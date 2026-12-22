//! Retained path dispatch. The kernel uses the raster material table, surface
//! evaluation and programs (hit.slang), and the same per-frame TLAS/light
//! buffer; no second geometry, material or lighting install.
use crate::pipelines::buffer_entry;
use crate::slang_forward::CLOSEST_STAGE;
use crate::*;
use vork_slang::renderer_registry::{
    REG_CAMERA_SOLID_BATCH,
    REG_PATH_ANALYTIC_TERMS, REG_PATH_FIELD_BASE, REG_PATH_MEDIUM_PHASE_TERM,
    REG_PATH_INTERFACE_WORDS, REG_PATH_LAMP_REPLAY_PLANES, REG_PATH_MESH_BASE, REG_PATH_SURFACE_TERMS,
};

#[allow(dead_code)]
mod path_queue_tail {
    include!(concat!(env!("OUT_DIR"), "/path_queue_tail.rs"));
}
use path_queue_tail as layout;
pub(crate) use path_queue_tail::{BUILTIN_SURFACE_WIDTH, MARKER_ADMIT_CAMERA, MARKER_RECORD_LIT};
mod pool;
pub(crate) mod stages;
use stages::{Launch, PathStage};

include!(concat!(env!("OUT_DIR"), "/path_uniform.rs"));
const _: () = assert!(std::mem::size_of::<PathUniform>() == if cfg!(target_os="macos") {336} else {320});

/// Open-lighting record before the variable-length visibility contributions.
/// The trailing direction exists only when an installed lit program reads it.
#[repr(C)]
pub(crate) struct LitReceiver {
    color: [u32; 3],
    direct: [u32; 3],
    visibility_count: u32,
    world_count: u32,
    normal: [u32; 3],
    opacity: u32,
    front_facing: u32,
    world: [u32; 3],
    rest: [u32; 3],
    tangent: [u32; 3],
    direction: [u32; 3],
}

impl LitReceiver {
    fn words(direction: bool) -> u32 {
        let bytes = if direction {
            std::mem::size_of::<Self>()
        } else {
            std::mem::offset_of!(Self, direction)
        };
        (bytes / std::mem::size_of::<u32>()) as u32
    }

    pub(crate) fn shader_layout(direction: bool) -> String {
        use std::fmt::Write;
        let words = Self::words(direction);
        let mut source = format!("static const uint lit_receiver_words = {words}u;\n");
        macro_rules! offsets {
            ($($field:ident),+ $(,)?) => {$(
                writeln!(
                    source,
                    concat!("static const uint lit_receiver_", stringify!($field), " = {}u;"),
                    std::mem::offset_of!(Self, $field) / std::mem::size_of::<u32>(),
                ).unwrap();
            )+};
        }
        offsets!(color, direct, visibility_count, world_count, normal, opacity, front_facing, world, rest, tangent);
        if direction {
            source.push_str("#define VORK_PATH_LIT_DIRECTION 1\n");
            offsets!(direction);
        }
        source
    }
}

/// Renderer object rows are split by material primitives and reordered during
/// draw grouping. Recover the authored mesh-instance identity of every row,
/// across all its material groups (u32::MAX for rows no draw uses).
/// This must never use a material ID, output segmentation ID, or TLAS primitive.
pub(crate) fn mesh_identities(draws: &[install::Draw], roots: &[install::MeshRoot]) -> Result<Vec<u32>> {
    let mut identities=std::collections::HashMap::new();
    let mut objects=vec![u32::MAX;roots.len()];
    for draw in draws {
        for object in draw.instances.clone() {
            let root=&roots[object as usize];
            // Material primitives share the imported path and both placement indices.
            let subtree_row = root.subtree_placement.map(|(_, row)| row);
            let key = (root.node, draw.gltf_path.identity(), subtree_row, root.instance_index);
            let next=u32::try_from(identities.len()).context("too many mesh identities")?;
            objects[object as usize]=*identities.entry(key).or_insert(next);
        }
    }
    Ok(objects)
}

/// Per-owner local-space AABB center and half-extents `[cx, cy, cz, hx, hy, hz]`
/// for spatial RandomWalk subsurface walks. Unbounded owners (evaluated, point,
/// curve, implicit, non-finite, or multi-placement) store `hx = -1.0` so the
/// shader skips exterior bounding-sphere culling and Russian roulette for them.
pub(crate) fn subsurface_owner_bounds(
    draws: &[install::Draw],
    roots: &[install::MeshRoot],
    subsurface_ids: &[u32],
) -> Vec<[f32; 6]> {
    let count = subsurface_ids
        .iter()
        .copied()
        .filter(|&id| id != u32::MAX)
        .map(|id| id as usize + 1)
        .max()
        .unwrap_or(0);
    if count == 0 {
        return Vec::new();
    }
    const EMPTY: (Vec3, Vec3) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    let mut local = vec![EMPTY; count];
    let mut first = vec![None::<usize>; count];
    let mut bounded = vec![true; count];
    for draw in draws {
        let draw_bounded = !draw.evaluated()
            && !draw.layout.points
            && draw.procedural_points.is_none()
            && draw.curves.is_none()
            && draw.implicit.is_none()
            && draw.bounds.0.is_finite()
            && draw.bounds.1.is_finite();
        for object in draw.instances.clone() {
            let object = object as usize;
            let Some(&owner) = subsurface_ids.get(object).filter(|&&id| id != u32::MAX) else {
                continue;
            };
            let id = owner as usize;
            if !draw_bounded
                || first[id].is_some_and(|other| !roots[other].same_placement(&roots[object]))
            {
                bounded[id] = false;
                continue;
            }
            first[id].get_or_insert(object);
            local[id] = (local[id].0.min(draw.bounds.0), local[id].1.max(draw.bounds.1));
        }
    }
    local
        .into_iter()
        .zip(bounded)
        .map(|((lo, hi), ok)| {
            if ok && lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z {
                let center = 0.5 * (lo + hi);
                let half = (0.5 * (hi - lo)).max(Vec3::ZERO);
                [center.x, center.y, center.z, half.x, half.y, half.z]
            } else {
                [0., 0., 0., -1., -1., -1.]
            }
        })
        .collect()
}

/// Dielectric solids: mesh instances with a solid-transmission material group.
#[derive(Default)]
pub(crate) struct Solids {
    /// Per object row: its solid if the row's material transmits, else u32::MAX.
    pub(crate) boundaries: Vec<u32>,
    /// Per object row: the solid owning the row's mesh instance, opaque groups included.
    pub(crate) owners: Vec<u32>,
    pub(crate) count: u32,
}
pub(crate) fn solids(draws: &[install::Draw], roots: &[install::MeshRoot], materials: &[Material]) -> Result<Solids> {
    solids_for(draws, roots, |material|materials[material].solid_transmission)
}
pub(crate) fn solids_for(draws: &[install::Draw], roots: &[install::MeshRoot], transmits:impl Fn(usize)->bool) -> Result<Solids> {
    solids_for_draws(draws, roots, |draw| transmits(draw.material))
}
pub(crate) fn solids_for_draws(draws: &[install::Draw], roots: &[install::MeshRoot], transmits: impl Fn(&install::Draw) -> bool) -> Result<Solids> {
    let mut transmitting = draws.iter().filter(|draw| transmits(draw)).peekable();
    if transmitting.peek().is_none() {return Ok(Solids::default());}
    let meshes = mesh_identities(draws, roots)?;
    // Mesh identities are dense from 0; u32::MAX marks rows no draw uses.
    let mut solid_of = vec![u32::MAX; meshes.iter().filter(|&&m| m != u32::MAX).map(|&m| m as usize + 1).max().unwrap_or(0)];
    let mut boundaries = vec![u32::MAX; roots.len()];
    let mut count = 0u32;
    for draw in transmitting {
        for object in draw.instances.clone() {
            let solid = &mut solid_of[meshes[object as usize] as usize];
            if *solid == u32::MAX {
                *solid = count;
                count = count.checked_add(1).context("too many path dielectric boundaries")?;
            }
            boundaries[object as usize] = *solid;
        }
    }
    let owners = meshes.iter().map(|&mesh| solid_of.get(mesh as usize).copied().unwrap_or(u32::MAX)).collect();
    Ok(Solids { boundaries, owners, count })
}

/// Check all material ranges together, so a range boundary can close against
/// another range and excess uses of an edge still invalidate the proof.
fn closed_edges<K: Ord + std::hash::Hash + Copy>(triangles: impl Iterator<Item = [K; 3]>) -> bool {
    let (edges, collapsed) = crate::geometry::triangle_edge_uses(triangles);
    !collapsed && edges.values().all(|&uses| uses == (2, 0))
}

fn triangles(indices: &[u32]) -> impl Iterator<Item = [u32; 3]> + '_ {
    indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]])
}

#[derive(Clone)]
struct BoundaryRange<'a> {
    geometry: &'a crate::geometry::Geometry,
    start: usize,
    end: usize,
    deform: bool,
    transmitting: bool,
    unknown: bool,
    possible_glass: bool,
    static_for_diagnostics: bool,
    authored_mesh: bool,
    authored_positions: Option<&'a [[f32; 3]]>,
}

type BoundaryRangeKey = (usize, usize, usize, bool);

impl<'a> BoundaryRange<'a> {
    fn key(&self) -> BoundaryRangeKey {
        (std::ptr::from_ref(self.geometry).addr(), self.start, self.end, self.deform)
    }

    fn for_draw(draw: &'a install::Draw, deform: bool) -> Option<Self> {
        let geometry = draw.exit_geometry.as_deref()?;
        let start = draw.primitive_start as usize * 3;
        let end = start + draw.count as usize;
        geometry.indices.get(start..end)?;
        // A deformation binding retains the indexed base mesh. Its winding
        // is an authored property even when a skin or morph changes the pose.
        let base_mesh = !draw.computed && draw.deform.is_some();
        let authored_positions = draw.deform.as_ref().and_then(|d| d.diagnostic_positions.as_deref())
            .map(Vec::as_slice).filter(|p| p.len() == geometry.vertices.len());
        Some(BoundaryRange { geometry, start, end, deform, unknown: false, possible_glass: false, transmitting: false,
            static_for_diagnostics: !deform || base_mesh, authored_mesh: !draw.computed, authored_positions })
    }

    fn position(&self, index: u32) -> [f32;3] {
        self.authored_positions.map_or_else(|| self.geometry.vertices[index as usize].POSITION, |p| p[index as usize])
    }

    fn weld_address(&self) -> usize {
        self.authored_positions.map_or_else(|| self.key().0, |p| p.as_ptr().addr())
    }

    fn triangles(&self) -> impl Iterator<Item = [u32; 3]> + use<'a> {
        triangles(&self.geometry.indices[self.start..self.end])
    }

}
mod solid_closure;
use solid_closure::boundary_closure;
pub(crate) use solid_closure::{OpenEdges, SolidClosure};

/// Closure belongs to the owning mesh instance regardless of which material
/// group caused it to be tracked. The proof follows the root as rows are regrouped.
pub(crate) fn prove_solid_closure(solids: &Solids, draws: &[install::Draw], roots: &[install::MeshRoot], known_glass: impl Fn(&install::Draw) -> (bool,bool), moving_positions: impl Fn(&install::Draw, usize) -> Option<bool>) -> Vec<SolidClosure> {
    if solids.count == 0 { return Vec::new(); }
    let mut ranges: Vec<_> = (0..solids.count).map(|_| Vec::new()).collect();
    let mut unknown = vec![false; solids.count as usize];
    let mut missing = vec![false; solids.count as usize];
    for draw in draws {
        let mut owners: Vec<_> = draw.instances.clone()
            .filter_map(|row| solids.owners.get(row as usize).copied().filter(|&id| id != u32::MAX))
            .collect();
        owners.sort_unstable();
        owners.dedup();
        if owners.is_empty() { continue; }
        let (transmitting, possible_glass) = known_glass(draw);
        for owner in owners {
            let id = owner as usize;
            let moving = moving_positions(draw, roots[draw.object as usize].node);
            unknown[id] |= moving.is_none();
            if let Some(mut range) = BoundaryRange::for_draw(draw, moving.unwrap_or(true)) {
                range.transmitting = transmitting;
                range.possible_glass = possible_glass;
                range.unknown = moving.is_none();
                range.static_for_diagnostics &= moving.is_some();
                ranges[id].push(range);
            } else {
                missing[id] = true;
            }
        }
    }
    // Deduplicate instances before scheduling topology work. Scatter results in
    // owner order so missing ranges and motion remain properties of each owner.
    use rayon::prelude::*;
    let mut cache = std::collections::HashMap::new();
    let mut unique = Vec::new();
    let mut welds = std::collections::HashMap::new();
    for ranges in &mut ranges {
        ranges.sort_unstable_by_key(BoundaryRange::key);
    }
    let owners: Vec<_> = ranges.iter().map(|ranges| {
        let key: Vec<_> = ranges.iter().map(|range| (range.key(), range.weld_address(), range.transmitting, range.unknown, range.possible_glass, range.static_for_diagnostics, range.authored_mesh)).collect();
        *cache.entry(key).or_insert_with(|| {
            for range in ranges.iter() {
                welds.entry(range.weld_address()).or_default();
            }
            unique.push(ranges.as_slice());
            unique.len() - 1
        })
    }).collect();
    let proofs: Vec<_> = unique.into_par_iter()
        .map(|ranges| boundary_closure(ranges, &welds)).collect();
    owners.into_iter().zip(unknown).zip(missing).map(|((index, unknown), missing)| {
        let mut proof = proofs[index].clone();
        proof.closed &= !unknown && !missing;
        proof.missing_ranges = missing;
        proof
    }).collect()
}

/// A path solid's bounds in its object space and the object row whose transform places them.
pub(crate) struct PathSolid {
    pub(crate) lo: Vec3, pub(crate) hi: Vec3, pub(crate) row: u32,
    /// Conservative world-space surface bounds; moving/unknown geometry is infinite.
    pub(crate) contact_bounds: (Vec3,Vec3),
    /// Conservative Chebyshev surface-to-surface clearance to every other solid
    /// (tighter than AABB gap for nested/concentric static triangle solids).
    pub(crate) surface_clearance: Option<f32>,
    /// Rest bounds of a closed, consistently placed domain. Shadow discovery
    /// refits deforming domains from the existing evaluated geometry bounds.
    pub(crate) shadow_bounds: Option<(Vec3,Vec3)>,
    /// World bounds of a closed solid that never moves or changes shape: every
    /// point the kernel lets it hold lies within them (placed_bounds). None for
    /// open, deforming, compute-placed or animated solids, which may hold any point.
    pub(crate) rest_bounds: Option<(Vec3,Vec3)>,
    /// Conservative upper bound on the solid's own world-space surface position
    /// error (constant term; moving solids add a world-proportional term on GPU).
    pub(crate) error_bound: f32,
}

#[derive(Default)]
pub(crate) struct Occupancy {
    pub(crate) solids: Vec<PathSolid>,
    pub(crate) overlap: u32,
    /// The most bounded solids (fixed, or moved rigidly with their group)
    /// whose bounds hold one point.
    pub(crate) bounded_overlap: u32,
    /// Solids that may hold any point: open, deforming or compute-placed.
    pub(crate) unbounded: u32,
}

/// Unbounded solids a staged interior row holds beyond the bounded overlap.
/// With no more unbounded solids than this the row is a proof. Otherwise
/// (127,500 open rain streaks in Neon Street) the proof would need a row per
/// solid; real paths hold a few at once, and a path that fills its row asks
/// collection for wider rows and fewer simultaneous paths.
pub(crate) const UNBOUNDED_INTERIOR_ALLOWANCE: u32 = 16;

impl Occupancy {
    pub(crate) fn kernel_capacity(&self) -> u32 {
        kernel_boundaries(self.overlap)
    }

    /// The most solids one staged path retains at once. Before each crossing
    /// the kernel drops every tracked solid whose bounds cannot hold the hit
    /// point (reconcile_occupancy). The crossing then adds only the hit solid
    /// and contacts whose bounds hold that point (boundary_event), provisional
    /// entries and absent exits included, and camera containment adds only
    /// solids whose bounds hold the origin. Each solid appears once. So a path
    /// never holds more than the solids whose bounds hold one point: at most
    /// the bounded overlap plus every unbounded solid (open, deforming and
    /// compute-placed solids hold every point; animated groups overlap
    /// anything outside their group). Separated instances need one.
    pub(crate) fn interior_bound(&self) -> u32 {
        let solids = u32::try_from(self.solids.len()).unwrap_or(u32::MAX);
        if solids == 0 { 0 } else { self.overlap.min(self.bounded_overlap.saturating_add(self.unbounded)).clamp(1, solids) }
    }

    /// Descriptors in each staged path's initial interior row: the bound,
    /// unless more than UNBOUNDED_INTERIOR_ALLOWANCE unbounded solids make it
    /// larger than the bounded overlap plus that allowance.
    pub(crate) fn interior_row(&self) -> u32 {
        let bound = self.interior_bound();
        bound.min(self.bounded_overlap.saturating_add(UNBOUNDED_INTERIOR_ALLOWANCE).max(1))
    }

    pub(crate) fn refraction_capacity(&self, enabled: bool) -> u32 {
        // Thin-only walks retain a slot to distinguish them from disabled transport.
        if enabled { self.kernel_capacity().max(1) } else { 0 }
    }

    pub(crate) fn camera_exterior(&self, origins: impl FnOnce() -> Result<Option<Vec<(Vec3, f32)>>>) -> Result<bool> {
        Ok(self.solids.is_empty() || camera_exterior(&self.solids, origins()?.as_deref()))
    }
}

/// Each solid's bounds in its object space (the union of its material groups'
/// draw bounds); ±inf for solids that deform, displace,
/// whose groups do not share one transform, or that are open (a water plane, a
/// single-surface pane): an open solid stays the half-space its faces bound.
///
/// Also returns the occupancy capacity: a bound on how many solids' bounds can
/// hold one point at one time. Solids that never move overlap as their world
/// bounds do. A solid moved by animation moves rigidly with the nearest node on
/// its chain that animates itself (a transform track, an aim, a glTF clip); the
/// solids sampling one such node at the same time offset keep their relative placement, so they overlap
/// as their bounds do in that node's frame, whatever it does over time, scale
/// 0 included. Each such group can overlap anything, so their capacities add.
/// Animated materials do not move geometry.
#[allow(clippy::too_many_arguments)]
pub(crate) fn occupancy(solids: &Solids, draws: &[install::Draw], roots: &[install::MeshRoot], nodes: &[install::EvalNode], objects: &[Object], compute: Option<&crate::compute::Compute>, animation: &crate::animation::Plan, targets: &crate::targets::Plan) -> Occupancy {
    const EMPTY: (Vec3, Vec3) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    let count = solids.count as usize;
    if count == 0 {return Occupancy::default();}
    let mut local = vec![EMPTY; count];
    let mut first = vec![None::<usize>; count];
    let mut unbounded = vec![false; count];
    let mut geometry_unbounded=vec![false;count];
    let mut moving_geometry = vec![false; count];
    let mut computed_placement = vec![false; count];
    let mut triangle_only = vec![true; count];
    let mut solid_draws: Vec<Vec<(usize, usize)>> = vec![Vec::new(); count];
    for (index, draw) in draws.iter().enumerate() {
        let device_placed = compute.is_some_and(|c| c.computed_draw(index));
        let has_static_tris = draw.implicit.is_none()
            && draw.curves.is_none()
            && draw.procedural_points.is_none()
            && BoundaryRange::for_draw(draw, false).is_some();
        for object in draw.instances.clone() {
            let object = object as usize;
            let Some(&id) = solids.owners.get(object).filter(|&&id| id != u32::MAX) else {continue};
            let id = id as usize;
            local[id] = (local[id].0.min(draw.bounds.0), local[id].1.max(draw.bounds.1));
            moving_geometry[id] |= draw.evaluated();
            computed_placement[id] |= device_placed;
            let placement_unbounded=first[id].is_some_and(|other| !roots[other].same_placement(&roots[object]));
            geometry_unbounded[id] |= placement_unbounded;
            unbounded[id] |= placement_unbounded;
            first[id].get_or_insert(object);
            unbounded[id] |= !roots[object].closed_solid;
            if has_static_tris {
                solid_draws[id].push((index, object));
            } else {
                triangle_only[id] = false;
            }
        }
    }
    let placed = |id: usize, model: Mat4| placed_bounds(local[id], model);
    let moves_itself = |node: usize| animation.transforms_node(node) || targets.aims[node].is_some()
        || (nodes[node].embedded.is_some() && nodes[node].dynamic);
    let mut fixed = Vec::new();
    let mut contact_bounds=vec![UNBOUNDED;count];
    let mut surface_margins = vec![f32::INFINITY; count];
    let mut rest_bounds=vec![None;count];
    let mut groups = std::collections::HashMap::<(usize, u32), Vec<(Vec3, Vec3)>>::new();
    for id in 0..count {
        let Some(object) = first[id] else {continue};
        let root = &roots[object];
        // Static nodes between the solid and the node that moves it.
        let mut chain = Vec::new();
        let mut node = Some(root.frame());
        let mover = loop {
            let Some(n) = node else {break None};
            if moves_itself(n) {break Some(n);}
            chain.push(n);
            node = nodes[n].parent;
        };
        if !computed_placement[id] && !geometry_unbounded[id] && !moving_geometry[id] && mover.is_none() {
            let (bounds, error) = placed_bounds_with_error(local[id], objects[object].model);
            contact_bounds[id] = bounds;
            surface_margins[id] = error.length();
        }
        // Device placement precludes a world-space overlap proof. Its rigid
        // transform still places the local bounds through the canonical object row.
        if computed_placement[id] || unbounded[id] || moving_geometry[id] {fixed.push(UNBOUNDED); continue;}
        match mover {
            None => {
                let bounds=placed(id, objects[object].model);
                rest_bounds[id]=(bounds.0.is_finite() && bounds.1.is_finite()).then_some(bounds);
                fixed.push(bounds);
            }
            // An embedded glTF node's world comes from its asset pose, not this chain.
            Some(_) if chain.iter().any(|&n| nodes[n].embedded.is_some()) => fixed.push(UNBOUNDED),
            Some(mover) => {
                let relative = chain.iter().rev().fold(Mat4::IDENTITY, |m, &n| m * nodes[n].node.transform.matrix()) * root.local;
                // Instance pose sampling shifts the entire ancestor chain.
                let offset = root.time_offset_key();
                // Relative placement: the kernel's margin also grows with the
                // node's world translation, which this does not bound.
                groups.entry((mover, offset)).or_default().push(placed(id, relative));
            }
        }
    }
    // Each solid set is swept once. An unbounded solid holds every point, so
    // it adds one to the bound of every point: the full bound is the bounded
    // overlap plus the unbounded count.
    let unbounded_solids = fixed.iter().filter(|&&bounds| bounds == UNBOUNDED).count();
    fixed.retain(|&bounds| bounds != UNBOUNDED);
    let bounded_overlap = groups.values().fold(overlap_capacity(&fixed), |sum, group| sum.saturating_add(overlap_capacity(group)));
    let unbounded_solids = u32::try_from(unbounded_solids).unwrap_or(u32::MAX);
    let capacity = bounded_overlap.saturating_add(unbounded_solids);
    let surface_clearances = compute_surface_clearances(
        &contact_bounds,
        &surface_margins,
        &triangle_only,
        &solid_draws,
        draws,
        objects,
    );
    // A solid without a row is in no draw, so never hit or tracked; its row is unused.
    let solids: Vec<_> = local.into_iter().zip(unbounded).zip(moving_geometry).zip(first).zip(contact_bounds).zip(rest_bounds).zip(surface_clearances).map(|(((((((lo, hi), unbounded), moving), first), contact_bounds), rest_bounds), surface_clearance)| {
        let row = first.unwrap_or_default() as u32;
        let error_bound = first.map_or(0.0, |obj| solid_error_bound((lo, hi), objects[obj].model, contact_bounds));
        let shadow_bounds=(!unbounded).then_some((lo,hi));
        let (lo, hi) = if unbounded || moving {UNBOUNDED} else {(lo, hi)};
        PathSolid { lo, hi, row, shadow_bounds, contact_bounds, surface_clearance: Some(surface_clearance), rest_bounds, error_bound }
    }).collect();
    #[cfg(test)]
    INSTALLED_SOLID_CLEARANCES.with_borrow_mut(|slot| if let Some(slot) = slot {
        *slot = contact_clearances(&solids);
    });
    Occupancy { solids, overlap: capacity, bounded_overlap, unbounded: unbounded_solids }
}
/// Whether a node's world position is fixed for the life of the install: no
/// transform track, glTF clip or aim moves it or any ancestor. An aim on the
/// node itself only turns it about that position.
pub(crate) fn position_at_rest(node: usize, nodes: &[install::EvalNode], animation: &crate::animation::Plan, targets: &crate::targets::Plan) -> bool {
    let moved = |n: usize| animation.transforms_node(n) || (nodes[n].embedded.is_some() && nodes[n].dynamic);
    !moved(node) && std::iter::successors(nodes[node].parent, |&n| nodes[n].parent).all(|n| !moved(n) && targets.aims[n].is_none())
}
/// Whether no camera sample can start inside a solid, so camera containment
/// (dielectric_scene.slang camera_occupancy) is empty for every sample of every
/// frame. `origins` are balls holding every origin of every reachable camera
/// (camera_program::origin_balls); None is a camera whose origins are unknown.
/// Every solid must be closed and at rest, and every ball must miss every
/// solid's placed bounds, which hold each point the kernel's bounds test
/// admits: then no containment candidate passes that test. Without a solid
/// there is nothing to be inside, whatever the cameras are or do.
pub(crate) fn camera_exterior(solids: &[PathSolid], origins: Option<&[(Vec3, f32)]>) -> bool {
    if solids.is_empty() {return true;}
    let Some(origins) = origins else {return false};
    solids.iter().all(|solid| solid.rest_bounds.is_some_and(|(lo, hi)|
        origins.iter().all(|&(centre, radius)| (lo - centre).max(centre - hi).max(Vec3::ZERO).length() > radius)))
}
/// Small register-resident interior list. Actual deeper nesting spills to the
/// device-backed material arena; scene size never grows invocation-private state.
pub(crate) const INLINE_BOUNDARIES: u32 = vork_slang::renderer_registry::REG_PATH_REGISTER_BOUNDARIES;
pub(crate) const BOUNDED_BOUNDARIES: u32 = vork_slang::renderer_registry::REG_PATH_BOUNDED_BOUNDARIES;
pub(crate) fn kernel_boundaries(capacity: u32) -> u32 {capacity.min(BOUNDED_BOUNDARIES + 1)}
/// Conservative per-solid Chebyshev clearance to every other solid's static
/// surface bounds. When a hit's contact interval has max component strictly
/// below `clearance[solid]`, no other solid's bounds can intersect that
/// interval, so `boundary_contact_possible` skips the contact ray query in O(1)
/// regardless of the solid count.
pub(crate) fn contact_clearances(solids: &[PathSolid]) -> Vec<f32> {
    let count = solids.len();
    if count == 0 { return Vec::new(); }
    if count == 1 { return vec![f32::INFINITY]; }
    if solids.iter().all(|s| s.surface_clearance.is_some()) {
        return solids.iter().map(|s| s.surface_clearance.unwrap()).collect();
    }
    if count > 2048 || solids.iter().any(|s| !s.contact_bounds.0.is_finite() || !s.contact_bounds.1.is_finite()) {
        return vec![0.0; count];
    }
    let shrink = 1.0_f32 - 4.0 * f32::EPSILON;
    (0..count).map(|i| {
        let (lo_i, hi_i) = solids[i].contact_bounds;
        let mut min_gap = f32::INFINITY;
        for (j, other) in solids.iter().enumerate() {
            if i == j { continue; }
            let (lo_j, hi_j) = other.contact_bounds;
            let gap = (lo_j - hi_i).max(lo_i - hi_j).max(Vec3::ZERO).max_element();
            if gap <= 0.0 { return 0.0; }
            min_gap = min_gap.min(gap);
        }
        (min_gap * shrink).max(0.0)
    }).collect()
}

fn solid_error_bound(local: (Vec3, Vec3), model: Mat4, contact_bounds: (Vec3, Vec3)) -> f32 {
    if !local.0.is_finite() || !local.1.is_finite() || crate::collapsed(model) {
        return 0.0;
    }
    let gamma = vork_slang::registry::FP32_GAMMA7;
    let mag = local.0.abs().max(local.1.abs());
    let span = (local.1 - local.0).abs();
    let ext = Vec3::splat(span.max_element());
    let abs_mat = |m: Mat4| Mat4::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs(), m.w_axis.abs());
    let am = abs_mat(model);
    if contact_bounds.0.is_finite() && contact_bounds.1.is_finite() {
        let inv = model.inverse();
        let ai = abs_mat(inv);
        let world_max = contact_bounds.0.abs().max(contact_bounds.1.abs());
        let local_err = gamma * (mag + ext + (ai * world_max.extend(1.0)).truncate());
        let world_err = (am * local_err.extend(0.0)).truncate() + gamma * (am * mag.extend(1.0)).truncate();
        if world_err.is_finite() {
            return world_err.max_element();
        }
    }
    let linear = glam::Mat3::from_mat4(model).abs();
    let lin_norm = (0..3).map(|i| linear.row(i).element_sum()).fold(0.0_f32, f32::max);
    let e = gamma * (6.0 * (mag.max_element() + span.max_element()) * lin_norm.max(1.0));
    if e.is_finite() { e } else { 0.0 }
}

/// Conservative per-solid upper bound on the constant position-error term of
/// any other solid whose static bounds can meet this solid (or any moving
/// solid). Disjoint solids get 0.0 so `boundary_contact_possible` skips them
/// in O(1) without enlarging their search interval.
pub(crate) fn contact_neighbor_errors(solids: &[PathSolid]) -> Vec<f32> {
    let count = solids.len();
    if count <= 1 { return vec![0.0; count]; }
    if count > 2048 {
        let global = solids.iter().map(|s| s.error_bound).fold(0.0_f32, f32::max);
        return vec![global; count];
    }
    (0..count).map(|i| {
        let (lo_i, hi_i) = solids[i].contact_bounds;
        let finite_i = lo_i.is_finite() && hi_i.is_finite();
        let e_i = solids[i].error_bound;
        let mut best = 0.0_f32;
        for (j, other) in solids.iter().enumerate() {
            if i == j { continue; }
            let e_j = other.error_bound;
            if e_j <= best { continue; }
            let (lo_j, hi_j) = other.contact_bounds;
            let touches = if finite_i && lo_j.is_finite() && hi_j.is_finite() {
                let gap = (lo_j - hi_i).max(lo_i - hi_j).max(Vec3::ZERO).max_element();
                gap <= e_i + e_j
            } else {
                true
            };
            if touches { best = e_j; }
        }
        best
    }).collect()
}

struct SurfaceBvhNode {
    lo: Vec3,
    hi: Vec3,
    left: u32,
    right_or_count: u32,
    is_leaf: bool,
}

struct SolidSurfaceBvh {
    nodes: Vec<SurfaceBvhNode>,
    tris: Vec<[Vec3; 3]>,
    max_abs: f32,
}

impl SolidSurfaceBvh {
    fn build(mut tris: Vec<[Vec3; 3]>) -> Option<Self> {
        if tris.is_empty() { return None; }
        let mut max_abs = 1.0_f32;
        for tri in &tris {
            for &v in tri {
                if !v.is_finite() { return None; }
                max_abs = max_abs.max(v.abs().max_element());
            }
        }
        let mut nodes = Vec::with_capacity(tris.len());
        fn build_node(nodes: &mut Vec<SurfaceBvhNode>, tris: &mut [[Vec3; 3]], start: usize, end: usize) -> u32 {
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            let mut clo = Vec3::splat(f32::INFINITY);
            let mut chi = Vec3::splat(f32::NEG_INFINITY);
            for tri in &tris[start..end] {
                let tlo = tri[0].min(tri[1]).min(tri[2]);
                let thi = tri[0].max(tri[1]).max(tri[2]);
                lo = lo.min(tlo);
                hi = hi.max(thi);
                let c = (tlo + thi) * 0.5;
                clo = clo.min(c);
                chi = chi.max(c);
            }
            let count = end - start;
            let idx = nodes.len() as u32;
            if count <= 4 {
                nodes.push(SurfaceBvhNode { lo, hi, left: start as u32, right_or_count: count as u32, is_leaf: true });
                return idx;
            }
            let ext = chi - clo;
            let axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
            let mid = start + count / 2;
            tris[start..end].select_nth_unstable_by(mid - start, |a, b| {
                let ca = (a[0][axis] + a[1][axis] + a[2][axis]) * (1.0 / 3.0);
                let cb = (b[0][axis] + b[1][axis] + b[2][axis]) * (1.0 / 3.0);
                ca.total_cmp(&cb)
            });
            nodes.push(SurfaceBvhNode { lo, hi, left: 0, right_or_count: 0, is_leaf: false });
            let left = build_node(nodes, tris, start, mid);
            let right = build_node(nodes, tris, mid, end);
            nodes[idx as usize].left = left;
            nodes[idx as usize].right_or_count = right;
            idx
        }
        let len = tris.len();
        build_node(&mut nodes, &mut tris, 0, len);
        Some(Self { nodes, tris, max_abs })
    }
}

fn aabb_dist_sq(lo_a: Vec3, hi_a: Vec3, lo_b: Vec3, hi_b: Vec3) -> f32 {
    (lo_b - hi_a).max(lo_a - hi_b).max(Vec3::ZERO).length_squared()
}

fn point_triangle_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 { return ap.length_squared(); }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 { return bp.length_squared(); }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom > 0.0 { d1 / denom } else { 0.0 };
        return (ap - ab * v).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 { return cp.length_squared(); }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom > 0.0 { d2 / denom } else { 0.0 };
        return (ap - ac * w).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom > 0.0 { (d4 - d3) / denom } else { 0.0 };
        return (bp - (c - b) * w).length_squared();
    }
    let denom = va + vb + vc;
    if denom <= 0.0 {
        return ap.length_squared().min(bp.length_squared()).min(cp.length_squared());
    }
    let inv = 1.0 / denom;
    let v = vb * inv;
    let w = vc * inv;
    (ap - ab * v - ac * w).length_squared()
}

fn segment_segment_dist_sq(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> f32 {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.length_squared();
    let e = d2.length_squared();
    let f = d2.dot(r);
    let eps = 1e-24_f32;
    let (s, t) = if a <= eps && e <= eps {
        (0.0, 0.0)
    } else if a <= eps {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= eps {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom > eps { ((b * f - c * e) / denom).clamp(0.0, 1.0) } else { 0.0 };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    ((p1 + d1 * s) - (p2 + d2 * t)).length_squared()
}

fn segment_triangle_intersects(p0: Vec3, p1: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> bool {
    let dir = p1 - p0;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() <= 1e-12 { return false; }
    let f = 1.0 / a;
    let s = p0 - v0;
    let u = f * s.dot(h);
    if !(-1e-6..=1.0 + 1e-6).contains(&u) { return false; }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-6 || u + v > 1.0 + 1e-6 { return false; }
    let t = f * e2.dot(q);
    (-1e-6..=1.0 + 1e-6).contains(&t)
}

fn tri_tri_dist_sq(a: [Vec3; 3], b: [Vec3; 3]) -> f32 {
    for k in 0..3 {
        if segment_triangle_intersects(a[k], a[(k + 1) % 3], b[0], b[1], b[2])
            || segment_triangle_intersects(b[k], b[(k + 1) % 3], a[0], a[1], a[2])
        {
            return 0.0;
        }
    }
    let mut best = f32::INFINITY;
    for k in 0..3 {
        best = best.min(point_triangle_dist_sq(a[k], b[0], b[1], b[2]));
        best = best.min(point_triangle_dist_sq(b[k], a[0], a[1], a[2]));
    }
    for k in 0..3 {
        let a0 = a[k];
        let a1 = a[(k + 1) % 3];
        for m in 0..3 {
            best = best.min(segment_segment_dist_sq(a0, a1, b[m], b[(m + 1) % 3]));
        }
    }
    best
}

fn bvh_min_dist_sq(a: &SolidSurfaceBvh, b: &SolidSurfaceBvh, max_checks: usize) -> f32 {
    let mut best = tri_tri_dist_sq(a.tris[0], b.tris[0]);
    if best == 0.0 { return 0.0; }
    let mut checks = 0usize;
    let mut stack = Vec::with_capacity(64);
    stack.push((0u32, 0u32, aabb_dist_sq(a.nodes[0].lo, a.nodes[0].hi, b.nodes[0].lo, b.nodes[0].hi)));
    while let Some((ia, ib, lb)) = stack.pop() {
        if lb >= best { continue; }
        checks += 1;
        if checks > max_checks { return 0.0; }
        let na = &a.nodes[ia as usize];
        let nb = &b.nodes[ib as usize];
        if na.is_leaf && nb.is_leaf {
            let sa = na.left as usize;
            let ea = sa + na.right_or_count as usize;
            let sb = nb.left as usize;
            let eb = sb + nb.right_or_count as usize;
            for &ta in &a.tris[sa..ea] {
                for &tb in &b.tris[sb..eb] {
                    checks += 1;
                    if checks > max_checks { return 0.0; }
                    let d = tri_tri_dist_sq(ta, tb);
                    if d < best {
                        best = d;
                        if best == 0.0 { return 0.0; }
                    }
                }
            }
            continue;
        }
        let split_a = if na.is_leaf {
            false
        } else if nb.is_leaf {
            true
        } else {
            (na.hi - na.lo).length_squared() >= (nb.hi - nb.lo).length_squared()
        };
        if split_a {
            let c0 = na.left;
            let c1 = na.right_or_count;
            let d0 = aabb_dist_sq(a.nodes[c0 as usize].lo, a.nodes[c0 as usize].hi, nb.lo, nb.hi);
            let d1 = aabb_dist_sq(a.nodes[c1 as usize].lo, a.nodes[c1 as usize].hi, nb.lo, nb.hi);
            // Push farther child first so the closer child pops first and tightens `best`.
            if d0 <= d1 {
                if d1 < best { stack.push((c1, ib, d1)); }
                if d0 < best { stack.push((c0, ib, d0)); }
            } else {
                if d0 < best { stack.push((c0, ib, d0)); }
                if d1 < best { stack.push((c1, ib, d1)); }
            }
        } else {
            let c0 = nb.left;
            let c1 = nb.right_or_count;
            let d0 = aabb_dist_sq(na.lo, na.hi, b.nodes[c0 as usize].lo, b.nodes[c0 as usize].hi);
            let d1 = aabb_dist_sq(na.lo, na.hi, b.nodes[c1 as usize].lo, b.nodes[c1 as usize].hi);
            if d0 <= d1 {
                if d1 < best { stack.push((ia, c1, d1)); }
                if d0 < best { stack.push((ia, c0, d0)); }
            } else {
                if d0 < best { stack.push((ia, c0, d0)); }
                if d1 < best { stack.push((ia, c1, d1)); }
            }
        }
    }
    best
}

/// Conservative per-solid Chebyshev clearance to every other solid's surface.
/// Uses O(1) AABB gap when disjoint and falls back to exact triangle-BVH
/// surface distance when static triangle solids have overlapping AABBs (such as
/// concentric dielectric shells or nested glass vessels).
fn compute_surface_clearances(
    contact_bounds: &[(Vec3, Vec3)],
    surface_margins: &[f32],
    triangle_only: &[bool],
    solid_draws: &[Vec<(usize, usize)>],
    draws: &[install::Draw],
    objects: &[Object],
) -> Vec<f32> {
    const MAX_SOLID_TRIS: usize = 65_536;
    const MAX_PAIR_CHECKS: usize = 65_536;
    let count = contact_bounds.len();
    if count == 0 { return Vec::new(); }
    if count == 1 { return vec![f32::INFINITY]; }
    if count > 2048 || contact_bounds.iter().any(|b| !b.0.is_finite() || !b.1.is_finite()) {
        return vec![0.0; count];
    }
    let mut clearances = vec![f32::INFINITY; count];
    let mut bvhs: Vec<Option<Option<SolidSurfaceBvh>>> = (0..count).map(|_| None).collect();
    let get_bvh = |id: usize, bvhs: &mut [Option<Option<SolidSurfaceBvh>>]| -> bool {
        if bvhs[id].is_none() {
            let built = if triangle_only[id] && surface_margins[id].is_finite() {
                let mut total = 0usize;
                for &(di, _) in &solid_draws[id] {
                    total = total.saturating_add((draws[di].count as usize) / 3);
                }
                if total > 0 && total <= MAX_SOLID_TRIS {
                    let mut tris = Vec::with_capacity(total);
                    for &(di, obj) in &solid_draws[id] {
                        let model = objects[obj].model;
                        if let Some(range) = BoundaryRange::for_draw(&draws[di], false) {
                            let verts = &range.geometry.vertices;
                            for [a, b, c] in range.triangles() {
                                tris.push([
                                    model.transform_point3(Vec3::from(verts[a as usize].POSITION)),
                                    model.transform_point3(Vec3::from(verts[b as usize].POSITION)),
                                    model.transform_point3(Vec3::from(verts[c as usize].POSITION)),
                                ]);
                            }
                        }
                    }
                    SolidSurfaceBvh::build(tris)
                } else {
                    None
                }
            } else {
                None
            };
            bvhs[id] = Some(built);
        }
        bvhs[id].as_ref().unwrap().is_some()
    };
    let inv_sqrt3 = 1.0_f32 / 3.0_f32.sqrt();
    for i in 0..count {
        let (lo_i, hi_i) = contact_bounds[i];
        for j in (i + 1)..count {
            let (lo_j, hi_j) = contact_bounds[j];
            let gap = (lo_j - hi_i).max(lo_i - hi_j).max(Vec3::ZERO).max_element();
            let pair = if gap > 0.0 {
                gap
            } else if clearances[i] == 0.0 && clearances[j] == 0.0 {
                0.0
            } else if get_bvh(i, &mut bvhs) && get_bvh(j, &mut bvhs) {
                let a = bvhs[i].as_ref().unwrap().as_ref().unwrap();
                let b = bvhs[j].as_ref().unwrap().as_ref().unwrap();
                let d_sq = bvh_min_dist_sq(a, b, MAX_PAIR_CHECKS);
                if d_sq > 0.0 {
                    let max_coord = a.max_abs.max(b.max_abs);
                    let margin = surface_margins[i] + surface_margins[j] + 16.0 * f32::EPSILON * max_coord;
                    ((d_sq.sqrt() - margin).max(0.0)) * inv_sqrt3
                } else {
                    0.0
                }
            } else {
                0.0
            };
            clearances[i] = clearances[i].min(pair);
            clearances[j] = clearances[j].min(pair);
        }
    }
    let shrink = 1.0_f32 - 4.0 * f32::EPSILON;
    for c in &mut clearances {
        if c.is_finite() {
            *c = (*c * shrink).max(0.0);
        }
    }
    clearances
}

/// Object-space bounds under `model`, padded twice:
/// - by the f32 error of transforming them (cancellation included),
///   γ7·(|L|·r+|t|), with L, t the model's linear part and translation and r
///   the bounds' reach max(|lo|,|hi|);
/// - by the margin staged_transport.slang's solid_bounds_hold grants a point in object
///   space, γ7·(|W|·|p|+|W_t|) with W = model⁻¹. That margin grows with the
///   points it lets in: an object-space padding e covers it when
///   e ≥ A·e + c, with A = γ7·|L⁻¹|·|L| and c = γ7·|L⁻¹|·(|L|·r+2|t|), which
///   holds for e = ‖c‖∞/(1-‖A‖∞) while ‖A‖∞ < 1/2. |L|·e is its world size.
///
/// Every point the kernel lets a solid hold under `model` lies within the
/// result. Placements too ill-conditioned for that bound (‖A‖∞ ≥ 1/2, which
/// leaves room for e's own rounding), and singular ones (the kernel's test
/// holds every point there), are UNBOUNDED.
fn placed_bounds_with_error(bounds: (Vec3, Vec3), model: Mat4) -> ((Vec3, Vec3), Vec3) {
    let gamma = vork_slang::registry::FP32_GAMMA7;
    let (lo, hi) = crate::shadow_envelope::transformed(model, bounds);
    if crate::collapsed(model) {return (UNBOUNDED, Vec3::splat(f32::INFINITY));}
    let linear = glam::Mat3::from_mat4(model);
    let (l_abs, l_inv_abs) = (linear.abs(), linear.inverse().abs());
    let translation = model.w_axis.truncate().abs();
    let reach = bounds.0.abs().max(bounds.1.abs());
    let a = l_inv_abs * l_abs * gamma;
    let c = l_inv_abs * (l_abs * reach + 2. * translation) * gamma;
    let a_norm = (0..3).map(|i| a.row(i).element_sum()).fold(0_f32, f32::max);
    if !(a_norm < 0.5) {return (UNBOUNDED, Vec3::splat(f32::INFINITY));}
    let e = Vec3::splat(c.max_element() / (1. - a_norm));
    let error = (l_abs * reach + translation) * gamma + l_abs * e;
    let (lo, hi) = (lo - error, hi + error);
    if !lo.is_finite() || !hi.is_finite() {return (UNBOUNDED, Vec3::splat(f32::INFINITY));}
    ((lo, hi), error)
}
fn placed_bounds(bounds: (Vec3, Vec3), model: Mat4) -> (Vec3, Vec3) {
    placed_bounds_with_error(bounds, model).0
}
/// Bounds that hold every point.
const UNBOUNDED: (Vec3, Vec3) = (Vec3::splat(f32::NEG_INFINITY), Vec3::splat(f32::INFINITY));
/// At most this many boxes hold any one point. Boxes holding a common point
/// overlap on every axis, so this is at most the fewest boxes overlapping on
/// one axis, and at most one more than the most boxes any one box intersects
/// (staged_transport.slang's camera_occupancy relies on it).
///
/// The pairwise degrees come from a sweep along the axis with that fewest
/// overlap: every box open at another's start shares that axis coordinate with
/// it, so each box meets fewer than the axis bound of them, and the sweep costs
/// O(n log n + n·bound) whatever the arrangement. Once a degree reaches the
/// axis bound less one the pairwise bound can no longer tighten it, so the
/// sweep stops. A sweep that would pass PAIR_TEST_BUDGET tests is not run:
/// the grid bound (grid_capacity) tightens the axis bound instead.
fn overlap_capacity(bounds: &[(Vec3,Vec3)]) -> u32 {
    overlap_bound(bounds.iter().copied(), false).0
}
/// overlap_capacity, or with `disjoint_only` whether it is at most one
/// (stopping at the first meeting pair), and the box pairs it tested.
fn overlap_bound(bounds: impl Iterator<Item = (Vec3, Vec3)>, disjoint_only: bool) -> (u32, u64) {
    // An empty box (a degenerate transform, or no geometry) bounds nothing.
    let mut boxes:Vec<_>=bounds.filter(|(lo,hi)|lo.cmple(*hi).all()).collect();
    // A universal box touches every nonempty box. Its degree plus one is
    // already the population, so the pairwise bound cannot tighten the axis bound.
    let universal = boxes.contains(&UNBOUNDED);
    if universal && boxes.iter().all(|b| *b == UNBOUNDED) {
        return (boxes.len() as u32, 0);
    }
    // Each axis: its peak overlap, and its overlapping pairs (the boxes open
    // at each entry), which are the pair tests a sweep along it makes.
    let (axis,bound,pairs)=(0..3).map(|axis| {
        let mut events:Vec<_>=boxes.iter().flat_map(|&(lo,hi)|[(lo[axis],false),(hi[axis],true)]).collect();
        // Entries precede exits at touching endpoints; roundoff cannot remove a solid.
        // Numeric equality also puts -0 and +0 at the same coordinate.
        events.sort_by(|a,b|a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        let mut active=0u32;let mut peak=0;let mut pairs=0u64;
        for (_,exit) in events {if exit {active-=1;} else {pairs+=u64::from(active);active+=1;peak=peak.max(active);}}
        (axis,peak,pairs)
    }).min_by_key(|&(_,peak,_)|peak).unwrap_or((0,0,0));
    // The pairwise bound is at least one for any box.
    if universal || bound<=1 { return (bound, 0); }
    // A sweep past the budget (a large lattice: every axis crowded, no two
    // boxes meeting) is replaced by the grid bound.
    if pairs>PAIR_TEST_BUDGET { return (bound.min(grid_capacity(&boxes)), 0); }
    let (u,v)=((axis+1)%3,(axis+2)%3);
    boxes.sort_by(|a,b|a.0[axis].total_cmp(&b.0[axis]));
    let mut degree=if disjoint_only {Vec::new()} else {vec![0u32;boxes.len()]};
    let mut open:Vec<usize>=Vec::new();
    let mut tests=0u64;
    for i in 0..boxes.len() {
        let (lo,hi)=boxes[i];
        open.retain(|&j|boxes[j].1[axis]>=lo[axis]);
        tests+=open.len() as u64;
        for &j in &open {
            let (a,b)=boxes[j];
            if a[u]<=hi[u] && lo[u]<=b[u] && a[v]<=hi[v] && lo[v]<=b[v] {
                if disjoint_only {return (bound, tests);}
                degree[i]+=1;degree[j]+=1;
                if degree[i].max(degree[j])+1>=bound {return (bound, tests);}
            }
        }
        open.push(i);
    }
    (degree.iter().max().map_or(1,|d|d+1).min(bound), tests)
}
/// Pair tests overlap_capacity spends tightening its axis bound (well under a
/// second of install on one core).
const PAIR_TEST_BUDGET: u64 = 1<<26;
/// Cells one box may count in grid_capacity; larger boxes count everywhere.
const GRID_BOX_CELLS: i128 = 64;
/// At most this many nonempty, non-universal boxes hold any one point: the
/// most boxes meeting one cell of a uniform grid, plus the boxes spanning
/// more than GRID_BOX_CELLS cells. A point lies in one cell, and every box
/// holding it meets that cell (floor of a positive scaling is monotone). The
/// cell is the median box extent, so most boxes meet at most eight cells and
/// the cost is linear in the boxes.
fn grid_capacity(boxes: &[(Vec3,Vec3)]) -> u32 {
    let all = u32::try_from(boxes.len()).unwrap_or(u32::MAX);
    let mut extents:Vec<f32>=boxes.iter().map(|(lo,hi)|(*hi-*lo).max_element()).filter(|e|e.is_finite()).collect();
    if extents.is_empty() {return all;}
    let middle=extents.len()/2;
    let cell=f64::from(*extents.select_nth_unstable_by(middle,f32::total_cmp).1);
    if !(cell>0. && cell.is_finite()) {return all;}
    let index=|v:f32|(f64::from(v)/cell).floor() as i64;
    let mut cells=std::collections::HashMap::<[i64;3],u32>::new();
    let mut large=0u32;
    for (lo,hi) in boxes {
        let (a,b)=(lo.to_array().map(index),hi.to_array().map(index));
        // Each axis spans at most 2^64 cells (infinite or huge extents
        // saturate the casts), so stopping once the partial product passes the
        // limit keeps every product below 2^71.
        let small=(0..3).try_fold(1i128,|cells,k|Some(cells*(i128::from(b[k])-i128::from(a[k])+1)).filter(|&c|c<=GRID_BOX_CELLS));
        if small.is_none() {large+=1;continue;}
        for x in a[0]..=b[0] {for y in a[1]..=b[1] {for z in a[2]..=b[2] {*cells.entry([x,y,z]).or_default()+=1;}}}
    }
    cells.values().copied().max().unwrap_or(0).saturating_add(large).min(all)
}

pub(crate) fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    use wgpu::ShaderStages as Stages;
    let mut entries = crate::pipelines::global_entries();
    entries.extend([
        wgpu::BindGroupLayoutEntry {
            binding: 11,
            visibility: Stages::COMPUTE,
            ty: wgpu::BindingType::AccelerationStructure {
                vertex_return: false,
            },
            count: None,
        },
        buffer_entry(
            12,
            Stages::COMPUTE,
            wgpu::BufferBindingType::Storage { read_only: true },
        ),
        wgpu::BindGroupLayoutEntry {
            binding: 13, visibility: Stages::COMPUTE,
            ty: wgpu::BindingType::Buffer {ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true, min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<PathUniform>() as u64)},
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 14,
            visibility: Stages::COMPUTE,
            // Transport reads the camera environment pass's value from the
            // sample's output pixel before writing the sample there.
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::ReadWrite,
                format: wgpu::TextureFormat::Rgba32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        },
        buffer_entry(
            15,
            Stages::COMPUTE,
            wgpu::BufferBindingType::Storage { read_only: true },
        ),
        buffer_entry(27, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
        pipelines::environment_texture_entry(16),
        buffer_entry(17, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
        buffer_entry(18, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
        buffer_entry(19, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(20, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(24, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(25, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        buffer_entry(26, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
    ]);
    entries.push(buffer_entry(28, Stages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }));
    for (binding,format) in [(21,wgpu::TextureFormat::Rg32Float),(22,wgpu::TextureFormat::Rgba16Float),(23,wgpu::TextureFormat::R32Uint),(32,wgpu::TextureFormat::Rgba16Float)] {
        entries.push(wgpu::BindGroupLayoutEntry {binding,visibility:Stages::COMPUTE,ty:wgpu::BindingType::StorageTexture {access:wgpu::StorageTextureAccess::WriteOnly,format,view_dimension:wgpu::TextureViewDimension::D2},count:None});
    }
    for e in &mut entries {
        e.visibility = Stages::COMPUTE;
    }
    entries
}

// Medium integration alone can publish a camera hit that needs a second
// coverage walk. All first-output shaders consume the same stage-30 queue.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum MediumFirstOutputs {
    Coverage = 55,
    Opaque = 56,
    TriangleGuides = 57,
}

pub(crate) const MEDIUM_FIRST_OUTPUTS: u32 = MediumFirstOutputs::Coverage as u32;

impl MediumFirstOutputs {
    pub(crate) const VARIANTS: [Self; 3] = [Self::Coverage, Self::Opaque, Self::TriangleGuides];

    pub(crate) fn from_stage(mode: u32) -> Option<Self> {
        Self::VARIANTS.into_iter().find(|&variant| variant as u32 == mode)
    }

    fn in_common_setup(self, backend: wgpu::Backend) -> bool {
        backend == wgpu::Backend::Metal
    }
}

#[cfg(any(target_os = "macos", test))]
fn metal_coverage_required(scene: &crate::slang_forward::SlangScene, mode: u32) -> bool {
    mode == CLOSEST_STAGE && scene.native_triangle_closest && !scene.closest_filter_programs.is_empty()
}

#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Copy)]
struct MetalCallerPlan {
    callable_table: bool,
    table: bool,
    warm_alternate: bool,
}

#[cfg(any(target_os = "macos", test))]
impl MetalCallerPlan {
    fn warm_tables(self, filtered: bool) -> [Option<bool>; 2] {
        let alternate = (self.warm_alternate && !filtered && self.callable_table)
            .then_some(!self.table);
        [Some(self.table), alternate]
    }
}

#[cfg(any(target_os = "macos", test))]
fn metal_caller_plan(mode: u32, callable_table: bool, has_material_units: bool) -> MetalCallerPlan {
    // Stages without Metal callable sites never link a function table.
    // The thin authored caller always links scene material units. Medium
    // coverage always uses the linkable caller, including with an empty table.
    // The opaque variant only has a standalone caller.
    if !callable_table || matches!(mode, crate::slang_forward::SURFACE_STAGE | crate::slang_forward::PHOTON_SURFACE_STAGE | crate::slang_forward::PHOTON_GATHER_STAGE) {
        return MetalCallerPlan { callable_table, table: false, warm_alternate: false };
    }
    if mode == crate::slang_forward::AUTHORED_SURFACE_STAGE {
        return MetalCallerPlan { callable_table, table: true, warm_alternate: false };
    }
    match MediumFirstOutputs::from_stage(mode) {
        Some(_) => MetalCallerPlan { callable_table, table: PathStage::of(mode).material_table, warm_alternate: false },
        None => MetalCallerPlan { callable_table, table: has_material_units, warm_alternate: true },
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn engine_library_modes(backend: wgpu::Backend, common: bool) -> Vec<(u32, bool)> {
    let mut entries: Vec<_> = PathStage::engines()
        .flat_map(|stage| stage.flight.implementations().iter().map(|&flight| (stage.mode, flight)))
        .collect();
    entries.extend(MediumFirstOutputs::VARIANTS.into_iter()
        .filter(|variant| !common || variant.in_common_setup(backend))
        .map(|variant| (variant as u32, false)));
    entries
}


/// Independent scene facts that specialize the fixed binding module and camera invocation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct StageVariant {
    pub repeated_binding: bool,
    pub medium_sensor: bool,
    pub flight_sensor: bool,
}

impl StageVariant {
    pub(crate) fn select(mode: u32, repeated: bool, sensor: bool) -> Self {
        Self {
            repeated_binding: repeated && PathStage::of(mode).straight_medium,
            medium_sensor: sensor && PathStage::of(mode).sensor == stages::Sensor::Medium,
            flight_sensor: sensor && PathStage::of(mode).sensor == stages::Sensor::Flight,
        }
    }
}

/// Both offline preparation and installation enumerate these same engine inputs.
#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn visit_engine_batches(
    backend: wgpu::Backend,
    exhaustive: bool,
    selected: &[u32],
    mut visit: impl FnMut(&crate::slang_forward::SlangScene, &mut [(u32, bool)]) -> Result<()>,
) -> Result<()> {
    let mut scene = crate::slang_forward::SlangScene::queued_mesh();
    scene.setup_catalogue = true;
    let vulkan_plain = !exhaustive && selected.is_empty() && backend == wgpu::Backend::Vulkan;
    // The general Surface reads the material record and handles both Fresnel responses.
    // Desktop setup warms it once. Offline preparation also ships the specialized
    // ordinary shader for layouts that still require native compilation.
    let mut visit = |scene: &crate::slang_forward::SlangScene, jobs: &mut [(u32, bool)]| -> Result<()> {
        if backend != wgpu::Backend::Vulkan || exhaustive {
            visit(scene, jobs)?;
        } else {
            let mut other: Vec<_> = jobs.iter().copied()
                .filter(|&(mode, _)| !matches!(mode, crate::slang_forward::SURFACE_STAGE | crate::slang_forward::PHOTON_SURFACE_STAGE | crate::slang_forward::PHOTON_GATHER_STAGE)).collect();
            if !other.is_empty() { visit(scene, &mut other)?; }
        }
        if backend == wgpu::Backend::Vulkan {
            let mut surface: Vec<_> = jobs.iter().copied()
                .filter(|&(mode, _)| matches!(mode, crate::slang_forward::SURFACE_STAGE | crate::slang_forward::PHOTON_SURFACE_STAGE | crate::slang_forward::PHOTON_GATHER_STAGE)).collect();
            if !surface.is_empty() {
                let mut gltf = scene.clone();
                gltf.gltf_dielectric_specular = true;
                visit(&gltf, &mut surface)?;
            }
        }
        Ok(())
    };
    let mut visit = |scene: &crate::slang_forward::SlangScene, jobs: &mut [(u32, bool)]| -> Result<()> {
        visit(scene, jobs)?;
        let mut receivers: Vec<_> = jobs.iter().copied()
            .filter(|&(mode, _)| PathStage::of(mode).lit_direction).collect();
        if !vulkan_plain && !receivers.is_empty() {
            let mut direction = scene.clone();
            direction.setup_lit_direction = true;
            visit(&direction, &mut receivers)?;
        }
        if backend == wgpu::Backend::Metal {
            for mode in [crate::slang_forward::SURFACE_STAGE, crate::slang_forward::PHOTON_SURFACE_STAGE, crate::slang_forward::PHOTON_GATHER_STAGE] {
                if jobs.contains(&(mode, false)) {
                    let mut prepared = scene.clone();
                    prepared.surface_calls = Some(true);
                    visit(&prepared, &mut [(mode, false)])?;
                }
            }
        }
        Ok(())
    };
    let mut visit_lamps = |scene: &crate::slang_forward::SlangScene, jobs: &mut [(u32, bool)]| -> Result<()> {
        visit(scene, jobs)?;
        // Plain Vulkan setup warms only the general lamp class and reuses it on
        // demand for multi-lamp and environment-only first pictures; exhaustive
        // setup warms the specialized lamp-hit and environment-only variants.
        if !vulkan_plain {
            let mut lamp_jobs: Vec<_> = jobs.iter().copied()
                .filter(|&(mode, flight)| PathStage::of(mode).lamp_hits && !flight).collect();
            if !lamp_jobs.is_empty() {
                let mut lamps = scene.clone();
                lamps.shared_lamp_hits = true;
                visit(&lamps, &mut lamp_jobs)?;
            }
            // An environment-only scene drops the local proposals from Surface.
            // Lamp counts share one recipe and choose flat or tree at run time.
            if !scene.path_field_sources && jobs.contains(&(crate::slang_forward::SURFACE_STAGE, false)) {
                let mut environment = scene.clone();
                environment.no_local_surface_sources = true;
                visit(&environment, &mut [(crate::slang_forward::SURFACE_STAGE, false)])?;
            }
        }
        Ok(())
    };
    let mut visit_surface = |scene: &crate::slang_forward::SlangScene, jobs: &mut [(u32, bool)]| -> Result<()> {
        // Photon stages are fixed engines warmed once alongside the core set
        // except for sensor batches, which cannot enable photon caustics.
        let include_photons = !scene.camera.as_ref().is_some_and(|c| c.sensor);
        let mut active: Vec<_> = jobs.iter().copied()
            .filter(|&(mode, _)| include_photons || !PathStage::of(mode).photon_only).collect();
        if !active.is_empty() {
            visit_lamps(scene, &mut active)?;
        }
        // The medium flight traversal is fixed, unlike the inline flight stages.
        let mut triangle_jobs: Vec<_> = active.iter().copied()
            .filter(|&(mode, _)| PathStage::of(mode).medium_leg_unit).collect();
        if !triangle_jobs.is_empty() {
            let mut triangles = scene.clone();
            triangles.native_curves = false;
            triangles.procedural_hits = false;
            visit_lamps(&triangles, &mut triangle_jobs)?;
        }
        // Warm both medium variants wherever setup includes the stage.
        // Photon caustics require a standard camera and straight flight.
        for prune in &crate::slang_forward::STAGE_PRUNES {
            let mut pruned: Vec<_> = active.iter().copied().filter(|&(mode, flight)| {
                prune.applies(scene, mode, flight) && match mode {
                    crate::slang_forward::MEDIUM_INTEGRATION_STAGE => include_photons && !flight,
                    crate::slang_forward::MEDIUM_LIGHT_SOURCES_STAGE => true,
                    _ => exhaustive,
                }
            }).collect();
            if pruned.is_empty() { continue; }
            let mut kept = scene.clone();
            (prune.keep)(&mut kept);
            visit_lamps(&kept, &mut pruned)?;
        }
        if active.contains(&(0, false)) {
            if scene.surface_response.no_film() {
                let mut base = scene.clone();
                base.surface_response = crate::slang_forward::SurfaceResponse::Base;
                visit_lamps(&base, &mut [(0, false)])?;
            }
        }
        // The pane Surface and visibility variants stay in exhaustive setup so
        // plain desktop setup stays under its budget.
        if exhaustive {
            let mut pane_jobs: Vec<_> = active.iter().copied()
                .filter(|&(mode, flight)| !flight && matches!(mode, 0 | 9)).collect();
            if !pane_jobs.is_empty() {
                let mut pane = scene.clone();
                pane.pane_connection = true;
                pane.triangle_flight = true;
                pane.procedural_hits = false;
                visit_lamps(&pane, &mut pane_jobs)?;
            }
            if scene.medium.is_none() {
                let mut thin_jobs: Vec<_> = active.iter().copied()
                    .filter(|&(mode, flight)| !flight && PathStage::of(mode).thin_sheet_connection()).collect();
                if !thin_jobs.is_empty() {
                    let mut thin = scene.clone();
                    thin.thin_sheet_connection = true;
                    visit_lamps(&thin, &mut thin_jobs)?;
                }
            }
        }
        Ok(())
    };
    let mut jobs = engine_library_modes(backend, !exhaustive && selected.is_empty());
    for mode in selected {
        anyhow::ensure!(jobs.iter().any(|&(known, _)| known == *mode), "unknown path stage {mode}");
    }
    if !selected.is_empty() {
        jobs.retain(|(mode, _)| selected.contains(mode));
    } else if !exhaustive {
        scene.surface_response = crate::slang_forward::SurfaceResponse::NoFilm;
        if vulkan_plain {
            // Plain desktop Vulkan setup warms core straight-ray stages needed
            // for ordinary first pictures (including glass, subsurface walk,
            // and authored closures). Optional media, fields, hair, curved
            // flight, and authored lit-receiver stages stay in exhaustive setup
            // and compile on demand.
            let core = StageQueues {
                sort_surfaces: true, authored_surface: true, photons: true, camera_boundary: true, solid: true,
                walk: true, shadow_shade: true, deferred_mesh_sources: true,
                ..Default::default()
            };
            jobs.retain(|&(mode, flight)| !flight && core.stages(false).any(|(_, shader, _)| shader == mode));
        } else {
            jobs.retain(|&(mode, flight)| (!flight || mode == 46) && mode != crate::slang_forward::BOUNDARY_CONTACT_STAGE);
        }
    } else {
        jobs.retain(|&(mode, _)| mode != crate::slang_forward::BOUNDARY_CONTACT_STAGE);
    }
    visit_surface(&scene, &mut jobs)?;
    for (repeated, sensor) in [(true, false), (false, true), (true, true)] {
        if sensor && !exhaustive { continue; }
        let mut variants: Vec<_> = jobs.iter().copied().filter(|&(mode, _)| {
            let variant = StageVariant::select(mode, repeated, sensor);
            variant.repeated_binding == repeated && (variant.medium_sensor || variant.flight_sensor) == sensor
        }).collect();
        if variants.is_empty() { continue; }
        let mut local = scene.clone();
        if repeated {
            local.medium = Some(std::sync::Arc::new(crate::medium::Native {
                homogeneous: true, repeated_homogeneous_binding: true, ..Default::default()
            }));
        }
        if sensor {
            std::sync::Arc::make_mut(local.camera.as_mut().expect("standard camera")).sensor = true;
        }
        visit_surface(&local, &mut variants)?;
    }
    // A world medium without bounded carriers needs no domain traversal.
    let mut world_jobs: Vec<_> = jobs.iter().copied().filter(|&(mode, flight)|
        !flight && PathStage::of(mode).installs_for() == crate::slang_forward::MEDIUM_INTEGRATION_STAGE
    ).collect();
    if !world_jobs.is_empty() {
        let mut local = scene.clone();
        local.medium = Some(std::sync::Arc::new(crate::medium::Native {
            world_only: true, ..Default::default()
        }));
        visit_surface(&local, &mut world_jobs)?;
        if exhaustive {
            std::sync::Arc::make_mut(local.camera.as_mut().unwrap()).sensor = true;
            visit_surface(&local, &mut world_jobs)?;
        }
    }
    // Keep both fixed medium engines in the setup catalogue. Thin scenes
    // use the original interval layout. Only the thick engine carries cells.
    let mut spatial_jobs: Vec<_> = jobs.iter().copied().filter(|&(mode, _)|
        PathStage::of(mode).medium_calls).collect();
    if !spatial_jobs.is_empty() {
        let mut local = scene.clone();
        local.medium = Some(std::sync::Arc::new(crate::medium::Native {
            spatial_majorants: true, ..Default::default()
        }));
        visit_surface(&local, &mut spatial_jobs)?;
        if exhaustive {
            spatial_jobs.retain(|&(mode, _)| {
                let variant = StageVariant::select(mode, false, true);
                variant.medium_sensor || variant.flight_sensor
            });
            std::sync::Arc::make_mut(local.camera.as_mut().unwrap()).sensor = true;
            visit_surface(&local, &mut spatial_jobs)?;
        }
    }
    // Ship and warm the volume-source receiver engine.
    // Installed scenes only supply its coefficient callables.
    let mut source_jobs: Vec<_> = jobs.iter().copied().filter(|&(mode, _)| PathStage::of(mode).volume_sources).collect();
    if !source_jobs.is_empty() {
        let mut local = scene.clone();
        local.medium = Some(std::sync::Arc::new(crate::medium::Native {
            volume_emitters: true, ..Default::default()
        }));
        visit_surface(&local, &mut source_jobs)?;
        std::sync::Arc::make_mut(local.medium.as_mut().unwrap()).spatial_majorants = true;
        visit_surface(&local, &mut source_jobs)?;
    }
    if !selected.is_empty() { return Ok(()); }
    {
        let mut shadow = scene.clone();
        shadow.native_triangle_shadow = true;
        visit_surface(&shadow, &mut [(crate::slang_forward::SHADOW_STAGE, false)])?;
        let mut closest = scene.clone();
        closest.native_triangle_closest = true;
        visit_surface(&closest, &mut [(crate::slang_forward::CLOSEST_STAGE, false)])?;
        let mut empty = scene.clone();
        empty.closest_active_slots = Some(Default::default());
        empty.shadow_active_slots = Some(Default::default());
        visit_surface(&empty, &mut [(crate::slang_forward::CLOSEST_STAGE, false), (crate::slang_forward::SHADOW_STAGE, false)])?;
        if backend != wgpu::Backend::Metal {
            let mut split = scene.clone();
            split.split_shadow = true;
            visit_surface(&split, &mut [
                (crate::slang_forward::SHADOW_STAGE, false),
                (crate::slang_forward::SHADOW_SHADING_STAGE, false),
            ])?;
        }
        let mut boundary = scene.clone();
        boundary.boundary_compute = true;
        visit_surface(&boundary, &mut [(14, false), (crate::slang_forward::BOUNDARY_CONTACT_STAGE, false)])?;
        boundary.boundary_constant_only = true;
        visit_surface(&boundary, &mut [(14, false), (crate::slang_forward::BOUNDARY_CONTACT_STAGE, false)])?;
        boundary.boundary_no_contacts = true;
        visit_surface(&boundary, &mut [(14, false)])?;
    }
    if backend != wgpu::Backend::Metal {
        let mut empty_proc = scene.clone();
        empty_proc.closest_active_slots = Some(Default::default());
        empty_proc.shadow_active_slots = Some(Default::default());
        empty_proc.opaque_procedural_closest = true;
        empty_proc.opaque_procedural_shadow = true;
        visit_surface(&empty_proc, &mut [(crate::slang_forward::CLOSEST_STAGE, false), (crate::slang_forward::SHADOW_STAGE, false)])?;
        let mut split_proc = scene.clone();
        split_proc.split_shadow = true;
        split_proc.opaque_procedural_shadow = true;
        visit_surface(&split_proc, &mut [(crate::slang_forward::SHADOW_STAGE, false)])?;
        let mut proc = scene.clone();
        proc.opaque_procedural_closest = true;
        proc.opaque_procedural_shadow = true;
        visit_surface(&proc, &mut [(crate::slang_forward::CLOSEST_STAGE, false), (crate::slang_forward::SHADOW_STAGE, false)])?;
    }
    if backend == wgpu::Backend::Metal {
        let mut triangle = scene.clone();
        triangle.native_triangle_closest = true;
        triangle.closest_filter_programs.insert(0);
        visit_surface(&triangle, &mut [(2, false)])?;
        let mut curve_closest = scene.clone();
        curve_closest.native_triangle_closest = true;
        curve_closest.native_curve_closest = true;
        visit_surface(&curve_closest, &mut [(2, false)])?;
        let mut curve_shadow = scene.clone();
        curve_shadow.native_triangle_shadow = true;
        curve_shadow.native_curve_shadow = true;
        visit_surface(&curve_shadow, &mut [(crate::slang_forward::SHADOW_STAGE, false)])?;
    }
    // Plain desktop Vulkan setup skips thin-film (SurfaceResponse::Full) so
    // non-film scenes and setup stay fast; thin-film portable units still ship
    // via exhaustive preparation and compile on demand when a scene uses film.
    use crate::slang_forward::SurfaceResponse;
    if !exhaustive && backend == wgpu::Backend::Vulkan {
        return Ok(());
    }
    scene.surface_response = if scene.surface_response.no_film() { SurfaceResponse::Full } else { SurfaceResponse::NoFilm };
    jobs.retain(|&(mode, _)| PathStage::of(mode).film);
    visit_surface(&scene, &mut jobs)?;
    if backend != wgpu::Backend::Metal {
        let mut split_film = scene.clone();
        split_film.split_shadow = true;
        visit_surface(&split_film, &mut [(crate::slang_forward::SHADOW_SHADING_STAGE, false)])?;
    }
    Ok(())
}

/// Setup order for path stages: the longest compiler and driver work first.
/// Curved traversal is a startup probe: leaving its driver build until the
/// short stages finish idles the other workers. Keep ordinary stages warm if
/// setup hits its time limit; within the flight-only stages, start the longest
/// light builds first.
fn warm_priority(mode: u32) -> u8 {
    PathStage::of(mode).warm
}

// Start straight Surface builds in group 0 ahead of shorter stages. Plain
// Vulkan setup defers thin-film (SurfaceResponse::Full) to demand / exhaustive.
fn common_group(scene: &crate::slang_forward::SlangScene, mode: u32) -> usize {
    if mode == crate::slang_forward::SURFACE_STAGE && !scene.triangle_flight { return 0; }
    PathStage::of(mode).group.into()
}

/// Path setup jobs in order: longest first.
#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn setup_jobs(backend: wgpu::Backend, selected: &[u32], exhaustive: bool) -> Result<Vec<WarmJob>> {
    let mut jobs = Vec::new();
    visit_engine_batches(backend, exhaustive, selected, |scene, batch| {
        let scene = std::sync::Arc::new(scene.clone());
        jobs.extend(batch.iter().copied()
            .map(|(mode, flight)| (scene.clone(), mode, flight)));
        Ok(())
    })?;
    if !exhaustive && selected.is_empty() && backend == wgpu::Backend::Vulkan {
        jobs.sort_by_key(|(scene, mode, _)| {
            let group = common_group(scene, *mode);
            // Start both opaque Surface builds before their shorter stages.
            (group, group == 0 && *mode != 0)
        });
    } else {
        jobs.sort_by_key(|(_, mode, _)| warm_priority(*mode));
    }
    Ok(jobs)
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn prepare_engine(r: &Renderer) -> Result<()> {
    let empty = crate::programs::Programs::default();
    // The offline engine batches describe independent compiler inputs. Queue
    // them together so a slow surface stage cannot hold back sensor and film.
    let mut batches = Vec::new();
    visit_engine_batches(r.adapter_info.backend, true, &[], |scene, jobs| {
        batches.push((scene.clone(), jobs.to_vec()));
        Ok(())
    })?;
    let jobs: Vec<_> = batches.iter().flat_map(|(scene, stages)| {
        stages.iter().map(move |&(mode, flight)| (scene, mode, flight))
    }).collect();
    #[cfg(target_os = "macos")]
    let metal_sources = crate::metal_libraries::source_dir();
    crate::programs::parallel_map_with_limit(&jobs, crate::programs::preparation_workers(), |&(scene, mode, flight)| {
        let target = crate::slang_forward::PathTarget::new(r);
        let units = scene.path_stage_units(&target, &empty, mode, flight, None, false)?;
        #[cfg(not(target_os = "macos"))]
        if r.adapter_info.backend == wgpu::Backend::Vulkan
            && matches!(mode, crate::slang_forward::SURFACE_STAGE | crate::slang_forward::PHOTON_GATHER_STAGE)
        {
            let alternate = crate::slang_forward::PathTarget::new(r)
                .with_blackwell_vulkan(!crate::slang_forward::nvidia_blackwell_vulkan(&r.adapter_info));
            let _ = scene.path_stage_units(&alternate, &empty, mode, flight, None, false)?;
        }
        #[cfg(target_os = "macos")]
        if let Some(directory) = &metal_sources {
            let source = std::str::from_utf8(&units[0].bytes)?;
            // Filtered traversal gets a scene's coverage evaluator when its
            // caller is assembled. This fixed unit is only half that library.
            if metal_coverage_required(scene, mode) {
                return Ok(());
            }
            let callable_table = units[0].callable_table;
            let plan = metal_caller_plan(mode, callable_table, false);
            for table in plan.warm_tables(false).into_iter().flatten() {
                let source = metal::caller(source, callable_table, table)?;
                // These are the fixed Path layout's texture, sampler, and hit
                // buffer argument tables. Larger scene layouts have other keys.
                use vork_slang::registry::{MATERIAL_SAMPLER_CAPACITY, MATERIAL_TEXTURE_CAPACITY, RAY_HIT_BUFFERS};
                use crate::binding_abi::{PATH_MATERIAL_TEXTURES, PATH_MATERIAL_SAMPLERS, PATH_RAY_HITS};
                let counts = [(PATH_MATERIAL_TEXTURES, MATERIAL_TEXTURE_CAPACITY), (PATH_MATERIAL_SAMPLERS, MATERIAL_SAMPLER_CAPACITY), (PATH_RAY_HITS, RAY_HIT_BUFFERS)];
                let source = wgpu::hal::metal::specialize_argument_arrays(&source, &counts)
                    .map_err(anyhow::Error::msg)?;
                crate::metal_libraries::capture(directory, &source, units[0].math_mode)?;
            }
        }
        drop(units);
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}

/// The target answers hardware queries. Replay runs the same layout constructor
/// and accepts a recorded answer only for the exact native descriptor query.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PathCapabilities {
    limits: TraceLimits,
    compute_width: u32,
    #[cfg(not(target_os="macos"))]
    variable_descriptor_count: bool,
    #[cfg(not(target_os="macos"))]
    features: wgpu::wgt::FeatureBits,
    #[cfg(not(target_os="macos"))]
    descriptor_queries: std::collections::BTreeMap<String, bool>,
    layouts: std::collections::BTreeSet<String>,
    #[cfg(target_os="macos")]
    metal_functions: std::collections::BTreeMap<String, Vec<String>>,
}

impl PathCapabilities {
    pub(crate) fn capture(device: &wgpu::Device, adapter: &wgpu::AdapterInfo, prepare: bool) -> Result<(Self, Vec<blake3::Hash>)> {
        let mut receipt = Self {
            limits: TraceLimits::query(device).map_err(anyhow::Error::msg)?,
            compute_width: crate::slang_forward::PathTarget::compute_width(device),
            #[cfg(not(target_os="macos"))]
            variable_descriptor_count: unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }
                .context("expected Vulkan device")?.variable_descriptor_count_enabled(),
            #[cfg(not(target_os="macos"))]
            features: device.features().bits(),
            #[cfg(not(target_os="macos"))]
            descriptor_queries: Default::default(),
            layouts: Default::default(),
            #[cfg(target_os="macos")]
            metal_functions: Default::default(),
        };
        let recipes = receipt.recipes(Some(device), adapter, prepare)?;
        Ok((receipt, recipes))
    }

    fn layout(&mut self, textures: u32, samplers: u32, capture: Option<&wgpu::Device>) -> Result<ResolvedTraceLayout> {
        let entries = TraceLayout::from_limits(&self.limits).map_err(anyhow::Error::msg)?;
        let layout = resolve_trace_layout(entries, textures, samplers,
            #[cfg(not(target_os="macos"))]
            (wgpu::Features::from_bits(self.features).context("invalid path capability features")?, self.variable_descriptor_count),
            #[cfg(not(target_os="macos"))]
            |desc| {
                let words = wgpu::hal::vulkan::Device::variable_descriptor_query_inputs(self.variable_descriptor_count, desc);
                let key = blake3::hash(bytemuck::cast_slice(&words)).to_hex().to_string();
                if let Some(device) = capture {
                    self.descriptor_queries.insert(key.clone(), variable_descriptor_support(device, desc));
                }
                self.descriptor_queries.get(&key).copied().context("target receipt lacks current descriptor query")
            },
        )?;
        let key = layout.identity().to_hex().to_string();
        if capture.is_some() { self.layouts.insert(key.clone()); }
        anyhow::ensure!(self.layouts.contains(&key), "target receipt lacks current resolved layout");
        Ok(layout)
    }

    pub(crate) fn recipes(&mut self, capture: Option<&wgpu::Device>, adapter: &wgpu::AdapterInfo, prepare: bool) -> Result<Vec<blake3::Hash>> {
        let metal = cfg!(target_os = "macos");
        let backend = if metal { wgpu::Backend::Metal } else { wgpu::Backend::Vulkan };
        let compute = self.compute_width >= BUILTIN_SURFACE_WIDTH;
        let mut target = crate::slang_forward::PathTarget::for_keys(metal, compute, crate::disk_cache::Store::host_paths())
            .with_blackwell_vulkan(crate::slang_forward::nvidia_blackwell_vulkan(adapter));
        target.limit_group_row(self.limits.max_compute_workgroups_per_dimension);
        let programs = crate::programs::Programs::default();
        let mut recipes = Vec::new();
        let jobs = release_jobs(backend)?;
        if let Some((first, _, _)) = jobs.first() {
            let layout = self.layout(first.textures, first.samplers, capture)?;
            let layout_id = layout.identity();
            for (scene, mode, flight) in jobs {
                let units = if prepare {
                    scene.path_stage_units(&target, &programs, mode, flight, None, false)?
                } else {
                    scene.installed_stage_units(&target, &programs, mode, flight)?
                };
                let mut recipe = blake3::Hasher::new();
                recipe.update(layout_id.as_bytes()).update(&mode.to_le_bytes());
                for unit in &units { recipe.update(unit.digest.as_bytes()); }
                #[cfg(target_os="macos")]
                {
                    let forms = metal::warm_construction(&scene, mode, &units, layout.installed_capacity)?;
                    let key = recipe.clone().finalize().to_hex().to_string();
                    if capture.is_some() { self.metal_functions.insert(key.clone(), forms.clone()); }
                    anyhow::ensure!(self.metal_functions.get(&key) == Some(&forms), "target receipt lacks current Metal caller or function table");
                    recipe.update(&serde_json::to_vec(&forms)?);
                }
                #[cfg(not(target_os="macos"))]
                if let Some(stage) = units.first().filter(|stage| stage.builtin_compute) {
                    recipe.update(crate::path_trace::LayoutKey(layout_id).compute_recipe(stage.digest).as_bytes());
                } else {
                    crate::path_trace::setup_library_state(&mut recipe, !PathStage::of(mode).material_table);
                }
                recipes.push(recipe.finalize());
            }
        }
        recipes.sort_unstable_by_key(|hash| *hash.as_bytes());
        recipes.dedup();
        Ok(recipes)
    }
}

/// Prepare the exhaustive catalogue's path inputs on one thread, longest first,
/// while the raster catalogue installs. Slang runs under a small admission
/// reservation; the native builds wait for `warm_engines`, whose 6 GiB driver
/// reservations would otherwise starve the raster catalogue on 32 GB hosts.
pub(crate) fn prepare_exhaustive_until(r: &Renderer, finished: &std::sync::atomic::AtomicBool) -> Result<()> {
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    if let Some(backend) = r.setup_path_backend() {
        let programs = crate::programs::Programs::default();
        for (scene, mode, flight) in setup_jobs(backend, &[], true)? {
            if finished.load(std::sync::atomic::Ordering::Relaxed) { break; }
            scene.path_stage_code(r, &programs, mode, flight, None)?;
        }
    }
    Ok(())
}

/// One setup warmup job: the scene configuration that selects its shader
/// recipe, the stage and whether it uses the flight implementation.
pub(crate) type WarmJob = (std::sync::Arc<crate::slang_forward::SlangScene>, u32, bool);

/// The common catalogue includes recipes for optional transport and specialised
/// volume bindings. Keep those out of the first-picture worker pool, where a
/// long driver call can delay publication of ordinary stages at the setup cap.
#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn first_picture_job((scene, mode, flight): &WarmJob) -> bool {
    // Ordinary straight camera paths, including glass and authored closures
    // (thin-film compiles on demand or in exhaustive setup); every lamp plan
    // shares these recipes. Medium bindings have their own recipes and follow
    // the first-picture checkpoint.
    let queues = StageQueues {
        sort_surfaces: true, authored_surface: true, photons: true, camera_boundary: true, solid: true, boundary_contact: true, walk: true, shadow_shade: true, deferred_mesh_sources: true,
        lit_receivers: true, lit_visibility: true, opaque_endpoints: true,
        ..Default::default()
    };
    !flight && scene.medium.is_none()
        && queues.stages(false).any(|(_, shader, _)| shader == *mode)
}

// Only fixed engine inputs belong in a donor. Scene programs and resources
// stay with the render. The private installation test derives the table by
// comparing actual stage keys against desktop setup and these projections.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ReleaseFeature { Photons, Sensor, Spatial, Volume, Fields, Direction, Thin, Film, Split, World, Repeated, Dispersion }

fn release_scene(features: &[ReleaseFeature]) -> slang_forward::SlangScene {
    use ReleaseFeature::*;
    let mut scene = slang_forward::SlangScene::queued_mesh();
    scene.setup_catalogue = true;
    scene.gltf_dielectric_specular = true;
    if !features.contains(&Film) { scene.surface_response = slang_forward::SurfaceResponse::NoFilm; }
    scene.path_photons = features.contains(&Photons);
    scene.path_field_sources = features.contains(&Fields);
    scene.setup_lit_direction = features.contains(&Direction);
    scene.thin_sheet_connection = features.contains(&Thin);
    scene.dispersion_only = features.contains(&Dispersion);
    scene.split_shadow = features.contains(&Split);
    if features.contains(&Sensor) {
        std::sync::Arc::make_mut(scene.camera.as_mut().unwrap()).sensor = true;
    }
    if features.iter().any(|f| matches!(f, Spatial | Volume | World | Repeated)) {
        scene.medium = Some(std::sync::Arc::new(crate::medium::Native {
            spatial_majorants: features.contains(&Spatial),
            volume_emitters: features.contains(&Volume),
            world_only: features.contains(&World),
            repeated_homogeneous_binding: features.contains(&Repeated),
            ..Default::default()
        }));
    }
    scene
}

const RELEASE_STAGES: &[(u32, &[ReleaseFeature])] = {
    use ReleaseFeature::*;
    include!("path/release_stages.rs")
};

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn release_base_jobs(backend: wgpu::Backend) -> Result<Vec<WarmJob>> {
    let mut jobs = setup_jobs(backend, &[], false)?;
    if backend != wgpu::Backend::Vulkan { return Ok(jobs); }

    let outputs = MediumFirstOutputs::VARIANTS.map(|variant| variant as u32);
    jobs.extend(setup_jobs(backend, &outputs, false)?);
    Ok(jobs)
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn release_jobs(backend: wgpu::Backend) -> Result<Vec<WarmJob>> {
    let mut jobs = release_base_jobs(backend)?;
    if backend != wgpu::Backend::Vulkan { return Ok(jobs); }
    for &(mode, features) in RELEASE_STAGES {
        jobs.push((std::sync::Arc::new(release_scene(features)), mode, false));
    }
    Ok(jobs)
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn common_vulkan_jobs(release: bool) -> Result<(Vec<WarmJob>, Vec<WarmJob>)> {
    let backend = wgpu::Backend::Vulkan;
    let batches = if release { release_jobs(backend)? } else { setup_jobs(backend, &[], false)? };
    Ok(batches.into_iter().partition(first_picture_job))
}

/// Warm straight-ray engines and representative propagation pipelines.
/// Every configuration shares one worker pool, so a long stage
/// of one configuration overlaps the others instead
/// of running after them on otherwise idle workers.
pub(crate) fn warm_engines(r: &Renderer, exhaustive: bool, selected: &[u32]) -> Result<()> {
    warm_engine_catalogue(r, exhaustive, selected, false)
}

pub(crate) fn warm_engine_catalogue(r: &Renderer, exhaustive: bool, selected: &[u32], medium_prepared: bool) -> Result<()> {
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    if let Some(backend) = r.setup_path_backend() {
        let mut jobs = setup_jobs(backend, selected, exhaustive)?;
        if medium_prepared { jobs.retain(|(_, mode, _)| *mode != MEDIUM_FIRST_OUTPUTS); }
        warm_engine_jobs(r, &jobs, false)?;
    }
    r.errors.check()
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn environment_unit_scene(mut primary: crate::environment_program::Primary) -> crate::slang_forward::SlangScene {
    // Setup warms std/environment_image with a tiny uniform test image whose
    // bake sets constant_camera = Some(...). Clear it so path_environment_prepass
    // actually compiles the path_environment_unit callable used by real HDRIs.
    primary.constant_camera = None;
    let mut slang = crate::slang_forward::SlangScene::queued_mesh();
    slang.environment = Some(primary);
    slang
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn ensure_environment_unit_warmed(units: &[StageCode]) -> Result<()> {
    anyhow::ensure!(
        units.iter().any(|u| u.unit == crate::slang_forward::PATH_ENVIRONMENT_UNIT && !u.is_unused()),
        "warm_environment_unit did not compile {}",
        crate::slang_forward::PATH_ENVIRONMENT_UNIT,
    );
    Ok(())
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn warm_environment_unit(r: &Renderer, primary: crate::environment_program::Primary) -> Result<()> {
    if r.setup_path_backend().is_none() { return Ok(()); }
    let slang = environment_unit_scene(primary);
    let units = slang.path_stage_code(r, &crate::programs::Programs::default(), layout::MARKER_ADMIT_CAMERA, false, None)?;
    ensure_environment_unit_warmed(&units)
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn warm_engine_jobs(r: &Renderer, jobs: &[WarmJob], checkpoint: bool) -> Result<()> {
    let Some((first, _, _)) = jobs.first() else { return Ok(()) };
    // The pipeline layout depends only on the material table capacity,
    // which every setup configuration shares.
    anyhow::ensure!(jobs.iter().all(|(scene, _, _)| (scene.textures, scene.samplers) == (first.textures, first.samplers)),
        "setup path configurations need one material table capacity");
    trace(r, first, Some((jobs, checkpoint)), &crate::programs::Programs::default(),
        TraceLayout::for_device(&r.device).map_err(anyhow::Error::msg)?, None,
        StageQueues { sort_surfaces:true, authored_surface:true, photons:true, propagation:false, medium:false, skip_first_stage:false, deferred_first:None, first_outputs:None, mesh_sources:true, deferred_mesh_sources:true, fields:true, field_emitters:true, volume_emitters:true, camera_boundary: true, solid: true, boundary_contact: true, weight_arrivals:true, measure_optics:true, thickness: true, walk: true, shadow_shade: true, physical_hair:true, lit_receivers:true, lit_visibility:true, opaque_endpoints:true, authored_queries:true })?;
    r.errors.check()
}
#[cfg(any(target_os="macos", test))]
#[path="path_metal.rs"]
pub(crate) mod metal;

#[derive(Clone)]
pub(crate) struct StageCode {
    pub(crate) unit: &'static str,
    pub(crate) fixed: bool,
    pub(crate) sensor_stage_53: bool,
    pub(crate) builtin_compute: bool,
    pub(crate) callable_table: bool,
    #[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
    pub(crate) math_mode: wgpu::ShaderMathMode,
    pub(crate) bytes: std::sync::Arc<[u8]>,
    pub(crate) digest: blake3::Hash,
}

impl StageCode {
    fn digest_for(bytes: &[u8], math_mode: wgpu::ShaderMathMode) -> blake3::Hash {
        match math_mode {
            wgpu::ShaderMathMode::Fast => blake3::hash(bytes),
            wgpu::ShaderMathMode::Safe => {
                let mut hash = blake3::Hasher::new();
                hash.update(b"stage-code-safe-math-v1\0");
                hash.update(bytes);
                hash.finalize()
            }
        }
    }

    pub(crate) fn new(bytes: Vec<u8>, fixed: bool) -> Self {
        Self::new_with_math_mode(bytes, fixed, wgpu::ShaderMathMode::Fast)
    }

    pub(crate) fn new_with_math_mode(
        bytes: Vec<u8>,
        fixed: bool,
        math_mode: wgpu::ShaderMathMode,
    ) -> Self {
        let digest = Self::digest_for(&bytes, math_mode);
        Self {
            unit: "",
            fixed,
            sensor_stage_53: false,
            builtin_compute: false,
            callable_table: false,
            math_mode,
            digest,
            bytes: bytes.into(),
        }
    }

    pub(crate) fn unused() -> Self {
        Self::new(Vec::new(), false)
    }

    pub(crate) fn is_unused(&self) -> bool {
        self.bytes.is_empty()
    }
}

impl From<Vec<u8>> for StageCode {
    fn from(bytes: Vec<u8>) -> Self {
        Self::new(bytes, false)
    }
}

struct CallableBank {
    policy: PathSpecialization,
    scene: crate::slang_forward::SlangScene,
    programs: crate::programs::Programs,
    layout: wgpu::PipelineLayout,
    #[cfg(any(target_os="linux",target_os="windows"))]
    key: crate::path_trace::LayoutKey,
    #[cfg(target_os="macos")]
    material_capacity: (u32,u32),
    /// Unmasked compiled surface callable bank (index 0 is a placeholder).
    surface_bank: Vec<StageCode>,
    code: Vec<(u32, u32, Vec<StageCode>)>,
}

pub(crate) struct SourceUpdate {
    executables: Vec<(u32, crate::graph::TraceVariant)>,
    programs: crate::programs::Programs,
    surface_bank: Vec<StageCode>,
    code: Vec<(u32, u32, Vec<StageCode>)>,
}

pub(crate) const GROUP_WIDTH: u32 = 32;

/// Tiles per path settings page. A tile's records (one per stage) stay on one
/// page: the graph records each tile's stages as one native sequence bound to
/// a single bind group. A page holds at least one tile and otherwise stays
/// within `page_bytes`; every record offset in it is a valid dynamic offset.
fn uniform_page_tiles(stride: u64, stages: u64, max_buffer_size: u64, page_bytes: u64) -> Result<usize> {
    let tile = stride.saturating_mul(stages);
    anyhow::ensure!(stride > 0 && stages > 0 && tile <= max_buffer_size && tile - stride <= u64::from(u32::MAX),
        crate::gpu_memory::DeviceLimit(format!("one tile's {stages} path settings records of {stride} bytes exceed the {max_buffer_size}-byte buffer or dynamic-offset limit")));
    let tiles = (page_bytes.min(max_buffer_size) / tile).min((u64::from(u32::MAX) + stride) / tile).max(1);
    Ok(usize::try_from(tiles)?)
}

const SETTINGS_PAGE_BYTES: u64 = 16 << 20;

/// A recording keeps one settings record and one dispatch per tile and stage
/// until it is replayed. Refuse before allocating when they exceed `budget`
/// bytes: fewer simultaneous paths add tiles, and past this point the frame
/// would exhaust memory while recording instead of failing cleanly.
fn recording_fits(tiles: u64, stages: usize, stride: usize, budget: u64) -> Result<()> {
    let records = tiles.saturating_mul(stages as u64);
    let bytes = records.saturating_mul((stride + std::mem::size_of::<crate::graph::Dispatch>()) as u64);
    anyhow::ensure!(bytes <= budget, crate::gpu_memory::device_limit("path recording",
        format_args!("{bytes} bytes of settings and dispatch records for {tiles} tiles of {stages} stages"),
        format_args!("the {budget}-byte recording budget (a sixteenth of planning memory)"),
        "reduce overlapping glass geometry, resolution or samples"));
    Ok(())
}

/// Install-time proofs about queue producers. A false field means no launch of
/// that queue can do work for any frame covered by this install.
#[derive(Clone, Copy, Default)]
pub(crate) struct StageQueues {
    pub(crate) sort_surfaces: bool,
    pub(crate) authored_surface: bool,
    pub(crate) photons: bool,
    pub(crate) propagation: bool,
    pub(crate) medium: bool,
    pub(crate) skip_first_stage: bool,
    /// Alternate first-hit consumer for the retained session. Never dispatched.
    pub(crate) deferred_first: Option<u32>,
    pub(crate) first_outputs: Option<MediumFirstOutputs>,
    pub(crate) fields: bool,
    pub(crate) field_emitters: bool,
    pub(crate) volume_emitters: bool,
    pub(crate) mesh_sources: bool,
    pub(crate) deferred_mesh_sources: bool,
    pub(crate) camera_boundary: bool,
    pub(crate) solid: bool,
    pub(crate) boundary_contact: bool,
    pub(crate) walk: bool,
    pub(crate) weight_arrivals: bool,
    pub(crate) measure_optics: bool,
    pub(crate) thickness: bool,
    pub(crate) shadow_shade: bool,
    pub(crate) physical_hair: bool,
    pub(crate) opaque_endpoints: bool,
    pub(crate) authored_queries: bool,
    pub(crate) lit_receivers: bool,
    pub(crate) lit_visibility: bool,
}

impl StageQueues {
    pub(crate) fn tracks_optics(self) -> bool {
        self.solid || self.camera_boundary
    }

    pub(crate) fn plan_first_outputs(&mut self, needs_medium_outputs: bool,
        triangle_guides: bool, opaque_surfaces: impl FnOnce() -> bool) {
        let replay = self.medium.then(|| {
            if crate::proofs::Group::Coverage.disabled() || self.fields || self.propagation {
                MediumFirstOutputs::Coverage
            } else if !self.tracks_optics() && opaque_surfaces() {
                MediumFirstOutputs::Opaque
            } else if triangle_guides {
                MediumFirstOutputs::TriangleGuides
            } else {
                MediumFirstOutputs::Coverage
            }
        });
        self.first_outputs = replay.filter(|_| needs_medium_outputs);
        self.deferred_first = match (self.first_outputs, replay) {
            (None, Some(stage)) => Some(stage as u32),
            (None, None) if self.skip_first_stage => Some(stages::FIRST_OUTPUTS_STAGE),
            _ => None,
        };
    }

    // Both coverage walkers can retain a second interior row while the
    // transport slot is parked. The opaque output stage never walks.
    fn interior_copies(self, first_outputs: bool) -> u64 {
        1 + u64::from(first_outputs && matches!(self.first_outputs,
            Some(MediumFirstOutputs::Coverage | MediumFirstOutputs::TriangleGuides)))
    }

    fn first_output_stage(self) -> u32 {
        self.first_outputs.map_or(stages::FIRST_OUTPUTS_STAGE, |variant| variant as u32)
    }

    fn stages(self, has_medium: bool) -> impl Iterator<Item = (u32, u32, bool)> {
        PathStage::engines().filter(move |stage| self.installs(stage.mode, has_medium)).map(move |stage| {
            let shader = if stage.mode == stages::FIRST_OUTPUTS_STAGE { self.first_output_stage() } else { stage.mode };
            (stage.mode, shader, stage.flight.uses(self.propagation))
        })
    }

    fn installs(self, mode: u32, has_medium: bool) -> bool {
        self.reachable(mode) && (has_medium || !PathStage::of(mode).requires_medium)
    }

    fn reachable(self, mode: u32) -> bool {
        match mode {
            stages::FIRST_OUTPUTS_STAGE => !self.skip_first_stage,
            crate::slang_forward::AUTHORED_SURFACE_STAGE => self.authored_surface,
            crate::slang_forward::PHOTON_SURFACE_STAGE | crate::slang_forward::PHOTON_GATHER_STAGE => self.photons,
            layout::MARKER_WALK_EXIT_PHOTON_GATHER => self.photons && self.walk,
            layout::MARKER_WALK_EXIT_AUTHORED => self.authored_surface && self.walk,
            10 | 11 => self.sort_surfaces,
            2 | 3 => !self.propagation,
            46 | 47 | 51 | 52 => self.propagation && !self.medium,
            49 | 50 | 53 | 54 => self.propagation && self.medium,
            slang_forward::MEDIUM_INTEGRATION_STAGE | slang_forward::MEDIUM_CONNECTION_STAGE => !self.propagation,
            22 => self.deferred_mesh_sources,
            37 | 39 => self.fields && !self.propagation,
            38 => self.field_emitters || self.volume_emitters,
            40 => (self.field_emitters || self.volume_emitters) && self.walk,
            42 | 43 => self.weight_arrivals,
            44 => self.measure_optics,
            45 => self.measure_optics && self.walk,
            41 => self.thickness,
            12 => self.shadow_shade,
            13 => self.camera_boundary,
            14..=16 => self.solid,
            crate::slang_forward::BOUNDARY_CONTACT_STAGE => self.boundary_contact,
            17 => self.walk && !self.propagation,
            48 => self.walk && self.propagation,
            19 => self.walk,
            25 => self.physical_hair,
            27 => self.opaque_endpoints,
            26 | 8 => self.lit_receivers,
            _ => true,
        }
    }
}

pub(crate) struct Trace {
    /// Own the optional compiler ticket until the retained trace is replaced.
    deferred_output: Option<crate::pipelines::Drawn<()>>,
    /// Live paths can hold dielectric interiors in the spill arena (the install has solids that can overlap).
    pub(crate) interiors: bool,
    builtin_compute: bool,
    #[cfg(any(target_os="linux",target_os="windows"))]
    blackwell_vulkan: bool,
    boundary_compute: bool,
    pane_connection: bool,
    thin_sheet_connection: bool,
    shared_lamp_hits: bool,
    opaque_triangle_paths: bool,
    segment_light_terms: bool,
    writes_aovs: bool,
    procedural_hits: bool,
    camera_environment_slot: Option<u32>,
    propagation_slot: u32,
    /// Stage 49's medium-leg callable (`PathStage::medium_leg_unit`): after the
    /// propagation unit and the flight sensor's camera units.
    medium_leg_slot: u32,
    queues: StageQueues,
    #[cfg(target_os="macos")]
    metal_launch: metal::Indirect,
    bank: Option<CallableBank>,
    executable: crate::graph::TraceVariant,
    base_range: Option<([u32; 2], crate::graph::TraceVariant)>,
    stages: Vec<(u32,crate::graph::TraceVariant)>,
    max_invocations: u32,
    reflecting_lit: bool,
    lit_lobes: Vec<crate::programs::LitReceiverLobes>,
    lit_receiver_words: u32,
    globals: wgpu::BindGroupLayout,
    material: wgpu::BindGroupLayout,
    hits: wgpu::BindGroupLayout,
}

/// Device-owned state is shared by successive installations. The submit guard
/// covers every command segment of an exposure using these buffers.
#[derive(Default)]
pub(crate) struct Pool {
    buffers: std::sync::Mutex<std::collections::HashMap<&'static str, wgpu::Buffer>>,
    pub(crate) submit: std::sync::Mutex<()>,
}

impl Pool {
    /// Forget pooled buffers, so a test's next allocation has exactly its own size.
    #[cfg(test)]
    pub(crate) fn clear(&self) {
        self.buffers.lock().unwrap().clear();
    }
    /// Allocated byte size of a pooled buffer by label, if present.
    #[cfg(test)]
    pub(crate) fn allocated_bytes(&self, label: &'static str) -> u64 {
        self.buffers.lock().unwrap().get(label).map_or(0, wgpu::Buffer::size)
    }
    fn buffer(&self, device: &wgpu::Device, label: &'static str, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.initialized_buffer(device, label, bytes, usage, |_| {})
    }

    pub(crate) fn initialized_buffer(&self, device: &wgpu::Device, label: &'static str, bytes: u64,
        usage: wgpu::BufferUsages, initialize: impl FnOnce(&wgpu::Buffer)) -> wgpu::Buffer {
        let mut buffers = self.buffers.lock().unwrap();
        if let Some(buffer) = buffers.get(label).filter(|buffer| buffer.size() >= bytes) {
            return buffer.clone();
        }
        if std::env::var_os("VORK_TRACE_OPEN").is_some() {
            diagnostic!("path pool allocate {label}: {bytes} bytes");
        }
        let buffer = crate::gpu_memory::buffer(device, &wgpu::BufferDescriptor {
            label: Some(label), size: bytes, usage, mapped_at_creation: false,
        });
        initialize(&buffer);
        buffers.insert(label, buffer.clone());
        buffer
    }
}

/// The most path slots one staged recording keeps live.
const MAX_LIVE_SLOTS: u32 = 1 << 20;

/// The most live path slots multi-sample batching may occupy at once.
/// Small frames batch several samples to keep the GPU full and amortize
/// per-launch overhead, while frames that already saturate this bound stay
/// single-sample instead of doubling live path state, shadow blockers, the
/// interior arena and deferred film outputs.
const MAX_BATCHED_LIVE_SLOTS: u32 = (MAX_LIVE_SLOTS / 4) * 3;

/// What bounds a staged recording's live path slots before its frame slot
/// exists: the dispatch limit, and the most samples one launch can batch per
/// pixel. `record` admits its slots within this bound, then narrows it by the
/// facts only the recording has (per-slot state against device memory, its
/// outputs and guides). The interior arena is sized
/// from the same bound, so admission cannot outgrow its reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotBound {
    pub(crate) dispatch: u32,
    pub(crate) batch: u32,
}
impl SlotBound {
    /// Maximum simultaneous samples for an image of `pixels`.
    pub(crate) fn batch_for(self, pixels: u64) -> u32 {
        if self.batch <= 1 || pixels == 0 {
            return 1;
        }
        let batched_slots = u64::from(self.dispatch.min(MAX_BATCHED_LIVE_SLOTS));
        (batched_slots / pixels).min(u64::from(self.batch)).max(1) as u32
    }
    /// Slots for an image of `pixels`: no more than one admitted batch of the whole image.
    pub(crate) fn live(self, pixels: u64) -> u64 {
        u64::from(self.dispatch).min(pixels.saturating_mul(u64::from(self.batch_for(pixels))))
    }
}

// The camera queue refills at one quarter of capacity (path_stages.slang).
// Aim to keep a full dispatch at that point. Apple recommends 1K–2K
// threads per core for complex kernels (WWDC22, session 10159).
fn medium_slots(local: u32, limit: u32, shader_cores: Option<u32>) -> u32 {
    let refill = shader_cores.unwrap_or(0).saturating_mul(2048);
    local.max(refill.saturating_mul(4)).min(limit)
}

fn transport_limit(samples: u32, photons: bool) -> u32 {
    if photons { (samples / 4).clamp(1, 4) } else { samples }
}

pub(crate) fn batch_limit(s: &InstalledScene, r: &Renderer, view: &crate::views::ViewDesc) -> u32 {
    let render = match &view.kind {crate::views::ViewKind::Image {render,..} => &render.settings, _ => &s.render};
    let batches = s.render.motion_blur.as_ref().is_none_or(|shutter| shutter.shutter == 0.)
        && !s.animation.has_shutter_animation() && s.graph.views.image_renders().next().is_none()
        && !s.has_catchers;
    let photon_caustics = s.photon_caustics && s.path.as_ref().is_none_or(|p| p.trace.queues.photons);
    let max_batch = transport_limit(render.settings.samples, photon_caustics);
    if batches { max_batch.min(r.device.limits().max_compute_workgroups_per_dimension).max(1) } else { 1 }
}

/// The admission bound of `view`'s staged recording in this installation.
/// Samples batch without shutter time, image producers or catchers
/// (all fixed by the install), and never beyond the view's samples or one
/// launch dimension. With progressive photon caustics, batches stay bounded so
/// multi-sample renders still advance across multiple progressive photon maps.
pub(crate) fn slot_bound(s: &InstalledScene, r: &Renderer, view: &crate::views::ViewDesc) -> Option<SlotBound> {
    let path = s.path.as_ref()?;
    let batch = batch_limit(s, r, view);
    Some(SlotBound { dispatch: MAX_LIVE_SLOTS.min(path.trace.max_invocations), batch })
}

/// The spill arena that holds a full interior row for every slot the largest
/// path view admits. Each live path owns `staged_interior_row` descriptors
/// (twice while a camera coverage walk is parked), so this is the most a frame
/// can retain while its rows hold. Slots come from `slot_bound` over the
/// live view table, evaluated per frame slot so a retained resize or sample
/// change sizes its arena from the views it records. `record` divides the bound arena by the
/// same row, so a capped arena admits fewer paths at once instead of failing.
pub(crate) fn interior_reservation(s: &InstalledScene, r: &Renderer) -> Option<u64> {
    use crate::materials::boundary_arena;
    let row = u64::from(s.staged_interior_row()) * interior_copies(s)?;
    if row == 0 {return None;}
    let slots = s.graph.views.entries.iter().filter_map(|view| {
        let [width, height] = view.extent;
        slot_bound(s, r, view).map(|bound| bound.live(u64::from(width) * u64::from(height)))
    }).max()?;
    let limits = r.device.limits();
    // Leave the scene most of the device; a smaller arena only admits fewer paths.
    let budget = (r.planning_memory(r.device_memory) / 32)
        .min(u64::from(limits.max_storage_buffer_binding_size)).min(limits.max_buffer_size);
    let nodes = slots.saturating_mul(row).min(budget / boundary_arena::NODE_BYTES).max(row);
    Some(boundary_arena::bytes(nodes))
}

/// Rows each live path can hold at once: its own, plus one for a parked
/// camera coverage walk. None without staged interiors.
pub(crate) fn interior_copies(s: &InstalledScene) -> Option<u64> {
    let trace = &s.path.as_ref().filter(|path| path.trace.interiors)?.trace;
    Some(trace.queues.interior_copies(true))
}

#[cfg(test)]
thread_local! {
    /// Each installation's path stage inputs, when a test asks for them.
    static INSTALLED_STAGES: std::cell::RefCell<Option<Vec<(crate::slang_forward::SlangScene, crate::programs::Programs, StageQueues)>>>
        = const { std::cell::RefCell::new(None) };
    static INSTALLED_SOLID_CLEARANCES: std::cell::RefCell<Option<Vec<f32>>>
        = const { std::cell::RefCell::new(None) };
}

pub(crate) type ProvisionalTraceSlot = std::sync::Arc<std::sync::Mutex<Option<Trace>>>;

pub(crate) struct InstalledTrace {
    pub(crate) trace: Trace,
    pub(crate) provisional_real: Option<crate::pipelines::Drawn<ProvisionalTraceSlot>>,
}

pub(crate) fn install_trace(
    r: &Renderer, scene: &crate::slang_forward::SlangScene,
    programs: &crate::programs::Programs,
    options: &crate::InstallOptions, queues: StageQueues,
) -> Result<Option<InstalledTrace>> {
    #[cfg(test)]
    INSTALLED_STAGES.with_borrow_mut(|installed| if let Some(installed) = installed {
        installed.push((scene.clone(), programs.clone(), queues));
    });
    // The no-op adapter can compile the real scene's units without making a
    // native pipeline. Every material-table stage shares these same units.
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    if r.check_scene_shaders() {
        let target = crate::slang_forward::PathTarget::new(r);
        let stages: Vec<_> = queues.stages(scene.medium.is_some()).into_iter()
            .map(|(_, mode, flight)| (mode, flight)).collect();
        crate::programs::parallel_map_with_limit(&stages, crate::programs::preparation_workers(), |&(mode, flight)| {
            scene.check_path_stage(&target, programs, mode, flight)
        })?;
    }
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    if r.prepare_path_units() {
        for (_, shader, flight) in queues.stages(scene.medium.is_some()) {
            let units = scene.path_stage_code(r, programs, shader, flight, None)?;
            #[cfg(test)]
            if r.adapter_info.backend == wgpu::Backend::Metal
                && let Some(directory) = std::env::var_os("VORK_INSTALLED_METAL_DIR") {
                let capacity = (scene.textures.max(vork_slang::registry::MATERIAL_TEXTURE_CAPACITY),
                    scene.samplers.max(vork_slang::registry::MATERIAL_SAMPLER_CAPACITY));
                if metal_coverage_required(scene, shader) {
                    let source = metal::filtered_caller(std::str::from_utf8(&units[0].bytes)?,std::str::from_utf8(&units[1].bytes)?,capacity)?;
                    let name = blake3::hash(source.as_bytes()).to_hex();
                    crate::output_run::write_atomic_once(&std::path::Path::new(&directory).join(format!("{name}.metal")), source.as_bytes())?;
                    continue;
                }
                for (slot, unit) in units.iter().enumerate() {
                    let source = std::str::from_utf8(&unit.bytes)?;
                    let source = if slot == 0 {
                        metal::caller(source, unit.callable_table, metal_caller_plan(shader, unit.callable_table, units.len() > 1).table)?
                    } else {
                        metal::material(source, &format!("material_{}", unit.digest.to_hex()))?
                    };
                    let name = blake3::hash(source.as_bytes()).to_hex();
                    crate::output_run::write_atomic_once(&std::path::Path::new(&directory).join(format!("{name}.metal")), source.as_bytes())?;
                }
            }
            drop(units);
        }
    }
    let capture_native_stages = false;
    #[cfg(all(target_os = "macos", test, feature = "macci-capture"))]
    let capture_native_stages = capture_native_stages || crate::macci_capture::enabled();
    if r.noop() && !capture_native_stages {
        return Ok(None);
    }
    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    {
        let layout = TraceLayout::for_device(&r.device).map_err(anyhow::Error::msg)?;
        layout.room.check(scene.textures, scene.samplers).map_err(anyhow::Error::msg)?;
        let custom_env = scene.environment.as_ref().is_some_and(|env| env.constant_camera.is_none() && !env.builtin_image);
        let has_deferrable = programs.callable_count() > 0
            || custom_env
            || queues.photons
            || queues.lit_receivers
            || queues.walk
            || queues.physical_hair;
        // The provisional trace has no authored material callables. A closest-hit
        // or shadow filter still needs its material even before beauty shading.
        let needs_authored_filter = scene.closest_filter_programs.iter()
            .chain(&scene.shadow_filter_programs).any(|&program| program != 0);
        if options.provisional_shaders && !needs_authored_filter
            && !r.check_only()
            && !r.noop()
            && has_deferrable
            && let Some(bg_renderer) = options.renderer_arc.clone()
            && !path_stages_warm(r, scene, programs, &layout, options, queues)?
        {
            let mut provisional_scene = scene.clone();
            provisional_scene.programs = None;
            provisional_scene.mesh_surface_calls = false;
            provisional_scene.surface_calls = Some(false);
            provisional_scene.closest_active_slots = None;
            provisional_scene.shadow_active_slots = None;
            provisional_scene.shadow_shade_active_slots = None;
            provisional_scene.shadow_surface_programs.clear();
            provisional_scene.closest_filter_programs.clear();
            provisional_scene.shadow_filter_programs.clear();
            provisional_scene.solid_surface_programs.clear();
            provisional_scene.endpoint_surface_programs.clear();
            provisional_scene.direct_surface_slots.clear();
            if custom_env {
                provisional_scene.environment = None;
            }
            let mut provisional_queues = queues;
            provisional_queues.sort_surfaces = false;
            provisional_queues.authored_surface = false;
            provisional_queues.photons = false;
            provisional_queues.lit_receivers = false;
            provisional_queues.lit_visibility = false;
            provisional_queues.authored_queries = false;
            provisional_queues.physical_hair = false;
            provisional_queues.opaque_endpoints = false;
            provisional_queues.walk = false;
            let empty_programs = crate::programs::Programs::default();
            let provisional = trace(r, &provisional_scene, None, &empty_programs, layout.clone(), Some(options), provisional_queues)?;
            if let Some(provisional_trace) = provisional {
                let mut bg_scene = scene.clone();
                bg_scene.installed_inputs = crate::programs::session_inputs::current();
                bg_scene.revision_files = vork_slang::RevisionFiles::current();
                let bg_programs = programs.clone();
                let keep_bank = options.previous_resources.is_some();
                let bg_variants = options.variants.clone();
                let pending = r.compiler.install_provisional(
                    &options.variants,
                    std::sync::Arc::new(std::sync::OnceLock::new()),
                    None,
                    move |_compiler| {
                        let bg_layout = TraceLayout::for_device(&bg_renderer.device).map_err(anyhow::Error::msg)?;
                        let bg_options = crate::InstallOptions {
                            variants: bg_variants,
                            previous_resources: keep_bank.then(Default::default),
                            ..Default::default()
                        };
                        let real = trace(&bg_renderer, &bg_scene, None, &bg_programs, bg_layout, Some(&bg_options), queues)?
                            .context("provisional path background build produced no trace")?;
                        Ok(std::sync::Arc::new(std::sync::Mutex::new(Some(real))))
                    },
                )?;
                return Ok(Some(InstalledTrace { trace: provisional_trace, provisional_real: Some(pending) }));
            }
        }
        let stages = trace(r, scene, None, programs, layout, Some(options), queues)?;
        // Capture installs and records the Metal stages on the no-op device.
        // The rest of the scene still uses the release-preparation path.
        Ok(stages.filter(|_| !r.noop()).map(|trace| InstalledTrace { trace, provisional_real: None }))
    }
    #[cfg(not(any(target_os="linux",target_os="windows",target_os="macos")))]
    anyhow::bail!("no path engine for this platform")
}

/// Material descriptor room above the minimum table, per type and shared.
#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MaterialRoom {
    textures: u32,
    samplers: u32,
    shared: u32,
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
impl MaterialRoom {
    const BASE: (u32, u32) = (vork_slang::registry::MATERIAL_TEXTURE_CAPACITY, vork_slang::registry::MATERIAL_SAMPLER_CAPACITY);

    /// Type-specific capacities.
    fn limits(self) -> (u32, u32) {
        (Self::BASE.0 + self.textures.min(self.shared), Self::BASE.1 + self.samplers.min(self.shared))
    }

    /// Refuse only a texture/sampler pair the device cannot bind together.
    fn check(self, textures: u32, samplers: u32) -> Result<(), String> {
        let (texture_limit, sampler_limit) = self.limits();
        let mut exceeded: Vec<_> = [("textures", textures, texture_limit), ("samplers", samplers, sampler_limit)]
            .into_iter().filter(|(_, needed, capacity)| needed > capacity)
            .map(|(resource, needed, capacity)| format!("{needed} material {resource} exceed staged capacity {capacity}"))
            .collect();
        let (textures, samplers) = (textures.max(Self::BASE.0), samplers.max(Self::BASE.1));
        let shared = Self::BASE.0 + Self::BASE.1 + self.shared;
        if exceeded.is_empty() && u64::from(textures) + u64::from(samplers) > u64::from(shared) {
            exceeded.push(format!("{textures} material textures and {samplers} material samplers exceed shared staged capacity {shared}"));
        }
        if exceeded.is_empty() { Ok(()) } else { Err(exceeded.join(", ")) }
    }

    /// The device-wide table: samplers up to their distinct keys, textures take the rest.
    fn partition(self) -> (u32, u32) {
        let samplers = self.samplers.min(self.shared);
        (Self::BASE.0 + self.textures.min(self.shared - samplers), Self::BASE.1 + samplers)
    }

    /// The device-wide table when the scene fits it, else one sized to the
    /// scene's samplers with the remaining shared room left to textures.
    fn capacity_for(self, textures: u32, samplers: u32) -> (u32, u32) {
        let partition = self.partition();
        if textures <= partition.0 && samplers <= partition.1 { return partition; }
        let samplers = samplers.clamp(Self::BASE.1, Self::BASE.1 + self.samplers.min(self.shared));
        (Self::BASE.0 + self.textures.min(self.shared - (samplers - Self::BASE.1)), samplers)
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TraceLimits {
    max_binding_array_elements_per_shader_stage: u32,
    max_binding_array_sampler_elements_per_shader_stage: u32,
    max_compute_workgroups_per_dimension: u32,
    #[cfg(not(target_os="macos"))]
    descriptors: crate::path_trace::DescriptorLimits,
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
impl TraceLimits {
    fn query(device: &wgpu::Device) -> Result<Self, String> {
        let limits = device.limits();
        Ok(Self {
            max_binding_array_elements_per_shader_stage: limits.max_binding_array_elements_per_shader_stage,
            max_binding_array_sampler_elements_per_shader_stage: limits.max_binding_array_sampler_elements_per_shader_stage,
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            #[cfg(not(target_os="macos"))]
            descriptors: crate::path_trace::descriptor_limits(device)?,
        })
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
#[derive(Clone)]
pub(crate) struct TraceLayout {
    room: MaterialRoom,
    globals: Vec<wgpu::BindGroupLayoutEntry>,
    hits: Vec<wgpu::BindGroupLayoutEntry>,
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
impl TraceLayout {
    const BLOCKERS: u32 = 29;
    const LIT_CLOSURES: u32 = 30;
    const FILM: u32 = 31;

    pub(crate) fn global_entries(visibility: wgpu::ShaderStages) -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut globals = layout_entries();
        for binding in [Self::BLOCKERS, Self::LIT_CLOSURES, Self::FILM] {
            globals.push(buffer_entry(binding, visibility, wgpu::BufferBindingType::Storage { read_only: false }));
        }
        for entry in &mut globals { entry.visibility = visibility; }
        globals
    }

    pub(crate) fn material_entries(
        (textures, samplers): (u32, u32), visibility: wgpu::ShaderStages,
        metal: bool,
    ) -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut entries = pipelines::material_entries_for(textures, samplers);
        for entry in &mut entries {
            if !metal {
                entry.binding = crate::binding_abi::staged_material_binding(entry.binding);
            }
            entry.visibility = visibility;
        }
        entries.sort_by_key(|entry| entry.binding);
        entries
    }

    fn for_device(device: &wgpu::Device) -> Result<Self, String> {
        Self::from_limits(&TraceLimits::query(device)?)
    }

    fn from_limits(limits: &TraceLimits) -> Result<Self, String> {
        let visibility = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::RAY_GENERATION | wgpu::ShaderStages::CALLABLE;
        let globals = Self::global_entries(visibility);
        let hits = vec![crate::rt::hit_buffers_entry(0, visibility), wgpu::BindGroupLayoutEntry {
            binding: 1, visibility, ty: wgpu::BindingType::AccelerationStructure {vertex_return: false}, count: None,
        }];
        let base_textures = vork_slang::registry::MATERIAL_TEXTURE_CAPACITY;
        let base_samplers = vork_slang::registry::MATERIAL_SAMPLER_CAPACITY;
        let minimum = pipelines::material_entries_for(base_textures, base_samplers);
        let reserved: u32 = globals.iter().chain(&hits).chain(&minimum)
            .filter_map(|entry| entry.count).map(|count| count.get()).sum();
        let available = limits.max_binding_array_elements_per_shader_stage.checked_sub(reserved).ok_or("minimum material binding array capacity")?;
        #[cfg(target_os="macos")]
        let (texture_room, sampler_room, total_room) = {
            if limits.max_compute_workgroups_per_dimension < 1 { return Err("one Metal compute workgroup".into()); }
            (available, available, available)
        };
        #[cfg(not(target_os="macos"))]
        let (texture_room, sampler_room, total_room) =
            crate::path_trace::material_headroom(&limits.descriptors, &[&globals, &minimum, &hits])?;
        // Each wrap axis has three modes. Authored images specify both filters.
        // Imported images can also omit either of the six min or two mag filters.
        let sampler_keys = crate::materials::MATERIAL_SAMPLER_KEY_COUNT;
        let samplers = limits.max_binding_array_sampler_elements_per_shader_stage
            .min(sampler_keys).checked_sub(base_samplers).ok_or("minimum material sampler capacity")?.min(sampler_room);
        let room = MaterialRoom { textures: texture_room, samplers, shared: available.min(total_room) };
        Ok(Self {globals, hits, room})
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
pub(crate) fn missing_layout_requirement(device: &wgpu::Device) -> Option<String> {
    TraceLayout::for_device(device).err()
}

#[derive(Clone)]
struct PathSpecialization {
    variants: crate::pipelines::VariantCompile,
    retained: bool,
}

impl PathSpecialization {
    fn specialize_in_background(&self, scene: &crate::slang_forward::SlangScene, mode: u32) -> bool {
        let surface = cfg!(not(target_os="macos")) && mode == crate::slang_forward::AUTHORED_SURFACE_STAGE && !scene.direct_surface_slots.is_empty();
        let traversal = cfg!(not(target_os="macos"))
            && matches!(mode, slang_forward::CLOSEST_STAGE | slang_forward::SHADOW_STAGE | slang_forward::SHADOW_SHADING_STAGE)
            && scene.stage_active_callables(mode).is_some_and(|s| (1..=8).contains(&s.len()));
        self.variants.specialize_path_calls(self.retained) && (surface || traversal || scene.single_density_stage(mode))
    }
}

#[cfg(target_os="macos")]
fn specializes_stage(mode: u32, callables: usize, limit: usize) -> bool {
    if !PathStage::of(mode).direct || matches!(mode, slang_forward::CLOSEST_STAGE | slang_forward::SHADOW_STAGE | slang_forward::SHADOW_SHADING_STAGE) {
        return false;
    }
    // Direct dispatch embeds every callable arm in the stage. Bound that fan-out
    // before starting a worker: large material banks cost both compile and hit time.
    if std::env::var_os("VORK_TRACE_OPEN").is_some() {
        diagnostic!("path stage {mode} direct dispatch: {callables} callable slots (limit {limit})");
    }
    (1..=limit).contains(&callables)
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn callable_bytes(code: &[StageCode], slots: impl Iterator<Item=usize>) -> usize {
    slots.fold(0usize, |total, slot| total.saturating_add(code[slot].bytes.len()))
}

// L4 native path compilation scales with the size of the SPIR-V input.
// Summing the generic caller and selected callees conservatively charges
// their shared code again. Retain the ordinary worker allowance as a floor.
#[cfg(any(target_os="linux",target_os="windows"))]
fn direct_working_set(caller: usize, arms: usize) -> u64 {
    use vork_limits::compiler::{DRIVER_PATH_BYTES_PER_CODE_BYTE, PATH_DRIVER_WORKING_SET};
    (caller.saturating_add(arms) as u64).saturating_mul(DRIVER_PATH_BYTES_PER_CODE_BYTE)
        .max(PATH_DRIVER_WORKING_SET)
}

#[cfg(any(target_os="macos", test))]
fn metal_active_code<'a>(scene: &crate::slang_forward::SlangScene, shader_mode: u32, code: &'a [StageCode]) -> &'a [StageCode] {
    if metal_coverage_required(scene, shader_mode) {
        return code;
    }
    let active_callables = scene.stage_active_callables(shader_mode);
    let has_active = code[1..].iter().enumerate().any(|(slot, unit)| {
        !unit.is_unused() && active_callables.is_none_or(|active| active.contains(&((slot + 1) as u32)))
    });
    if has_active { code } else { &code[..1] }
}

/// Compile a specialized Vulkan path stage on the background worker
/// after the first frame submits on `fallback`, cancelling cooperatively if the
/// foreground render drops before completion.
#[cfg(any(target_os="linux",target_os="windows"))]
#[allow(clippy::too_many_arguments)]
fn background_vulkan_stage(
    r: &Renderer,
    fallback: std::sync::Arc<dyn wgpu::hal::PathTraceExecutable>,
    scene: crate::slang_forward::SlangScene,
    programs: crate::programs::Programs,
    layout: wgpu::PipelineLayout,
    key: crate::path_trace::LayoutKey,
    mode: u32,
    shader_mode: u32,
    flight: bool,
    retained: Option<(Vec<StageCode>, Vec<usize>)>,
    working_set: u64,
) -> crate::graph::TraceVariant {
    let target = crate::slang_forward::PathTarget::new(r);
    let device = r.device.clone();
    let libraries = r.path_libraries.clone();
    crate::pipelines::Drawn::after_first_submit(
        fallback,
        &r.compiler,
        mode,
        working_set,
        move |compiler, mut permit, cancel| {
            cancel.check()?;
            permit.use_per_call_admission();
            let retain = retained.as_ref().map(|(code, changed)| (code.as_slice(), changed.as_slice()));
            let code = scene.path_stage_units_cancellable(
                &target,
                &programs,
                shader_mode,
                flight,
                retain,
                &cancel,
            )?;
            cancel.check()?;
            let has_active = code[1..].iter().any(|unit| !unit.is_unused());
            let linked = if code[0].builtin_compute || !has_active { &code[..1] } else { &code[..] };
            let executable = crate::path_trace::Executable::new_cancellable(
                &device, compiler, layout, linked, shader_mode, (&libraries, key), None, &cancel,
            )?;
            Ok(executable as std::sync::Arc<dyn wgpu::hal::PathTraceExecutable>)
        },
    )
}

// A bounded-only miss exits before evaluation. With world fog every ray still
// needs a sample, even when the candidate mask is empty. If all domains share
// one evaluator, the direct caller needs no density dispatch at all.
fn use_direct_density(adapter: &wgpu::AdapterInfo, scene: &slang_forward::SlangScene, mode: u32) -> bool {
    requires_direct_density(adapter, mode)
        || (scene.single_density_evaluator(mode) && scene.medium.as_ref().is_some_and(|m| m.has_world))
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn vulkan_link_units<'a>(
    adapter: &wgpu::AdapterInfo, target: &slang_forward::PathTarget,
    scene: &slang_forward::SlangScene, programs: &crate::programs::Programs,
    shader_mode: u32, flight: bool, code: &'a [StageCode], installed_only: bool,
) -> Result<std::borrow::Cow<'a, [StageCode]>> {
    // NVIDIA 595 corrupts interval state across density calls in integrate_medium and
    // medium_connection, up to a GPU context timeout. Use the existing direct
    // dispatcher for these stages before the first submission.
    // A uniform world has neither finite boundaries nor a varying majorant.
    // Keep the setup caller for it, including on the installed-only probe.
    let code = if use_direct_density(adapter, scene, shader_mode)
        && let Some(medium) = scene.medium.as_ref().filter(|m| needs_density_dispatch(m))
    {
        let mut direct = scene.direct_density_units(target, programs, shader_mode,
            flight, code, installed_only)?;
        retire_density_callables(&mut direct, programs.callable_count() as usize, medium.point_entries.len());
        std::borrow::Cow::Owned(direct)
    } else { std::borrow::Cow::Borrowed(code) };
    // Other stages and retained edits still need the full material bank. Only
    // this executable uses the single-unit Vulkan compute layout. Stages whose
    // callable slots are all unreachable use the warmed 0-callable link.
    let active_callables = scene.stage_active_callables(shader_mode);
    let has_active = code[1..].iter().enumerate().any(|(slot, unit)| {
        !unit.is_unused() && active_callables.is_none_or(|active| active.contains(&((slot + 1) as u32)))
    });
    Ok(if code[0].builtin_compute || !has_active {
        match code {
            std::borrow::Cow::Owned(mut units) => {
                units.truncate(1);
                std::borrow::Cow::Owned(units)
            }
            std::borrow::Cow::Borrowed(units) => std::borrow::Cow::Borrowed(&units[..1]),
        }
    } else { code })
}

// Only selected arms can be embedded. Retired density slots contribute no
// code even if a later sensor keeps the callable table in the link.
#[cfg(any(target_os="linux",target_os="windows"))]
fn specialization_bytes(scene: &slang_forward::SlangScene, programs: &crate::programs::Programs,
    shader_mode: u32, code: &[StageCode]) -> usize {
    if code.len() <= 1 || code[0].builtin_compute || !PathStage::of(shader_mode).direct {
        return 0;
    }
    match shader_mode {
        slang_forward::AUTHORED_SURFACE_STAGE => callable_bytes(code, scene.direct_surface_slots.iter().copied()),
        slang_forward::CLOSEST_STAGE | slang_forward::SHADOW_STAGE | slang_forward::SHADOW_SHADING_STAGE => scene.stage_active_callables(shader_mode)
            .map_or(0, |active| callable_bytes(code, active.iter().map(|&s| s as usize).filter(|&s| s < code.len()))),
        _ => {
            let count = scene.medium.as_ref().map_or(0, |medium| medium.point_entries.len());
            let first = programs.callable_count() as usize + 1;
            callable_bytes(code, first..first + count)
        }
    }
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn vulkan_stage(
    r: &Renderer, scene: &crate::slang_forward::SlangScene, programs: &crate::programs::Programs,
    layout: &wgpu::PipelineLayout, key: crate::path_trace::LayoutKey, mode: u32, shader_mode: u32,
    code: &[StageCode], flight: bool, specialize: bool,
) -> Result<(crate::graph::TraceVariant, u32)> {
    let target = slang_forward::PathTarget::new(r);
    let linked = vulkan_link_units(&r.adapter_info, &target, scene, programs, shader_mode, flight, code, false)?;
    let code = linked.as_ref();
    let active_callables = scene.stage_active_callables(shader_mode);
    let slot = r.path_libraries.link_slot(mode, key, code, active_callables);
    if std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some() {
        let active_count = if code.len() <= 1 { 0 } else {
            code[1..].iter().enumerate().filter(|(slot, unit)| {
                !unit.is_unused() && active_callables.is_none_or(|active| active.contains(&((slot + 1) as u32)))
            }).count()
        };
        vork_slang::progress::line(format!("path trace: {} raygen bytes, {} callable groups ({} total){}", code[0].bytes.len(), active_count, code.len()-1,
            if slot.get().is_some() {", linked executable reused"} else {""}));
    }
    let (generic, limit) = crate::pipelines::try_init(&slot, || {
        let executable = crate::path_trace::Executable::new(&r.device, &r.compiler, layout.clone(),
            code, shader_mode, (&r.path_libraries, key), active_callables)?;
        let limit = executable.max_invocations;
        let handle: std::sync::Arc<dyn wgpu::hal::PathTraceExecutable> = executable;
        Ok((crate::pipelines::Drawn::inline(handle), limit))
    })?;
    let direct_bytes = if specialize { specialization_bytes(scene, programs, shader_mode, code) } else { 0 };
    if direct_bytes == 0 {
        return Ok((generic.clone(), *limit));
    }
    if std::env::var_os("VORK_TRACE_OPEN").is_some() {
        diagnostic!("path stage {shader_mode} direct dispatch: {} caller bytes, {direct_bytes} selected callable bytes", code[0].bytes.len());
    }
    let retain = (!matches!(shader_mode, slang_forward::CLOSEST_STAGE | slang_forward::SHADOW_STAGE | slang_forward::SHADOW_SHADING_STAGE))
        .then(|| (code.to_vec(), vec![0usize]));
    let specialized = background_vulkan_stage(
        r,
        generic.current(true).clone(),
        scene.clone(),
        programs.callable_bank(),
        layout.clone(),
        key,
        mode,
        shader_mode,
        flight,
        retain,
        direct_working_set(code[0].bytes.len(), direct_bytes),
    );
    Ok((specialized, *limit))
}

// NVIDIA proprietary Vulkan 595.x–620.x places stage 32 (`MEDIUM_INTEGRATION_STAGE`)
// in a ~20–24% slower execution regime on L4 (`n-heist` 1322 vs 1645 ms on 595.91.07
// and 1854 vs 2078 ms on 620.70.06; `spotlight-fog` 198 vs 225 ms on 595.91.07 and
// 206 vs 229 ms on 620.70.06) when other ray-tracing pipelines link before it on
// the device. Compute Surface linking does not trigger it. Scope the prerequisite
// link strictly to affected NVIDIA proprietary Vulkan driver branches so all other
// adapters and drivers run with full parallel stage installation.
fn nvidia_density_integrator_first(info: &wgpu::AdapterInfo) -> bool {
    matches!(nvidia_vulkan_branch(info), Some(595..=620))
}

// Direct evaluation replaces the density bank only. Keep the holes so
// arrival sensors following that bank retain their shader binding indices.
#[cfg(any(target_os="linux", target_os="windows", test))]
fn retire_density_callables(code: &mut [StageCode], surface_slots: usize, densities: usize) {
    let first = 1 + surface_slots;
    code[first..first + densities].fill(StageCode::unused());
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn needs_density_dispatch(medium: &crate::medium::Native) -> bool {
    !medium.point_entries.is_empty() && !(medium.world_only && medium.homogeneous)
}

// The straight segment loop needs live cursor and rate values to survive
// CallShader. In mixed_height_proposals_match_slab_survival on L4 595.91.07
// the cursor can resume as the candidate and the rate as zero. L4 620.70.06
// preserves both. Vulkan exposes no feature bit for this compiler defect.
fn requires_direct_density(info: &wgpu::AdapterInfo, mode: u32) -> bool {
    PathStage::of(mode).straight_medium && nvidia_vulkan_branch(info) == Some(595)
}

fn nvidia_vulkan_branch(info: &wgpu::AdapterInfo) -> Option<u32> {
    if info.backend != wgpu::Backend::Vulkan
        || info.vendor != crate::constants::NVIDIA_VENDOR_ID
        || !info.driver.eq_ignore_ascii_case("NVIDIA")
    {
        return None;
    }
    info.driver_info.trim().split('.').next()?.parse().ok()
}

fn take_prerequisite_density_stage(
    stages: &mut Vec<(u32, u32, bool)>,
    density_integrator_first: bool,
) -> Option<(u32, u32, bool)> {
    if !density_integrator_first {
        return None;
    }
    let index = stages.iter().position(|stage| stage.0 == slang_forward::MEDIUM_INTEGRATION_STAGE)?;
    Some(stages.remove(index))
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn is_boundary_compute_stage(scene: &crate::slang_forward::SlangScene, mode: u32) -> bool {
    mode == 14 && scene.boundary_compute
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn stage_callable_mask_for_scene(
    scene: &crate::slang_forward::SlangScene,
    programs: &crate::programs::Programs,
    queues: StageQueues,
    inline_first_guides: bool,
    shader_mode: u32,
) -> Vec<bool> {
    // Straight transport reads surface records but never evaluates a surface.
    // Keep the indices of the density and optional sensor units that follow
    // the surface bank. Metal embeds every unmasked arm in its direct switch.
    if cfg!(target_os="macos") && PathStage::of(shader_mode).straight_medium {
        return vec![false; programs.callable_count() as usize];
    }
    programs.stage_callable_mask(
        shader_mode,
        queues,
        scene.procedural_hits,
        scene.aov_count > 0 && programs.writes_aovs(),
        inline_first_guides,
        &scene.shadow_surface_programs,
        &scene.solid_surface_programs,
        &scene.endpoint_surface_programs,
    )
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn filter_active_stage_slots(
    scene: &crate::slang_forward::SlangScene,
    shader_mode: u32,
    mask: &[bool],
) -> Vec<usize> {
    let stage_active = scene.stage_active_callables(shader_mode);
    mask.iter()
        .enumerate()
        .filter_map(|(i, &keep)| {
            let slot = (i + 1) as u32;
            (keep && stage_active.is_none_or(|s| s.contains(&slot))).then_some(slot as usize)
        })
        .collect()
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn active_stage_slots(
    scene: &crate::slang_forward::SlangScene,
    programs: &crate::programs::Programs,
    queues: StageQueues,
    inline_first_guides: bool,
    shader_mode: u32,
) -> Vec<usize> {
    let mask = stage_callable_mask_for_scene(scene, programs, queues, inline_first_guides, shader_mode);
    filter_active_stage_slots(scene, shader_mode, &mask)
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn mask_stage_units(
    scene: &crate::slang_forward::SlangScene,
    programs: &crate::programs::Programs,
    queues: StageQueues,
    inline_first_guides: bool,
    mode: u32,
    shader_mode: u32,
    code: &mut [StageCode],
) {
    if !PathStage::of(shader_mode).material_table || code.len() <= 1 {
        return;
    }
    let native_closest = cfg!(target_os="macos") && mode == CLOSEST_STAGE && scene.native_triangle_closest;
    if native_closest {
        return;
    }
    let mask = stage_callable_mask_for_scene(scene, programs, queues, inline_first_guides, shader_mode);
    for (i, &keep) in mask.iter().enumerate() {
        if !keep && let Some(slot) = code.get_mut(i + 1) {
            *slot = StageCode::unused();
        }
    }
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn can_generalize_surface(scene: &crate::slang_forward::SlangScene, shader_mode: u32) -> bool {
    matches!(
        shader_mode,
        slang_forward::SURFACE_STAGE | slang_forward::PHOTON_SURFACE_STAGE | slang_forward::PHOTON_GATHER_STAGE
    ) && (!scene.gltf_dielectric_specular
        || (shader_mode == slang_forward::SURFACE_STAGE && scene.no_local_surface_sources))
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn general_surface_scene(
    scene: &crate::slang_forward::SlangScene,
    shader_mode: u32,
    clear_no_local_sources: bool,
) -> crate::slang_forward::SlangScene {
    let mut general = scene.clone();
    general.gltf_dielectric_specular = true;
    if clear_no_local_sources && shader_mode == slang_forward::SURFACE_STAGE {
        general.no_local_surface_sources = false;
    }
    general
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn general_surface_candidates(
    scene: &crate::slang_forward::SlangScene,
    shader_mode: u32,
) -> Vec<crate::slang_forward::SlangScene> {
    let mut candidates = Vec::with_capacity(2);
    if shader_mode == slang_forward::SURFACE_STAGE
        && !scene.gltf_dielectric_specular
        && scene.no_local_surface_sources
    {
        candidates.push(general_surface_scene(scene, shader_mode, false));
    }
    candidates.push(general_surface_scene(scene, shader_mode, true));
    candidates
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn single_installed_stage_unit(
    scene: &crate::slang_forward::SlangScene,
    target: &slang_forward::PathTarget,
    programs: &crate::programs::Programs,
    shader_mode: u32,
    flight: bool,
) -> Option<StageCode> {
    scene
        .installed_stage_units(target, programs, shader_mode, flight)
        .ok()
        .and_then(|mut units| (units.len() == 1).then(|| units.swap_remove(0)))
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn warmed_surface_candidate(
    target: &slang_forward::PathTarget,
    cache: &crate::pipelines::Compiler,
    scene: &crate::slang_forward::SlangScene,
    programs: &crate::programs::Programs,
    key: crate::path_trace::LayoutKey,
    shader_mode: u32,
    flight: bool,
    single_unit_only: bool,
) -> Option<StageCode> {
    for candidate in general_surface_candidates(scene, shader_mode) {
        let unit = if single_unit_only {
            single_installed_stage_unit(&candidate, target, programs, shader_mode, flight)
                .filter(|unit| unit.fixed)
        } else {
            candidate
                .installed_stage_units(target, programs, shader_mode, flight)
                .ok()
                .and_then(|units| units.into_iter().next())
        };
        if let Some(unit) = unit.filter(|unit| cache.is_known(&key.surface_recipe(unit))) {
            return Some(unit);
        }
    }
    None
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn reuse_warmed_surface(
    installed_ordinary: impl FnOnce() -> Option<StageCode>,
    installed_general: impl FnOnce() -> Option<StageCode>,
    is_known: impl Fn(&StageCode) -> bool,
) -> Option<StageCode> {
    if let Some(ordinary) = installed_ordinary().filter(|unit| unit.fixed && is_known(unit)) {
        return Some(ordinary);
    }
    installed_general().filter(|unit| unit.fixed && is_known(unit))
}

// On Vulkan, if a scene requests lamp-hit replay (`shared_lamp_hits`) whose
// Surface is not in the driver cache while the non-replay Surface is warmed
// (the plain-setup case), keep both Closest and Surface on the warmed
// non-replay path so first picture compiles nothing.
#[cfg(any(target_os="linux",target_os="windows"))]
fn downgrade_unwarmed_lamp_replay(
    r: &Renderer,
    scene: &crate::slang_forward::SlangScene,
    programs: &crate::programs::Programs,
    key: crate::path_trace::LayoutKey,
) -> Option<crate::slang_forward::SlangScene> {
    if !scene.shared_lamp_hits {
        return None;
    }
    let cache = r.path_libraries.compiler(&r.device)?;
    let target = slang_forward::PathTarget::new(r);
    let is_warm = |candidate: &crate::slang_forward::SlangScene| {
        single_installed_stage_unit(candidate, &target, programs, slang_forward::SURFACE_STAGE, false)
            .filter(|unit| unit.fixed && cache.is_known(&key.surface_recipe(unit)))
            .is_some()
    };
    let replay_warm = is_warm(scene)
        || (!scene.gltf_dielectric_specular
            && is_warm(&general_surface_scene(scene, slang_forward::SURFACE_STAGE, false)));
    if replay_warm {
        return None;
    }
    let mut no_replay = scene.clone();
    no_replay.shared_lamp_hits = false;
    let no_replay_warm = is_warm(&no_replay)
        || (can_generalize_surface(&no_replay, slang_forward::SURFACE_STAGE)
            && warmed_surface_candidate(
                &target,
                cache,
                &no_replay,
                programs,
                key,
                slang_forward::SURFACE_STAGE,
                false,
                true,
            )
            .is_some());
    no_replay_warm.then_some(no_replay)
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
struct ResolvedTraceLayout {
    groups: [Option<(Vec<wgpu::BindGroupLayoutEntry>, bool)>; 4],
    immediate_size: u32,
    #[cfg(target_os="macos")]
    installed_capacity: (u32, u32),
    #[cfg(not(target_os="macos"))]
    native_groups: Vec<Vec<u32>>,
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
impl ResolvedTraceLayout {
    fn identity(&self) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        {
            let mut enc = crate::disk_cache::setup_recipes::DescriptorEncoder::new(&mut hash);
            enc.tag(b"vork-trace-layout-v1\0");
            enc.slice(&self.groups, |enc, group| {
                enc.option(group.as_ref(), |enc, (entries, variable)| {
                    enc.bool(*variable);
                    enc.slice(entries, crate::disk_cache::setup_recipes::DescriptorEncoder::bind_group_layout_entry);
                });
            });
            enc.u32(self.immediate_size);
        }
        #[cfg(not(target_os="macos"))]
        {
            hash.update(&(self.native_groups.len() as u64).to_le_bytes());
            for group in &self.native_groups {
                hash.update(&(group.len() as u64).to_le_bytes());
                for word in group { hash.update(&word.to_le_bytes()); }
            }
        }
        hash.finalize()
    }
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn resolve_trace_layout(entries: TraceLayout, textures: u32, samplers: u32,
    #[cfg(not(target_os="macos"))] capabilities: (wgpu::Features, bool),
    #[cfg(not(target_os="macos"))] mut supports: impl FnMut(&wgpu::hal::BindGroupLayoutDescriptor) -> anyhow::Result<bool>,
) -> Result<ResolvedTraceLayout> {
    let visibility=wgpu::ShaderStages::COMPUTE;
    #[cfg(not(target_os="macos"))]
    let visibility=visibility|wgpu::ShaderStages::RAY_GENERATION|wgpu::ShaderStages::CALLABLE;
    // Fixed-count backends allocate the entire declaration for each bind group.
    let installed_capacity = (
        textures.max(vork_slang::registry::MATERIAL_TEXTURE_CAPACITY),
        samplers.max(vork_slang::registry::MATERIAL_SAMPLER_CAPACITY),
    );
    #[cfg(not(target_os="macos"))]
    let materials = {
        let capacity = entries.room.capacity_for(textures, samplers);
        let candidate = TraceLayout::material_entries(capacity, visibility, false);
        let flags = wgpu::hal::BindGroupLayoutFlags::VARIABLE_TEXTURE_COUNT | wgpu::hal::BindGroupLayoutFlags::PARTIALLY_BOUND;
        let desc = wgpu::hal::BindGroupLayoutDescriptor { label: None, entries: &candidate, flags };
        if supports(&desc)? {
            candidate
        } else {
            TraceLayout::material_entries(installed_capacity, visibility, false)
        }
    };
    #[cfg(target_os="macos")]
    let materials = TraceLayout::material_entries(installed_capacity, visibility, true);
    let mut groups = [
        Some((entries.globals, false)),
        Some((materials, cfg!(not(target_os="macos")))),
        None,
        Some((entries.hits, false)),
    ];
    for (entries, _) in groups.iter_mut().flatten() {
        for entry in entries { entry.visibility = visibility; }
    }
    #[cfg(not(target_os="macos"))]
    let native_groups = groups.iter().flatten().map(|(entries, variable)| {
        let (entries, flags) = wgpu::wgc::device::native_layout_entries(entries, capabilities.0, *variable)?;
        let desc = wgpu::hal::BindGroupLayoutDescriptor { label: None, entries: &entries, flags };
        let supported = *variable && capabilities.1 && supports(&desc)?;
        Ok(wgpu::hal::vulkan::Device::resolved_descriptor_inputs(capabilities.1, &desc, supported))
    }).collect::<Result<Vec<_>>>()?;
    Ok(ResolvedTraceLayout { groups, immediate_size: 0,
        #[cfg(target_os="macos")] installed_capacity,
        #[cfg(not(target_os="macos"))] native_groups })
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn variable_descriptor_support(device: &wgpu::Device, desc: &wgpu::hal::BindGroupLayoutDescriptor) -> bool {
    device.features().contains(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY) &&
        unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }.is_some_and(|hal| hal.supports_variable_descriptor_count(desc))
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn path_stages_warm(
    r: &Renderer,
    scene: &crate::slang_forward::SlangScene,
    programs: &crate::programs::Programs,
    entries: &TraceLayout,
    #[cfg_attr(not(test), allow(unused_variables))]
    options: &crate::InstallOptions,
    queues: StageQueues,
) -> Result<bool> {
    #[cfg(test)]
    if matches!(options.variants, crate::pipelines::VariantCompile::Gated(_)) {
        return Ok(false);
    }
    let target = crate::slang_forward::PathTarget::new(r);
    #[cfg(not(target_os="macos"))]
    let key = {
        let resolved = resolve_trace_layout(
            entries.clone(),
            scene.textures,
            scene.samplers,
            (r.device.features(), unsafe { r.device.as_hal::<wgpu::hal::api::Vulkan>() }
                .is_some_and(|hal| hal.variable_descriptor_count_enabled())),
            |desc| Ok(variable_descriptor_support(&r.device, desc)),
        )?;
        crate::path_trace::LayoutKey(resolved.identity())
    };
    #[cfg(target_os="macos")]
    let _ = entries;
    #[cfg(not(target_os="macos"))]
    // Spectral hits fall through to FIRST_OUTPUTS_STAGE so guides stay RGB.
    let inline_first_guides = target.inline_first_guides() && !scene.spectral;
    for (mode, shader_mode, flight) in queues.stages(scene.medium.is_some()) {
        let Ok(mut code) = scene.installed_stage_units(&target, programs, shader_mode, flight) else {
            return Ok(false);
        };
        #[cfg(not(target_os="macos"))]
        {
            mask_stage_units(scene, programs, queues, inline_first_guides, mode, shader_mode, &mut code);
            let Ok(linked) = vulkan_link_units(&r.adapter_info, &target, scene, programs, shader_mode, flight, &code, true) else {
                return Ok(false);
            };
            let active_callables = scene.stage_active_callables(shader_mode);
            if r.path_libraries.link_slot(mode, key, &linked, active_callables).get().is_none() {
                return Ok(false);
            }
        }
        #[cfg(target_os="macos")]
        {
            let _ = (&mut code, mode);
        }
    }
    Ok(true)
}

#[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
fn trace(r:&Renderer, scene:&crate::slang_forward::SlangScene,
    warm_jobs:Option<(&[WarmJob], bool)>, programs:&crate::programs::Programs, entries:TraceLayout, options:Option<&crate::InstallOptions>, queues:StageQueues)->Result<Option<Trace>> {
    let keep_bank = options.is_some_and(|opts| opts.previous_resources.is_some());
    let resolved = resolve_trace_layout(entries, scene.textures, scene.samplers,
        #[cfg(not(target_os="macos"))]
        (r.device.features(), unsafe { r.device.as_hal::<wgpu::hal::api::Vulkan>() }
            .is_some_and(|hal| hal.variable_descriptor_count_enabled())),
        #[cfg(not(target_os="macos"))]
        |desc| Ok(variable_descriptor_support(&r.device, desc)),
    )?;
    #[cfg(not(target_os="macos"))]
    let key = crate::path_trace::LayoutKey(resolved.identity());
    let ResolvedTraceLayout { groups, immediate_size, #[cfg(target_os = "macos")] installed_capacity: material_capacity, .. } = resolved;
    let layouts = groups.map(|group| group.map(|(entries, variable_textures)| {
        let desc = wgpu::BindGroupLayoutDescriptor { label: Some("path trace group"), entries: &entries };
        if variable_textures { r.device.create_variable_texture_bind_group_layout(&desc) }
        else { r.device.create_bind_group_layout(&desc) }
    }));
    let layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("path trace"), bind_group_layouts: &layouts.each_ref().map(Option::as_ref), immediate_size,
    });
    let [Some(globals), Some(material), None, Some(hits)] = layouts else { unreachable!() };

    let trace_open = std::env::var_os("VORK_TRACE_OPEN").is_some();

    if let Some((jobs, checkpoint)) = warm_jobs {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut remaining = [const { AtomicUsize::new(0) }; 7];
        if checkpoint {
            for (scene, mode, _) in jobs.iter() {
                *remaining[common_group(scene, *mode)].get_mut() += 1;
            }
        }
        let started = std::time::Instant::now();
        // Start the longest driver builds as soon as their own input is ready.
        // Waiting for every Slang job first puts unrelated cache misses on their
        // critical path. Budget live stage builds against host headroom.
        // `setup_jobs` orders the jobs: see `warm_priority`.
        crate::programs::parallel_map_with_limit(jobs, crate::programs::preparation_workers(), |(scene, mode, flight)| {
            let (scene, mode, flight) = (&**scene, *mode, *flight);
            let input_start = started.elapsed();
            let code = scene.path_stage_code(r,programs,mode,flight,None)?;
            let driver_start = started.elapsed();
            let _stage = vork_slang::progress::announce("path stage", &mode.to_string());
            #[cfg(target_os="macos")]
            metal::warm_pipeline(r,&layout,scene,mode,&code,material_capacity)
                .with_context(|| format!("warm path stage {mode}"))?;
            #[cfg(not(target_os="macos"))]
            {
                // Stages that can execute with zero callables warm their linked
                // 1-library executable at setup so first picture needs no link.
                let link = mode != slang_forward::AUTHORED_SURFACE_STAGE;
                crate::path_trace::Executable::warm_stage(&r.device,&r.compiler,layout.clone(),&code,&r.path_libraries,key,mode,link)
                    .with_context(|| format!("warm path stage {mode}"))?;
            }
            if checkpoint {
                let group = common_group(scene, mode);
                if remaining[group].fetch_sub(1, Ordering::AcqRel) == 1 {
                    #[cfg(any(target_os="linux",target_os="windows"))]
                    if let Some(cache) = r.path_libraries.opened_cache() {
                        cache.checkpoint_setup_cache()?;
                        if trace_open { diagnostic!("saved path setup group {group}"); }
                    }
                }
            }
            if trace_open {
                let finish = started.elapsed();
                diagnostic!("path stage {mode}: input {:.3}s, driver {:.3}s (input {:.3}..{:.3}, driver {:.3}..{:.3})",
                    (driver_start - input_start).as_secs_f64(), (finish - driver_start).as_secs_f64(),
                    input_start.as_secs_f64(), driver_start.as_secs_f64(), driver_start.as_secs_f64(), finish.as_secs_f64());
            }
            Ok(())
        })?;
        if trace_open {
            diagnostic!("path engine warmup {:.3}s", started.elapsed().as_secs_f64());
        }
        return Ok(None);
    }
    // Warmup returns above. All rendering installs carry the delivery intent.
    #[cfg(any(target_os="linux",target_os="windows"))]
    let adjusted_scene = downgrade_unwarmed_lamp_replay(r, scene, programs, key);
    #[cfg(any(target_os="linux",target_os="windows"))]
    let scene = adjusted_scene.as_ref().unwrap_or(scene);
    let policy = PathSpecialization {
        variants: options.expect("render install options").variants.clone(),
        retained: keep_bank,
    };
    // Spectral hits skip inline first guides so FIRST_OUTPUTS_STAGE keeps its callables.
    let inline_first_guides = slang_forward::PathTarget::new(r).inline_first_guides() && !scene.spectral;
    let has_aovs = scene.aov_count > 0 && programs.writes_aovs();
    let mut remaining: Vec<_> = queues.stages(scene.medium.is_some()).collect();
    let deferred_output = queues.deferred_first.and_then(|shader| {
        let renderer = options.filter(|o| keep_bank && !o.provisional_shaders)
            .and_then(|o| o.renderer_arc.as_ref())?;
        let mut queues = queues;
        queues.skip_first_stage = false;
        queues.first_outputs = MediumFirstOutputs::from_stage(shader);
        let scene = scene.clone();
        let programs = programs.callable_bank();
        let layout = layout.clone();
        #[cfg(target_os="macos")]
        let capacity = material_capacity;
        let r = renderer.clone();
        Some(crate::pipelines::Drawn::after_first_submit((), &renderer.compiler, shader,
            vork_limits::compiler::PATH_DRIVER_WORKING_SET, move |_, mut permit, _| {
                // Admission already puts required stages first. Inherit worker QoS
                // so a subsequent foreground install cannot outrun this build.
                permit.use_per_call_admission();
                let mode = stages::FIRST_OUTPUTS_STAGE;
                let flight = PathStage::of(mode).flight.uses(queues.propagation);
                let inline = slang_forward::PathTarget::new(&r).inline_first_guides() && !scene.spectral;
                let mut code = scene.path_stage_code(&r, &programs, shader, flight, None)?;
                mask_stage_units(&scene, &programs, queues, inline, mode, shader, &mut code);
                #[cfg(target_os="macos")]
                metal::pipeline(&r, &layout, &scene, shader, metal_active_code(&scene, shader, &code), capacity, false)?;
                #[cfg(not(target_os="macos"))]
                vulkan_stage(&r, &scene, &programs, &layout, key, mode, shader, &code, flight, false)?;
                Ok(())
            }))
    });
    // Surface and both stage queues run concurrently. Submit one optional
    // job only when all required stages have a worker. If compiler capacity
    // is busy, the retained ticket wakes on admission without blocking setup.
    let pending = std::sync::atomic::AtomicUsize::new(remaining.len());
    let started = || {
        if let Some(job) = &deferred_output
            && pending.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) == 1
        {
            job.submitted();
        }
    };
    let surface_index = remaining.iter().position(|stage| stage.0 == slang_forward::SURFACE_STAGE).expect("surface engine");
    let surface = remaining.remove(surface_index);
    let surface_mode = surface.0;
    let stage_code = |(mode, shader_mode, flight), surface: Option<&[StageCode]>| {
        if trace_open { diagnostic!("queued stage {mode}"); }
        // A volume source stage appends its own density callables to the surface bank.
        let stage = PathStage::of(mode);
        let reuse = surface.filter(|_| (stage.surface_bank || mode == slang_forward::AUTHORED_SURFACE_STAGE)
            && !is_boundary_compute_stage(scene, mode)
            && !(stage.volume_sources && scene.medium.as_ref().is_some_and(|m| m.volume_emitters)))
            .map(|code| (code, &[0usize][..]));
        // Keep authored medium source in its callable so edits reuse the installed stage.
        #[cfg(any(target_os="linux",target_os="windows"))]
        if can_generalize_surface(scene, shader_mode)
            && let Some(cache) = r.path_libraries.compiler(&r.device)
        {
            let target = slang_forward::PathTarget::new(r);
            if let Some(surface) = reuse_warmed_surface(
                || single_installed_stage_unit(scene, &target, programs, shader_mode, flight),
                || warmed_surface_candidate(&target, cache, scene, programs, key, shader_mode, flight, true),
                |unit| cache.is_known(&key.surface_recipe(unit)),
            ) {
                return Ok::<_, anyhow::Error>(vec![surface]);
            }
        }
        let mut code = scene.path_stage_code(r,programs,shader_mode,flight,reuse)?;
        #[cfg(any(target_os="linux",target_os="windows"))]
        if can_generalize_surface(scene, shader_mode)
            && code[0].fixed
            && let Some(cache) = r.path_libraries.compiler(&r.device)
            && !cache.is_known(&key.surface_recipe(&code[0]))
        {
            // A cold layout compiles the cheaper specialized shader. Only substitute
            // the general Surface when the driver already has that exact recipe.
            let target = slang_forward::PathTarget::new(r);
            if let Some(surface) = warmed_surface_candidate(&target, cache, scene, programs, key, shader_mode, flight, false) {
                code[0] = surface;
            }
        }
        Ok::<_, anyhow::Error>(code)
    };
    let install_stage = |mode, shader_mode, code: &[StageCode]| -> Result<_> {
        let specialize = policy.specialize_in_background(scene, shader_mode);
        #[cfg(target_os="macos")]
        {
            let active = metal_active_code(scene, shader_mode, code);
            let fallback = metal::pipeline(r,&layout,scene,shader_mode,active,material_capacity, specialize)?;
            Ok((fallback, u32::MAX))
        }
        #[cfg(not(target_os="macos"))]
        {
            let flight = PathStage::of(mode).flight.uses(queues.propagation);
            vulkan_stage(r, scene, programs, &layout, key, mode, shader_mode, code, flight, specialize)
        }
    };
    let propagation_slot = programs.callable_count()+if queues.medium {scene.medium.as_ref().map_or(0,|m|m.point_entries.len() as u32)} else {0};
    let medium_leg_slot = propagation_slot + 1 + scene.camera.as_ref().filter(|camera| camera.sensor).map_or(0, |camera| camera.units.len() as u32);
    // Compile the shared surface callable bank once before building the
    // material-table stages in parallel so each stage reuses its callable units.
    let uses_surface_bank = |mode: u32, shader_mode: u32| -> bool {
        let stage = PathStage::of(mode);
        programs.callable_count() > 0
            && (mode == slang_forward::AUTHORED_SURFACE_STAGE
                || (PathStage::of(shader_mode).material_table && stage.surface_bank
                    && !(stage.volume_sources && scene.medium.as_ref().is_some_and(|m| m.volume_emitters))
                    && !is_boundary_compute_stage(scene, mode)
                    && !(mode == stages::FIRST_OUTPUTS_STAGE && shader_mode == stages::FIRST_OUTPUTS_STAGE && inline_first_guides && !has_aovs)
                    && !(mode == CLOSEST_STAGE && (scene.native_triangle_closest || scene.stage_active_callables(mode).is_some_and(|s| s.is_empty())))
                    && !(mode == slang_forward::SHADOW_STAGE && (scene.native_triangle_shadow || scene.split_shadow || scene.stage_active_callables(mode).is_some_and(|s| s.is_empty())))))
    };
    let bank_seed = remaining.iter().copied()
        .find(|&(mode, shader_mode, _)| uses_surface_bank(mode, shader_mode));
    // Compile the shared direct evaluator alongside the other stages. The
    // link-order constraint below applies to the general callable integrator.
    let parallel_density = scene.single_density_stage(slang_forward::MEDIUM_INTEGRATION_STAGE)
        && scene.medium.as_ref().is_some_and(|m| m.has_world)
        && use_direct_density(&r.adapter_info, scene, slang_forward::MEDIUM_INTEGRATION_STAGE);
    let density_integrator_first = !parallel_density
        && nvidia_density_integrator_first(&r.adapter_info)
        && scene.medium.as_ref().is_some_and(|medium| !medium.point_entries.is_empty());
    let workers = crate::programs::preparation_workers();

    let (builtin_compute, (executable, mut max_invocations), built, bank_source) = {
        // Overlap SURFACE_STAGE, PHOTON_SURFACE_STAGE, and other non-bank stages
        // with authored callable bank Slang + Vulkan material library creation so
        // no independent stage waits behind a global barrier.
        #[cfg(not(target_os="macos"))]
        let active_bank_callables: std::collections::BTreeSet<u32> = {
            let mut active = std::collections::BTreeSet::new();
            for &(mode, shader_mode, _) in &remaining {
                if !PathStage::of(shader_mode).material_table
                    || is_boundary_compute_stage(scene, mode)
                {
                    continue;
                }
                active.extend(
                    active_stage_slots(scene, programs, queues, inline_first_guides, shader_mode)
                        .into_iter()
                        .map(|slot| slot as u32),
                );
            }
            active
        };
        let (mut bank_stages, mut independent_stages): (Vec<_>, Vec<_>) = remaining
            .into_iter()
            .partition(|&(mode, shader_mode, _)| uses_surface_bank(mode, shader_mode));
        independent_stages.sort_by_key(|&(mode, _, _)| (
            mode != slang_forward::PHOTON_SURFACE_STAGE,
            warm_priority(mode),
        ));
        let prerequisite_density = take_prerequisite_density_stage(&mut independent_stages, density_integrator_first);
        bank_stages.sort_by_key(|&(mode, _, _)| warm_priority(mode));
        let revision = vork_slang::RevisionFiles::current();
        let capture = crate::programs::session_inputs::current();
        let program_cache = crate::programs::install_cache::current();
        let warning_collector = crate::warnings::Collector::current();
        let build_with_bank = |stage: &(u32, u32, bool), bank_source: Option<&(u32, Vec<StageCode>)>| -> Result<_> {
            started();
            let mode = stage.0;
            let mut code = if let Some((seed_mode, seed_code)) = bank_source && mode == *seed_mode {
                seed_code.clone()
            } else {
                stage_code(*stage, bank_source.map(|(_, code)| code.as_slice()))?
            };
            mask_stage_units(scene, programs, queues, inline_first_guides, mode, stage.1, &mut code);
            #[cfg(not(target_os="macos"))]
            anyhow::ensure!(r.adapter_info.backend != wgpu::Backend::Vulkan || !PathStage::of(stage.1).medium_leg_unit || code.len() == medium_leg_slot as usize + 2,
                "path stage {mode}: the medium leg is callable {} of {}, not {medium_leg_slot}", code.len().saturating_sub(2), code.len() - 1);
            let (pipeline, limit) = install_stage(mode, stage.1, &code)?;
            let saved = (keep_bank && PathStage::of(stage.1).material_table
                && code.len() > 1).then_some((mode, stage.1, code));
            Ok(((mode, pipeline), limit, saved))
        };
        std::thread::scope(|scope| -> Result<_> {
            let surface_job = scope.spawn(|| {
                let _revision = revision.enter();
                let _inputs = crate::programs::session_inputs::enter(capture.clone());
                let _cache = crate::programs::install_cache::enter(program_cache.clone());
                let _warning_scope = warning_collector.as_ref().map(|c| c.enter());
                crate::warnings::Notices::defer(|| -> Result<_> {
                    started();
                    let surface_code = stage_code(surface, None)?;
                    // Keep Vulkan compute dispatch enabled for the remaining compute
                    // stages even when SURFACE_STAGE itself routes through raygen (e.g.
                    // NVIDIA Blackwell Vulkan).
                    let builtin_compute = slang_forward::PathTarget::supports_builtin_compute(r)
                        && r.adapter_info.backend != wgpu::Backend::Metal;
                    let (executable, limit) = install_stage(surface_mode, surface.1, &surface_code)?;
                    Ok((builtin_compute, executable, limit))
                })
            });
            let first_density = prerequisite_density
                .as_ref()
                .map(|stage| build_with_bank(stage, None))
                .transpose()?;
            let independent_job = (!independent_stages.is_empty()).then(|| {
                let stages_ref = &independent_stages;
                scope.spawn(|| {
                    let _revision = revision.enter();
                    let _inputs = crate::programs::session_inputs::enter(capture.clone());
                    let _cache = crate::programs::install_cache::enter(program_cache.clone());
                    let _warning_scope = warning_collector.as_ref().map(|c| c.enter());
                    crate::warnings::Notices::defer(|| {
                        crate::programs::parallel_map_with_limit(stages_ref, workers, |stage| {
                            build_with_bank(stage, None)
                        })
                    })
                })
            });
            #[cfg(not(target_os="macos"))]
            let warmed_libraries = std::sync::Mutex::new(Vec::<crate::path_trace::WarmedLibrary>::new());
            let bank_source = if programs.callable_count() > 0 && let Some(seed) = bank_seed {
                #[cfg(not(target_os="macos"))]
                let seed_code = if !active_bank_callables.is_empty() && r.adapter_info.backend == wgpu::Backend::Vulkan {
                    let on_callable = |slot: usize, code: &StageCode| -> Result<()> {
                        if !code.is_unused() && active_bank_callables.contains(&(slot as u32)) {
                            let lib = crate::path_trace::Executable::warm_callable_library(
                                &r.device,
                                &r.compiler,
                                &layout,
                                code,
                                seed.1,
                                (&r.path_libraries, key),
                            )?;
                            warmed_libraries.lock().unwrap().push(lib);
                        }
                        Ok(())
                    };
                    scene.path_stage_code_pipelined(r, programs, seed.1, seed.2, &on_callable)?
                } else {
                    stage_code(seed, None)?
                };
                #[cfg(target_os="macos")]
                let seed_code = stage_code(seed, None)?;
                (seed_code.len() > programs.callable_count() as usize).then_some((seed.0, seed_code))
            } else { None };
            let bank_res = if bank_stages.is_empty() {
                Ok(Vec::new())
            } else {
                crate::programs::parallel_map_with_limit(&bank_stages, workers, |stage| {
                    build_with_bank(stage, bank_source.as_ref())
                })
            };
            #[cfg(not(target_os="macos"))]
            drop(warmed_libraries);
            let independent_res = match independent_job {
                Some(job) => {
                    let (res, notices) = job.join().expect("independent path stage worker panicked");
                    notices.replay();
                    res
                }
                None => Ok(Vec::new()),
            };
            let (surface_res, surface_notices) = surface_job.join().expect("surface path stage worker panicked");
            surface_notices.replay();
            let (builtin_compute, executable, limit) = surface_res?;
            let mut built = bank_res?;
            built.extend(first_density);
            built.extend(independent_res?);
            Ok((builtin_compute, (executable, limit), built, bank_source))
        })?
    };
    // Start with general shading and compile Base after the first submission.
    // A provisional replacement already builds on a worker without a renderer
    // handle, so finish its Base pipeline there before publishing the trace.
    #[cfg(target_os="macos")]
    let base_range = if let Some(starts) = scene.surface_ranges
        && queues.sort_surfaces && !queues.propagation && !programs.has_reflecting_lit()
        && !r.noop() && !r.check_only()
    {
        let mut base = scene.clone();
        base.surface_response = slang_forward::SurfaceResponse::Base;
        let programs = programs.callable_bank();
        let layout = layout.clone();
        let build = move |renderer: &Renderer, cancel: Option<&crate::pipelines::VariantCancel>| {
            let code = base.path_stage_code(renderer, &programs, surface_mode, false, None)?;
            if let Some(cancel) = cancel { cancel.check()?; }
            let active = metal_active_code(&base, surface_mode, &code);
            metal::pipeline(renderer, &layout, &base, surface_mode, active, material_capacity, false)
        };
        if let Some(renderer) = options.and_then(|o| o.renderer_arc.clone()) {
            let pipeline = crate::pipelines::Drawn::after_first_submit(
                executable.current(false).clone(), &r.compiler, surface_mode,
                vork_limits::compiler::PATH_DRIVER_WORKING_SET, move |_, mut permit, cancel| {
                    cancel.check()?;
                    permit.use_per_call_admission();
                    Ok(build(&renderer, Some(&cancel))?.current(false).clone())
                });
            Some((starts, pipeline))
        } else {
            match build(r, None) {
                Ok(pipeline) => Some((starts, pipeline)),
                Err(error) => {
                    crate::warnings::diagnostic(&format!("Metal Base specialization failed, using general shading: {error:#}"));
                    None
                }
            }
        }
    } else { None };
    #[cfg(not(target_os="macos"))]
    let base_range = None;
    let mut stages = Vec::with_capacity(built.len());
    let mut saved_code = Vec::new();
    for (stage, limit, saved) in built {
        stages.push(stage);
        max_invocations = max_invocations.min(limit);
        saved_code.extend(saved);
    }
    let retained_bank = bank_source.map(|(_, code)| code).unwrap_or_default();
    let bank=keep_bank.then(|| CallableBank { policy, scene:scene.clone(), programs:programs.callable_bank(), layout, #[cfg(not(target_os="macos"))] key, #[cfg(target_os="macos")] material_capacity, surface_bank: retained_bank, code:saved_code });
    #[cfg(target_os="macos")]
    let metal_launch = metal::Indirect::new(r);
    let camera_environment_slot=scene.environment.as_ref().is_some_and(|env|env.constant_camera.is_none()).then(||scene.camera.as_ref().map_or(0,|camera|camera.units.len() as u32));
    // Only a light with a finite position can produce an equiangular segment
    // sample. Arrival sensors also use the segment term boundary to map lengths.
    let segment_light_terms = queues.medium && (queues.measure_optics
        || scene.medium.as_ref().is_none_or(|medium| medium.local_lights));
    // With only covered, non-transmitting triangles, every continuation
    // consumes a scatter bounce. Other transport routes keep the full budget.
    let opaque_triangle_paths = scene.opaque_transport_surfaces && !queues.solid
        && !queues.propagation && !queues.walk && !queues.lit_receivers;
    Ok(Some(Trace {base_range,deferred_output, interiors: false, builtin_compute, #[cfg(any(target_os="linux",target_os="windows"))] blackwell_vulkan: slang_forward::nvidia_blackwell_vulkan(&r.adapter_info), boundary_compute: builtin_compute && scene.boundary_compute, pane_connection: scene.pane_connection, thin_sheet_connection: scene.thin_sheet_connection, shared_lamp_hits: scene.shared_lamp_hits, opaque_triangle_paths,#[cfg(target_os="macos")] metal_launch,segment_light_terms,writes_aovs: programs.writes_aovs(),camera_environment_slot,propagation_slot,medium_leg_slot,procedural_hits:scene.procedural_hits,queues,lit_lobes:programs.lit_receiver_lobes(),lit_receiver_words:LitReceiver::words(programs.has_lit_direction()),reflecting_lit:programs.has_reflecting_lit(),bank,max_invocations,executable,stages,globals,material,hits}))
}

#[cfg(any(target_os="linux",target_os="windows"))]
fn vulkan_compute_dispatch_back(builtin_compute: bool, boundary_compute: bool, blackwell_vulkan: bool, mode: u32, flight: bool) -> Option<u32> {
    if !builtin_compute {
        return None;
    }
    if slang_forward::vulkan_compute_stage(mode, flight, blackwell_vulkan) || (mode == 14 && boundary_compute) {
        let back = match mode {
            slang_forward::SURFACE_STAGE | slang_forward::PHOTON_SURFACE_STAGE | slang_forward::PHOTON_GATHER_STAGE | 9 | 11 => layout::COMPUTE_SURFACE_BACK,
            19 | layout::MARKER_WALK_EXIT_PHOTON_GATHER => layout::COMPUTE_WALK_EXIT_BACK,
            10 => layout::COMPUTE_REGION_PREFIX_BACK,
            14 => layout::COMPUTE_BOUNDARY_BACK,
            // Stage 28 reuses QUEUE_OPAQUE_ENDPOINT (mutually exclusive with stage 27: solids > 1 vs 0).
            slang_forward::BOUNDARY_CONTACT_STAGE => layout::COMPUTE_OPAQUE_ENDPOINT_BACK,
            15 => layout::COMPUTE_COMMIT_BACK,
            16 => layout::COMPUTE_ATTENUATE_BACK,
            4 => layout::COMPUTE_MISS_BACK,
            5 => layout::COMPUTE_FINISH_BACK,
            _ => unreachable!("missing compute grid slot for Vulkan compute path stage {mode}"),
        };
        return Some(back);
    }
    None
}

impl Trace {
    /// Indirect compute dispatch back-offset (from `round_words`) for Vulkan
    /// compute path stages.
    #[cfg(any(target_os="linux",target_os="windows"))]
    fn compute_dispatch_back(&self, mode: u32, flight: bool) -> Option<u32> {
        vulkan_compute_dispatch_back(
            self.builtin_compute,
            self.boundary_compute,
            self.blackwell_vulkan,
            mode,
            flight,
        )
    }

    fn validate_interface_record(&self) -> Result<()> {
        // The interface record has two exclusive owners: boundary queues keep a
        // segment pair there, and installs without them lend its first planes to
        // lamp replay (install.rs admits replay only then).
        const _: () = assert!(REG_PATH_LAMP_REPLAY_PLANES <= REG_PATH_INTERFACE_WORDS);
        anyhow::ensure!(!(self.shared_lamp_hits && (self.queues.solid || self.queues.camera_boundary)),
            "lamp replay and boundary queues both claim the path interface record");
        Ok(())
    }
}

pub(crate) struct Pipeline {
    volume_bounces: u32,
    trace: Trace,
    provisional_real: Option<crate::pipelines::Drawn<ProvisionalTraceSlot>>,
    adaptive: bool,
    random_walk: bool,
    media: Option<u32>,
}
impl Pipeline {
    pub(crate) fn has_callable_bank(&self) -> bool {
        self.trace.bank.is_some()
    }

    /// Snapshot which path stage programs (`0..64`) have their specialized
    /// executable ready. Stages whose bit is clear keep their fallback for the
    /// whole frame or sample batch so swaps never split a tile or wavefront.
    pub(crate) fn ready_stage_mask(&self) -> u64 {
        let mut mask = !0u64;
        if !self.trace.executable.ready() || self.trace.base_range.as_ref().is_some_and(|(_, base)| !base.ready()) {
            mask &= !1u64;
        }
        for &(mode, ref stage) in &self.trace.stages {
            if !stage.ready() {
                mask &= !(1u64 << (mode % 64));
            }
        }
        mask
    }

    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    pub(crate) fn replace_surface(&self, r: &Renderer, old: &std::sync::Arc<vork_slang::Program>,
        new: std::sync::Arc<vork_slang::Program>) -> Result<Option<SourceUpdate>> {
        let trace = &self.trace;
        let Some(bank) = &trace.bank else { return Ok(None) };
        let mut programs = bank.programs.clone();
        let Some(slots) = programs.replace_surface(old, new) else { return Ok(None) };
        // A changed writer set can require a different replay stage and callable mask.
        if bank.scene.aov_count != 0 && programs.writes_aovs() != trace.writes_aovs { return Ok(None); }
        let mut scene = bank.scene.clone();
        scene.installed_inputs = crate::programs::session_inputs::current();
        scene.revision_files = vork_slang::RevisionFiles::current();
        // Recompile only the changed callable unit(s) once from the retained surface bank.
        let mut surface_bank = bank.surface_bank.clone();
        if !surface_bank.is_empty() {
            let updated = scene.path_stage_code(r, &programs, slang_forward::AUTHORED_SURFACE_STAGE,
                false, Some((&surface_bank, &slots)))?;
            for &slot in &slots {
                if let Some(dst) = surface_bank.get_mut(slot) && let Some(src) = updated.get(slot) {
                    *dst = src.clone();
                }
            }
        }
        let mut codes: Vec<(u32, u32, Vec<StageCode>)> = Vec::with_capacity(bank.code.len());
        let mut executables = Vec::new();
        for (mode, shader_mode, prior) in &bank.code {
            let native_closest = cfg!(target_os="macos") && *mode == CLOSEST_STAGE && scene.native_triangle_closest;
            let native_shadow = *mode == crate::slang_forward::SHADOW_STAGE && (scene.native_triangle_shadow || scene.split_shadow);
            let callable_free_traversal = native_shadow
                || (matches!(*mode, CLOSEST_STAGE | crate::slang_forward::SHADOW_STAGE) && !native_closest && prior.len() == 1);
            if callable_free_traversal {
                codes.push((*mode, *shader_mode, prior.clone()));
                continue;
            }
            if native_closest {
                if scene.closest_filter_programs.contains(&(slots[0] as u32)) {
                    let code = scene.path_stage_code(r, &programs, *shader_mode, false, None)?;
                    let specialize = bank.policy.specialize_in_background(&scene, *shader_mode);
                    #[cfg(target_os="macos")]
                    let executable = metal::pipeline(r, &bank.layout, &scene, *shader_mode, &code, bank.material_capacity, specialize)?;
                    #[cfg(not(target_os="macos"))]
                    let executable = vulkan_stage(r, &scene, &programs, &bank.layout, bank.key, *mode, *shader_mode, &code, false, specialize)?.0;
                    executables.push((*mode, executable));
                    codes.push((*mode, *shader_mode, code));
                } else {
                    codes.push((*mode, *shader_mode, prior.clone()));
                }
                continue;
            }
            // Skip stages that do not link any of the edited callable slots.
            let active_callables = scene.stage_active_callables(*shader_mode);
            let touched = slots.iter().any(|&slot| {
                prior.get(slot).is_some_and(|unit| !unit.is_unused())
                    && active_callables.is_none_or(|active| active.contains(&(slot as u32)))
            });
            if !touched {
                codes.push((*mode, *shader_mode, prior.clone()));
                continue;
            }
            let mut code = prior.clone();
            for &slot in &slots {
                if let Some(dst) = code.get_mut(slot) && !dst.is_unused() {
                    *dst = surface_bank[slot].clone();
                }
            }
            let specialize = bank.policy.specialize_in_background(&scene, *shader_mode);
            #[cfg(target_os="macos")]
            let executable = {
                let active = metal_active_code(&scene, *shader_mode, &code);
                metal::pipeline(r, &bank.layout, &scene, *shader_mode, active, bank.material_capacity, specialize)?
            };
            #[cfg(not(target_os="macos"))]
            let executable = vulkan_stage(r, &scene, &programs, &bank.layout, bank.key, *mode, *shader_mode, &code,
                PathStage::of(*mode).flight.uses(trace.queues.propagation), specialize)?.0;
            executables.push((*mode, executable));
            codes.push((*mode, *shader_mode, code));
        }
        Ok(Some(SourceUpdate { executables, programs, surface_bank, code: codes }))
    }

    pub(crate) fn replace_medium(&self, r: &Renderer, mut medium: crate::medium::Native) -> Result<Option<Trace>> {
        let Some(bank) = &self.trace.bank else { return Ok(None) };
        let Some(old) = &bank.scene.medium else { return Ok(None) };
        if medium.scattering_free != old.scattering_free || medium.emission_free != old.emission_free
            || medium.time_dependent != old.time_dependent || medium.tracking != old.tracking
            || medium.homogeneous != old.homogeneous || medium.sampled_error.is_some() {
            return Ok(None);
        }
        medium.repeated_homogeneous_binding = old.repeated_homogeneous_binding;
        medium.convex = old.convex;
        medium.work_limit = old.work_limit;
        medium.mesh_sources = old.mesh_sources;
        medium.local_lights = old.local_lights;
        medium.punctual_lights = old.punctual_lights;
        let mut scene = bank.scene.clone();
        scene.medium = Some(std::sync::Arc::new(medium));
        scene.installed_inputs = crate::programs::session_inputs::current();
        scene.revision_files = vork_slang::RevisionFiles::current();
        let options = crate::InstallOptions { variants: bank.policy.variants.clone(), previous_resources: Some(Default::default()), ..Default::default() };
        install_trace(r, &scene, &bank.programs, &options, self.trace.queues)
            .map(|installed| installed.map(|installed| installed.trace))
    }

    pub(crate) fn publish_medium(&mut self, trace: Trace) {
        self.trace = trace;
    }

    pub(crate) fn publish_surface(&mut self, update: SourceUpdate) {
        let trace = &mut self.trace;
        let bank = trace.bank.as_mut().unwrap();
        trace.writes_aovs = update.programs.writes_aovs();
        trace.lit_lobes = update.programs.lit_receiver_lobes();
        bank.programs = update.programs;
        bank.surface_bank = update.surface_bank;
        bank.code = update.code;
        for (mode, executable) in update.executables {
            if mode == 0 {trace.executable = executable;} else {trace.stages.iter_mut().find(|(id,_)| *id == mode).unwrap().1 = executable;}
        }
    }

    pub(crate) fn adaptive(&self)->bool {self.adaptive}
    fn variants(&self) -> impl Iterator<Item = &crate::graph::TraceVariant> {
        std::iter::once(&self.trace.executable)
            .chain(self.trace.base_range.iter().map(|(_, stage)| stage))
            .chain(self.trace.stages.iter().map(|(_, stage)| stage))
    }
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn published_distinct_surface(&self) -> bool {
        let surface = self.trace.stages.iter()
            .find(|(mode, _)| *mode == crate::slang_forward::AUTHORED_SURFACE_STAGE)
            .map_or(&self.trace.executable, |(_, stage)| stage);
        !std::sync::Arc::ptr_eq(surface.current(false), surface.current(true))
    }
    pub(crate) fn submitted(&self) {
        if let Some((_, stage)) = self.trace.stages.iter()
            .find(|(mode, _)| *mode == crate::slang_forward::AUTHORED_SURFACE_STAGE)
        {
            stage.submitted();
        }
        for stage in self.variants() { stage.submitted(); }
    }
    /// One-shot trigger that starts any still-pending `after_first_submit` path
    /// stage workers as soon as the first GPU command buffer hits the queue.
    /// Returns `None` without allocating once every stage has been submitted.
    pub(crate) fn submit_trigger(&self) -> Option<Box<dyn FnOnce() + Send>> {
        let mut pending = Vec::new();
        if let Some((_, stage)) = self.trace.stages.iter()
            .find(|(mode, _)| *mode == crate::slang_forward::AUTHORED_SURFACE_STAGE)
            && stage.pending_after_submit()
        {
            pending.push(stage.clone());
        }
        for stage in self.variants() {
            if stage.pending_after_submit() {
                pending.push(stage.clone());
            }
        }
        (!pending.is_empty()).then(|| {
            Box::new(move || {
                for stage in pending {
                    stage.submitted();
                }
            }) as Box<dyn FnOnce() + Send>
        })
    }
    pub(crate) fn pending_shaders(&self) -> usize {
        usize::from(self.provisional_real.as_ref().is_some_and(|d| d.pending()))
    }
    pub(crate) fn check_deferred_shaders(&self) -> Result<()> {
        if let Some(job) = &self.trace.deferred_output {
            job.check()?;
        }
        if let Some(pending) = &self.provisional_real {
            pending.check()?;
        }
        for stage in self.variants() {
            stage.check()?;
        }
        Ok(())
    }
    pub(crate) fn promote_provisional(&mut self) -> bool {
        let Some(pending) = &self.provisional_real else { return false; };
        let Some(slot) = pending.try_current(true) else { return false; };
        let Some(mut real) = slot.lock().unwrap().take() else {
            self.provisional_real = None;
            return false;
        };
        real.interiors = self.trace.interiors;
        self.trace = real;
        self.provisional_real = None;
        true
    }
    pub(crate) fn variants_ready(&self) -> bool {
        self.provisional_real.is_none()
            && self.variants().all(|stage| stage.ready())
    }
    pub(crate) fn deferred_variants(&self) -> usize {
        usize::from(self.provisional_real.is_some())
            + self.variants().filter(|stage| stage.deferred()).count()
    }
    pub(crate) fn new(r: &Renderer, installed: InstalledTrace, adaptive: bool, random_walk: bool,
        media: Option<u32>, volume_bounces: u32, options: &crate::InstallOptions) -> Self {
        #[cfg(any(test, feature = "test-support"))]
        let adaptive = adaptive && r.reference_transport_bounces.is_none();
        #[cfg(any(test, feature = "test-support"))]
        let volume_bounces = if options.test_participating_media {options.test_volume_bounces} else {volume_bounces};
        let _ = (r, options);
        Self {
            volume_bounces,
            trace: installed.trace,
            provisional_real: installed.provisional_real,
            adaptive,
            random_walk,
            media,
        }
    }
}

/// First opportunity to stop, if the exposure has samples left after its pilot.
/// Use the full exposure budget, including when a session renders it in windows.
pub(crate) fn adaptive_pilot(budget: usize) -> Option<usize> {
    let pilot = ((budget as f32).sqrt() as usize).max(16);
    (pilot < budget).then_some(pilot)
}

pub(crate) fn variance_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
    let compute = wgpu::ShaderStages::COMPUTE;
    [buffer_entry(0, compute, wgpu::BufferBindingType::Storage {read_only: false}),
     buffer_entry(1, compute, wgpu::BufferBindingType::Uniform)]
}

pub(crate) fn variance_pipeline(r: &Renderer) -> &wgpu::ComputePipeline {
    let label = Some("adaptive pilot variance");
    r.pipelines.path_variance.get_or_init(|| {
        let group = r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label, entries: &variance_entries(),
        });
        let layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label, bind_group_layouts: &[Some(&group)], immediate_size: 0,
        });
        let shader = &native::PATH_VARIANCE_REDUCE;
        r.compiler.compute_entry(&layout, &native::shader_module(&r.device, shader), shader.entry, "adaptive pilot variance")
    })
}

fn variance_dispatch(r: &Renderer, moments: &wgpu::Buffer, width: u32, height: u32, samples: u32, threshold: f32) -> crate::graph::AdaptiveCheckpoints {
    let label = Some("adaptive pilot variance");
    let pipeline = variance_pipeline(r);
    let dispatch = |checkpoint: u32| {
        let config = [width, height, samples, threshold.to_bits(), checkpoint, 0, 0, 0];
        let size = init(&r.device, "adaptive pilot configuration", bytemuck::cast_slice(&config), wgpu::BufferUsages::UNIFORM);
        let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label, layout: &pipeline.get_bind_group_layout(0),
            entries: &[entry(0, moments.as_entire_binding()), entry(1, size.as_entire_binding())],
        });
        crate::graph::Dispatch::new(pipeline, bind, [width.div_ceil(8), height.div_ceil(8), 1])
    };
    let first = adaptive_pilot(samples as usize).expect("active adaptive budget") as u32;
    let reductions = std::iter::successors(Some(first), |n| n.checked_mul(2))
        .take_while(|&n| n < samples).map(dispatch).collect();
    crate::graph::AdaptiveCheckpoints { support: dispatch(0), reductions }
}

pub(crate) fn catcher_scratch_stride(
    has_catchers: bool,
    light_group_count: u32,
    lighting: bool,
    variance: bool,
    extra_guides: bool,
    surface_vectors: u32,
) -> u32 {
    (if has_catchers { 3 } else { 0 })
        + light_group_count
        + (if lighting { 13 } else { 0 })
        + (if variance { 2 } else { 0 })
        + (if extra_guides { 4 } else { 0 }) + surface_vectors
}

/// Resolution-, sample-, and spectrum-aware photon emission target: 128K at
/// non-spectral previews or low-sample (< 32 spp) looks, 256K for dispersive
/// spectral looks below the HD quality tier so 4-wavelength bundles retain
/// dense spatial coverage, and `PHOTON_IDS` (512K) at >= 2M pixels and
/// >= 32 samples (e.g. 1080p+ quality renders). Never depends on cold vs
/// warm refill capacity, keeping progressive maps invariant.
fn photon_target_count(pixel_count: u64, samples: u32, spectral: bool) -> u32 {
    use vork_slang::registry::PHOTON_IDS;
    if pixel_count >= 2_000_000 && samples >= 32 {
        PHOTON_IDS
    } else if spectral {
        262_144u32.min(PHOTON_IDS)
    } else {
        131_072u32.min(PHOTON_IDS)
    }
}

/// Photon map suffix words in the shared blocker binding for `slots` admitted
/// paths, capped at `target_photons` (at most `PHOTON_IDS`). Shared identically
/// by both admission capacity searches and buffer allocation.
pub(crate) fn photon_map_words(light_capacity: usize, target_photons: u32, slots: u32) -> u64 {
    use vork_slang::registry::{
        PHOTON_BUCKETS, PHOTON_CASTER_TABLE_WORDS, PHOTON_IDS, PHOTON_META_WORDS,
        PHOTON_RECORD_WORDS,
    };
    let records = slots.min(target_photons).min(PHOTON_IDS);
    light_capacity as u64
        + 1
        + u64::from(
            PHOTON_CASTER_TABLE_WORDS
                + PHOTON_META_WORDS
                + PHOTON_BUCKETS / 32
                + 2 * PHOTON_BUCKETS,
        )
        + u64::from(records) * u64::from(PHOTON_RECORD_WORDS)
}

/// Largest live slot count `<= limit` whose working set, blocker+photon suffix,
/// and optional surface-transfer buffer fit within the planning and storage budgets.
fn admit_path_slots(
    limit: u32,
    working_set: &pool::StateLayout,
    plan_budget: u64,
    blocker_words: u64,
    storage: u64,
    transfer_words: u64,
    needs_transfer: bool,
    photon_words: impl Fn(u32) -> u64,
) -> u32 {
    pool::capacity_while(limit, |slots| {
        let photons = photon_words(slots);
        working_set.output_start(slots) + photons <= plan_budget
            && 1 + blocker_words * u64::from(slots) + photons <= storage / 4
            && (!needs_transfer || u64::from(slots) <= storage / (transfer_words * 4))
    })
}

fn reserve_photons(reference: u32, minimum_capacity: impl FnOnce() -> u32) -> anyhow::Result<u32> {
    if reference > 0 { return Ok(reference); }
    anyhow::ensure!(minimum_capacity() > 0, "GPU scratch budget cannot fit one photon slot and map");
    Ok(1)
}

/// Allocation uses the union of view dependencies. Recording narrows it to
/// the current view. Only material AOVs and Cryptomatte require camera replay.
#[derive(Clone, Copy, Default)]
pub(crate) struct FirstOutputs {
    pub(crate) guides: bool,
    pub(crate) authored: bool,
    pub(crate) crypto: bool,
}

impl FirstOutputs {
    pub(crate) fn surface_guides(deps: crate::compositor::Dependencies) -> bool {
        deps.extra_guides || deps.mist || deps.world_normal || deps.uv
            || deps.ao || deps.lobe_colors || deps.position
    }

    pub(crate) fn replay(self) -> bool {
        self.authored || self.crypto
    }

    fn requested(self) -> bool {
        self.guides || self.replay()
    }

    pub(crate) fn stage(self, inline: bool, spectral: bool, catcher: bool) -> bool {
        self.replay() || (self.guides && (!inline || spectral || catcher))
    }
}

fn photon_stage_first_outputs(
    first_outputs: bool,
    light_pass: bool,
    direct_packed_guides: bool,
) -> bool {
    first_outputs && !(light_pass && direct_packed_guides)
}

/// Keep the historic full-frame admission rules for sample and photon identity.
/// Only direct film can recycle rows during transport. Deferred publication
/// needs every row until the graph has consumed the last sample.
struct FilmPlan {
    batch: u32,
    resident: u64,
    words: u64,
}

fn plan_film(pixels: u64, limit: u32, cap: u64, direct: bool, packed: bool,
             channels: u32, guides: u32, deferred_words: u64, inline_guides: bool) -> FilmPlan {
    let legacy_row = if !direct { 0 } else if packed { 8 } else { 4 };
    // Previously inline guides used the persistent buffer. Reserve their
    // ordered rows from the slot budget without changing the light interval.
    let admission = deferred_words - if !direct && inline_guides { u64::from(guides) } else { 0 };
    let batch = if pixels == 0 { 1 } else {
        stream_batch_limit(pixels, admission, cap, legacy_row).min(limit).max(1)
    };
    if batch == 1 {
        return FilmPlan { batch, resident: pixels, words: 0 };
    }
    let row = if direct {
        u64::from(channels) * 12 + u64::from(guides) * u64::from(batch) + 4 * u64::from(packed)
    } else {
        deferred_words * u64::from(batch)
    };
    let resident = if direct { pixels.min(cap / row) } else { pixels };
    FilmPlan { batch, resident, words: resident * row }
}

fn stream_batch_limit(
    pixel_count: u64,
    output_words: u64,
    output_cap: u64,
    direct_pixel_words: u64,
) -> u32 {
    if direct_pixel_words > 0 {
        if direct_pixel_words * pixel_count <= output_cap {
            (u64::from(u32::MAX) / pixel_count).min(64) as u32
        } else {
            1
        }
    } else if output_words > 0 {
        (output_cap / pixel_count / output_words).min(u64::from(u32::MAX) / pixel_count) as u32
    } else {
        1
    }
}
pub(crate) fn record(
    s: &InstalledScene,
    r: &Renderer,
    uniform: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    light_tree: &wgpu::Buffer,
    cluster_config: &wgpu::Buffer,
    cluster_lights: &wgpu::Buffer,
    objects: &wgpu::Buffer,
    rays: Option<&crate::rt::FrameRays>,
    path_material: &crate::materials::FrameMaterials,
    target: &wgpu::TextureView,
    aovs: &wgpu::Buffer,
    controls: &crate::view::Targets,
    catcher: &wgpu::Buffer,
    pixels: &wgpu::Buffer,
    plane_layout: crate::ring::OutputPlaneLayout,
    invalid_bitmap_word: u32,
    recorder: &mut crate::graph::Recorder,
    view: &crate::views::ViewDesc,
    outputs: crate::compositor::Dependencies,
    position_only: bool,
) -> Result<()> {
    if !s.graph.runs(crate::graph::Pass::Path) {return Ok(());}
    let guides=controls.denoising_guides.as_ref().filter(|_| !position_only);
    let render=match &view.kind {crate::views::ViewKind::Image {render,..}=>&render.settings,_=>&s.render};
    let quality = if let Some(path) = render.settings.integrator.path() {
        &path.quality
    } else {
        return Ok(());
    };
    let d = &r.device;
    let rays = rays.context("path integrator requires the installed frame TLAS")?;
    let table = &s
        .rays
        .as_ref()
        .context("path integrator requires hit attributes")?
        .alpha;
    let retained = s.path.as_ref().context("path pipeline installed")?;
    let samples = match &view.kind {
        crate::views::ViewKind::Image { render, .. } => render.exposure_samples,
        _ => crate::plan::sampling_counts(render, true).0,
    };
    let adaptive = !position_only && retained.adaptive && adaptive_pilot(samples as usize).is_some();
    let random_walk = retained.random_walk && retained.trace.queues.walk;
    let flags = (u32::from(quality.animated_seed) * layout::ANIMATED_SEED) | (u32::from(quality.specular_antialiasing) * layout::SPECULAR_AA);
    let rays_table = s.rays.as_ref().context("path ray table")?;
    let capture = view.passes == crate::views::PassSet::Image;
    let light_group_count = if outputs.light_groups { view.light_groups.names.len() as u32 } else { 0 };
    let light_group_table_base = if light_group_count > 0 { view.light_groups.table_base } else { 0 };
    let catcher_base = plane_layout.catcher_base;
    let light_group_base = plane_layout.light_group_base.unwrap_or(0);
    let crypto_sample = if !capture && outputs.crypto { plane_layout.crypto_sample_base.unwrap_or(0) } else { 0 };
    let pass_lighting = !capture && outputs.lighting_layers && plane_layout.lighting_base.is_some();
    let pass_variance = !capture && outputs.variance && plane_layout.variance_base.is_some();
    let pass_denoise_guides = !capture && outputs.denoise_guides && plane_layout.denoise_guides_base.is_some();
    let pass_extra_guides = !capture && outputs.extra_guides && plane_layout.extra_guides_base.is_some();
    let normal_base = plane_layout.world_normal_base.filter(|_| outputs.world_normal && !capture);
    let position_base = plane_layout.position_base.filter(|_| outputs.position && !capture);
    let uv_base = plane_layout.uv_base.filter(|_| outputs.uv && !capture);
    let lobe_colors_base = plane_layout.lobe_colors_base.filter(|_| outputs.lobe_colors && !capture);
    let material_index_base = plane_layout.material_index_base.filter(|_| outputs.material_index && !capture);
    let ao_base = plane_layout.ao_base.filter(|_| outputs.ao && !capture);
    let mist_base = plane_layout.mist_base.filter(|_| outputs.mist && !capture);
    let mist = &s.render.mist;
    let mist_flags = if mist_base.is_some() {
        use vork_scene::v2::MistFalloff;
        layout::PASS_MIST | match mist.falloff {
            MistFalloff::Quadratic => layout::MIST_QUADRATIC,
            MistFalloff::Linear => 0,
            MistFalloff::InverseQuadratic => layout::MIST_INVERSE_QUADRATIC,
        }
    } else { 0 };
    let surface_rows = u32::from(mist_base.is_some()) + u32::from(normal_base.is_some()) + u32::from(uv_base.is_some()) + u32::from(ao_base.is_some()) + 3 * u32::from(lobe_colors_base.is_some());
    let surface_base = normal_base.or(uv_base).or(lobe_colors_base).or(ao_base).or(mist_base).or(position_base).or(material_index_base).unwrap_or(0);
    ensure!(surface_base <= u32::from(u16::MAX), "surface pass plane offset exceeds uniform packing");
    let pass_flags = (surface_base << 16) | mist_flags
        | u32::from(normal_base.is_some()) * layout::PASS_WORLD_NORMAL
        | u32::from(lobe_colors_base.is_some()) * layout::PASS_LOBE_COLORS
        | u32::from(material_index_base.is_some()) * layout::PASS_MATERIAL_INDEX
        | u32::from(ao_base.is_some()) * layout::PASS_AO
        | u32::from(uv_base.is_some()) * layout::PASS_UV
        | u32::from(position_base.is_some()) * layout::PASS_POSITION
        | u32::from(pass_lighting) * layout::PASS_LIGHTING
        | u32::from(pass_variance) * layout::PASS_VARIANCE
        | u32::from(pass_denoise_guides) * layout::PASS_DENOISE_GUIDES
        | u32::from(pass_extra_guides) * layout::PASS_EXTRA_GUIDES;
    let scratch_stride = catcher_scratch_stride(
        s.has_catchers,
        light_group_count,
        pass_lighting,
        pass_variance,
        pass_extra_guides,
        surface_rows,
    );
    let lighting_base = plane_layout.lighting_base.unwrap_or(0);
    let variance_base = plane_layout.variance_base.unwrap_or(0);
    let denoise_guides_base = plane_layout.denoise_guides_base.unwrap_or(0);
    let extra_guides_base = plane_layout.extra_guides_base.unwrap_or(0);
    ensure!(
        variance_base <= u32::from(u16::MAX)
            && denoise_guides_base <= u32::from(u16::MAX)
            && extra_guides_base <= u32::from(u16::MAX)
            && scratch_stride <= u32::from(u16::MAX),
        "path pass plane layout exceeds 16-bit uniform packing"
    );
    let mut params = PathUniform {
        // Propagation table offset and the camera-exterior proof.
        propagation: [s.propagation_base,0,0,0],
        pool: [1,1,0,1],
        tile: [0;4],
        queue_layout: [0;4],
        light_groups: [light_group_count, light_group_base, light_group_table_base, crypto_sample],
        path_passes: [
            pass_flags,
            lighting_base,
            variance_base | (denoise_guides_base << 16),
            extra_guides_base | (scratch_stride << 16),
        ],
        authored_flight: [s.propagation_base,retained.trace.propagation_slot,0,retained.trace.medium_leg_slot],
        surface_tables: [s.surface_tables_base, plane_layout.sample_count_base.filter(|_| outputs.sample_count && !capture).unwrap_or(0), mist.start.to_bits(), mist.depth.to_bits()],
        receiver: [0; 4],
        material_aovs: [0, u32::from(!retained.trace.writes_aovs), 0, 0],
        #[cfg(target_os="macos")]
        metal_dispatch: [0;4],
        interiors: [s.staged_interior_row(), 0, 0, 0],
        implicit: rays_table.implicit,
        bounces: [quality.bounces.total, quality.bounces.diffuse, quality.bounces.glossy, quality.bounces.transmission],
        limits: [retained.volume_bounces, rays_table.film_filter, quality.bounces.transparent,
            u32::from(quality.caustics.reflective && quality.bounces.glossy > 0) * layout::REFLECTIVE_CAUSTICS
                | u32::from(quality.caustics.refractive && quality.bounces.transmission > 0) * layout::REFRACTIVE_CAUSTICS],
        clamp: [quality.sample_clamp.direct.to_bits(), quality.sample_clamp.indirect.to_bits(), 0, 0],
        sampling: [1, s.render.settings.seed, flags | (u32::from(s.camera_exterior) * layout::CAMERA_EXTERIOR), 0],
        adaptive: [quality.adaptive.noise_threshold.to_bits(), s.rays.as_ref().context("path emitter topology")?.emitters,
            quality.light_sampling_threshold.to_bits(), u32::from(adaptive) * layout::ADAPTIVE | u32::from(random_walk) * layout::RANDOM_WALK],
        boundaries: [rays_table.boundaries, rays_table.subsurface, 0, rays_table.occupancy_solids],
        environment: [s.environment.distribution_size[0], s.environment.distribution_size[1], s.render.aovs.len() as u32,
            layout::GUIDE_PLANES * u32::from(guides.is_some())],
        matte: [if s.has_catchers {catcher_base} else {0},invalid_bitmap_word,
            if s.environment.primary.as_ref().is_some_and(|p|p.constant_camera.is_some()) {
                layout::CAMERA_ENVIRONMENT_CONSTANT
            } else {
                layout::CAMERA_ENVIRONMENT_LIGHTING
            },u32::from(s.shared_connection_visibility)],
    };
    // Previs keeps required ray camera visibility (IES, hair, custom cameras,
    // catchers and propagation) but spends no diffuse or glossy continuation.
    // Existing direct-light MIS handles a zero continuation budget.
    if render.settings.direct_only {
        params.bounces[1] = 0;
        params.bounces[2] = 0;
    }
    #[cfg(any(test, feature = "test-support"))]
    if let Some(limit)=r.reference_transport_bounces {
        ensure!(limit <= u32::from(u16::MAX), "reference transport depth exceeds 65535");
        params.bounces=[limit;4];
        params.limits[2]=limit;
        params.clamp[0]=0f32.to_bits();
        params.clamp[1]=0f32.to_bits();
    }
    #[cfg(any(test, feature = "test-support"))]
    if let Some(limit)=r.reference_transparent_bounces {
        ensure!(limit <= u32::from(u16::MAX), "reference transparent depth exceeds 65535");
        params.limits[2]=limit;
    }
    let [width,height] = [target.texture().width(),target.texture().height()];
    let moments = if adaptive {
        let bytes = u64::from(width) * u64::from(height) * constants::PATH_MOMENT_BYTES;
        ensure!(
            bytes <= d.limits().max_buffer_size
                && bytes <= u64::from(d.limits().max_storage_buffer_binding_size),
            crate::gpu_memory::device_limit("path adaptive moments", format_args!("{bytes} bytes"), format_args!("storage binding={} bytes, buffer={} bytes",d.limits().max_storage_buffer_binding_size,d.limits().max_buffer_size), "reduce resolution")
        );
        // Interleaved captures retain their own convergence
        // history, just as their resolve keeps a separate exposure sum.
        let owned;
        let label = if let crate::views::ViewKind::Image {name,..} = &view.kind {
            owned = format!("image {name}: path adaptive moments"); owned.as_str()
        } else { "path adaptive moments" };
        let usage = wgpu::BufferUsages::STORAGE;
        #[cfg(test)]
        let usage = usage | wgpu::BufferUsages::COPY_SRC;
        Some(s.transients.buffer(d,label,bytes,usage))
    } else {
        None
    };
    // Per-sample camera environments live in the output texture; only a
    // proven-constant one has storage of its own (its one installed value).
    let environment_constant=s.environment.primary.as_ref().and_then(|p|p.constant_camera.clone())
        .unwrap_or_else(||s.transients.buffer(d,"unused path environment constant",16,wgpu::BufferUsages::STORAGE));
    let trace=&retained.trace;
    let camera_environment_slot=trace.camera_environment_slot;
    if camera_environment_slot.is_some() { params.matte[2]=layout::CAMERA_ENVIRONMENT_SAMPLE; }
    if s.scene.propagation.is_some() && s.environment.primary.as_ref().is_some_and(|env|env.constant_camera.is_none()) {
        params.matte[2]=layout::CAMERA_ENVIRONMENT_PROPAGATED;
    }
    let medium=retained.media.is_some();
    let base_rare_planes = s.camera_programs.iter().map(|camera| {
        let spectral=u32::from(s.spectral || camera.spectral);
        let optics=if camera.sensor { layout::SENSOR_CAMERA_PLANES }
            else if !camera.standard_camera { layout::AUTHORED_CAMERA_PLANES } else { spectral };
        optics+7*spectral+3*u32::from(!camera.unit_weight)
    }).max().unwrap_or(8*u32::from(s.spectral));
    let physical_hair = trace.queues.physical_hair;
    {
        if !outputs.aovs { params.environment[2]=0; }
        // Path owns geometric controls directly (depth, IDs, normals, motion).
        // Resolve uses depth and object identity to distinguish a surface normal
        // or motion vector from background, even when only one channel is exported.
        let ids = outputs.ids || outputs.normals || outputs.motion;
        params.sampling[3] = u32::from(outputs.depth || ids) * layout::OUTPUT_DEPTH
            | u32::from(ids) * layout::OUTPUT_IDS
            | u32::from(outputs.normals) * layout::OUTPUT_NORMALS
            | u32::from(outputs.motion) * layout::OUTPUT_MOTION
            | u32::from(crate::catcher::has_mattes(&s.scene)) * layout::OUTPUT_HOLDOUT
            | u32::from(s.spectral) * layout::OUTPUT_SPECTRAL;
    }
    let catcher_film=s.has_catchers && !position_only;
    if catcher_film { params.sampling[3]|=layout::CATCHER_FILM; }
    let procedural_hits=trace.procedural_hits;
    if procedural_hits { params.sampling[3]|=layout::PROCEDURAL_HITS; }
    // Direct lamps store an unattenuated response per term. World taps carry
    // their own response in the connection and need only result rows.
    let (mut lamps, mut world, mut receiver_terms) = (0u32, 0u32, 0u32);
    if !trace.lit_lobes.is_empty() {
        let sky = s.environment.node.map(|i| &s.nodes[i]);
        let (color, intensity) = crate::environment_node::light_values(sky)?;
        let radiates = s.glossy_world_permitted && !s.environment.lighting_is_black
            && (sky.is_some_and(|n| n.dynamic) || intensity > 0. && color.iter().any(|&c| c > 0.));
        let sources = if trace.queues.lit_visibility { s.light_plan.capacity() as u64 } else { 0 };
        for draw in &s.draws {
            let bounds = &trace.lit_lobes[s.materials[draw.material].program as usize];
            if bounds.lobes == 0 || draw.instances.is_empty() { continue; }
            let direct = u32::try_from(sources * 2 * u64::from(bounds.lobes))?;
            let glossy = if radiates && s.environment.node.is_none_or(|i| {
                s.links.illuminates(i).all || draw.instances.clone().any(|obj|
                    s.links.illuminates_groups(i, s.objects[obj as usize].metadata[0]))
            }) {
                if s.environment.settings.has_radiance() { bounds.textured_world } else { bounds.constant_world }
            } else { 0 };
            lamps = lamps.max(direct);
            world = world.max(glossy);
            receiver_terms = receiver_terms.max(direct.checked_add(glossy).context("lit receiver connection storage exceeds address space")?);
        }
    }
    // Surface and receiver terms have disjoint lifetimes. The medium segment
    // survives both and reserves its own analytic pair at the end.
    let surface_terms = if params.implicit[3] != 0 || trace.queues.volume_emitters {
        REG_PATH_SURFACE_TERMS
    } else if trace.queues.mesh_sources {
        REG_PATH_FIELD_BASE
    } else {
        REG_PATH_MESH_BASE
    };
    let scratch_terms = (REG_PATH_MEDIUM_PHASE_TERM + 1) * u32::from(medium);
    let receiver_capacity =
        receiver_terms.max(surface_terms).max(scratch_terms) + u32::from(ao_base.is_some()) + REG_PATH_ANALYTIC_TERMS * u32::from(trace.segment_light_terms);
    // Every lit receiver stores its point and lighting for the hook resolve;
    // visibility adds one contribution per connection term.
    let open_lighting_planes = if trace.queues.lit_receivers {
        params.receiver = [lamps, world, REG_PATH_ANALYTIC_TERMS * u32::from(trace.segment_light_terms), 0];
        trace.lit_receiver_words.checked_add(lamps.checked_mul(3).context("lit contribution storage exceeds address space")?)
            .context("lit receiver storage exceeds address space")?
    } else { 0 };
    // Each slot reserves this many result terms, interleaved in groups of 32 slots.
    params.propagation[3]=receiver_capacity;
    let output_flags=params.sampling[3];
    let first = FirstOutputs {
        authored: params.environment[2] != 0 && trace.writes_aovs,
        crypto: crypto_sample != 0,
        guides: guides.is_some() || output_flags & layout::OUTPUT_HOLDOUT != 0
            || (!capture && FirstOutputs::surface_guides(outputs)),
    };
    let first_outputs = first.requested();
    let inline_first_guides = crate::slang_forward::PathTarget::new(r).inline_first_guides();
    let spectral_active = s.spectral || s.camera_programs.iter().any(|c| c.spectral);
    let needs_first_outputs_stage = first.stage(inline_first_guides, spectral_active, catcher_film);
    // A requested channel without a writer is zero for the whole view. Clear
    // its resolved buffer once, without allocating film terms or queuing replay.
    let clear_unwritten = params.environment[2] != 0 && !first.authored;
    if clear_unwritten { params.environment[2] = 0; }
    params.sampling[2] |= u32::from(first_outputs) * layout::FIRST_OUTPUTS;
    // No boundary producer can create optical state in an install without solids.
    let tracks_optics = trace.queues.tracks_optics();
    let walk_records = trace.queues.walk || trace.queues.thickness;
    let sampled_sources = trace.queues.deferred_mesh_sources;
    params.sampling[2] |= u32::from(tracks_optics) * layout::TRACK_OPTICS
        | u32::from(tracks_optics && s.shadow_skip_solids) * layout::SHADOW_SKIP_SOLIDS
        | u32::from(walk_records) * layout::WALK_RECORDS
        | u32::from(sampled_sources) * layout::SAMPLED_SOURCES
        | u32::from(trace.shared_lamp_hits) * layout::LAMP_REPLAY
        | u32::from(trace.pane_connection) * layout::PANE_RECORDS
        | u32::from(trace.thin_sheet_connection) * layout::THIN_SHEET_RECORDS;
    let ray_planes = if s.scene.propagation.is_some() {
        u64::from(if medium { layout::MEDIUM_FLIGHT_PLANES } else { layout::FLIGHT_PLANES })
    } else {
        u64::from(trace.pane_connection) * u64::from(layout::PANE_WORDS)
            + u64::from(trace.thin_sheet_connection) * u64::from(layout::THIN_SHEET_WORDS)
    };
    // Event visibility is an install fact. In the staged route matte.w holds the round.
    let shared_events = s.shared_connection_visibility && s.scene.propagation.is_none() && !procedural_hits && !medium
        && (!trace.queues.fields && !trace.queues.authored_queries)
        && (params.path_passes[0] & layout::PASS_LIGHTING) == 0;
    params.sampling[2] |= u32::from(shared_events) * layout::SHARED_EVENTS;
    params.sampling[2] |= u32::from(trace.queues.shadow_shade) * layout::SHADE_BLOCKERS;
    // Each simultaneous connection owns its overflow membership words. Small
    // intervals keep their entire mask in raygen locals.
    let bounded_media = retained.media.unwrap_or(0);
    let membership_words = bounded_media.div_ceil(32);
    // Source evaluation caches RGB scattering and anisotropy for each carrier
    // beyond the one local component used by the staged medium shaders.
    let phase_planes = 4 * u64::from(bounded_media.saturating_sub(1));
    let overflow_planes = u64::from(membership_words.saturating_sub(1)) * u64::from(receiver_capacity)
        + 3 * u64::from(membership_words) + phase_planes;
    let base_optional_tail_planes = path_queue_tail::CATCHER_PLANES * u32::from(catcher_film)
        + path_queue_tail::MEDIUM_PLANES * u32::from(medium)
        + u32::from(s.has_interior_media);
    trace.validate_interface_record()?;
    let interface_record = if tracks_optics {
        u64::from(REG_PATH_INTERFACE_WORDS) + 2 * u64::from(s.has_interior_media)
    } else if trace.shared_lamp_hits {
        u64::from(REG_PATH_LAMP_REPLAY_PLANES)
    } else {
        0
    };
    let base_planes = {
        // Through FinishSlots, then each term's RGB result, connection record
        // and a queue index. Regional counters are sized in StateLayout.
        let path_and_terms = u64::from(layout::FIXED_PATH_PLANES)
            + u64::from(layout::RESULT_WORDS + layout::CONNECTION_WORDS + 1) * u64::from(receiver_capacity);
        // Interface/lamp-replay record, subsurface walk/slab record, and deferred sampled source.
        let side_records = interface_record
            + u64::from(layout::WALK_WORDS) * u64::from(walk_records)
            + u64::from(layout::SAMPLED_SOURCE_WORDS) * u64::from(sampled_sources);
        1 + ray_planes + path_and_terms + side_records + u64::from(layout::FIELD_HIT_WORDS) * u64::from(params.implicit[1] != 0)
            + u64::from(layout::FIELD_SOURCE_WORDS) * u64::from(params.implicit[3] != 0 || trace.queues.volume_emitters) + u64::from(layout::PROCEDURAL_PLANES) * u64::from(procedural_hits)
            + u64::from(layout::FIBRE_WORDS) * u64::from(physical_hair)
            + overflow_planes
    };

    // Each round owns its indirect arguments and regional scatter counter.
    let photon_caustics = !position_only && s.photon_caustics && trace.queues.photons;
    let bucket_count = if trace.queues.sort_surfaces { s.surface_bucket_count } else { 0 };
    let rounds=(params.bounces[0]+params.limits[2]+2) as usize;
    let scheduled_rounds = if trace.opaque_triangle_paths && !photon_caustics {
        // Without media or authored closures, a covered non-transmitting
        // triangle can continue only with a diffuse or glossy event. Allow
        // the final hit after the last permitted scatter.
        let mut depth = params.bounces[0];
        if !medium && s.first_program_material.is_none() {
            depth = depth.min(params.bounces[1].saturating_add(params.bounces[2]));
        }
        depth as usize + 1
    } else { rounds };
    let reflecting_lit=trace.reflecting_lit;
    let phases=if reflecting_lit {2u64} else {1};
    let round_words=u64::from(if medium { layout::MEDIUM_ROUND_WORDS } else { layout::BASE_ROUND_WORDS })
        + u64::from(layout::COMPUTE_ROUND_WORDS) * u64::from(trace.builtin_compute);
    let header_rounds = 2usize;
    let header_words = (2 * phases + 1) * round_words;
    let storage=d.limits().max_storage_buffer_binding_size.min(d.limits().max_buffer_size);
    // queue_connection and the shadow stages use blocker nodes for ordered
    // shadow hits, field hits, propagation and segments with a solid owner.
    let needs_blockers = trace.queues.shadow_shade || trace.queues.fields || trace.queues.propagation
        || trace.queues.solid || trace.queues.camera_boundary;
    let shadow_blocker_words = if needs_blockers { u64::from(layout::BLOCKER_WORDS) * u64::from(receiver_capacity) } else { 0 };
    // Camera boundary initialization precedes all light connections and can
    // reuse their blocker prefix. The photon map still has its own suffix.
    let initial_boundary = !s.camera_exterior;
    let camera_words = layout::CAMERA_CROSSING_WORDS * rays_table.occupancy_solid_count.min(REG_CAMERA_SOLID_BATCH)
        * u32::from(initial_boundary || photon_caustics);
    let blocker_words = shadow_blocker_words.max(u64::from(camera_words));
    let pixel_count = u64::from(width) * u64::from(height);
    let target_photons = photon_target_count(pixel_count, samples, s.dispersion_only || s.spectral);
    // Source prefix, fast-skip metadata header + L1 bucket occupancy bitmap, bucket heads,
    // per-bucket deposit counts and one linked record per emitted path share the blocker binding.
    let photon_words = |slots: u32| {
        if photon_caustics {
            photon_map_words(s.light_plan.capacity(), target_photons, slots)
        } else { 0 }
    };
    let direct_guides_eligible = guides.is_some() && !adaptive && !medium && params.light_groups[0] == 0;
    let direct_accumulate_eligible = !adaptive
        && !first.authored
        && !catcher_film
        && !medium
        && output_flags & layout::OUTPUT_CONTROLS_AND_HOLDOUT == 0
        && params.light_groups[0] == 0
        && params.light_groups[3] == 0
        && params.path_passes[0] == 0 && params.surface_tables[1] == 0
        && !reflecting_lit
        && s.scene.propagation.is_none()
        && s.render.motion_blur.as_ref().is_none_or(|shutter| shutter.shutter == 0.)
        && !s.animation.has_shutter_animation()
        && s.graph.views.image_renders().next().is_none()
        && !s.graph.runs(crate::graph::Pass::Controls)
        && !s.graph.runs(crate::graph::Pass::Depth)
        && std::env::var_os("VORK_STAGE_PROFILE").is_none();
    #[cfg(test)]
    let direct_accumulate_eligible = direct_accumulate_eligible && r.test_path_launches.as_ref().is_none_or(|t| t.lock().unwrap().capture_map);
    let transfer_words = (crate::programs::abi().closure_vec4s() as u64 + 2) * 4;
    let needs_transfer = trace.queues.authored_surface || reflecting_lit;
    let state_budget = (storage / 4).min(u64::from(u32::MAX));
    let bound = slot_bound(s, r, view).context("path pipeline installed")?;
    // The interior arena is sized from the view extent (interior_reservation).
    debug_assert!(view.extent == [width, height], "path target differs from its view extent");
    // A sixteenth of device memory lets inexpensive transport fill the GPU,
    // while expensive connection layouts admit proportionately fewer paths.
    let limit = bound.dispatch.min(trace.max_invocations / receiver_capacity);
    // Each live path owns one row of params.interiors[0] descriptors. The
    // pending camera coverage walk keeps an independent row while transport
    // is parked. Admit only the slots whose rows fit the bound buffer: wider
    // rows from collection admit fewer simultaneous paths.
    let limit = if params.interiors[0] > 0 {
        let copies = trace.queues.interior_copies(first_outputs);
        let bytes = path_material.spill_bytes();
        path_material.admit_interior_copies(copies);
        let row = u64::from(params.interiors[0]) * copies;
        let slots = crate::materials::boundary_arena::nodes(bytes) / row;
        let limits = d.limits();
        anyhow::ensure!(slots > 0, crate::gpu_memory::device_limit("one path's dielectric interiors",
            format_args!("{row} descriptors of {} bytes", crate::materials::boundary_arena::NODE_BYTES),
            format_args!("the {bytes}-byte interior arena (max_storage_buffer_binding_size={} bytes, max_buffer_size={} bytes)",
                limits.max_storage_buffer_binding_size, limits.max_buffer_size),
            "reduce overlapping glass geometry"));
        limit.min(slots.min(u64::from(u32::MAX)) as u32)
    } else { limit };
    let per_sample_outputs = params.light_groups[3] != 0
        || params.path_passes[0] & (layout::PASS_LIGHTING | layout::PASS_EXTRA_GUIDES) != 0;
    let plan_budget = r.planning_memory(r.device_memory) / 16 / 4;
    let output_cap = (plan_budget / 4).min(state_budget / 4).min(64 << 20);
    let batch_limit = bound.batch_for(pixel_count);
    let live_bound = bound.live(pixel_count).max(if photon_caustics { u64::from(target_photons) } else { 0 });
    struct BatchPlan {
        photon_slots: u32,
        interval: u32,
        env_guides: u32,
        rare_planes: u32,
        tail_planes: u32,
        batch_output_words: u64,
        window_pixels: u64,
        layout: pool::StateLayout,
        capacity: u32,
        needs_refill: bool,
        sample_batch: u32,
    }
    let plan_batch = |allow_direct: bool, packed_guides: bool, direct_env: bool| -> Result<BatchPlan> {
        let env_guides = layout::GUIDE_PLANES * u32::from(guides.is_some() && !packed_guides);
        let rare_planes = base_rare_planes + u32::from(surface_rows > 0 || position_base.is_some()) + 3 * u32::from(direct_env);
        let optional_tail_planes = path_queue_tail::FIRST_OUTPUT_PLANES * u32::from(first_outputs && !packed_guides)
            + base_optional_tail_planes
            + 2;
        let tail_planes = open_lighting_planes.checked_add(optional_tail_planes)
            .context("path queue tail exceeds address space")?;
        let planes = base_planes + u64::from(env_guides) + u64::from(rare_planes) + u64::from(tail_planes);
        let output_words = if allow_direct {
            0
        } else {
            4 * (1 + u64::from(params.environment[2])) + u64::from(adaptive)
                + u64::from(env_guides)
                + 3 * u64::from(params.light_groups[0])
                + u64::from(medium) + 4 * u64::from(surface_rows)
        };
        let layout = pool::StateLayout { planes, buckets: bucket_count, header_words };
        // Film rows are shared by the entire pool and charged separately.
        let working_set = pool::StateLayout {
            planes: planes + blocker_words + transfer_words * u64::from(needs_transfer),
            header_words: header_words + 1 + transfer_words * u64::from(!needs_transfer),
            buckets: bucket_count,
        };
        let aligned_cap = if position_only || per_sample_outputs { 1 } else if adaptive {
            adaptive_pilot(samples as usize).unwrap_or(1) as u32
        } else { samples.min(64) };
        let photon_cap = if photon_caustics && samples >= 32 { batch_limit } else { bound.batch };
        let alpha = render.settings.studio_clay.is_none() && render.background.transparent();
        let FilmPlan { batch: interval, mut resident, mut words } =
            plan_film(pixel_count, aligned_cap.min(photon_cap), output_cap, allow_direct,
                packed_guides, 3 + u32::from(alpha), env_guides, output_words, direct_guides_eligible);
        let total_batch_work = pixel_count.saturating_mul(u64::from(interval));
        let work_bound = total_batch_work.max(if photon_caustics { u64::from(target_photons) } else { 0 });
        // Never allocate more live slots than the batch (or photon pass) can occupy.
        let cap_bound = limit
            .min(live_bound.min(u64::from(u32::MAX)) as u32)
            .min(work_bound.min(u64::from(u32::MAX)) as u32);
        #[cfg(test)]
        let cap_bound = r.test_path_launches.as_ref().map_or(cap_bound, |test| {
            cap_bound.min(test.lock().unwrap().max_rays.max(1))
        });
        // Bound the state reused between medium integration and source sampling.
        // Shadow blockers and material transfers live in separate passes. Charge
        // them to device memory, but not to this pair's bandwidth budget.
        // Photon density depends on the original combined admission.
        const MEDIUM_POOL_WORDS: u64 = 24 << 20;
        let pool_limit = if medium && photon_caustics { MEDIUM_POOL_WORDS } else { u64::MAX };
        let cap_bound = if medium && !photon_caustics {
            // A source phase processes one analytic pair. Segment and
            // scattering phases run in sequence. Scattering also samples
            // the environment and any mesh and field emitters.
            let source_terms = REG_PATH_ANALYTIC_TERMS
                + 1 + u32::from(trace.queues.mesh_sources)
                + u32::from(params.implicit[3] != 0 || trace.queues.volume_emitters);
            let cold = u64::from(receiver_capacity - source_terms) * u64::from(layout::CONNECTION_WORDS + 1);
            let active = pool::StateLayout { planes: planes - cold, ..layout };
            // Locality can shrink a batch to one path, never raise a device limit.
            let local = active.capacity(cap_bound, MEDIUM_POOL_WORDS.max(active.output_start(1)));
            #[cfg(target_os="macos")]
            let cores = trace.metal_launch.shader_cores;
            #[cfg(not(target_os="macos"))]
            let cores = None;
            medium_slots(local, cap_bound, cores)
        } else { cap_bound };
        let admit = |set: &pool::StateLayout, film, target: u32| {
            let slots = admit_path_slots(cap_bound, set,
                plan_budget.saturating_sub(film).min(pool_limit), blocker_words, storage,
                transfer_words, needs_transfer, |n| photon_words(n.min(target)));
            layout.capacity(slots, state_budget.saturating_sub(film))
        };
        // Photon density is part of the estimator. Freeze it at the full-frame
        // admission point, including the original per-slot output allowance.
        let photon_slots = if photon_caustics {
            let allowance = output_words - if !allow_direct && direct_guides_eligible {
                u64::from(env_guides)
            } else { 0 };
            let reference = pool::StateLayout { planes: working_set.planes + allowance, ..working_set };
            let film = if interval == 1 { 0 } else if allow_direct {
                pixel_count * if packed_guides { 8 } else { 4 }
            } else { total_batch_work * allowance };
            reserve_photons(admit(&reference, film, target_photons).min(target_photons),
                || admit(&working_set, 0, 1))?
        } else { 0 };
        // Reserve the map and enough live slots to emit it before choosing
        // spatial windows or the number of resident deferred sample planes.
        let reserve = photon_slots.max(1);
        let available = plan_budget.saturating_sub(working_set.output_start(reserve) + photon_words(reserve))
            .min(state_budget.saturating_sub(layout.output_start(reserve)));
        #[cfg(test)]
        let available = if r.test_path_launches.as_ref().is_some_and(|t| t.lock().unwrap().split_film) {
            available.min(words / 2)
        } else { available };
        let mut sample_batch = interval;
        if words > available {
            if allow_direct {
                let stride = words / resident;
                resident = available / stride;
                words = resident * stride;
            } else {
                // Each subset must divide the interval so it cannot straddle
                // two light maps. Single samples publish without scratch.
                let plane = words / u64::from(interval);
                sample_batch = (2..interval).rev().find(|&n| interval % n == 0
                    && plane * u64::from(n) <= available).unwrap_or(1);
                words = if sample_batch == 1 { 0 } else { plane * u64::from(sample_batch) };
            }
        }
        let window_pixels = resident;
        let batch_output_words = words;
        anyhow::ensure!(pixel_count == 0 || window_pixels > 0, "path film cannot fit one pixel in the GPU scratch budget");
        let capacity = admit(&working_set, words, photon_slots);
        anyhow::ensure!(capacity > 0, "lit receiver connections exceed the GPU pool or dispatch limit");
        debug_assert!(capacity >= photon_slots);
        debug_assert!(u64::from(capacity) <= live_bound, "admission exceeds its slot bound");
        let needs_refill = window_pixels < pixel_count || total_batch_work > u64::from(capacity);
        Ok(BatchPlan {
            photon_slots, interval,
            env_guides,
            rare_planes,
            tail_planes,
            batch_output_words,
            window_pixels,
            layout,
            capacity,
            needs_refill,
            sample_batch,
        })
    };
    let packed_eligible = direct_accumulate_eligible
        && direct_guides_eligible
        && !needs_first_outputs_stage
        && 8 * pixel_count <= output_cap;
    let direct_env_eligible = direct_accumulate_eligible && camera_environment_slot.is_some();
    let mut plan = plan_batch(direct_accumulate_eligible, packed_eligible, direct_env_eligible)?;
    let mut direct_accumulate = direct_accumulate_eligible && plan.sample_batch > 1;
    let mut direct_packed_guides = packed_eligible && direct_accumulate;
    if !direct_accumulate && (packed_eligible || direct_env_eligible) {
        plan = plan_batch(false, false, false)?;
        direct_accumulate = false;
        direct_packed_guides = false;
    }
    params.environment[3] = plan.env_guides;
    let BatchPlan {
        photon_slots, interval,
        rare_planes,
        tail_planes,
        batch_output_words,
        window_pixels,
        layout,
        capacity,
        needs_refill,
        sample_batch,
        ..
    } = plan;
    // Zero-refill batches without adaptive skipping, containment, or media
    // launch a dense contiguous camera queue on round 0 (matte.w == 0).
    let dense_camera = !needs_refill && !adaptive && !initial_boundary && !medium && !trace.queues.volume_emitters;
    let mut stages = Vec::new();
    let queues = trace.queues;
    // Snapshot for the whole recording. Photon and walk-exit dispatches
    // continue to use the original, complete Surface queue.
    // Standalone renders reuse one recording across sample batches and frames.
    // Record both ranges up front. Until the next readiness snapshot sees Base,
    // its dispatch runs the general fallback on just the simple range. Retained
    // installs can record the split later and keep one launch for early previews.
    let base_range = trace.base_range.as_ref()
        .filter(|(_, stage)| trace.bank.is_none() || stage.ready());
    let push_eye_stage = |stages: &mut Vec<(usize, u32)>, round, mode| {
        if mode == slang_forward::SURFACE_STAGE && base_range.is_some() {
            stages.push((round, mode));
        }
        stages.push((round, mode));
    };
    let eye_round: Vec<u32> = stages::ROUND.into_iter()
        .filter(|&mode| !(mode == stages::FIRST_OUTPUTS_STAGE && !needs_first_outputs_stage) && queues.installs(mode, medium))
        .collect();
    stages.push((0, 6));
    stages.push((0, 1));
    let push_eye_round = |stages: &mut Vec<(usize, u32)>, round: usize| {
        if initial_boundary { stages.push((round, 13)); }
        for &mode in &eye_round {
            push_eye_stage(stages, round, mode);
        }
        if catcher_film { stages.push((round, 18)); }
        if reflecting_lit {
            for &mode in &eye_round {
                if PathStage::of(mode).lit_marker.is_some() { stages.push((round, 64 + mode)); }
            }
            if catcher_film { stages.push((round, 64 + 18)); }
        }
        stages.push((round, layout::MARKER_RESET_ROUND));
        if needs_refill { stages.push((round, layout::MARKER_REFILL_CAMERA)); }
    };
    let mut first_even_split = if dense_camera {
        let start = stages.len();
        push_eye_round(&mut stages, 0);
        Some((start, stages.len()))
    } else { None };
    let even_start = stages.len();
    push_eye_round(&mut stages, 0);
    let odd_start = stages.len();
    push_eye_round(&mut stages, 1);
    let mut stream_split = (even_start, odd_start, stages.len());
    let mut catcher_split = None;
    if catcher_film {
        let c_init = stages.len();
        stages.push((rounds, 6));
        stages.push((rounds, 31));
        let c_even = stages.len();
        let mut c_odd = c_even;
        for round in 0..2 {
            let step = rounds + round;
            if initial_boundary { stages.push((step, 13)); }
            for &mode in &eye_round {
                if mode == stages::FIRST_OUTPUTS_STAGE { continue; }
                push_eye_stage(&mut stages, step, mode);
            }
            stages.push((step, 18));
            if reflecting_lit {
                for &mode in &eye_round {
                    if PathStage::of(mode).lit_marker.is_some() { stages.push((step, 64 + mode)); }
                }
                stages.push((step, 64 + 18));
            }
            stages.push((step, layout::MARKER_RESET_ROUND));
            if round == 0 { c_odd = stages.len(); }
        }
        let c_resume = stages.len();
        if needs_refill {
            stages.push((1, layout::MARKER_RESET_ROUND));
            stages.push((1, layout::MARKER_REFILL_CAMERA));
        }
        catcher_split = Some((c_init, c_even, c_odd, c_resume, stages.len()));
    }
    let mut photon_split = None;
    if photon_caustics {
        let (mut light, split) = stages::stream_light_pass(&eye_round);
        light.push((0, layout::MARKER_FINALIZE_PHOTONS));
        let count = light.len();
        stages.splice(..0, light);
        photon_split = Some(split);
        if let Some((a, b)) = first_even_split {
            first_even_split = Some((a + count, b + count));
        }
        stream_split = (stream_split.0 + count, stream_split.1 + count, stream_split.2 + count);
        if let Some((a, b, c, d, e)) = catcher_split {
            catcher_split = Some((a + count, b + count, c + count, d + count, e + count));
        }
    }
    let photon_stages = photon_split.map_or(0, |(_, _, end)| end);
    let publish_start = stages.len();
    if sample_batch > 1 { stages.push((0,7)); }
    // The two launches share mode 0. Use the same word for the indirect
    // grid, shader bound and profiler, even when one range is empty.
    let surface_queue = |index: usize| {
        if base_range.is_none() || stages[index].1 != slang_forward::SURFACE_STAGE { return None; }
        Some(if stages[index - 1].1 == slang_forward::SURFACE_STAGE {
            layout::QUEUE_GENERAL_SURFACE
        } else {
            layout::QUEUE_BASE_SURFACE
        })
    };
    let alignment = d.limits().min_uniform_buffer_offset_alignment as usize;
    let settings_bytes = std::mem::size_of::<PathUniform>();
    let stride = settings_bytes.next_multiple_of(alignment);
    let recording_budget = r.planning_memory(r.device_memory) / 16;
    let header_offset = layout.header_offset(capacity);
    let output_start = header_offset + header_words;
    // The light reset clears the photon table and the eye reset links deposits.
    // Without surface sorting the headers alone would give both jobs just three
    // lanes. Give each photon slot a lane, retaining striding at device limits.
    let reset_width = layout.region_count(capacity).saturating_mul(bucket_count)
        .max(header_rounds as u32 * phases as u32 + 1)
        .max(if photon_caustics { photon_slots } else { 0 })
        .min(trace.max_invocations);
    #[cfg(target_os="macos")]
    let reset_width = {
        let width = reset_width.min(d.limits().max_compute_workgroups_per_dimension.saturating_mul(GROUP_WIDTH));
        params.metal_dispatch[1] = width;
        width
    };
    params.pool = [width * height, sample_batch, 0, (header_rounds as u64 * phases) as u32];
    // The device lock protects one submission sequence. Deferred film rows
    // can outlive it until publication. The blocker tail holds both the current
    // map and pilot feedback used by later intervals, even on the direct path.
    // Keep these bindings with the installation retained by the slot.
    // Surface transfers and dielectric spill are consumed before a wave drains.
    let stage_buffer = |label, bytes, usage, retained| {
        if s.nested_world || retained { s.transients.buffer(d, label, bytes, usage) }
        else { r.path_pool.buffer(d, label, bytes, usage) }
    };
    let state_words = output_start + batch_output_words;
    let map_words = photon_words(photon_slots);
    let blocker_total_words = 1 + blocker_words * u64::from(capacity) + map_words;
    {
        let header = header_offset as u32 - capacity * ray_planes as u32;
        if s.scene.propagation.is_some() {
            params.authored_flight[2] = header;
        } else if photon_caustics {
            // Native Metal does not expose StructuredBuffer.GetDimensions.
            params.authored_flight[2] = u32::try_from(blocker_total_words)?;
        }
        let overflow_start = header - u32::try_from(u64::from(capacity) * overflow_planes)?;
        params.queue_layout = [capacity * receiver_capacity, 0, overflow_start - capacity * tail_planes, overflow_start];
    }

    recording_fits(1, stages.len(), stride, recording_budget)?;
    let _ = uniform_page_tiles(stride as u64, stages.len() as u64, d.limits().max_buffer_size, SETTINGS_PAGE_BYTES)?;
    let mut uniforms = vec![0u8; stages.len() * stride];
    for (stage_index, &(raw_round, mode)) in stages.iter().enumerate() {
        let light_pass = stage_index < photon_stages;
        params.sampling[3] = output_flags | (camera_environment_slot.unwrap_or(0) << layout::CAMERA_ENVIRONMENT_SLOT_SHIFT)
            | u32::from(raw_round >= rounds) * layout::CATCHER_PASS;
        let round = (raw_round % rounds) % header_rounds;
        // matte.w == 0 marks the initial dense camera round (iter 0 of zero-refill);
        // subsequent ping-pong rounds set matte.w = 1 so closest_slot reads ClosestSlots.
        let is_first_dense_round = first_even_split.is_some_and(|(a, b)| stage_index >= a && stage_index < b);
        params.matte[3] = u32::from(!is_first_dense_round);
        let next_round = 1 - round;
        params.queue_layout[1] = (header_offset + round_words * (next_round as u64 * phases)) as u32;
        if mode == 6 {
            // Reset does not consume the next-round header offset. Supply the exact
            // requested extent even when the retained binding is larger.
            params.queue_layout[1] = u32::try_from(state_words)?;
            params.sampling[2] |= (rare_planes << layout::CAMERA_PLANES_SHIFT) | u32::from(physical_hair) * layout::PHYSICAL_HAIR
                | u32::from(trace.pane_connection) * layout::PANE_RECORDS
                | u32::from(trace.thin_sheet_connection) * layout::THIN_SHEET_RECORDS
                | u32::from(open_lighting_planes != 0) * layout::OPEN_LIGHTING;
        }
        params.propagation[1] = capacity;
        let stage = PathStage::of(mode % 64);
        params.propagation[2] = if mode >= 64 { stage.lit_marker.expect("scheduled in the reflecting-lit phase") } else { stage.marker };
        params.adaptive[3] = u32::from(adaptive && !light_pass) * layout::ADAPTIVE | u32::from(random_walk) * layout::RANDOM_WALK
            | u32::from(reflecting_lit) * layout::REFLECTING_LIT | u32::from(mode >= 64) * layout::LIT_PHASE
            | u32::from(trace.builtin_compute) * layout::BUILTIN_GRID
            | u32::from(needs_refill) * layout::STREAM_REFILL
            | u32::from(direct_accumulate && !light_pass) * layout::DIRECT_ACCUMULATE
            | u32::from(direct_packed_guides && !light_pass) * layout::DIRECT_GUIDES;
        params.propagation[0] = u32::from(light_pass || initial_boundary) * layout::CAMERA_CONTAINMENT
            | u32::from(medium) * layout::HAS_MEDIA | u32::from(trace.queues.volume_emitters) * layout::VOLUME_SOURCES;
        params.clamp[2] = (bucket_count as f32).to_bits();
        params.interiors[1] = if trace.queues.sort_surfaces { s.authored_surface_bucket_count } else { 0 };
        params.interiors[2] = photon_slots;
        params.interiors[3] = s.objects.len() as u32;
        params.pool[2] = output_start as u32;
        params.clamp[3] = (header_offset + round_words * (round as u64 * phases + u64::from(mode >= 64))) as u32;
        #[cfg(target_os="macos")]
        if let Some(word) = stage.queue_word() {
            params.metal_dispatch[0] = params.clamp[3] + surface_queue(stage_index).unwrap_or(word);
        } else if stage.launch == Launch::StreamRefill {
            params.metal_dispatch[0] = layout::STREAM_REFILL_DISPATCH;
        }
        #[cfg(target_os="macos")]
        {
            params.metal_dispatch[1] = if mode == layout::MARKER_RESET_ROUND { (phases * round_words) as u32 } else { reset_width };
            params.metal_dispatch[2] = if light_pass {
                width.max(64)
            } else if needs_refill && mode == layout::MARKER_ADMIT_CAMERA {
                1024u32.min(capacity)
            } else {
                width
            };
        }
        params.tile = [0, 0, 0, 1];
        if mode == 10 && !light_pass && let Some(([authored, constant], _)) = base_range {
            // Prefix only. Shading needs the original tile for pixel identity.
            params.tile = [*authored, *constant, 1, 1];
        }
        params.pool[0] = if light_pass { photon_slots } else { width * height };
        params.propagation[0] |= u32::from(stage.walk && rays.walk_tlas.is_some()) * layout::LOCAL_WALK_QUERY;
        params.boundaries[2] = 0;
        params.sampling[0] = interval;
        params.sampling[2] = (params.sampling[2] & !layout::PHOTON_CAUSTICS)
            | u32::from(photon_caustics) * layout::PHOTON_CAUSTICS;
        if photon_caustics {
            params.sampling[2] = (params.sampling[2] & !layout::CAMERA_EXTERIOR) | u32::from(!light_pass && s.camera_exterior) * layout::CAMERA_EXTERIOR;
            params.sampling[2] = (params.sampling[2] & !layout::PHOTON_PASS) | u32::from(light_pass) * layout::PHOTON_PASS;
            // Photon light passes clear DIRECT_ACCUMULATE and DIRECT_GUIDES. When
            // direct_packed_guides omitted FIRST_OUTPUT_PLANES from tail_planes,
            // also clear FIRST_OUTPUTS on light_pass so reset_all's tail_start
            // check matches host queue_layout.z instead of assuming FirstAccepted.
            params.sampling[2] = (params.sampling[2] & !layout::FIRST_OUTPUTS)
                | u32::from(photon_stage_first_outputs(first_outputs, light_pass, direct_packed_guides)) * layout::FIRST_OUTPUTS;
        }
        uniforms[stage_index * stride..stage_index * stride + std::mem::size_of::<PathUniform>()]
            .copy_from_slice(bytemuck::bytes_of(&params));
    }
    let pages = [init(d, "path settings", &uniforms, wgpu::BufferUsages::UNIFORM)];
    let mut entries = vec![
        entry(10, light_tree.as_entire_binding()),
        entry(0, uniform.as_entire_binding()),
        entry(1, objects.as_entire_binding()),
        entry(2, lights.as_entire_binding()),
        entry(
            3,
            wgpu::BindingResource::TextureView(&s.environment.specular),
        ),
        entry(4, wgpu::BindingResource::Sampler(&s.environment.sampler)),
        entry(
            5,
            wgpu::BindingResource::TextureView(&s.environment.diffuse),
        ),
        entry(7, cluster_config.as_entire_binding()),
        entry(8, cluster_lights.as_entire_binding()),
        entry(6, wgpu::BindingResource::TextureView(&s.environment.brdf)),
        entry(
            9,
            wgpu::BindingResource::TextureView(&s.scattering_fits),
        ),
        entry(15, light_tree.as_entire_binding()),
        entry(11, rays.tlas.as_binding()),
        entry(12, table.as_entire_binding()),
        entry(13, wgpu::BindingResource::Buffer(wgpu::BufferBinding {buffer: &pages[0], offset: 0,
            size: std::num::NonZeroU64::new(settings_bytes as u64)})),
        entry(14, wgpu::BindingResource::TextureView(target)),
        entry(27,s.environment.primary.as_ref().and_then(|p|p.image_data.as_ref()).unwrap_or(table).as_entire_binding()),
        entry(16, wgpu::BindingResource::TextureView(&s.environment.source)),
        entry(17, s.environment.distribution.as_ref().unwrap_or(table).as_entire_binding()),
        entry(18, rays.emitter_weights_binding(rays_table)?.as_entire_binding()),
    ];
    entries.push(entry(19, aovs.as_entire_binding()));
    let unused_guides = guides.is_none().then(|| s.transients.buffer(d,"unused path guides",32,wgpu::BufferUsages::STORAGE));
    entries.push(entry(20,guides.or(unused_guides.as_ref()).unwrap().as_entire_binding()));
    entries.extend([entry(21,wgpu::BindingResource::TextureView(&controls.post_depth)),entry(22,wgpu::BindingResource::TextureView(&controls.post_normals)),entry(23,wgpu::BindingResource::TextureView(&controls.post_ids)),entry(32,wgpu::BindingResource::TextureView(&controls.post_motion))]);
    entries.push(entry(24, catcher.as_entire_binding()));
    entries.push(entry(25, pixels.as_entire_binding()));
    entries.push(entry(26, environment_constant.as_entire_binding()));
    if let Some(moments) = &moments {
        entries.push(entry(28, moments.as_entire_binding()));
    }
    // Transport also writes the control targets here, so it runs in samples that
    // produce no colour. The camera environment pass runs in exactly the samples
    // transport does: transport reads what that pass left in the output.
    let targets = |dispatch: crate::graph::Dispatch| {
        if (params.sampling[3] & layout::OUTPUT_CONTROLS!=0) || rays_table.implicit[1]>0 || s.scene.propagation.is_some() || s.plan.effects.implicit {dispatch.all_targets()} else {dispatch}
    };
    let unused_moments=(!adaptive).then(||s.transients.buffer(d,"unused path moments",constants::PATH_MOMENT_BYTES,wgpu::BufferUsages::STORAGE));
    #[cfg(test)]
    let map_buffer;
    let (groups,address,state,header) = {
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let state=stage_buffer("queued path fields", 4 * state_words, usage,
            !direct_accumulate && sample_batch > 1);
        let usage = wgpu::BufferUsages::STORAGE;
        #[cfg(test)]
        let usage = usage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let blockers=stage_buffer("queued shadow blocker nodes",blocker_total_words * 4,usage,
            photon_caustics && samples > 1);
        #[cfg(test)]
        { map_buffer = blockers.clone(); }
        let slots=if needs_transfer {capacity} else {1};
        let lit_results=stage_buffer("path surface transfer",u64::from(slots)*transfer_words*4,wgpu::BufferUsages::STORAGE, false);
        entries.push(entry(TraceLayout::LIT_CLOSURES,lit_results.as_entire_binding()));
        entries.push(entry(TraceLayout::BLOCKERS,blockers.as_entire_binding()));
        entries.push(entry(TraceLayout::FILM,pixels.as_entire_binding()));
        if let Some(dummy)=&unused_moments {entries.push(entry(28,dummy.as_entire_binding()));}
        entries.iter_mut().find(|e|e.binding==25).unwrap().resource=state.as_entire_binding();
        #[cfg(any(target_os="linux",target_os="windows"))]
        let address=unsafe {
            type Vk=wgpu::hal::api::Vulkan;
            let device=d.as_hal::<Vk>().unwrap();
            let buffer=state.as_hal::<Vk>().unwrap();
            device.raw_device().get_buffer_device_address(&ash::vk::BufferDeviceAddressInfo::default().buffer(buffer.raw_buffer()))
        };
        #[cfg(not(any(target_os="linux",target_os="windows")))]
        let address=0u64;
        let groups:Vec<_>=pages.iter().map(|page| {
            entries.iter_mut().find(|e|e.binding==13).unwrap().resource=wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: page, offset: 0, size: std::num::NonZeroU64::new(settings_bytes as u64)});
            d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("path trace scene"),layout:&trace.globals,entries:&entries})
        }).collect();
        (groups,address,state,4*header_offset)
    };
    let material=path_material.trace_bind(d,&trace.material);
    let geometry=rays.hit_bindings();
    let hits=d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("path trace geometry"),layout:&trace.hits,
        entries:&[entry(0,wgpu::BindingResource::BufferArray(&geometry)),
                  entry(1,rays.walk_tlas.as_ref().map_or(&rays.tlas,|(local,_)|local).as_binding())]});
    #[cfg(target_os="macos")]
    let metal_args: Vec<_> = pages.iter().map(|page| trace.metal_launch.bind(d,&state,page)).collect();
    // Rounds and tiles reuse the same stage programs. Resolve each scheduled
    // mode once before recording dispatches.
    let mut executables = [None; 64];
    {
        for &(_, mode) in &stages {
            let mode = mode % 64;
            let executable = &mut executables[mode as usize];
            if executable.is_some() {
                continue;
            }
            let program = PathStage::of(mode).program();
            *executable = Some(if program == 0 {
                &trace.executable
            } else {
                trace.stages.iter().find(|(id, _)| *id == program).map(|(_, exe)| exe)
                    .with_context(|| format!("internal error: missing executable for path stage mode {mode} (program {program})"))?
            });
        }
    }
    let dispatches: Vec<_> = stages.iter().enumerate().map(|(stage_index, &(raw_round, mode))| {
        let round = (raw_round % rounds) % header_rounds;
        let phase = u64::from(mode >= 64);
        let mode = mode % 64;
        let argument_address = |offset: u64| {
            let size = state.size();
            assert!(offset + 12 <= size, "path launch dimensions exceed state binding");
            address + offset
        };
        let queue = surface_queue(stage_index);
        let exe = if queue == Some(layout::QUEUE_BASE_SURFACE) {
            &base_range.expect("split Surface pipeline").1
        } else {
            executables[mode as usize].expect("validated path stage")
        };
        let stage = PathStage::of(mode);
        let dims = {
            assert!(state_words <= state_budget && 4 * state_words <= state.size(),
                "path state columns, headers or sample outputs exceed binding");
            match stage.launch {
                Launch::Reset if mode == layout::MARKER_RESET_ROUND => [(phases * round_words) as u32, 1, 1],
                Launch::Reset => [reset_width, 1, 1],
                Launch::CatcherCamera if cfg!(target_os="macos") => [width, height, 1],
                Launch::Camera if stage_index < photon_stages => {
                    let pw = width.max(64);
                    [pw, photon_slots.div_ceil(pw).max(1), 1]
                }
                Launch::Camera if needs_refill => {
                    let init_x = 1024u32.min(capacity);
                    [init_x, capacity.div_ceil(init_x), 1]
                }
                Launch::Camera => [width, height, sample_batch],
                Launch::CatcherCamera => {
                    let args = argument_address(u64::from(layout::CATCHER_DISPATCH) * 4);
                    [args as u32, (args >> 32) as u32, 0]
                }
                Launch::Image => [width, (window_pixels as u32).div_ceil(width), 1],
                Launch::Queue(word) => {
                    let word = u64::from(queue.unwrap_or(word));
                    assert!(word + u64::from(layout::DISPATCH_WORDS) <= round_words);
                    let args = argument_address(header + ((round as u64 * phases + phase) * round_words + word) * 4);
                    [args as u32, (args >> 32) as u32, 0]
                }
                Launch::StreamRefill => {
                    let args = argument_address(u64::from(layout::STREAM_REFILL_DISPATCH) * 4);
                    [args as u32, (args >> 32) as u32, 0]
                }
            }
        };
        #[allow(unused_mut)]
        let mut dispatch = crate::graph::Dispatch::path_trace(exe.clone(), groups[0].clone(),
            material.clone(), hits.clone(), u32::try_from(stage_index * stride).expect("uniform offset"), dims);
        #[cfg(any(target_os="linux",target_os="windows"))]
        if let Some(back) = trace.compute_dispatch_back(mode, stage.flight.uses(trace.queues.propagation)) {
            use ash::vk::Handle;
            let buffer = unsafe { state.as_hal::<wgpu::hal::api::Vulkan>() }.unwrap();
            let handle = buffer.raw_buffer().as_raw();
            let word = round_words - u64::from(back);
            let offset = header + ((round as u64 * phases + phase) * round_words + word) * 4;
            let packed = [handle as u32, (handle >> 32) as u32,
                u32::try_from(offset).expect("path state binding limit")];
            dispatch.native_dispatch = Some(packed);
        }
        #[cfg(target_os="macos")]
        if stage.queue_word().is_some() || stage.launch == Launch::StreamRefill {
            dispatch.metal_args = Some(metal_args[0].clone());
        }
        let dispatch = dispatch.at_path_stage(round, mode, 0, stage_index == 0);
        if stage.controls { targets(dispatch) } else { dispatch }
    }).collect();
    let pilot_dispatch = |moments: &wgpu::Buffer| {
        variance_dispatch(r, moments, width, height, samples, quality.adaptive.noise_threshold)
    };
    {
        let film = direct_accumulate.then(|| {
            use wgpu::util::DeviceExt;
            let windows: Vec<[u32; 2]> = (0..pixel_count).step_by(window_pixels as usize)
                .map(|start| [start as u32, window_pixels as u32]).collect();
            crate::graph::FilmWindows {
                pixels: window_pixels,
                ranges: d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("path film windows"),
                    contents: bytemuck::cast_slice(&windows),
                    usage: wgpu::BufferUsages::COPY_SRC,
                }),
                offset: u64::from(layout::FILM_WINDOW) * 4,
                clear: (4 * output_start, 4 * batch_output_words),
                publish: dispatches[publish_start..].to_vec(),
            }
        });
        let clear = (direct_accumulate || clear_unwritten).then(|| crate::graph::FilmClear {
            guides: guides.filter(|_| direct_accumulate && !direct_packed_guides).cloned(),
            aovs: (clear_unwritten || first.authored).then(|| aovs.clone()),
        });
        let mut feedback = crate::graph::PathFeedback::new(
            d, Some(state), address, sample_batch as usize, view.path_probe.clone(),
        ).with_film(direct_accumulate, clear);
        feedback.position_only = position_only;
        let feedback = std::sync::Arc::new(feedback);
        let profile = std::env::var("VORK_STAGE_PROFILE").ok().and_then(|s| {
            if s == "queues" { Some(crate::graph::StreamStageProfile::Queues) }
            else { s.parse::<u32>().ok().map(crate::graph::StreamStageProfile::Mode) }
        });
        let (even_start, odd_start, odd_end) = stream_split;
        let init_end = first_even_split.map_or(even_start, |(start, _)| start);
        let photon = photon_split.map(|(p_even, p_odd, p_end)| crate::graph::PhotonWavefront {
            interval: interval as usize,
            init: dispatches[..p_even].to_vec(),
            even: dispatches[p_even..p_odd].to_vec(),
            odd: dispatches[p_odd..p_end].to_vec(),
            #[cfg(test)]
            map: (map_buffer, 4 * (blocker_total_words - map_words), 4 * map_words),
            finalize: dispatches[p_end].clone(),
        });
        let catcher = catcher_split.map(|(c_init, c_even, c_odd, c_resume, c_end)| crate::graph::CatcherWavefront {
            init: dispatches[c_init..c_even].to_vec(),
            even: dispatches[c_even..c_odd].to_vec(),
            odd: dispatches[c_odd..c_resume].to_vec(),
            resume: dispatches[c_resume..c_end].to_vec(),
            dispatch_offset: u64::from(layout::CATCHER_DISPATCH) * 4,
        });
        let eye_start = photon_stages + usize::from(photon.is_some());
        let init = dispatches[eye_start..init_end].to_vec();
        let first_even = first_even_split.map(|(a, b)| dispatches[a..b].to_vec());
        let even = dispatches[even_start..odd_start].to_vec();
        let odd = dispatches[odd_start..odd_end].to_vec();
        let stream = crate::graph::StreamWavefront {
            film,
            photon,
            catcher,
            first_even,
            even,
            odd,
            needs_refill,
            capacity,
            pixel_count,
            scheduled_rounds,
            adaptive_pilot: adaptive.then(|| adaptive_pilot(samples as usize).unwrap()),
            cursor_offset: u64::from(layout::STREAM_CURSOR) * 4,
            header_offsets: [
                header + u64::from(layout::QUEUE_CLOSEST) * 4,
                header + (phases * round_words + u64::from(layout::QUEUE_CLOSEST)) * 4,
            ],
            boundary_offsets: initial_boundary.then_some([
                header + u64::from(layout::QUEUE_CAMERA_BOUNDARY) * 4,
                header + (phases * round_words + u64::from(layout::QUEUE_CAMERA_BOUNDARY)) * 4,
            ]),
            profile,
        };
        let name = if position_only { "position visibility" } else { crate::constants::GPU_SPANS[32] };
        recorder.compute(crate::graph::Pass::Path, name, name, false, init);
        recorder.feedback_last(r, Some(feedback.clone()));
        recorder.stream_last(stream);
        if sample_batch > 1 && !direct_accumulate {
            let publish = dispatches[publish_start..].to_vec();
            let name = crate::constants::GPU_SPANS[75];
            recorder.compute(crate::graph::Pass::Path, name, name, false, publish);
            recorder.feedback_last(r, Some(feedback.clone()));
        }
        if adaptive {
            recorder.path_pilot(pilot_dispatch(moments.as_ref().unwrap()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn builtin_surface_with_an_installed_bank_keeps_other_stages_callables() -> anyhow::Result<()> {
        use crate::slang_forward::{AUTHORED_SURFACE_STAGE, PathTarget, SURFACE_STAGE};
        use serde_json::json;
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false })))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let mut surface_keys = Vec::new();
        // The triangle uses slot zero. Both bindings install a bank containing
        // the same authored program, including when only slot one names it.
        // Surface shading stays on the single fixed compute stage with zero
        // callables; authored evaluation lives in AUTHORED_SURFACE_STAGE.
        for (slots, authored_queue) in [(["white", "red"], false), (["red", "white"], true)] {
            let mut doc: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
                "version": 2,
                "geometry": {"tri": {"topology": "triangles", "attributes": {"POSITION": {
                    "type": "vec3", "data": [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]}}}},
                "programs": {"red": {"source": "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = float3(1.,0.,0.); c.geometry_opacity=1.; return c; }"}},
                "materials": {"white": {"program": "std/openpbr"}, "red": {"program": "red"}},
                "nodes": [{"type":"camera", "translation":[0,0,3]}, {"type":"light", "shape":"environment", "energy":1},
                    {"type":"mesh", "geometry":"tri", "materials":slots}]
            }))?;
            doc.render.settings = settings.clone();
            super::INSTALLED_STAGES.set(Some(Vec::new()));
            let result = renderer.install(doc, std::path::Path::new("."));
            let installed = super::INSTALLED_STAGES.take().unwrap();
            result?;
            assert!(!installed.is_empty());
            for (scene, programs, queues) in installed {
                assert!(programs.callable_count() > 0);
                // Even the reachable authored record is cached at ordinary
                // positions. Its callable handles hits outside the proof domain.
                assert!(scene.direct_surface_slots.is_empty());
                assert_eq!(queues.authored_surface, authored_queue);
                let surface = scene.path_stage_key_units(&target, &programs, SURFACE_STAGE, false)?;
                let caller = surface[0].as_ref().expect("fixed Surface stage");
                assert!(caller.builtin_compute, "SURFACE_STAGE stays on fixed compute");
                assert_eq!(surface.len(), 1, "SURFACE_STAGE has zero callables");
                surface_keys.push(caller.bytes.clone());
                let native_authored = scene.path_stage_key_units(&target, &programs, AUTHORED_SURFACE_STAGE, false)?;
                let native_caller = native_authored[0].as_ref().expect("native AuthoredSurface stage");
                assert!(!native_caller.builtin_compute);
                assert_eq!(native_authored.len() - 1, programs.callable_count() as usize);
                assert!(native_authored[1..].iter().all(Option::is_none));
            }
        }
        assert_eq!(surface_keys.len(), 2);
        assert_eq!(surface_keys[0], surface_keys[1],
            "Vulkan SURFACE_STAGE shares one fixed compute engine across built-in and authored scenes");
        assert!(std::fs::read_dir(store.path())?.next().is_none(),
            "key inspection must not compile into the test cache");
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn vulkan_setup_warms_one_surface_and_ships_both_specular_responses() -> anyhow::Result<()> {
        use crate::slang_forward::{AUTHORED_SURFACE_STAGE, PathTarget, SURFACE_STAGE};
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let programs = crate::programs::Programs::default();
        let common = super::setup_jobs(wgpu::Backend::Vulkan, &[], false)?;
        let all = super::setup_jobs(wgpu::Backend::Vulkan, &[], true)?;
        let key = |scene: &crate::slang_forward::SlangScene, flight|
            scene.path_stage_engine_key(&target, &programs, SURFACE_STAGE, flight)?
                .ok_or_else(|| anyhow::anyhow!("expected a fixed Surface"));
        let mut shipped = std::collections::HashSet::new();
        for (scene, mode, flight) in &all {
            if *mode == SURFACE_STAGE { shipped.insert(key(scene, *flight)?); }
        }
        let mut layouts = std::collections::BTreeSet::new();
        for (general, mode, flight) in &common {
            if *mode != SURFACE_STAGE { continue; }
            layouts.insert(general.surface_calls.unwrap_or(false));
            assert!(general.gltf_dielectric_specular);
            let mut ordinary = general.as_ref().clone();
            ordinary.gltf_dielectric_specular = false;
            let specialized = key(&ordinary, *flight)?;
            assert_ne!(key(general, *flight)?, specialized);
            assert!(shipped.contains(&specialized), "missing portable specialization: {specialized}");
        }
        assert_eq!(layouts, [false].into());
        assert!(common.iter().any(|(_, mode, flight)| *mode == AUTHORED_SURFACE_STAGE && !flight),
            "setup covers fixed AuthoredSurface callable caller");
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn reuse_warmed_surface_prefers_warmed_general_without_compiling_ordinary() {
        use super::{StageCode, reuse_warmed_surface};
        let ordinary = StageCode::new(vec![1], true);
        let general = StageCode::new(vec![2], true);

        // Ordinary missing from disk or driver cache, general warmed -> reuse general.
        let picked = reuse_warmed_surface(
            || None,
            || Some(general.clone()),
            |unit| unit.digest == general.digest,
        ).expect("warmed general surface");
        assert_eq!(picked.digest, general.digest);

        // Ordinary itself warmed -> keep ordinary without falling back to general.
        let picked = reuse_warmed_surface(
            || Some(ordinary.clone()),
            || Some(general.clone()),
            |unit| unit.digest == ordinary.digest || unit.digest == general.digest,
        ).expect("warmed ordinary surface");
        assert_eq!(picked.digest, ordinary.digest);

        // Neither known in driver cache -> return None so caller compiles ordinary.
        assert!(reuse_warmed_surface(
            || None,
            || Some(general.clone()),
            |_| false,
        ).is_none());
    }

    #[test]
    fn general_surface_candidates_and_boundary_compute_predicate() {
        use crate::slang_forward::{CLOSEST_STAGE, PHOTON_GATHER_STAGE, PHOTON_SURFACE_STAGE, SURFACE_STAGE, SlangScene};

        let mut boundary = SlangScene::queued_mesh();
        assert!(!super::is_boundary_compute_stage(&boundary, 14));
        boundary.boundary_compute = true;
        assert!(super::is_boundary_compute_stage(&boundary, 14));
        assert!(!super::is_boundary_compute_stage(&boundary, SURFACE_STAGE));
        assert!(!super::is_boundary_compute_stage(&boundary, CLOSEST_STAGE));

        #[cfg(any(target_os="linux",target_os="windows"))]
        {
            let mut env_only = SlangScene::queued_mesh();
            env_only.gltf_dielectric_specular = false;
            env_only.no_local_surface_sources = true;
            assert!(super::can_generalize_surface(&env_only, SURFACE_STAGE));
            let candidates = super::general_surface_candidates(&env_only, SURFACE_STAGE);
            assert_eq!(candidates.len(), 2);
            assert!(candidates[0].gltf_dielectric_specular && candidates[0].no_local_surface_sources);
            assert!(candidates[1].gltf_dielectric_specular && !candidates[1].no_local_surface_sources);

            let mut local_only = SlangScene::queued_mesh();
            local_only.gltf_dielectric_specular = false;
            local_only.no_local_surface_sources = false;
            assert!(super::can_generalize_surface(&local_only, SURFACE_STAGE));
            let candidates = super::general_surface_candidates(&local_only, SURFACE_STAGE);
            assert_eq!(candidates.len(), 1);
            assert!(candidates[0].gltf_dielectric_specular && !candidates[0].no_local_surface_sources);

            let mut gltf_env = SlangScene::queued_mesh();
            gltf_env.gltf_dielectric_specular = true;
            gltf_env.no_local_surface_sources = true;
            assert!(super::can_generalize_surface(&gltf_env, SURFACE_STAGE));
            let candidates = super::general_surface_candidates(&gltf_env, SURFACE_STAGE);
            assert_eq!(candidates.len(), 1);
            assert!(candidates[0].gltf_dielectric_specular && !candidates[0].no_local_surface_sources);

            let mut already_general = SlangScene::queued_mesh();
            already_general.gltf_dielectric_specular = true;
            already_general.no_local_surface_sources = false;
            assert!(!super::can_generalize_surface(&already_general, SURFACE_STAGE));
            assert!(!super::can_generalize_surface(&env_only, CLOSEST_STAGE));

            for photon_stage in [PHOTON_SURFACE_STAGE, PHOTON_GATHER_STAGE] {
                assert!(super::can_generalize_surface(&env_only, photon_stage));
                let candidates = super::general_surface_candidates(&env_only, photon_stage);
                assert_eq!(candidates.len(), 1);
                assert!(candidates[0].gltf_dielectric_specular);
                assert!(candidates[0].no_local_surface_sources);
                assert!(!super::can_generalize_surface(&gltf_env, photon_stage));
            }
        }
    }

    #[test]
    fn metal_filtered_closest_keeps_intersection_filter_unit() {
        use super::{StageCode, metal_active_code};
        use crate::slang_forward::{CLOSEST_STAGE, SlangScene};
        let code = [StageCode::new(vec![1], true), StageCode::new(vec![2], true)];

        // Built-in cutout: closest_filter_programs = {0}, closest_active_slots = Some({})
        let mut builtin_cutout = SlangScene::queued_mesh();
        builtin_cutout.native_triangle_closest = true;
        builtin_cutout.closest_filter_programs.insert(0);
        builtin_cutout.closest_active_slots = Some(Default::default());
        assert_eq!(metal_active_code(&builtin_cutout, CLOSEST_STAGE, &code).len(), 2,
            "filtered Metal closest must retain code[1] intersection filter even with empty callable slots");

        // Authored cutout: closest_filter_programs = {1}, coverage callable is at slot 2
        let mut authored_cutout = SlangScene::queued_mesh();
        authored_cutout.native_triangle_closest = true;
        authored_cutout.closest_filter_programs.insert(1);
        authored_cutout.closest_active_slots = Some([2].into());
        assert_eq!(metal_active_code(&authored_cutout, CLOSEST_STAGE, &code).len(), 2,
            "filtered Metal closest must retain code[1] intersection filter regardless of callable slot index");

        // Unfiltered Metal closest with empty active slots drops unused callable bank
        let mut unfiltered = SlangScene::queued_mesh();
        unfiltered.native_triangle_closest = false;
        unfiltered.closest_active_slots = Some(Default::default());
        assert_eq!(metal_active_code(&unfiltered, CLOSEST_STAGE, &code).len(), 1);
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn direct_compile_budget_charges_only_embedded_code() {
        use super::{StageCode, callable_bytes, direct_working_set};
        let caller = StageCode::new(vec![0; 1024], false);
        let cheap = StageCode::new(vec![0; 256], false);
        let expensive = StageCode::new(vec![0; 8 << 20], false);
        let mut code = vec![caller, expensive];
        code.extend(std::iter::repeat_n(cheap, 100));
        let cheap = direct_working_set(code[0].bytes.len(), callable_bytes(&code, 2..102));
        let expensive = direct_working_set(code[0].bytes.len(), callable_bytes(&code, [1].into_iter()));
        assert!(cheap < expensive);
    }

    #[test]
    #[ignore = "requires a ray-tracing device and pinned Slang"]
    fn one_shot_path_rejects_conflicting_interface_owners() -> anyhow::Result<()> {
        let renderer = crate::test_renderer()?;
        use serde_json::json;
        let lamp = |x: f32| json!({"type":"light", "shape":"rectangle", "size":1,
            "translation":[x,0,2], "target":[0,0,0], "energy":1});
        let scene = vork_scene::v2::from_test_value(json!({
            "version":2,
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[0,1,0]]}},
            "geometry":{"triangle":{"attributes":{"POSITION":"p"}}},
            "materials":{"mirror":{"inputs":{"base_metalness":1}}},
            "nodes":[{"type":"camera","translation":[0,0,3]},
                {"type":"mesh","geometry":"triangle","materials":["mirror"]}, lamp(-1.), lamp(1.)],
            "render":{"resolution":[8,8],"settings":{"integrator":"path","samples":1}}
        }))?;
        super::INSTALLED_STAGES.set(Some(Vec::new()));
        let installed_result = renderer.install(scene, std::path::Path::new("."));
        let stages = super::INSTALLED_STAGES.take().unwrap_or_default();
        let mut installed = installed_result?;
        let (admitted_scene, admitted_programs, admitted_queues) = stages
            .into_iter()
            .next()
            .expect("path install must record admitted stages");
        assert!(admitted_scene.shared_lamp_hits && !admitted_queues.solid && !admitted_queues.camera_boundary,
            "two-lamp specular scene without boundary queues must admit shared_lamp_hits");
        let trace = &mut installed.path.as_mut().expect("path pipeline").trace;
        assert!(trace.bank.is_none());
        let expected_replay = {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                let entries = super::TraceLayout::for_device(&renderer.device).map_err(anyhow::Error::msg)?;
                let resolved = super::resolve_trace_layout(
                    entries,
                    admitted_scene.textures,
                    admitted_scene.samplers,
                    (renderer.device.features(), unsafe { renderer.device.as_hal::<wgpu::hal::api::Vulkan>() }
                        .is_some_and(|hal| hal.variable_descriptor_count_enabled())),
                    |desc| Ok(super::variable_descriptor_support(&renderer.device, desc)),
                )?;
                let key = crate::path_trace::LayoutKey(resolved.identity());
                super::downgrade_unwarmed_lamp_replay(&renderer, &admitted_scene, &admitted_programs, key).is_none()
            }
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            {
                let _ = &admitted_programs;
                true
            }
        };
        assert_eq!(trace.shared_lamp_hits, expected_replay,
            "installed Trace::shared_lamp_hits must match the selected replay mode");
        trace.validate_interface_record()?;
        if !trace.shared_lamp_hits {
            // Plain-setup Vulkan reuses the warmed non-replay Surface, so lamp replay
            // does not claim the interface record and boundary queues do not conflict.
            for (solid, camera_boundary) in [(true, false), (false, true)] {
                trace.queues.solid = solid;
                trace.queues.camera_boundary = camera_boundary;
                trace.validate_interface_record()?;
            }
            trace.queues.solid = false;
            trace.queues.camera_boundary = false;
            trace.shared_lamp_hits = true;
            trace.validate_interface_record()?;
        }
        // Inject each conflicting boundary owner on a one-shot Trace claiming lamp replay.
        for (solid, camera_boundary) in [(true, false), (false, true)] {
            trace.queues.solid = solid;
            trace.queues.camera_boundary = camera_boundary;
            let error = trace.validate_interface_record().err()
                .expect("conflicting interface owners must stop the frame");
            assert!(format!("{error:#}").contains("both claim the path interface record"), "{error:#}");
        }
        Ok(())
    }

    #[test]
    fn subtree_mesh_instances_get_distinct_dielectric_solids() -> anyhow::Result<()> {
        use serde_json::json;
        let (positions, indices) = crate::modelling::box_columns([2.; 3]);
        let scene = vork_scene::v2::from_test_value(json!({
            "version":2,
            "buffers":{
                "p":{"type":"vec3","data":positions}, "i":{"type":"u32","data":indices},
                "outer":{"type":"vec3","data":[[0,0,0],[0,0,3]]},
                "inner":{"type":"vec3","data":[[0,0,0],[0,0,1]]}
            },
            "geometry":{"box":{"attributes":{"POSITION":"p"},"indices":"i","material_ranges":[
                {"start":0,"count":18,"material_index":0},{"start":18,"count":18,"material_index":1}
            ]}},
            "materials":{
                "glass":{"inputs":{"transmission_weight":1,"specular_ior":1.5}},
                "second":{"inputs":{"transmission_weight":1,"specular_ior":1.5}}
            },
            "nodes":[
                {"name":"group","instances":{"attributes":{"TRANSLATION":"outer"}},"children":[
                    {"name":"boxes","type":"mesh","geometry":"box","materials":["glass","second"],
                     "instances":{"attributes":{"TRANSLATION":"inner"}}}
                ]},
                {"name":"camera","type":"camera","translation":[0,0,8]}
            ],
            "render":{"camera":"camera","resolution":[16,16]}
        }))?;
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        let installed = renderer.install(scene, std::path::Path::new("."))?;
        let solids = super::solids(&installed.draws, &installed.roots, &installed.materials)?;
        assert_eq!(solids.count, 4);
        let mut by_depth = std::collections::BTreeMap::<u32, Vec<u32>>::new();
        for row in installed.draws.iter().flat_map(|draw| draw.instances.clone()) {
            let row = row as usize;
            let depth = installed.roots[row].local.w_axis.z as u32;
            by_depth.entry(depth).or_default().push(solids.boundaries[row]);
        }
        assert_eq!(by_depth.keys().copied().collect::<Vec<_>>(), [0, 1, 3, 4]);
        let mut distinct = std::collections::BTreeSet::new();
        for boundaries in by_depth.values() {
            assert_eq!(boundaries.as_slice(), [boundaries[0]; 2]);
            assert!(distinct.insert(boundaries[0]));
        }
        assert_eq!(distinct.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3]);
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn receipt_requires_exact_vulkan_query_and_resolved_layout() -> anyhow::Result<()> {
        use super::*;
        let mut receipt: PathCapabilities = serde_json::from_value(serde_json::json!({
            "limits": {
                "max_binding_array_elements_per_shader_stage": 65536,
                "max_binding_array_sampler_elements_per_shader_stage": 4096,
                "max_compute_workgroups_per_dimension": 65535,
                "descriptors": {"ordinary": vec![65536; 6], "ordinary_total": 65536,
                    "indexed": vec![65536; 6], "indexed_total": 65536}
            },
            "compute_width": 256,
            "features": wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY.bits(),
            "variable_descriptor_count": true, "descriptor_queries": {}, "layouts": []
        }))?;
        let entries = TraceLayout::from_limits(&receipt.limits).map_err(anyhow::Error::msg)?;
        let layout = resolve_trace_layout(entries, 0, 0, (wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY, true), |desc| {
            let words = wgpu::hal::vulkan::Device::variable_descriptor_query_inputs(true, desc);
            receipt.descriptor_queries.insert(blake3::hash(bytemuck::cast_slice(&words)).to_hex().to_string(), true);
            Ok(true)
        })?;
        let fallback = |installed_supported| -> anyhow::Result<_> {
            let entries = TraceLayout::from_limits(&receipt.limits).map_err(anyhow::Error::msg)?;
            let mut queries = 0;
            let result = resolve_trace_layout(entries, 0, 0,
                (wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY, true), |_| {
                    queries += 1;
                    Ok(queries == 2 && installed_supported)
                })?;
            assert_eq!(queries, 2);
            Ok(result.identity())
        };
        assert_ne!(fallback(false)?, fallback(true)?);
        receipt.layouts.insert(layout.identity().to_hex().to_string());
        assert_eq!(receipt.layout(0, 0, None)?.identity(), layout.identity());
        *receipt.descriptor_queries.values_mut().next().unwrap() = false;
        assert!(receipt.layout(0, 0, None).is_err());
        receipt.descriptor_queries.clear();
        assert!(receipt.layout(0, 0, None).err().unwrap().to_string().contains("current descriptor query"));
        Ok(())
    }

    #[test]
    fn direct_density_preserves_the_arrival_sensor_slot() {
        let mut units = (1..=5).map(|id| super::StageCode::new(vec![id], false)).collect::<Vec<_>>();
        units[4].unit = "path_camera_unit";
        super::retire_density_callables(&mut units, 1, 2);
        assert_eq!(units[0].bytes.as_ref(), &[1]);
        assert_eq!(units[1].bytes.as_ref(), &[2]);
        assert!(units[2].is_unused() && units[3].is_unused());
        assert_eq!(units[4].bytes.as_ref(), &[5]);
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn uniform_world_uses_the_prepared_density_caller() {
        let mut medium = crate::medium::Native {
            point_entries: vec!["density".into()],
            world_only: true,
            homogeneous: true,
            ..Default::default()
        };
        assert!(!super::needs_density_dispatch(&medium));
        medium.world_only = false;
        assert!(super::needs_density_dispatch(&medium));
        medium.world_only = true;
        medium.homogeneous = false;
        assert!(super::needs_density_dispatch(&medium));
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn warm_probe_reuses_callable_and_direct_density_links() -> anyhow::Result<()> {
        let mut r = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;
        r.adapter_info.backend = wgpu::Backend::Vulkan;
        r.adapter_info.vendor = crate::constants::NVIDIA_VENDOR_ID;
        r.adapter_info.driver = "NVIDIA".into();
        let fog = crate::medium::compiled(&r, r#"
            import vork;
            struct Inputs { float strength = 0.5; };
            MediumCoefficients medium(MediumContext c, Inputs i) {
                MediumCoefficients m = {};
                m.absorption = float3(.3,.45,.6);
                m.emission = i.strength * saturate(c.position.y);
                return m;
            }
        "#, std::path::Path::new("fog.slang"))?;
        let mut scene = crate::slang_forward::SlangScene::default();
        scene.medium = Some(std::sync::Arc::new(crate::medium::Native {
            point_entries: vec![format!("{}_coefficients", fog.native_point)],
            modules: vec![("medium_program_0".into(), fog.native.clone())],
            includes: fog.native_includes.clone(),
            ..Default::default()
        }));
        let abi = crate::programs::abi();
        let sensor = vork_slang::Compiler::discover().compile_camera(&abi, r#"
            import vork;
            struct Inputs {};
            CameraRay camera(CameraContext c, Inputs i) {
                CameraRay ray = {};
                ray.origin = c.origin;
                ray.direction = c.forward;
                ray.t_min = 0.001;
                ray.t_max = 100.0;
                ray.weight = float3(1.0);
                return ray;
            }
            float3 sensor(SensorContext c, Inputs i) { return float3(c.path_length); }
        "#, std::path::Path::new("sensor.slang"), "densityprobesensor")?;
        let mut camera = crate::camera_dispatch_native::generate(&abi, [(1, &sensor)]);
        camera.units.push(std::sync::Arc::new(camera.clone()));
        scene.camera = Some(std::sync::Arc::new(camera));

        use crate::slang_forward::{MEDIUM_CONNECTION_STAGE, MEDIUM_INTEGRATION_STAGE};
        let programs = crate::programs::Programs::default();
        let mut target = crate::slang_forward::PathTarget::new(&r);
        // The sensor caller exceeds the static site screen for V710 raygen qualification.
        target.check_spirv_shape = false;
        for mode in [MEDIUM_INTEGRATION_STAGE, MEDIUM_CONNECTION_STAGE] {
            std::sync::Arc::make_mut(scene.medium.as_mut().unwrap()).has_world = false;
            let units = scene.path_stage_units(&target, &programs, mode, false, None, false)?;
            let installed = scene.installed_stage_units(&target, &programs, mode, false)?;
            assert!(!units[1].is_unused());
            if mode == MEDIUM_INTEGRATION_STAGE {
                assert_eq!(units[2].unit, "path_camera_unit");
                assert!(!units[2].is_unused());
            }

            r.adapter_info.driver_info = "620.70.06".into();
            let callable = super::vulkan_link_units(&r.adapter_info, &target, &scene, &programs, mode, false, &units, false)?;
            assert!(callable.iter().map(|u| u.digest).eq(units.iter().map(|u| u.digest)));
            assert_eq!(super::specialization_bytes(&scene, &programs, mode, &callable), units[1].bytes.len());
            let warm = super::vulkan_link_units(&r.adapter_info, &target, &scene, &programs, mode, false, &installed, true)?;
            assert!(callable.iter().map(|u| u.digest).eq(warm.iter().map(|u| u.digest)));

            std::sync::Arc::make_mut(scene.medium.as_mut().unwrap()).has_world = true;
            // Constant coefficients use the prepared caller even with a world.
            std::sync::Arc::make_mut(scene.medium.as_mut().unwrap()).homogeneous = true;
            for installed_only in [false, true] {
                let linked = super::vulkan_link_units(&r.adapter_info, &target, &scene, &programs, mode, false, &units, installed_only)?;
                assert!(linked.iter().map(|u| u.digest).eq(callable.iter().map(|u| u.digest)));
            }
            r.adapter_info.driver_info = "595.91.07".into();
            assert!(super::use_direct_density(&r.adapter_info, &scene, mode));
            r.adapter_info.driver_info = "620.70.06".into();
            // A shared varying evaluator can bypass dispatch even on a driver
            // that supports the callable version.
            std::sync::Arc::make_mut(scene.medium.as_mut().unwrap()).homogeneous = false;
            let direct = super::vulkan_link_units(&r.adapter_info, &target, &scene, &programs, mode, false, &units, false)?;
            assert_ne!(direct[0].digest, callable[0].digest);
            assert_eq!(super::specialization_bytes(&scene, &programs, mode, &direct), 0);
            if mode == MEDIUM_INTEGRATION_STAGE {
                assert!(direct[1].is_unused());
                assert_eq!(direct[2].digest, units[2].digest);
            } else {
                assert_eq!(direct.len(), 1);
            }
            let warm = super::vulkan_link_units(&r.adapter_info, &target, &scene, &programs, mode, false, &installed, true)?;
            assert!(direct.iter().map(|u| u.digest).eq(warm.iter().map(|u| u.digest)));

            std::sync::Arc::make_mut(scene.medium.as_mut().unwrap()).has_world = false;
            r.adapter_info.driver_info = "595.91.07".into();
            let required = super::vulkan_link_units(&r.adapter_info, &target, &scene, &programs, mode, false, &installed, true)?;
            assert!(direct.iter().map(|u| u.digest).eq(required.iter().map(|u| u.digest)));
        }
        Ok(())
    }

    #[test]
    fn density_stage_workarounds_are_scoped_to_affected_nvidia_vulkan_drivers() {
        use crate::slang_forward;
        let adapter = |backend, vendor, driver: &str, driver_info: &str| wgpu::AdapterInfo {
            name: "test adapter".into(),
            vendor,
            device: 0,
            device_type: wgpu::DeviceType::DiscreteGpu,
            device_pci_bus_id: String::new(),
            driver: driver.into(),
            driver_info: driver_info.into(),
            backend,
            subgroup_min_size: 32,
            subgroup_max_size: 32,
            transient_saves_memory: false,
        };
        let nv = crate::constants::NVIDIA_VENDOR_ID;
        let affected = adapter(wgpu::Backend::Vulkan, nv, "NVIDIA", "595.91.07");
        assert!(super::requires_direct_density(&affected, 34));
        assert!(super::requires_direct_density(&affected, 32));
        for stage in [slang_forward::MEDIUM_LIGHT_SOURCES_STAGE, slang_forward::SHADOW_SHADING_STAGE] {
            assert!(!super::requires_direct_density(&affected, stage));
        }
        assert!(!super::requires_direct_density(&adapter(wgpu::Backend::Vulkan, nv, "NVIDIA", "620.70.06"), 34));
        assert!(!super::requires_direct_density(&adapter(wgpu::Backend::Vulkan, nv, "NVK", "595.91.07"), 34));
        assert!(super::nvidia_density_integrator_first(&affected));
        assert!(super::nvidia_density_integrator_first(&adapter(wgpu::Backend::Vulkan, nv, "NVIDIA", "620.70.06")));
        assert!(super::nvidia_density_integrator_first(&adapter(wgpu::Backend::Vulkan, nv, "NVIDIA", "620.0.0")));
        assert!(!super::nvidia_density_integrator_first(&adapter(wgpu::Backend::Vulkan, nv, "NVIDIA", "570.124.06")));
        assert!(!super::nvidia_density_integrator_first(&adapter(wgpu::Backend::Vulkan, nv, "NVIDIA", "625.10.00")));
        assert!(!super::nvidia_density_integrator_first(&adapter(wgpu::Backend::Vulkan, nv, "NVIDIA", "")));
        assert!(!super::nvidia_density_integrator_first(&adapter(wgpu::Backend::Vulkan, nv, "NVK", "620.70.06")));
        assert!(!super::nvidia_density_integrator_first(&adapter(wgpu::Backend::Vulkan, 0x1002, "radv", "Mesa 25.3.4")));
        assert!(!super::nvidia_density_integrator_first(&adapter(wgpu::Backend::Vulkan, 0x8086, "Intel open-source Mesa driver", "Mesa 25.2.0")));
        assert!(!super::nvidia_density_integrator_first(&adapter(wgpu::Backend::Metal, 0x106b, "", "")));
    }

    #[test]
    fn take_prerequisite_density_stage_extracts_stage_32_only_when_enabled() {
        for order in [[32, 34, 2], [2, 32, 34], [34, 2, 32]] {
            let mut stages = order.map(|mode| (mode, mode, false)).to_vec();
            assert_eq!(super::take_prerequisite_density_stage(&mut stages, false), None);
            assert_eq!(stages, order.map(|mode| (mode, mode, false)).to_vec());

            assert_eq!(super::take_prerequisite_density_stage(&mut stages, true), Some((32, 32, false)));
            let expected: Vec<_> = order.into_iter().filter(|&m| m != 32).map(|m| (m, m, false)).collect();
            assert_eq!(stages, expected);
        }
        let mut without = vec![(2, 2, false), (34, 34, false)];
        assert_eq!(super::take_prerequisite_density_stage(&mut without, true), None);
        assert_eq!(without, vec![(2, 2, false), (34, 34, false)]);
    }

    // The embedded registry in native.rs does not include these generated engines.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn installed_path_catalogue_loops_have_progress_on_every_back_edge() -> anyhow::Result<()> {
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        // The induction proof also covers stages above release admission's callable limit.
        let target = crate::slang_forward::PathTarget::for_loop_proof(&renderer);
        let programs = crate::programs::Programs::default();
        let jobs = super::setup_jobs(wgpu::Backend::Vulkan, &[], true)?;
        let results = crate::programs::parallel_map_with_limit(
            &jobs,
            crate::programs::preparation_workers(),
            |(scene, mode, flight)| {
                let label = format!("path stage {mode}, flight={flight}");
                let mut count = 0;
                let mut failures = Vec::new();
                match scene.path_stage_units(&target, &programs, *mode, *flight, None, false) {
                    Ok(units) => {
                        for unit in units {
                            match vork_slang::spirv::check_engine_loop_bounds(&unit.bytes) {
                                Ok(loops) => count += loops,
                                Err(error) => failures.push(format!(
                                    "{label}, module {}: {error}",
                                    unit.digest
                                )),
                            }
                        }
                    }
                    Err(error) => failures.push(format!("{label}: {error:#}")),
                }
                Ok((count, failures))
            },
        )?;
        let count: usize = results.iter().map(|(count, _)| count).sum();
        let failures: Vec<_> = results.into_iter().flat_map(|(_, failures)| failures).collect();
        anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
        assert!(count > 0, "the installed path catalogue did not contain any loops");
        eprintln!("Proved {count} loops across {} path catalogue jobs", jobs.len());
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn photon_stages_compile_and_have_bounded_loops() -> anyhow::Result<()> {
        let mut renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let target = crate::slang_forward::PathTarget::for_loop_proof(&renderer);
        let programs = crate::programs::Programs::default();
        let base = crate::slang_forward::SlangScene::queued_mesh();
        let mut total_loops = 0;
        for mode in [6, super::layout::MARKER_ADMIT_CAMERA, 5, crate::slang_forward::SURFACE_STAGE, crate::slang_forward::PHOTON_SURFACE_STAGE, crate::slang_forward::PHOTON_GATHER_STAGE] {
            let units = base.path_stage_units(&target, &programs, mode, false, None, false)?;
            for unit in units {
                total_loops += vork_slang::spirv::check_engine_loop_bounds(&unit.bytes)
                    .map_err(|e| anyhow::anyhow!("photon stage {mode} module {}: {e}", unit.digest))?;
            }
        }
        assert!(total_loops > 0, "photon stages must contain proved loops");
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn exhaustive_setup_prioritizes_long_stages_across_film_variants() -> anyhow::Result<()> {
        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            let jobs = super::setup_jobs(backend, &[], true)?;
            for no_film in [true, false] {
                assert!(jobs.iter().any(|(scene, mode, _)| {
                    *mode == crate::slang_forward::SURFACE_STAGE && scene.surface_response.no_film() == no_film
                }));
            }
            assert!(jobs.iter().map(|(_, mode, _)| super::warm_priority(*mode)).is_sorted());
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn pane_stages_are_reserved_for_exhaustive_warmup() -> anyhow::Result<()> {
        for exhaustive in [false, true] {
            let jobs = super::setup_jobs(wgpu::Backend::Vulkan, &[], exhaustive)?;
            let modes: std::collections::BTreeSet<_> = jobs.iter()
                .filter(|(scene, _, _)| scene.pane_connection)
                .map(|(_, mode, flight)| (*mode, *flight))
                .collect();
            let expected = if exhaustive { vec![(0, false), (9, false)] } else { vec![] };
            assert_eq!(modes.into_iter().collect::<Vec<_>>(), expected);
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn vulkan_plain_setup_defers_thin_film_to_demand_and_exhaustive() -> anyhow::Result<()> {
        use crate::slang_forward::SurfaceResponse;
        let has_full = |backend, exhaustive| -> anyhow::Result<bool> {
            Ok(super::setup_jobs(backend, &[], exhaustive)?
                .iter()
                .any(|(scene, _, _)| scene.surface_response == SurfaceResponse::Full))
        };
        assert!(!has_full(wgpu::Backend::Vulkan, false)?);
        assert!(has_full(wgpu::Backend::Vulkan, true)?);
        assert!(has_full(wgpu::Backend::Metal, false)?);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn setup_film_recipes_are_limited_to_film_evaluating_stages() -> anyhow::Result<()> {
        use crate::passes::path::stages::STAGES;
        use crate::slang_forward::{
            AUTHORED_SURFACE_STAGE, PHOTON_GATHER_STAGE, PHOTON_SURFACE_STAGE, PathTarget,
            SHADOW_SHADING_STAGE, SURFACE_STAGE, SurfaceResponse,
        };
        use std::collections::{BTreeMap, BTreeSet};

        let film_stages: BTreeSet<u32> = STAGES.iter().filter(|s| s.film).map(|s| s.mode).collect();
        assert_eq!(
            film_stages,
            BTreeSet::from([SURFACE_STAGE, SHADOW_SHADING_STAGE, PHOTON_SURFACE_STAGE, PHOTON_GATHER_STAGE]),
            "only inline BSDF / blocker stages should carry film variants"
        );
        assert!(!film_stages.contains(&AUTHORED_SURFACE_STAGE));

        let store = tempfile::tempdir()?;
        let empty = crate::programs::Programs::default();
        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            let target = PathTarget::for_keys(
                backend == wgpu::Backend::Metal,
                true,
                crate::disk_cache::Store::for_test(store.path().into()),
            );
            for exhaustive in [false, true] {
                let jobs = super::setup_jobs(backend, &[], exhaustive)?;
                let mut seen_keys = BTreeSet::new();
                let mut responses_by_stage: BTreeMap<u32, BTreeSet<bool>> = BTreeMap::new();
                for (scene, mode, flight) in &jobs {
                    if !exhaustive && backend == wgpu::Backend::Vulkan {
                        assert!(scene.surface_response != SurfaceResponse::Full);
                        assert_ne!(super::common_group(scene, *mode), 5);
                    }
                    let key = scene
                        .path_stage_engine_key(&target, &empty, *mode, *flight)?
                        .ok_or_else(|| anyhow::anyhow!("setup stage {mode} is not a fixed engine"))?;
                    assert!(
                        seen_keys.insert(key),
                        "{backend:?} exhaustive={exhaustive}: duplicate setup key for stage {mode} flight={flight}"
                    );
                    let has_no_film = scene.surface_response.no_film() && super::PathStage::of(*mode).film;
                    responses_by_stage.entry(*mode).or_default().insert(has_no_film);
                }
                for (mode, responses) in &responses_by_stage {
                    if responses.len() > 1 {
                        assert!(
                            film_stages.contains(mode),
                            "{backend:?} exhaustive={exhaustive}: non-film stage {mode} emitted both Full and NoFilm recipes"
                        );
                    }
                }
                assert_eq!(
                    responses_by_stage.get(&AUTHORED_SURFACE_STAGE).map(BTreeSet::len),
                    Some(1),
                    "{backend:?} exhaustive={exhaustive}: AUTHORED_SURFACE_STAGE must not duplicate film variants"
                );
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn setup_catalogues_cover_straight_base_lamp_variants() -> anyhow::Result<()> {
        use crate::slang_forward::SurfaceResponse;

        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            for exhaustive in [false, true] {
                let jobs = super::setup_jobs(backend, &[], exhaustive)?;
                for &gltf in if backend != wgpu::Backend::Vulkan { &[false][..] } else if exhaustive { &[false,true][..] } else { &[true][..] } {
                    let base: Vec<_> = jobs.iter().filter(|(s, _, _)| s.gltf_dielectric_specular == gltf)
                        .filter(|(scene, _, _)| scene.surface_response == SurfaceResponse::Base)
                        .collect();
                    let mut lamp_variants = Vec::new();
                    for (scene, mode, flight) in base {
                        assert_eq!(*mode, 0);
                        assert!(!flight && !scene.pane_connection && !scene.dispersion_only);
                        lamp_variants.push((scene.surface_calls.unwrap_or(false), scene.no_local_surface_sources, scene.shared_lamp_hits));
                    }
                    lamp_variants.sort_unstable();
                    // Flat or tree is a runtime choice. Exhaustive setup (and Metal)
                    // also warms lamp-hit replay and environment-only Surface recipes;
                    // plain Vulkan setup warms only the general lamp class and reuses it.
                    let mut expected = if backend == wgpu::Backend::Vulkan && !exhaustive {
                        vec![(false, false, false)]
                    } else {
                        vec![(false, false, false), (false, false, true), (false, true, false)]
                    };
                    if backend == wgpu::Backend::Metal {
                        expected.extend([(true, false, false), (true, false, true), (true, true, false)]);
                    }
                    assert_eq!(lamp_variants, expected, "{backend:?}, exhaustive={exhaustive}");
                    let surface_copies = if backend == wgpu::Backend::Metal { 2 } else { 1 };
                    for response in [SurfaceResponse::Full, SurfaceResponse::NoFilm] {
                        let count = jobs.iter().filter(|(s, _, _)| s.gltf_dielectric_specular == gltf).filter(|(s, mode, flight)| *mode == 0
                            && !flight && s.surface_response == response && s.path_field_sources
                            && !s.shared_lamp_hits).count();
                        assert_eq!(count, usize::from(exhaustive) * surface_copies);
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn common_vulkan_setup_defers_optional_medium_and_lit_recipes_to_exhaustive() -> anyhow::Result<()> {
        use crate::slang_forward::SURFACE_STAGE;
        let plain = super::setup_jobs(wgpu::Backend::Vulkan, &[], false)?;
        assert!(plain.iter().all(super::first_picture_job));
        assert!(plain.iter().filter(|(scene, mode, _)| *mode == SURFACE_STAGE && scene.medium.is_none()).count() == 2);
        assert!(plain.iter().any(|(scene, mode, _)| *mode == crate::slang_forward::PHOTON_SURFACE_STAGE && !scene.dispersion_only));
        assert!(plain.iter().any(|(scene, mode, _)| *mode == crate::slang_forward::PHOTON_GATHER_STAGE && !scene.dispersion_only));
        assert!(!plain.iter().any(|(scene, _, _)| scene.medium.is_some()));
        assert!(!plain.iter().any(|(_, mode, _)| super::MediumFirstOutputs::from_stage(*mode).is_some()));
        assert!(plain.iter().any(|(_, mode, _)| *mode == 17));
        assert!(plain.iter().any(|(scene, mode, _)| *mode == crate::slang_forward::SHADOW_STAGE && scene.split_shadow && scene.opaque_procedural_shadow));
        assert!(!plain.iter().any(|(_, mode, _)| matches!(*mode, 8 | 25 | 26 | 27 | 32 | 34 | 35 | 36 | 37 | 38 | 39 | 41 | 42 | 43 | 44 | 46)));
        // Exhaustive setup retains all medium, first-output, and optional stages.
        let all = super::setup_jobs(wgpu::Backend::Vulkan, &[], true)?;
        assert!(all.iter().any(|(scene, _, _)| scene.medium.as_ref().is_some_and(|m| m.spatial_majorants)));
        assert!(all.iter().any(|(_, mode, _)| super::MediumFirstOutputs::from_stage(*mode).is_some()));
        Ok(())
    }

    /// Path stages that installing small scenes of each kind asks for: plain
    /// triangles, curves, a world medium, glass implicit fields, thin film and
    /// glass dispersion. Installation runs on the no-op device and compiles nothing.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    fn representative_installed_stages(backend: wgpu::Backend)
        -> anyhow::Result<Vec<(&'static str, Vec<(crate::slang_forward::SlangScene, crate::programs::Programs, super::StageQueues)>)>> {
        use serde_json::json;
        let quad = json!({
            "p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]},
            "n":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1],[0,0,1]]},
            "i":{"type":"u32","data":[0,1,2,0,2,3]}});
        let scene = |extra_buffers: serde_json::Value, geometry: serde_json::Value, materials: serde_json::Value,
            nodes: serde_json::Value| {
            let mut buffers = quad.clone();
            buffers.as_object_mut().unwrap().extend(extra_buffers.as_object().unwrap().clone());
            let mut all_geometry = json!({"quad":{"attributes":{"POSITION":"p","NORMAL":"n"},"indices":"i"}});
            all_geometry.as_object_mut().unwrap().extend(geometry.as_object().unwrap().clone());
            let mut all_nodes = vec![
                json!({"type":"mesh","geometry":"quad","materials":["floor"],"translation":[0,0,-1],"scale":[4,4,1]}),
                json!({"type":"light","shape":"sun","energy":2}),
                json!({"type":"camera","name":"camera","translation":[0,0,6],"target":[0,0,0]})];
            all_nodes.extend(nodes.as_array().unwrap().iter().cloned());
            let mut all_materials = json!({"floor":{"inputs":{"base_color":[0.6,0.6,0.6]}}});
            all_materials.as_object_mut().unwrap().extend(materials.as_object().unwrap().clone());
            json!({"version":2, "buffers":buffers, "geometry":all_geometry, "materials":all_materials, "nodes":all_nodes,
                "render":{"camera":"camera","resolution":[16,16],"background":[0.1,0.1,0.1]}})
        };
        let mut field = Vec::new();
        for z in 0..8 { for y in 0..8 { for x in 0..8 {
            let p = [x, y, z].map(|v| 2. * v as f32 / 7. - 1.);
            field.push(p.iter().map(|v| v * v).sum::<f32>().sqrt() - 0.7);
        }}}
        let medium = "import vork;\nstruct Inputs {};\nMediumCoefficients medium(MediumContext ctx, Inputs inputs) {\
            MediumCoefficients m; m.absorption = float3(0.02); m.scattering = float3(0.05); m.emission = float3(0.); m.anisotropy = 0.; return m;}";
        let (positions, indices) = crate::modelling::box_columns([2.; 3]);
        let mut sensor_carrier = scene(
            json!({"positions":{"type":"vec3","data":positions},"indices":{"type":"u32","data":indices}}),
            json!({"carrier":{"attributes":{"POSITION":"positions"},"indices":"indices"}}),
            json!({"fog":{"program":{"source":medium.replace("float3(0.02)", "float3(200. * (1. + ctx.position.z))")}}}),
            json!([{"type":"mesh","geometry":"carrier","materials":["fog"]}]));
        sensor_carrier["nodes"][2]["material"] = json!({"program":{"source":"struct Inputs {};
            CameraRay camera(CameraContext c, Inputs i) { CameraRay r = {}; r.origin=c.origin;
                r.direction=c.forward; r.t_min=.001; r.t_max=100.; return r; }
            float3 sensor(SensorContext c, Inputs i) { return float3(c.path_length); }"}});
        let documents = [
            ("spatial sensor", sensor_carrier),
            ("plain triangles", scene(json!({}), json!({}), json!({}), json!([]))),
            ("multiple lamps", scene(json!({}), json!({}), json!({}),
                json!([{"type":"light","shape":"rectangle","energy":3,"translation":[0,0,2]}]))),
            ("curves", scene(
                json!({"cp":{"type":"vec3","data":[[0,-1,0],[0,1,0]]},"cw":{"type":"f32","data":[0.1,0.1]},"cn":{"type":"u32","data":[2]}}),
                json!({"strand":{"topology":"curves","widths":"cw","curve_vertex_counts":"cn","attributes":{"POSITION":"cp"}}}),
                json!({}), json!([{"type":"mesh","geometry":"strand","materials":["floor"]}]))),
            ("medium", scene(json!({}), json!({}),
                json!({"fog":{"program":{"source":medium}}}),
                json!([{"type":"light","shape":"environment","color":[0.2,0.2,0.2],"energy":1,"medium":"fog"}]))),
            ("fog with emitting field", scene(
                json!({"field":{"type":"f32","dims":[8,8,8],"data":field}}),
                json!({"field":{"topology":"implicit","attributes":{"field":"field"}}}),
                json!({"fog":{"program":{"source":medium}}, "glow":{"inputs":{"emission_luminance":8,"emission_color":[1,1,1]}}}),
                json!([{"type":"light","shape":"environment","energy":1,"medium":"fog"},
                    {"type":"mesh","geometry":"field","materials":["glow"]}]))),
            ("implicit fields", scene(
                json!({"field":{"type":"f32","dims":[8,8,8],"data":field}}),
                json!({"field":{"topology":"implicit","attributes":{"field":"field"}}}),
                json!({"glass":{"inputs":{"base_weight":0,"transmission_weight":1,"specular_ior":1.333}}}),
                json!([{"type":"mesh","geometry":"field","materials":["glass"]}]))),
            ("film", scene(json!({}), json!({}),
                json!({"film":{"inputs":{"base_color":[0.8,0.8,0.8],"specular_roughness":0.2,
                    "thin_film_weight":1,"thin_film_thickness":0.42,"thin_film_ior":1.33}}}),
                json!([{"type":"mesh","geometry":"quad","materials":["film"]}]))),
            ("dispersion", scene(json!({}), json!({}),
                json!({"prism":{"inputs":{"base_weight":0,"transmission_weight":1,"specular_ior":1.5,"transmission_dispersion_scale":1}}}),
                json!([{"type":"mesh","geometry":"quad","materials":["prism"]}]))),
        ];
        let mut renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        renderer.adapter_info.backend = backend;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let mut installed = Vec::new();
        for (name, document) in documents {
            let mut scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(document)?;
            scene.render.settings = settings.clone();
            super::INSTALLED_STAGES.set(Some(Vec::new()));
            let result = renderer.install(scene, std::path::Path::new("."));
            let stages = super::INSTALLED_STAGES.take().unwrap_or_default();
            result.map_err(|error| error.context(format!("install {name}")))?;
            anyhow::ensure!(!stages.is_empty(), "{name}: installation did not reach the path stages");
            installed.push((name, stages));
        }
        Ok(installed)
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn release_seed_covers_emitting_volumes_with_each_first_output_walker() -> anyhow::Result<()> {
        let store = tempfile::tempdir()?;
        let target = crate::slang_forward::PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let empty = crate::programs::Programs::default();
        let mut keys = std::collections::HashSet::new();
        for (scene, mode, flight) in super::release_jobs(wgpu::Backend::Vulkan)? {
            keys.extend(scene.path_stage_engine_key(&target, &empty, mode, flight)?);
        }
        for (spatial_majorants, volume_emitters) in [(false, false), (false, true), (true, true)] {
            let mut scene = crate::slang_forward::SlangScene::queued_mesh();
            scene.medium = Some(std::sync::Arc::new(crate::medium::Native {
                volume_emitters, spatial_majorants, ..Default::default()
            }));
            scene.path_field_sources = volume_emitters;
            scene.surface_response = crate::slang_forward::SurfaceResponse::NoFilm;
            let scene = super::general_surface_scene(&scene, crate::slang_forward::SURFACE_STAGE, true);
            for variant in super::MediumFirstOutputs::VARIANTS {
                let queues = super::StageQueues {
                    medium: true, volume_emitters, opaque_endpoints: true,
                    first_outputs: Some(variant), ..Default::default()
                };
                for (_, mode, flight) in queues.stages(true) {
                    if let Some(key) = scene.path_stage_engine_key(&target, &empty, mode, flight)? {
                        assert!(keys.contains(&key), "missing volume engine for stage {mode}");
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(all(vork_private_tests, target_os = "linux"))]
    #[test]
    fn release_seed_covers_installed_path_engines() -> anyhow::Result<()> {
        use std::collections::BTreeSet;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../../../../scripts/release-shader-scenes.json"))?;
        let scenes = ["public", "private"].into_iter()
            .flat_map(|group| manifest[group].as_array().unwrap()).map(|name| name.as_str().unwrap())
            .chain(include_str!("../../../../dist/example-payload.txt").lines()
                .filter(|p| p.ends_with(".json") && !p.ends_with(".profile.json")))
            .chain(["examples/toon.json", "scenes/agent-bench/courier/shot.json"]).map(|name| root.join(name));
        let generated = tempfile::tempdir()?;
        let status = std::process::Command::new("python3")
            .arg(root.join("bench/cold-corpus/release-scenes.py")).arg(generated.path()).status()?;
        anyhow::ensure!(status.success(), "could not generate release scenes");
        let paths: Vec<std::path::PathBuf> = serde_json::from_reader(std::fs::File::open(generated.path().join("paths.json"))?)?;
        let mut renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let store = tempfile::tempdir()?;
        let target = crate::slang_forward::PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let empty = crate::programs::Programs::default();
        let mut keys = BTreeSet::new();
        for (scene, mode, flight) in super::release_base_jobs(wgpu::Backend::Vulkan)? {
            keys.extend(scene.path_stage_engine_key(&target, &empty, mode, flight)?);
        }
        use super::ReleaseFeature::*;
        let mut rows = BTreeSet::new();
        for path in scenes.chain(paths).collect::<BTreeSet<_>>() {
            let name = path.display();
            let mut scene = crate::load_scene_document(&path)?;
            if scene.is_canvas() { continue; }
            scene.render.settings = settings.clone();
            scene.render.resolution = [64, 64];
            super::INSTALLED_STAGES.set(Some(Vec::new()));
            let result = renderer.install(scene, path.parent().unwrap());
            let installed = super::INSTALLED_STAGES.take().unwrap();
            result.map_err(|e| e.context(format!("install {name}")))?;
            for (mut scene, programs, queues) in installed {
                // Vulkan falls back to the general lamp and Fresnel engines
                // when the exact specialization has not been warmed.
                scene.shared_lamp_hits = false;
                scene = super::general_surface_scene(&scene, crate::slang_forward::SURFACE_STAGE, true);
                // Emission proposals are independent of the optical thickness
                // that selects spatial tracking. Exercise both layouts.
                let thin = scene.medium.as_ref().filter(|m| m.volume_emitters && m.spatial_majorants).map(|_| {
                    let mut thin = scene.clone();
                    std::sync::Arc::make_mut(thin.medium.as_mut().unwrap()).spatial_majorants = false;
                    thin
                });
                for scene in std::iter::once(scene).chain(thin) {
                    for (_, mode, flight) in queues.stages(scene.medium.is_some()) {
                        if let Some(key) = scene.path_stage_engine_key(&target, &programs, mode, flight)?
                            && !keys.contains(&key) {
                            anyhow::ensure!(!flight, "{name}: unexpected flight stage {mode}");
                            let mut features = Vec::new();
                            if scene.path_photons { features.push(Photons); }
                            if scene.camera.as_ref().is_some_and(|c| c.sensor) { features.push(Sensor); }
                            if let Some(m) = &scene.medium {
                                if m.spatial_majorants { features.push(Spatial); }
                                if m.volume_emitters { features.push(Volume); }
                                if m.world_only { features.push(World); }
                                if m.repeated_homogeneous_binding { features.push(Repeated); }
                            }
                            if scene.path_field_sources { features.push(Fields); }
                            if programs.has_lit_direction() { features.push(Direction); }
                            if scene.thin_sheet_connection { features.push(Thin); }
                            if !scene.surface_response.no_film() || programs.has_reflecting_lit() { features.push(Film); }
                            if scene.split_shadow { features.push(Split); }
                            if scene.dispersion_only { features.push(Dispersion); }
                            let matches = |flags: &[_]| -> anyhow::Result<bool> {
                                Ok(super::release_scene(flags).path_stage_engine_key(&target, &empty, mode, false)?.as_ref() == Some(&key))
                            };
                            anyhow::ensure!(matches(&features)?, "{name}: cannot project stage {mode} {features:?}");
                            // Drop inputs that do not affect this stage's compiler key.
                            for i in (0..features.len()).rev() {
                                let f = features.remove(i);
                                if !matches(&features)? { features.insert(i, f); }
                            }
                            keys.insert(key);
                            rows.insert((mode, features));
                        }
                    }
                }
            }
        }
        let mut table = String::from("// Generated by release_seed_covers_installed_path_engines.\n&[\n");
        for (mode, features) in rows {
            table.push_str(&format!("    ({mode}, &{features:?}),\n"));
        }
        table.push_str("]\n");
        if let Some(output) = std::env::var_os("VORK_TEST_RELEASE_STAGES_DUMP") {
            std::fs::write(output, &table)?;
        }
        let mut warmed = BTreeSet::new();
        for (scene, mode, flight) in super::release_jobs(wgpu::Backend::Vulkan)? {
            warmed.extend(scene.path_stage_engine_key(&target, &empty, mode, flight)?);
        }
        anyhow::ensure!(keys.is_subset(&warmed), "missing installed engines, regenerate release_stages.rs with VORK_TEST_RELEASE_STAGES_DUMP:\n{table}");
        Ok(())
    }

    /// Every fixed path engine a representative scene installs must be one
    /// that exhaustive setup prepares, compared by the engine's cache inputs:
    /// stage, compiler arguments, modules and transforms. A specialization
    /// that installation selects but setup does not prepare is a compile at
    /// the first picture. Plain setup must cover the plain-triangle scene.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn setup_catalogues_cover_representative_installed_stages() -> anyhow::Result<()> {
        use std::collections::BTreeSet;
        let store = tempfile::tempdir()?;
        let empty = crate::programs::Programs::default();
        let dump = std::env::var_os("VORK_TEST_STAGE_CATALOGUE_DUMP");
        let mut lines = Vec::new();
        let mut misses = Vec::new();
        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            let target = crate::slang_forward::PathTarget::for_keys(backend == wgpu::Backend::Metal, true,
                crate::disk_cache::Store::for_test(store.path().into()));
            let mut catalogues = Vec::new();
            let mut first_picture_keys = BTreeSet::new();
            for exhaustive in [false, true] {
                let mut keys = BTreeSet::new();
                let jobs = super::setup_jobs(backend, &[], exhaustive)?;
                for job @ (scene, mode, flight) in &jobs {
                    let key = scene.path_stage_engine_key(&target, &empty, *mode, *flight)?
                        .ok_or_else(|| anyhow::anyhow!("setup stage {mode} is not a fixed engine"))?;
                    lines.push(format!("{backend:?} exhaustive={exhaustive} stage={mode} flight={flight} {key}"));
                    if !exhaustive && super::first_picture_job(job) {
                        first_picture_keys.insert(key.clone());
                    }
                    keys.insert(key);
                }
                catalogues.push(keys);
            }
            let [plain, all] = &catalogues[..] else { unreachable!() };
            for sensor in [false, true] {
                let mut fog = crate::slang_forward::SlangScene::queued_mesh();
                std::sync::Arc::make_mut(fog.camera.as_mut().unwrap()).sensor = sensor;
                let mut bounded = None;
                for (world_only, spatial_majorants) in [(false, false), (true, false), (false, true)] {
                    fog.medium = Some(std::sync::Arc::new(crate::medium::Native {
                        world_only, spatial_majorants, ..Default::default()
                    }));
                    for flight in [false, true] {
                        fog.path_photons = false;
                        let pruned = fog.path_stage_engine_key(&target, &empty, 32, flight)?.unwrap();
                        fog.path_photons = true;
                        let full = fog.path_stage_engine_key(&target, &empty, 32, flight)?.unwrap();
                        let case = format!("{backend:?} sensor={sensor} world={world_only} spatial={spatial_majorants} flight={flight}");
                        assert_ne!(pruned, full, "{case}");
                        assert_eq!(all.contains(&full), !sensor && !flight, "{case}");
                        let plain_medium = backend == wgpu::Backend::Metal && !sensor && !flight;
                        assert_eq!(plain.contains(&full), plain_medium, "{case}");
                        if !flight {
                            assert!(all.contains(&pruned), "{case}");
                            assert_eq!(plain.contains(&pruned), plain_medium, "{case}");
                            if world_only {
                                assert_ne!(bounded.as_ref(), Some(&pruned), "bounded media must retain domain traversal");
                            } else if !spatial_majorants {
                                bounded = Some(pruned);
                            }
                        }
                    }
                }
            }
            let mut sensor_fog = crate::slang_forward::SlangScene::queued_mesh();
            std::sync::Arc::make_mut(sensor_fog.camera.as_mut().unwrap()).sensor = true;
            sensor_fog.medium = Some(std::sync::Arc::new(crate::medium::Native {
                homogeneous: true, repeated_homogeneous_binding: true, ..Default::default()
            }));
            let key = sensor_fog.path_stage_engine_key(&target, &empty, 32, false)?.unwrap();
            anyhow::ensure!(all.contains(&key), "{backend:?}: missing fixed stage 32 for sensor and repeated binding");
            for (name, installs) in representative_installed_stages(backend)? {
                // Each scene must keep the fact it stands for and reach the stage it specializes.
                use crate::slang_forward::{SHADOW_SHADING_STAGE, SURFACE_STAGE, SurfaceResponse};
                let (represents, stage): (fn(&crate::slang_forward::SlangScene) -> bool, u32) = match name {
                    "spatial sensor" => (|scene| scene.medium.as_ref().is_some_and(|m| m.spatial_majorants)
                        && scene.camera.as_ref().is_some_and(|c| c.sensor), 32),
                    "multiple lamps" => (|scene| scene.shared_lamp_hits, SURFACE_STAGE),
                    "curves" => (|scene| scene.native_curves, SURFACE_STAGE),
                    "medium" => (|scene| scene.medium.is_some(), SURFACE_STAGE),
                    "fog with emitting field" => (|scene| scene.medium.is_some() && scene.path_field_sources,
                        crate::slang_forward::MEDIUM_LIGHT_SOURCES_STAGE),
                    "implicit fields" => (|scene| scene.path_fields, SHADOW_SHADING_STAGE),
                    "film" => (|scene| scene.surface_response == SurfaceResponse::Full, SURFACE_STAGE),
                    "dispersion" => (|scene| scene.dispersion_only, SURFACE_STAGE),
                    _ => (|_| true, SURFACE_STAGE),
                };
                anyhow::ensure!(installs.iter().any(|(scene, _, queues)| represents(scene)
                    && queues.stages(scene.medium.is_some()).any(|(_, mode, _)| mode == stage)),
                    "{backend:?} {name}: the installed scene lacks its fact or does not reach stage {stage}");
                let mut fixed = 0;
                for (scene, programs, queues) in installs {
                    for (_, mode, flight) in queues.stages(scene.medium.is_some()) {
                        let Some(key) = scene.path_stage_engine_key(&target, &programs, mode, flight)? else { continue };
                        let plain_key = if backend == wgpu::Backend::Vulkan && mode == SURFACE_STAGE {
                            let mut general = scene.clone();
                            general.gltf_dielectric_specular = true;
                            general.path_stage_engine_key(&target, &programs, mode, flight)?.expect("fixed general Surface")
                        } else { key.clone() };
                        fixed += 1;
                        lines.push(format!("{backend:?} scene={name:?} stage={mode} flight={flight} plain={} {key}", plain.contains(&plain_key)));
                        if backend == wgpu::Backend::Vulkan && matches!(name, "plain triangles" | "multiple lamps" | "film") && plain.contains(&plain_key) {
                            anyhow::ensure!(first_picture_keys.contains(&plain_key),
                                "{name}: plain setup defers first-picture stage {mode}");
                        }
                        let plain_required = name == "plain triangles"
                            || (backend == wgpu::Backend::Metal && mode == crate::slang_forward::MEDIUM_LIGHT_SOURCES_STAGE
                                && matches!(name, "medium" | "fog with emitting field"));
                        if !all.contains(&key) || plain_required && !plain.contains(&plain_key) {
                            misses.push(format!("{backend:?} {name}: stage {mode} (flight {flight}) installs an engine \
                                {} setup does not prepare: {key}", if all.contains(&key) { "plain" } else { "exhaustive" }));
                        }
                    }
                }
                anyhow::ensure!(fixed > 0, "{backend:?} {name}: no fixed path engines installed");
            }
        }
        if let Some(dump) = dump { std::fs::write(dump, lines.join("\n") + "\n")?; }
        anyhow::ensure!(misses.is_empty(), "{}", misses.join("\n"));
        Ok(())
    }

    #[cfg(vork_private_tests)]
    #[test]
    fn warm_surface_suites_cover_every_variant() -> anyhow::Result<()> {
        use crate::slang_forward::{PathTarget, SURFACE_STAGE, SURFACE_VARIANTS};
        use std::collections::{BTreeMap, BTreeSet};

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let fixtures: BTreeMap<String, serde_json::Value> = serde_json::from_str(include_str!(
            "../../../../internal/quickpair/surface-scenes.json"
        ))?;
        assert_eq!(fixtures.keys().map(String::as_str).collect::<BTreeSet<_>>(),
            SURFACE_VARIANTS.iter().map(|(variant, _, _)| *variant).collect(),
            "every Surface variant needs a default benchmark scene");

        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let store = tempfile::tempdir()?;
        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            let target = PathTarget::for_keys(backend == wgpu::Backend::Metal, true,
                crate::disk_cache::Store::for_test(store.path().into()));
            let mut renderer = pollster::block_on(crate::Renderer::create(
                crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
            ))?;
            renderer.adapter_info.backend = backend;
            for (expected, row) in &fixtures {
                let path = root.join(row["scene"].as_str().expect("benchmark scene path"));
                let mut scene = crate::load_scene_document(&path)?;
                scene.render.settings = settings.clone();
                super::INSTALLED_STAGES.set(Some(Vec::new()));
                let result = renderer.install(scene, path.parent().unwrap());
                let installed = super::INSTALLED_STAGES.take().unwrap_or_default();
                result.map_err(|error| error.context(format!("install {}", path.display())))?;
                let mut seen = BTreeSet::new();
                for (scene, programs, queues) in installed {
                    for (_, mode, flight) in queues.stages(scene.medium.is_some()) {
                        if mode == SURFACE_STAGE {
                            let key = scene.path_stage_engine_key(&target, &programs, mode, flight)?
                                .expect("benchmark fixture needs a fixed Surface stage");
                            let &(selected, _, _) = SURFACE_VARIANTS.iter()
                                .find(|(_, _, bound)| bound.is_none_or(|flag| key.split_whitespace().any(|arg| arg == flag)))
                                .expect("Surface variants need a fallback");
                            // Installation selected the key. The setup catalogue
                            // owns compilation of fixed Surface variants.
                            seen.insert(selected);
                            println!("{backend:?} surface-{expected}: {selected} ({key})");
                        }
                    }
                }
                assert_eq!(seen, BTreeSet::from([expected.as_str()]), "{backend:?} {}", path.display());
            }
        }
        Ok(())
    }

    #[test]
    fn medium_first_outputs_respect_the_coverage_diagnostic() -> anyhow::Result<()> {
        const EXPECTED: &str = "VORK_TEST_MEDIUM_FIRST_OUTPUT_STAGE";
        if let Ok(stage) = std::env::var(EXPECTED) {
            let mut queues = super::StageQueues { medium: true, ..Default::default() };
            queues.plan_first_outputs(true, false, || true);
            assert_eq!(queues.first_output_stage(), stage.parse::<u32>()?);
            queues.plan_first_outputs(true, false, || false);
            assert_eq!(queues.first_output_stage(), 55);
            queues.plan_first_outputs(true, true, || false);
            assert_eq!(queues.first_output_stage(), if stage=="56" {57} else {55});
            queues.solid=true;
            queues.plan_first_outputs(true, true, || true);
            assert_eq!(queues.first_output_stage(), if stage=="56" {57} else {55});
            queues.plan_first_outputs(true, false, || false);
            assert_eq!(queues.first_output_stage(), 55);
            return Ok(());
        }

        // The proof policy is read once per process. Start the same test with
        // each diagnostic policy so tests cannot change another test's policy.
        for (selection, expected) in [("", "56"), ("coverage", "55"), ("all", "55"), ("constant", "56")] {
            let result = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env("VORK_NO_PROOFS", selection)
                .env(EXPECTED, expected)
                .output()?;
            assert!(result.status.success(), "proof selection {selection:?}: {}{}",
                String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn medium_first_outputs_warm_the_callers_used_by_installation() -> anyhow::Result<()> {
        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            for exhaustive in [false, true] {
                let jobs = super::setup_jobs(backend, &[], exhaustive)?;
                let mut modes: Vec<_> = jobs.iter()
                    .filter_map(|(_, mode, flight)| matches!(*mode, 55..=57).then_some((*mode, *flight)))
                    .collect();
                modes.sort_unstable();
                let expected: &[(u32, bool)] = if exhaustive || backend == wgpu::Backend::Metal {
                    &[(55, false), (56, false), (57, false)]
                } else {
                    // Plain Vulkan setup defers optional medium first-output stages to SetupTier::All.
                    &[]
                };
                assert_eq!(modes, expected, "{backend:?}, exhaustive={exhaustive}");
            }
        }
        for mode in [55, 56, 57] {
            let diagnostic = super::setup_jobs(wgpu::Backend::Vulkan, &[mode], false)?;
            assert_eq!(diagnostic.iter().map(|(_, mode, _)| *mode).collect::<Vec<_>>(), [mode]);
        }

        let coverage = super::metal_caller_plan(55, true, false);
        assert!(coverage.table);
        assert!(!coverage.warm_alternate);
        let opaque = super::metal_caller_plan(56, true, false);
        assert!(!opaque.table);
        assert!(!opaque.warm_alternate);
        let closest_plain = super::metal_caller_plan(crate::slang_forward::CLOSEST_STAGE, false, false);
        let closest_callable = super::metal_caller_plan(crate::slang_forward::CLOSEST_STAGE, true, false);
        assert_eq!(closest_plain.warm_tables(false), [Some(false), None]);
        assert_eq!(closest_callable.warm_tables(false), [Some(false), Some(true)]);
        assert_eq!(closest_callable.warm_tables(true), [Some(false), None]);
        assert_eq!(coverage.warm_tables(false), [Some(true), None]);
        assert_eq!(opaque.warm_tables(false), [Some(false), None]);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn metal_callable_table_matches_compiled_stage_msl() -> anyhow::Result<()> {
        let mut renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;
        renderer.adapter_info.backend = wgpu::Backend::Metal;
        let target = crate::slang_forward::PathTarget::new(&renderer);
        let empty = crate::programs::Programs::default();

        // Cover every distinct (mode, flight, traversal-pruning) Metal stage
        // across the full setup catalogue plus empty-traversal overrides.
        let mut seen = std::collections::HashSet::new();
        let mut cases = Vec::new();
        for (scene, mode, flight) in super::setup_jobs(wgpu::Backend::Metal, &[], true)? {
            let key = (
                mode,
                flight,
                scene.native_triangle_closest,
                scene.native_triangle_shadow,
                scene.split_shadow,
                scene.surface_calls,
                super::metal_coverage_required(&scene, mode),
                mode == crate::slang_forward::MEDIUM_LIGHT_SOURCES_STAGE && scene.path_field_sources,
            );
            if seen.insert(key) {
                cases.push((scene, mode, flight));
            }
        }
        // Also verify empty_traversal pruning for CLOSEST_STAGE and SHADOW_STAGE.
        for (mode, native_closest, native_shadow, split_shadow) in [
            (crate::slang_forward::CLOSEST_STAGE, true, false, false),
            (crate::slang_forward::SHADOW_STAGE, false, true, false),
            (crate::slang_forward::SHADOW_STAGE, false, false, true),
        ] {
            let mut scene = crate::slang_forward::SlangScene::queued_mesh();
            scene.native_triangle_closest = native_closest;
            scene.native_triangle_shadow = native_shadow;
            scene.split_shadow = split_shadow;
            cases.push((std::sync::Arc::new(scene), mode, false));
        }

        crate::programs::parallel_map_with_limit(
            &cases,
            crate::programs::preparation_workers(),
            |(scene, mode, flight)| {
                let (scene, mode, flight) = (&**scene, *mode, *flight);
                let units = scene.path_stage_units(&target, &empty, mode, flight, None, false)?;
                let stage = &units[0];
                let source = std::str::from_utf8(&stage.bytes)?;
                let has_call = source.contains("vork_metal_call(");
                let has_table_arg = source.contains("[[buffer(30)]]");
                assert_eq!(
                    stage.callable_table, has_call,
                    "mode={mode} flight={flight} native_closest={} native_shadow={} split_shadow={}: callable_table={} != has_call={has_call}",
                    scene.native_triangle_closest, scene.native_triangle_shadow, scene.split_shadow, stage.callable_table
                );
                assert_eq!(
                    stage.callable_table, has_table_arg,
                    "mode={mode} flight={flight}: callable_table={} != has_table_arg={has_table_arg}",
                    stage.callable_table
                );
                let filtered = super::metal_coverage_required(scene, mode);
                if !filtered {
                    let plan = super::metal_caller_plan(mode, stage.callable_table, false);
                    for table in plan.warm_tables(false).into_iter().flatten() {
                        super::metal::caller(source, stage.callable_table, table)
                            .with_context(|| format!("metal::caller failed for mode={mode} flight={flight} table={table}"))?;
                    }
                }
                Ok::<(), anyhow::Error>(())
            },
        )?;
        Ok(())
    }

    #[test]
    fn medium_camera_walks_reserve_an_independent_interior_row() {
        use super::{MediumFirstOutputs, StageQueues};

        for (first_outputs, copies) in [
            (None, 1),
            (Some(MediumFirstOutputs::Opaque), 1),
            (Some(MediumFirstOutputs::Coverage), 2),
            (Some(MediumFirstOutputs::TriangleGuides), 2),
        ] {
            let queues = StageQueues { medium: true, first_outputs, ..Default::default() };
            assert_eq!(queues.interior_copies(true), copies);
            assert_eq!(queues.interior_copies(false), 1);
        }
    }

    /// Vulkan splits stage 49's medium leg into a callable built with the
    /// raygen's arguments; Metal keeps it inline in its compute stage.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn medium_leg_callable_is_built_with_the_raygen_arguments() -> anyhow::Result<()> {
        let store = tempfile::tempdir()?;
        let empty = crate::programs::Programs::default();
        assert_eq!(super::stages::STAGES.iter().filter(|stage| stage.medium_leg_unit).map(|stage| stage.mode).collect::<Vec<_>>(), [49]);
        for (backend, split) in [(wgpu::Backend::Vulkan, true), (wgpu::Backend::Metal, false)] {
            let target = crate::slang_forward::PathTarget::for_keys(backend == wgpu::Backend::Metal, true,
                crate::disk_cache::Store::for_test(store.path().into()));
            let jobs = super::setup_jobs(backend, &[], true)?;
            let (scene, _, flight) = jobs.iter().find(|(_, mode, _)| *mode == 49)
                .ok_or_else(|| anyhow::anyhow!("{backend:?}: exhaustive setup lacks stage 49"))?;
            let keys = scene.path_stage_unit_keys(&target, &empty, 49, *flight)?;
            let args = |key: &Option<String>| key.as_deref().and_then(|key| key.split_once(' '))
                .map(|(_, args)| args.split(' ').map(str::to_owned).collect::<Vec<_>>());
            let raygen = args(&keys[0]).expect("fixed stage 49 raygen");
            if !split {
                assert_eq!(keys.len(), 1);
                assert!(!raygen.iter().any(|arg| arg == "-DVORK_MEDIUM_LEG_CALLABLE"));
                continue;
            }
            assert!(raygen.iter().any(|arg| arg == "-DVORK_MEDIUM_LEG_CALLABLE"), "{raygen:?}");
            let leg = args(keys.last().unwrap()).expect("fixed medium leg callable");
            assert_eq!(leg, raygen.into_iter().filter(|arg| arg != "-DVORK_MEDIUM_LEG_CALLABLE").collect::<Vec<_>>());
        }
        Ok(())
    }

    #[test]
    fn adaptive_state_requires_samples_after_the_pilot() {
        for budget in 1..=16 {
            assert_eq!(super::adaptive_pilot(budget), None);
        }
        assert_eq!(super::adaptive_pilot(17), Some(16));
        assert_eq!(super::adaptive_pilot(1024), Some(32));
    }

    #[test]
    fn path_stage_specialization_follows_delivery_and_stage_eligibility() {
        let bg = PathSpecialization { variants: crate::pipelines::VariantCompile::Background, retained: true };
        let fallback = PathSpecialization { variants: crate::pipelines::VariantCompile::Fallback, retained: false };
        let pinned = PathSpecialization { variants: crate::pipelines::VariantCompile::Pinned, retained: true };

        let mut scene = crate::slang_forward::SlangScene::default();
        scene.direct_surface_slots = vec![1];
        scene.closest_active_slots = Some([1, 2].into_iter().collect());
        scene.shadow_active_slots = Some((1..=9).collect());
        scene.medium = Some(std::sync::Arc::new(crate::medium::Native {
            point_entries: vec!["fog".into()],
            ..Default::default()
        }));

        // Delivery policy gates every eligible stage.
        assert!(!fallback.specialize_in_background(&scene, slang_forward::MEDIUM_INTEGRATION_STAGE));
        assert!(!pinned.specialize_in_background(&scene, slang_forward::MEDIUM_INTEGRATION_STAGE));
        assert!(!fallback.specialize_in_background(&scene, slang_forward::AUTHORED_SURFACE_STAGE));
        assert!(!pinned.specialize_in_background(&scene, slang_forward::CLOSEST_STAGE));

        // Single-density straight medium stages specialize on all targets.
        assert!(bg.specialize_in_background(&scene, slang_forward::MEDIUM_INTEGRATION_STAGE));
        assert!(bg.specialize_in_background(&scene, 34));
        assert!(!bg.specialize_in_background(&scene, slang_forward::SURFACE_STAGE));

        // Multiple bounded carriers can share one constant density program.
        // Each carrier still supplies its own input base to that program.
        let medium = std::sync::Arc::get_mut(scene.medium.as_mut().unwrap()).unwrap();
        medium.homogeneous = true;
        medium.repeated_homogeneous_binding = true;
        assert!(bg.specialize_in_background(&scene, slang_forward::MEDIUM_INTEGRATION_STAGE));
        std::sync::Arc::get_mut(scene.medium.as_mut().unwrap()).unwrap().point_entries.push("smoke".into());
        assert!(!bg.specialize_in_background(&scene, slang_forward::MEDIUM_INTEGRATION_STAGE));

        // Non-macOS also specializes authored surface (non-empty direct slots) and
        // traversal stages with 1..=8 active callables, declining >8 or empty sets.
        let expect_non_macos = cfg!(not(target_os = "macos"));
        assert_eq!(bg.specialize_in_background(&scene, slang_forward::AUTHORED_SURFACE_STAGE), expect_non_macos);
        assert_eq!(bg.specialize_in_background(&scene, slang_forward::CLOSEST_STAGE), expect_non_macos);
        assert!(!bg.specialize_in_background(&scene, slang_forward::SHADOW_STAGE));
        assert!(!bg.specialize_in_background(&scene, slang_forward::SHADOW_SHADING_STAGE));

        scene.direct_surface_slots.clear();
        assert!(!bg.specialize_in_background(&scene, slang_forward::AUTHORED_SURFACE_STAGE));
    }

    #[test]
    fn path_layout_fits_every_backend_per_stage() {
        let globals = layout_entries();
        let materials = crate::pipelines::material_entries_for(
            vork_slang::registry::MATERIAL_TEXTURE_CAPACITY,
            vork_slang::registry::MATERIAL_SAMPLER_CAPACITY);
        let hits = [crate::rt::hit_buffers_entry(0, wgpu::ShaderStages::COMPUTE)];
        let groups: [&[wgpu::BindGroupLayoutEntry]; 3] = [&globals, &materials, &hits];
        crate::pipelines::check_stage_limits("path layout", &groups, wgpu::ShaderStages::COMPUTE).unwrap();
    }

    use super::*;

    #[test]
    fn material_room_refuses_only_pairs_the_device_cannot_bind() {
        let (t, s) = MaterialRoom::BASE;
        // 32 shared slots above the minimum and at least 32 of each type.
        let room = MaterialRoom { textures: 40, samplers: 32, shared: 32 };
        assert_eq!(room.partition(), (t, s + 32));
        // One extra image and no extra sampler fits, though not the default table.
        room.check(t + 1, s).unwrap();
        assert_eq!(room.capacity_for(t + 1, s), (t + 32, s));
        room.check(t + 32, 0).unwrap();
        assert_eq!(room.capacity_for(t + 32, 0), (t + 32, s));
        room.check(t + 12, s + 20).unwrap();
        assert_eq!(room.capacity_for(t + 12, s + 20), (t + 12, s + 20));
        // Scenes inside the device-wide table keep its shared layout.
        assert_eq!(room.capacity_for(t, s + 32), (t, s + 32));
        assert_eq!(room.capacity_for(0, 0), room.partition());
        // The pair must fit the shared room as well as each type's room.
        let shared = room.check(t + 13, s + 20).unwrap_err();
        assert!(shared.contains("shared staged capacity"), "{shared}");
        let textures = room.check(t + 33, 0).unwrap_err();
        assert!(textures.contains(&format!("{} material textures exceed staged capacity {}", t + 33, t + 32)), "{textures}");
        let samplers = MaterialRoom { textures: 64, samplers: 8, shared: 64 }.check(0, s + 9).unwrap_err();
        assert!(samplers.contains(&format!("exceed staged capacity {}", s + 8)), "{samplers}");
        // A type limit below the shared room leaves the rest to the other type.
        let narrow = MaterialRoom { textures: 10, samplers: 100, shared: 50 };
        assert_eq!(narrow.partition(), (t, s + 50));
        assert_eq!(narrow.capacity_for(t + 10, s + 40), (t + 10, s + 40));
        narrow.check(t + 10, s + 40).unwrap();
        assert!(narrow.check(t + 10, s + 41).is_err());
    }

    /// A copy of staged_transport.slang's solid_bounds_hold (its object-space margin
    /// γ7·(|W|·|p|+|W_t|)), in f32 as the kernel evaluates it.
    fn kernel_holds(bounds: (Vec3, Vec3), model: Mat4, p: Vec3) -> bool {
        let w = model.inverse();
        let local = w.transform_point3(p);
        let error = Vec3::from_array([0, 1, 2].map(|i| w.row(i).abs().dot(p.abs().extend(1.)))) * vork_slang::registry::FP32_GAMMA7;
        !(local + error).cmplt(bounds.0).any() && !(local - error).cmpgt(bounds.1).any()
    }
    #[test]
    fn placed_bounds_hold_every_point_the_kernel_holds() {
        let unit = (Vec3::splat(-0.5), Vec3::splat(0.5));
        for model in [
            Mat4::from_translation(Vec3::new(1000., 0., 0.)),
            Mat4::from_translation(Vec3::new(-4000., 250., 9000.)),
            Mat4::from_scale_rotation_translation(Vec3::new(0.01, 3., 100.), glam::Quat::from_rotation_y(0.7), Vec3::new(1000., -20., 5.)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1e-3), glam::Quat::from_rotation_x(1.1), Vec3::new(0., 0., 2000.)),
            // A sheared placement (condition number about 100) at the origin.
            Mat4::from_cols(glam::Vec4::new(0.5, 0.49, 0., 0.), glam::Vec4::new(0.49, 0.5, 0., 0.), glam::Vec4::Z, glam::Vec4::W),
        ] {
            let (lo, hi) = placed_bounds(unit, model);
            assert!(lo.is_finite() && hi.is_finite(), "{model:?}");
            // Along each axis from the solid's centre, find the farthest point the
            // kernel holds (the held set is convex, so bisect).
            let centre = model.transform_point3(Vec3::ZERO);
            for axis in 0..3 {
                for side in [-1_f32, 1.] {
                    let at = |d: f32| {let mut q = centre; q[axis] += side * d; q};
                    let (mut held, mut out) = (0_f32, 2. * (hi[axis] - lo[axis]));
                    assert!(!kernel_holds(unit, model, at(out)));
                    loop {
                        let mid = 0.5 * (held + out);
                        if mid == held || mid == out {break;}
                        if kernel_holds(unit, model, at(mid)) {held = mid} else {out = mid}
                    }
                    let p = at(held);
                    assert!(p[axis] >= lo[axis] && p[axis] <= hi[axis], "{model:?} axis {axis} side {side}: kernel holds {p:?} outside {lo:?}..{hi:?}");
                }
            }
        }
        // Too ill-conditioned to bound (eigenvalues 1 and 2^-22): unbounded.
        let (a, b) = (0.5 + 2_f32.powi(-23), 0.5 - 2_f32.powi(-23));
        let ill = Mat4::from_cols(glam::Vec4::new(a, b, 0., 0.), glam::Vec4::new(b, a, 0., 0.), glam::Vec4::Z, glam::Vec4::W);
        assert_eq!(placed_bounds(unit, ill), UNBOUNDED);
    }

    #[test]
    fn contact_neighbor_errors_bound_abutting_unequal_solids_and_skip_disjoint() {
        let make = |lo: Vec3, hi: Vec3, model: Mat4| {
            let contact_bounds = placed_bounds((lo, hi), model);
            PathSolid {
                row: 0,
                lo,
                hi,
                contact_bounds,
                surface_clearance: None,
                shadow_bounds: Some(contact_bounds),
                rest_bounds: Some(contact_bounds),
                error_bound: solid_error_bound((lo, hi), model, contact_bounds),
            }
        };
        let sliver = make(Vec3::new(-0.01, -0.01, -0.001), Vec3::new(0.01, 0.01, 0.001), Mat4::IDENTITY);
        let large = make(
            Vec3::new(-0.01, -0.01, -0.45),
            Vec3::new(0.01, 0.01, 0.45),
            Mat4::from_translation(Vec3::new(0., 0., 0.451)),
        );
        let isolated = make(
            Vec3::splat(-0.5),
            Vec3::splat(0.5),
            Mat4::from_translation(Vec3::new(10., 0., 0.)),
        );
        let (sliver_err, large_err) = (sliver.error_bound, large.error_bound);
        assert!(large_err > 5.0 * sliver_err);
        let errors = contact_neighbor_errors(&[sliver, large, isolated]);
        assert!(errors[0] >= large_err, "sliver must see large neighbor error: {errors:?}");
        assert!(errors[1] >= sliver_err, "large block must see sliver error: {errors:?}");
        assert_eq!(errors[2], 0.0, "disjoint solid should skip neighbor search: {errors:?}");
    }

    #[test]
    fn open_solids_are_found_across_groups() {
        // A unit cube: 12 triangles over 8 corners, outward winding.
        let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let quads = |faces: &[[u32; 4]]| -> Vec<u32> {faces.iter().flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]]).collect()};
        let closed = |indices: &[u32]| closed_edges(triangles(indices));
        let cube = quads(&faces);
        assert!(closed(&cube));
        // Material groups are checked together, including winding and duplicate faces.
        assert!(!closed(&quads(&faces[..5])));
        assert!(!closed(&[quads(&faces[..5]), quads(&[[1, 5, 7, 3]])].concat()));
        assert!(!closed(&[cube.clone(), quads(&faces[5..])].concat()));
        assert!(!closed(&[cube.clone(), vec![0, 0, 1]].concat()));
    }

    fn check_boundary_ranges(positions: Vec<[f32; 3]>, indices: Vec<u32>, split: usize, deform: bool) -> (bool, bool) {
        let geometry = crate::geometry::Geometry {
            vertices: positions.into_iter().map(|position| Vertex {
                POSITION: position, ..bytemuck::Zeroable::zeroed()
            }).collect(),
            indices,
            point_centers: Vec::new(),
            point_widths: Vec::new(),
            point_normals: Vec::new(),
            shared_point_shape: false,
            adaptive_point_lod: false,
            refinement: None,
            vertex_ids: Vec::new(),
            primitive_ids: Vec::new(),
            bounds: (Vec3::ZERO, Vec3::ZERO),
            uv_sets: 0,
            attributes: Default::default(),
        };
        let ranges = [
            BoundaryRange { geometry: &geometry, start: 0, end: split, deform, unknown: false, possible_glass: false, transmitting: true, static_for_diagnostics: !deform, authored_mesh: !deform, authored_positions: None },
            BoundaryRange { geometry: &geometry, start: split, end: geometry.indices.len(), deform, unknown: false, possible_glass: false, transmitting: true, static_for_diagnostics: !deform, authored_mesh: !deform, authored_positions: None },
        ];
        let welds = std::collections::HashMap::from([(ranges[0].weld_address(), Default::default())]);
        (boundary_closure(&ranges, &welds).closed, welds.values().any(|w| w.get().is_some()))
    }

    #[test]
    fn split_seam_preserves_centimetre_triangle_with_distant_vertex() {
        let corners: [[f32; 3]; 4] = [[0., 0., 0.], [0.01, 0., 0.], [0., 0.01, 0.], [0., 0., 20_000.]];
        let tetrahedron = vec![0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];
        assert_eq!(check_boundary_ranges(corners.to_vec(), tetrahedron.clone(), 3, false), (true, false));

        // Duplicate the near face's positions as a separate attribute chart.
        let mut positions = corners.to_vec();
        positions.extend([[-0., 0., 0.], corners[1], corners[2]]);
        let mut split = tetrahedron;
        for index in &mut split[..3] {
            *index += 4;
        }
        assert_eq!(check_boundary_ranges(positions.clone(), split.clone(), 3, false), (true, true));
        assert_eq!(check_boundary_ranges(positions.clone(), split.clone(), 3, true), (false, false));

        // Even a one-ULP mismatch at the seam leaves the boundary open.
        positions[5][0] = positions[5][0].next_up();
        assert_eq!(check_boundary_ranges(positions, split, 3, false), (false, true));
    }

    #[test]
    fn projected_ocean_grid_requires_a_closed_skirt() {
        // Project screen rays from one metre above the surface. The near
        // grid has centimetre edges while the horizon row reaches 20 km.
        let mut positions = Vec::new();
        for down in [1., 0.25, 1. / 20_000.] {
            for across in [-0.01, 0., 0.01] {
                positions.push([across / down, 0., 1. / down]);
            }
        }
        let mut top = Vec::new();
        for i in [0, 1, 3, 4] {
            top.extend([i, i + 3, i + 1, i + 1, i + 3, i + 4]);
        }
        let perimeter = [0, 3, 6, 7, 8, 5, 2, 1];
        positions.extend(perimeter.map(|i| {
            let [x, _, z] = positions[i];
            [x, -120., z]
        }));
        positions.push([0., -120., 10_000.]);
        let mut closed = top.clone();
        for i in 0..perimeter.len() {
            let j = (i + 1) % perimeter.len();
            let (a, b) = (perimeter[i] as u32, perimeter[j] as u32);
            let (ab, bb) = (9 + i as u32, 9 + j as u32);
            closed.extend([b, a, ab, b, ab, bb, 17, bb, ab]);
        }
        assert_eq!(check_boundary_ranges(positions.clone(), closed.clone(), top.len(), false), (true, false));
        assert_eq!(check_boundary_ranges(positions.clone(), top.clone(), top.len(), false), (false, true));

        // Give the skirt a separate chart, then open its seam at the horizon.
        positions.extend_from_within(..9);
        for index in &mut closed[top.len()..] {
            if *index < 9 {
                *index += 18;
            }
        }
        assert_eq!(check_boundary_ranges(positions.clone(), closed.clone(), top.len(), false), (true, true));
        let horizon_z = &mut positions[18 + 7][2];
        *horizon_z = horizon_z.next_up();
        assert_eq!(check_boundary_ranges(positions, closed, top.len(), false), (false, true));
    }

    #[test]
    fn camera_exterior_requires_resting_solids_and_missing_origin_balls() {
        let solid=|rest_bounds|PathSolid {lo:Vec3::splat(-1.),hi:Vec3::splat(1.),row:0,
            contact_bounds:(Vec3::splat(f32::NEG_INFINITY),Vec3::splat(f32::INFINITY)),surface_clearance:None,shadow_bounds:None,rest_bounds,error_bound:0.0};
        let unit=Some((Vec3::splat(-1.),Vec3::splat(1.)));
        let far=Some((Vec3::new(9.,-1.,-1.),Vec3::new(11.,1.,1.)));
        let ball=|x:f32,radius:f32|(Vec3::new(x,0.,0.),radius);
        // Without a solid no camera can be inside one: a tracked, programmed or
        // otherwise unknown camera holds the proof as a known one does.
        assert!(camera_exterior(&[],None));
        assert!(camera_exterior(&[],Some(&[ball(0.,1.)])));
        // With a solid, unknown origins prove nothing.
        assert!(!camera_exterior(&[solid(unit)],None));
        assert!(!camera_exterior(&[solid(far)],None));
        assert!(camera_exterior(&[solid(unit),solid(far)],Some(&[ball(4.,2.5)])));
        // Inside, touching, and a ball reaching the box all keep the query.
        assert!(!camera_exterior(&[solid(unit)],Some(&[ball(0.,0.)])));
        assert!(!camera_exterior(&[solid(unit)],Some(&[ball(3.,2.)])));
        assert!(!camera_exterior(&[solid(unit),solid(far)],Some(&[ball(4.,5.5)])));
        // Every camera and every solid must pass.
        assert!(!camera_exterior(&[solid(unit)],Some(&[ball(4.,1.),ball(1.5,1.)])));
        assert!(!camera_exterior(&[solid(unit),solid(None)],Some(&[ball(4.,1.)])));
    }
    /// The all-pairs definition overlap_capacity must equal: the fewest boxes
    /// overlapping on one axis, or one more than the most boxes one box meets.
    fn overlap_capacity_by_all_pairs(bounds: &[(Vec3,Vec3)]) -> u32 {
        let boxes:Vec<_>=bounds.iter().copied().filter(|(lo,hi)|lo.cmple(*hi).all()).collect();
        let axis=(0..3).map(|k|boxes.iter().map(|a|boxes.iter().filter(|b|b.0[k]<=a.0[k] && a.0[k]<=b.1[k]).count() as u32).max().unwrap_or(0)).min().unwrap();
        let degree=boxes.iter().enumerate().map(|(i,a)|boxes.iter().enumerate()
            .filter(|&(j,b)|i!=j && a.0.cmple(b.1).all() && b.0.cmple(a.1).all()).count() as u32).max();
        degree.map_or(0,|d|axis.min(d+1))
    }
    #[test]
    fn overlap_capacity_agrees_with_all_pairs() {
        let mut seed=0x9e3779b9u32;
        let mut next=|scale:f32|{seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;(seed>>8) as f32/(1u32<<24) as f32*scale};
        for case in 0..400 {
            let count=1+case%37;
            let spread=[2.,6.,20.][case%3];
            let bounds:Vec<_>=(0..count).map(|_|{
                // Integer corners make touching boxes common.
                let lo=Vec3::new(next(spread).floor(),next(spread).floor(),next(spread).floor());
                (lo,lo+Vec3::new(next(4.).floor(),next(4.).floor(),next(4.).floor()))
            }).collect();
            assert_eq!(overlap_capacity(&bounds),overlap_capacity_by_all_pairs(&bounds),"{bounds:?}");
        }
    }

    #[test]
    fn contact_clearances_bound_large_disjoint_sets_conservatively() {
        let mk = |lo: Vec3, hi: Vec3| PathSolid {
            lo, hi, row: 0, contact_bounds: (lo, hi), surface_clearance: None, shadow_bounds: Some((lo, hi)), rest_bounds: Some((lo, hi)), error_bound: 0.0,
        };
        assert_eq!(contact_clearances(&[mk(Vec3::ZERO, Vec3::ONE)]), vec![f32::INFINITY]);
        // 12 disjoint solids spaced 3 units apart along X (past the old <=8 cap).
        let disjoint: Vec<_> = (0..12).map(|i| {
            let x = i as f32 * 4.0;
            mk(Vec3::new(x, 0.0, 0.0), Vec3::new(x + 1.0, 1.0, 1.0))
        }).collect();
        let clearances = contact_clearances(&disjoint);
        assert_eq!(clearances.len(), 12);
        for &c in &clearances {
            assert!(c > 2.99 && c < 3.0, "expected conservative clearance just below 3.0, got {c}");
        }
        // Two overlapping solids get zero clearance while a far solid stays > 0.
        let mixed = vec![
            mk(Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 2.0, 2.0)),
            mk(Vec3::new(1.5, 0.0, 0.0), Vec3::new(3.5, 2.0, 2.0)),
            mk(Vec3::new(10.0, 0.0, 0.0), Vec3::new(11.0, 2.0, 2.0)),
        ];
        let mc = contact_clearances(&mixed);
        assert_eq!(mc[0], 0.0);
        assert_eq!(mc[1], 0.0);
        assert!(mc[2] > 6.49 && mc[2] < 6.5, "got {}", mc[2]);
        // Any unbounded solid forces zero clearance for all solids.
        let mut unbounded = disjoint;
        unbounded[5].contact_bounds = UNBOUNDED;
        assert_eq!(contact_clearances(&unbounded), vec![0.0; 12]);
    }
    /// Path area audit p-3: 100,000 separated unit cubes in a row along y share
    /// their x and z intervals. All-pairs sweeping along x tested 5·10⁹ pairs;
    /// the axis bound (one) settles it. A 30³ lattice of separated cubes has
    /// 900 boxes open on every axis yet no two meet: sweeping it tests each
    /// box against fewer than the axis bound.
    #[test]
    fn overlap_capacity_of_separated_rows_and_lattices_is_one() {
        let cube=|c:Vec3|(c-0.5,c+0.5);
        let row:Vec<_>=(0..100_000).map(|i|cube(Vec3::new(0.,3.*i as f32,0.))).collect();
        assert_eq!(overlap_capacity(&row),1);
        let lattice:Vec<_>=(0..30*30*30).map(|i|cube(2.*Vec3::new((i%30) as f32,(i/30%30) as f32,(i/900) as f32))).collect();
        assert_eq!(overlap_capacity(&lattice),1);
        // A 50x50x40 lattice puts 2,000 boxes on every axis: about 10^8 pair
        // tests, past the budget. The grid bound settles it without one.
        let lattice:Vec<_>=(0..100_000u32).map(|i|cube(3.*Vec3::new((i%50) as f32,(i/50%50) as f32,(i/2500) as f32))).collect();
        assert_eq!(overlap_bound(lattice.iter().copied(), false),(1,0));
        // Touching cubes share a cell; a large box meets every cell.
        assert_eq!(grid_capacity(&[cube(Vec3::ZERO),cube(Vec3::X)]),2);
        assert_eq!(grid_capacity(&[cube(Vec3::ZERO),cube(Vec3::X*3.),(Vec3::splat(-100.),Vec3::splat(100.))]),2);
        // Nested shells: every shell holds the centre.
        let shells:Vec<_>=(0..50).map(|i|(Vec3::splat(-1.-i as f32),Vec3::splat(1.+i as f32))).collect();
        assert_eq!(grid_capacity(&shells),50);
        // 12,000 coincident unit boxes pass the pair budget on every axis, so
        // admission takes the grid. A finite box at +-1e20 spans 2^64 cells
        // per axis; one with infinite or near-f32::MAX extents saturates the
        // same casts. Each counts as large, and the bound is the full overlap.
        let mut crowd:Vec<_>=(0..12_000).map(|_|cube(Vec3::ZERO)).collect();
        crowd.push((Vec3::splat(-1e20),Vec3::splat(1e20)));
        assert_eq!(overlap_capacity(&crowd),12_001);
        crowd.push((Vec3::new(f32::NEG_INFINITY,-f32::MAX,-1.),Vec3::new(f32::INFINITY,f32::MAX,1.)));
        crowd.push((Vec3::splat(-f32::MAX),Vec3::splat(f32::MAX)));
        assert_eq!(overlap_capacity(&crowd),12_003);
    }
    #[test]
    fn dielectric_storage_bounds_disjoint_nested_and_touching_solids() {
        let b=|lo:f32,hi:f32|(Vec3::new(lo,-1.,-1.),Vec3::new(hi,1.,1.));
        assert_eq!(overlap_capacity(&[]),0);
        assert_eq!(overlap_capacity(&[b(0.,1.),b(2.,3.),b(4.,5.)]),1);
        assert_eq!(overlap_capacity(&[b(0.,5.),b(1.,4.),b(2.,3.)]),3);
        assert_eq!(overlap_capacity(&[b(0.,1.),b(1.,2.)]),2);
        assert_eq!(overlap_capacity(&[b(-1.,-0.),b(0.,1.)]),2);
        assert_eq!(overlap_capacity(&[b(0.,1.),b(2.,3.),(Vec3::splat(f32::NEG_INFINITY),Vec3::splat(f32::INFINITY))]),2);
        // Choose a separating axis rather than summing mutually disjoint solids.
        let y=|lo:f32,hi:f32|(Vec3::new(-1.,lo,-1.),Vec3::new(1.,hi,1.));
        assert_eq!(overlap_capacity(&[y(0.,1.),y(2.,3.)]),1);
        // Empty boxes (degenerate transforms) bound nothing and never underflow.
        let empty=(Vec3::splat(f32::INFINITY),Vec3::splat(f32::NEG_INFINITY));
        assert_eq!(overlap_capacity(&[empty]),0);
        assert_eq!(overlap_capacity(&[empty,empty,b(0.,1.)]),1);
        assert_eq!(overlap_capacity(&[b(0.,5.),empty,b(1.,4.),empty]),2);
        // Every axis has two boxes overlapping, but no two boxes meet.
        let xy=|x:f32,y:f32|(Vec3::new(x,y,0.),Vec3::new(x+1.,y+1.,1.));
        assert_eq!(overlap_capacity(&[xy(0.,0.),xy(0.,2.),xy(2.,0.)]),1);
        assert_eq!(overlap_capacity(&[xy(0.,0.),xy(0.5,0.5),xy(2.,0.)]),2);
        // One open mesh and 10,000 boxes sharing one x interval, separated
        // along y: the bound is two and the sweep is linear, not quadratic.
        let n=10_000usize;
        let mut mixed:Vec<_>=(0..n).map(|i|y(3.*i as f32,3.*i as f32+1.)).collect();
        assert_eq!(overlap_bound(mixed.iter().copied(), false),(1,0));
        mixed.push(UNBOUNDED);
        let (bound,tests)=overlap_bound(mixed.iter().copied(), false);
        assert_eq!(bound,2);
        assert!(tests<=n as u64,"{tests} pair tests for {n} boxes");
        // Nested shells still meet every open shell: the bound is the depth.
        let shells:Vec<_>=(0..100).map(|i|(Vec3::splat(-1.-i as f32),Vec3::splat(1.+i as f32))).collect();
        assert_eq!(overlap_bound(shells.iter().copied(), false).0,100);
    }
    #[test]
    fn uniform_pages_bound_buffers_and_dynamic_offsets() -> anyhow::Result<()> {
        // 16 MiB of 256-byte records: 65536 records, whole tiles only.
        assert_eq!(uniform_page_tiles(256, 1, 1 << 40, SETTINGS_PAGE_BYTES)?, 65536);
        assert_eq!(uniform_page_tiles(256, 300, 1 << 40, SETTINGS_PAGE_BYTES)?, 218);
        assert_eq!(uniform_page_tiles(256, 300, 1 << 20, SETTINGS_PAGE_BYTES)?, 13);
        // Ninety thousand tiles of three hundred stages: every offset is valid.
        let per_page = uniform_page_tiles(256, 300, 1 << 32, SETTINGS_PAGE_BYTES)?;
        assert!(((per_page * 300 - 1) * 256) as u64 <= u64::from(u32::MAX));
        assert!(90_000usize.div_ceil(per_page) * per_page >= 90_000);
        // A tile larger than a page still gets a page of its own.
        assert_eq!(uniform_page_tiles(256, 100_000, 1 << 40, SETTINGS_PAGE_BYTES)?, 1);
        assert!(uniform_page_tiles(256, 300, 1 << 16, SETTINGS_PAGE_BYTES).is_err());
        assert!(uniform_page_tiles(256, 0, 1 << 40, SETTINGS_PAGE_BYTES).is_err());
        // Paging bounds each buffer, not the recording: those 90,000 tiles
        // would retain about 6.4 GiB of settings alone, so they refuse with a
        // capacity error before allocating. An ordinary recording (hundreds of
        // tiles of depth-64 stages) stays far inside a 24 GiB card's budget.
        let budget = (24u64 << 30) / 16;
        let refusal = format!("{:#}", recording_fits(90_000, 300, 256, budget).unwrap_err());
        assert!(refusal.contains("path recording exceeds"), "{refusal}");
        recording_fits(512, 640, 256, budget)?;
        assert!(recording_fits(u64::MAX, usize::MAX, 256, u64::MAX - 1).is_err());
        Ok(())
    }
    #[test]
    fn interior_rows_follow_overlap_not_solid_count() {
        // (initial row, proven bound), split as occupancy() splits fixed solids.
        let rows=|bounds:&[(Vec3,Vec3)]| {
            let bounded:Vec<_>=bounds.iter().copied().filter(|&b|b!=UNBOUNDED).collect();
            let occupancy=Occupancy {
                solids:bounds.iter().map(|&(lo,hi)|PathSolid {lo,hi,row:0,contact_bounds:(lo,hi),surface_clearance:None,shadow_bounds:None,rest_bounds:Some((lo,hi)),error_bound:0.0}).collect(),
                overlap:overlap_capacity(bounds),
                bounded_overlap:overlap_capacity(&bounded),
                unbounded:(bounds.len()-bounded.len()) as u32,
            };
            (occupancy.interior_row(),occupancy.interior_bound())
        };
        // 100,000 separated instances on a 3D lattice: one interior at a time.
        let lattice:Vec<_>=(0..100_000u32).map(|i| {
            let p=Vec3::new((i%50) as f32,(i/50%50) as f32,(i/2500) as f32)*3.;
            (p,p+Vec3::ONE)
        }).collect();
        assert_eq!(rows(&lattice),(1,1));
        // Touching neighbours can both hold a shared face point.
        let touching:Vec<_>=(0..1000).map(|i|(Vec3::new(i as f32,0.,0.),Vec3::new(i as f32+1.,1.,1.))).collect();
        assert_eq!(rows(&touching),(2,2));
        // Nested shells keep a proven descriptor for every shell, however deep.
        let shells:Vec<_>=(0..300).map(|i|(Vec3::splat(-1.-i as f32),Vec3::splat(1.+i as f32))).collect();
        assert_eq!(rows(&shells[..33]),(33,33));
        assert_eq!(rows(&shells),(300,300));
        // Unbounded solids (open, deforming, compute-placed) can each hold any point.
        let mut open=lattice[..10].to_vec();
        open.extend([UNBOUNDED;3]);
        assert_eq!(rows(&open),(4,4));
        let allowance=UNBOUNDED_INTERIOR_ALLOWANCE as usize;
        assert_eq!(rows(&vec![UNBOUNDED;allowance]),(allowance as u32,allowance as u32));
        // Beyond the allowance the bound stays, but the row does not grow with
        // the scene: Neon Street's 127,500 open rain streaks inside 33 shells.
        let mut rain=vec![UNBOUNDED;127_500];
        assert_eq!(rows(&rain),(allowance as u32,127_500));
        rain.extend_from_slice(&shells[..33]);
        assert_eq!(rows(&rain),(33+allowance as u32,127_533));
        // A solid in no draw still keeps a valid row; no solid needs none.
        let empty=(Vec3::splat(f32::INFINITY),Vec3::splat(f32::NEG_INFINITY));
        assert_eq!(rows(&[empty]),(1,1));
        assert_eq!(rows(&[]),(0,0));
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn authored_surface_stage_is_thin_and_surface_stage_has_no_callshader() -> anyhow::Result<()> {
        use crate::slang_forward::{AUTHORED_SURFACE_STAGE, PathTarget, SlangScene, SURFACE_STAGE};
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let programs = crate::programs::Programs::default();
        let scene = SlangScene::queued_mesh();
        let surface = scene.path_stage_units(&target, &programs, SURFACE_STAGE, false, None, false)?;
        let flight_surface = scene.path_stage_units(&target, &programs, SURFACE_STAGE, true, None, false)?;
        let authored = scene.path_stage_units(&target, &programs, AUTHORED_SURFACE_STAGE, false, None, false)?;
        assert_eq!(surface.len(), 1);
        assert!(surface[0].builtin_compute);
        let expected_surface_label = crate::slang_forward::vulkan_stage_pipeline_label(
            SURFACE_STAGE,
            if surface[0].builtin_compute {
                crate::slang_forward::VULKAN_COMPUTE_STAGE_LABEL
            } else {
                crate::slang_forward::VULKAN_RAYGEN_LIBRARY_LABEL
            },
        );
        assert_eq!(crate::vulkan_surface_stage_pipeline_label(), expected_surface_label);
        assert_eq!(flight_surface.len(), 1);
        assert!(flight_surface[0].builtin_compute, "flight=true SURFACE_STAGE must also use callable-free compute");
        assert_eq!(authored.len(), 1);
        assert!(!authored[0].builtin_compute);
        let count_op_execute_callable = |bytes: &[u8]| -> usize {
            assert_eq!(bytes.len() % 4, 0);
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut i = 5;
            let mut hits = 0;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = words[i] & 0xffff;
                assert!(wc > 0 && i + wc <= words.len());
                if op == 4446 { hits += 1; }
                i += wc;
            }
            hits
        };
        assert_eq!(count_op_execute_callable(&surface[0].bytes), 0, "SURFACE_STAGE must not invoke OpExecuteCallableKHR");
        assert_eq!(count_op_execute_callable(&flight_surface[0].bytes), 0, "flight=true SURFACE_STAGE must not invoke OpExecuteCallableKHR");
        assert!(count_op_execute_callable(&authored[0].bytes) > 0, "AUTHORED_SURFACE_STAGE must invoke OpExecuteCallableKHR");
        assert!(authored[0].bytes.len() * 3 < surface[0].bytes.len(),
            "AUTHORED_SURFACE_STAGE ({} bytes) should be much smaller than SURFACE_STAGE ({} bytes)",
            authored[0].bytes.len(), surface[0].bytes.len());
        Ok(())
    }

    #[test]
    fn vulkan_surface_deferred_spectrum_keeps_spectral_weight_out_of_scatter_loop() -> anyhow::Result<()> {
        use crate::slang_forward::{PathTarget, SlangScene, SURFACE_STAGE, SurfaceResponse};
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let programs = crate::programs::Programs::default();
        let mut scene = SlangScene::queued_mesh();
        scene.setup_catalogue = true;
        scene.native_curves = false;
        scene.surface_response = SurfaceResponse::NoFilm;
        scene.no_local_surface_sources = true;
        scene.dispersion_only = true;
        let units = scene.path_stage_units(&target, &programs, SURFACE_STAGE, false, None, false)?;
        assert_eq!(units.len(), 1);
        let bytes = &units[0].bytes;
        vork_slang::spirv::check_compute_surface(bytes)?;
        vork_slang::spirv::check_engine_loop_bounds(bytes)?;
        assert_eq!(bytes.len() % 4, 0);
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut names = std::collections::HashMap::<u32, String>::new();
        let mut i = 5;
        let mut cur_fn: Option<u32> = None;
        let mut scatter_dont_unroll_loops = 0usize;
        let mut has_spectral_weight_fn = false;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xffff;
            assert!(wc > 0 && i + wc <= words.len());
            match op {
                5 if wc >= 3 => { // OpName
                    let mut raw = Vec::new();
                    for &w in &words[i + 2..i + wc] {
                        for b in w.to_le_bytes() {
                            if b == 0 { break; }
                            raw.push(b);
                        }
                    }
                    if let Ok(s) = String::from_utf8(raw) {
                        names.insert(words[i + 1], s);
                    }
                }
                54 if wc >= 5 => { // OpFunction
                    let id = words[i + 2];
                    cur_fn = Some(id);
                    if names.get(&id).is_some_and(|n| n == "spectral_surface_weight") {
                        has_spectral_weight_fn = true;
                    }
                    assert_eq!(words[i + 3] & 2, 0, "OpFunction DontInline must stay cleared");
                }
                56 => cur_fn = None, // OpFunctionEnd
                246 if wc >= 4 => { // OpLoopMerge
                    if cur_fn.and_then(|id| names.get(&id)).is_some_and(|n| n == "scatter_surface")
                        && (words[i + 3] & 2) != 0
                    {
                        scatter_dont_unroll_loops += 1;
                    }
                }
                _ => {}
            }
            i += wc;
        }
        assert!(has_spectral_weight_fn, "deferred spectral weighting must stay in outlined spectral_surface_weight");
        assert!(
            scatter_dont_unroll_loops <= 2,
            "scatter_surface must not wrap task_bit/k loops in an outer DontUnroll pass loop (found {scatter_dont_unroll_loops})",
        );
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn vulkan_surface_mode0_uses_fused_bsdf_eval_and_prunes_non_dispersive_curve_spectrum() -> anyhow::Result<()> {
        use crate::slang_forward::{PathTarget, SlangScene, SURFACE_STAGE, SurfaceResponse};
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let programs = crate::programs::Programs::default();

        let inspect_spv = |bytes: &[u8]| -> (std::collections::HashSet<String>, usize) {
            vork_slang::spirv::check_compute_surface(bytes).expect("compute surface check");
            vork_slang::spirv::check_engine_loop_bounds(bytes).expect("engine loop bounds");
            assert_eq!(bytes.len() % 4, 0);
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut names = std::collections::HashMap::<u32, String>::new();
            let mut fn_names = std::collections::HashSet::<String>::new();
            let mut i = 5;
            let mut cur_fn: Option<u32> = None;
            let mut scatter_dont_unroll = 0usize;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = words[i] & 0xffff;
                assert!(wc > 0 && i + wc <= words.len());
                match op {
                    5 if wc >= 3 => {
                        let mut raw = Vec::new();
                        for &w in &words[i + 2..i + wc] {
                            for b in w.to_le_bytes() {
                                if b == 0 { break; }
                                raw.push(b);
                            }
                        }
                        if let Ok(s) = String::from_utf8(raw) {
                            names.insert(words[i + 1], s);
                        }
                    }
                    54 if wc >= 5 => {
                        let id = words[i + 2];
                        cur_fn = Some(id);
                        assert_eq!(words[i + 3] & 2, 0, "OpFunction DontInline must stay cleared");
                        if let Some(name) = names.get(&id) {
                            fn_names.insert(name.clone());
                        }
                    }
                    56 => cur_fn = None,
                    246 if wc >= 4 => {
                        if cur_fn.and_then(|id| names.get(&id)).is_some_and(|n| n == "scatter_surface")
                            && (words[i + 3] & 2) != 0
                        {
                            scatter_dont_unroll += 1;
                        }
                    }
                    _ => {}
                }
                i += wc;
            }
            (fn_names, scatter_dont_unroll)
        };

        // 1. Ordinary NoFilm no-field Surface: fused transport_eval_and_pdf_mask,
        // no standalone transport_pdf_mask, and unrolled 3-family scatter loop.
        let mut no_field = SlangScene::queued_mesh();
        no_field.setup_catalogue = true;
        no_field.native_curves = false;
        no_field.surface_response = SurfaceResponse::NoFilm;
        let nf_units = no_field.path_stage_units(&target, &programs, SURFACE_STAGE, false, None, false)?;
        assert_eq!(nf_units.len(), 1);
        let (nf_fns, nf_dont_unroll) = inspect_spv(&nf_units[0].bytes);
        assert!(
            nf_fns.iter().any(|n| n.starts_with("transport_eval_and_pdf_mask")),
            "no-field SURFACE_STAGE must use fused transport_eval_and_pdf_mask",
        );
        assert!(
            !nf_fns.iter().any(|n| n == "transport_pdf_mask"),
            "no-field SURFACE_STAGE must not keep duplicate standalone transport_pdf_mask",
        );
        assert_eq!(
            nf_dont_unroll, 0,
            "NoFilm no-field scatter_surface must unroll its 3 light families and 3 event lobes",
        );

        // 2. Non-dispersive curve Surface: must prune VORK_NO_DEFERRED_SPECTRUM
        // so Fishy Cat / fur scenes do not retain spectral_surface_weight.
        let mut curves = SlangScene::queued_mesh();
        curves.setup_catalogue = true;
        curves.native_curves = true;
        curves.surface_response = SurfaceResponse::NoFilm;
        let curve_key = curves.path_stage_engine_key(&target, &programs, SURFACE_STAGE, false)?
            .expect("fixed curve surface key");
        assert!(
            curve_key.contains("-DVORK_NO_DEFERRED_SPECTRUM"),
            "non-dispersive curve SURFACE_STAGE must prune deferred spectrum: {curve_key}",
        );
        let curve_units = curves.path_stage_units(&target, &programs, SURFACE_STAGE, false, None, false)?;
        assert_eq!(curve_units.len(), 1);
        let (curve_fns, _) = inspect_spv(&curve_units[0].bytes);
        assert!(
            !curve_fns.iter().any(|n| n == "spectral_surface_weight"),
            "non-dispersive curve SURFACE_STAGE must omit spectral_surface_weight",
        );
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn vulkan_surface_mode0_shares_single_first_hit_guides_and_avoids_redundant_guard_switch() -> anyhow::Result<()> {
        use crate::slang_forward::{PathTarget, SlangScene, SURFACE_STAGE, SurfaceResponse};
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let programs = crate::programs::Programs::default();

        // Issue #6248: NVIDIA Blackwell (RTX 5090, driver 595.112.07) crashes inside
        // libnvidia-gpucomp when compiling Vulkan compute path stage 0 if scatter_surface
        // either (a) emits a redundant negated early-return OpSwitch feeding OpPhi %bool %true
        // under a dominating outer guard (SIGILL), or (b) inlines multiple first_hit_guides
        // call sites into Full-film scatter_surface (SIGSEGV).
        for (label, response, dispersion) in [
            ("base", SurfaceResponse::Base, false),
            ("full-film", SurfaceResponse::Full, true),
        ] {
            let mut scene = SlangScene::queued_mesh();
            scene.setup_catalogue = true;
            scene.native_curves = false;
            scene.surface_response = response;
            scene.dispersion_only = dispersion;
            scene.path_aov_passes = true;
            let units = scene.path_stage_units(&target, &programs, SURFACE_STAGE, false, None, false)?;
            assert_eq!(units.len(), 1, "{label}");
            let bytes = &units[0].bytes;
            vork_slang::spirv::check_compute_surface(bytes)?;
            vork_slang::spirv::check_engine_loop_bounds(bytes)?;
            assert_eq!(bytes.len() % 4, 0);
            let words: Vec<u32> = bytes.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();

            let mut names = std::collections::HashMap::<u32, String>::new();
            let mut bool_type: Option<u32> = None;
            let mut const_true = std::collections::HashSet::<u32>::new();
            let mut path_catcher_id: Option<u32> = None;
            let mut first_hit_guide_calls = 0usize;
            let mut finish_first_guide_calls = 0usize;
            let mut catcher_switch_bool_phi_true = 0usize;

            let mut i = 5;
            let mut in_scatter = false;
            let mut pending_merge: Option<u32> = None;
            let mut switch_stack: Vec<(u32, bool)> = Vec::new();
            let mut cur_closed_catcher_switch = false;

            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = words[i] & 0xffff;
                assert!(wc > 0 && i + wc <= words.len());
                match op {
                    5 if wc >= 3 => { // OpName
                        let mut raw = Vec::new();
                        for &w in &words[i + 2..i + wc] {
                            for b in w.to_le_bytes() {
                                if b == 0 { break; }
                                raw.push(b);
                            }
                        }
                        if let Ok(s) = String::from_utf8(raw) {
                            if s == "path_catcher" { path_catcher_id = Some(words[i + 1]); }
                            names.insert(words[i + 1], s);
                        }
                    }
                    20 if wc >= 2 => bool_type = Some(words[i + 1]), // OpTypeBool
                    41 if wc >= 3 => { const_true.insert(words[i + 2]); } // OpConstantTrue
                    54 if wc >= 5 => { // OpFunction
                        let id = words[i + 2];
                        in_scatter = names.get(&id).is_some_and(|n| n == "scatter_surface");
                        pending_merge = None;
                        switch_stack.clear();
                        cur_closed_catcher_switch = false;
                    }
                    56 => {
                        in_scatter = false;
                        pending_merge = None;
                        switch_stack.clear();
                        cur_closed_catcher_switch = false;
                    }
                    248 if in_scatter && wc >= 2 => { // OpLabel
                        let lbl = words[i + 1];
                        let mut closed = false;
                        while switch_stack.last().is_some_and(|&(merge, _)| merge == lbl) {
                            let (_, saw_catcher) = switch_stack.pop().unwrap();
                            closed |= saw_catcher;
                        }
                        cur_closed_catcher_switch = closed;
                        pending_merge = None;
                    }
                    247 if in_scatter && wc >= 3 => { // OpSelectionMerge
                        pending_merge = Some(words[i + 1]);
                    }
                    251 if in_scatter && wc == 3 => { // zero-case early-return OpSwitch %sel %default
                        if let Some(merge) = pending_merge.take() {
                            switch_stack.push((merge, false));
                        }
                    }
                    245 if in_scatter && cur_closed_catcher_switch && wc >= 5 => { // OpPhi
                        if Some(words[i + 1]) == bool_type
                            && words[i + 3..i + wc].chunks_exact(2).any(|pair| const_true.contains(&pair[0]))
                        {
                            catcher_switch_bool_phi_true += 1;
                        }
                    }
                    65 if in_scatter && wc >= 4 => { // OpAccessChain
                        if Some(words[i + 3]) == path_catcher_id {
                            for entry in &mut switch_stack { entry.1 = true; }
                        }
                        pending_merge = None;
                    }
                    57 if in_scatter && wc >= 4 => { // OpFunctionCall
                        if let Some(callee) = names.get(&words[i + 3]) {
                            if callee == "first_hit_guides" || callee == "first_hit_guides_closure" { first_hit_guide_calls += 1; }
                            if callee == "finish_first_guides" || callee == "finish_first_guides_closure" { finish_first_guide_calls += 1; }
                        }
                        pending_merge = None;
                    }
                    _ => {
                        if op != 247 { pending_merge = None; }
                    }
                }
                i += wc;
            }
            assert_eq!(
                finish_first_guide_calls, 0,
                "{label}: scatter_surface must not call finish_first_guides separately from extra bounce guides",
            );
            assert!(
                first_hit_guide_calls <= 1,
                "{label}: scatter_surface must share at most one first_hit_guides call site (found {first_hit_guide_calls})",
            );
            assert_eq!(
                catcher_switch_bool_phi_true, 0,
                "{label}: scatter_surface must not wrap path_catcher extra-guide reads in an early-return OpSwitch -> OpPhi bool true",
            );
        }
        Ok(())
    }

    #[test]
    fn metal_surface_mode0_has_no_inline_ray_queries_and_prunes_aov_passes() -> anyhow::Result<()> {
        use crate::slang_forward::{PathTarget, SlangScene, SURFACE_STAGE, SurfaceResponse};
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(true, false, crate::disk_cache::Store::for_test(store.path().into()));
        let programs = crate::programs::Programs::default();

        // Issue #6250: Metal SURFACE_STAGE (mode 0) must stay free of inline
        // raytracing intersectors / intersection_query / curve_strand_origin
        // (curve self-hit filtering runs in CLOSEST_STAGE / SHADOW_STAGE), and
        // standard renders (path_aov_passes == false) prune lighting layers,
        // extra guides, light groups, and no-local area spread from mode 0 MSL.
        for (label, no_local, thin_sheet) in [
            ("full", false, false),
            ("no-local", true, false),
            ("thin-sheet", false, true),
        ] {
            let mut scene = SlangScene::queued_mesh();
            scene.setup_catalogue = true;
            scene.native_curves = true;
            scene.surface_response = SurfaceResponse::NoFilm;
            scene.no_local_surface_sources = no_local;
            scene.thin_sheet_connection = thin_sheet;
            let units = scene.path_stage_units(&target, &programs, SURFACE_STAGE, false, None, false)?;
            assert_eq!(units.len(), 1, "{label}");
            let msl = std::str::from_utf8(&units[0].bytes)?;
            assert!(
                !msl.contains("intersector<")
                    && !msl.contains("intersection_query<")
                    && !msl.contains("VorkCurveQuery")
                    && !msl.contains("curve_strand_origin"),
                "{label}: Metal SURFACE_STAGE must not emit inline ray queries or curve_strand_origin",
            );
            assert!(
                !msl.contains("layer_bucket_for")
                    && !msl.contains("add_light_group_pixel_plane")
                    && !msl.contains("extra_guides_enabled"),
                "{label}: standard Metal SURFACE_STAGE must prune unused path AOV passes",
            );
            if no_local {
                assert!(
                    !msl.contains("spread_eval_offset"),
                    "no-local Metal SURFACE_STAGE must prune area spread helpers",
                );
            }
        }

        // Requesting lighting layers / extra guides / light groups keeps them in mode 0.
        let mut with_aovs = SlangScene::queued_mesh();
        with_aovs.setup_catalogue = true;
        with_aovs.native_curves = true;
        with_aovs.surface_response = SurfaceResponse::NoFilm;
        with_aovs.path_aov_passes = true;
        let aov_units = with_aovs.path_stage_units(&target, &programs, SURFACE_STAGE, false, None, false)?;
        assert_eq!(aov_units.len(), 1);
        let aov_msl = std::str::from_utf8(&aov_units[0].bytes)?;
        assert!(aov_msl.contains("layer_bucket_for") && aov_msl.contains("extra_guides_enabled"));
        assert!(!aov_msl.contains("VorkCurveQuery") && !aov_msl.contains("curve_strand_origin"));
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn vulkan_photon_gather_mode20_keeps_single_bsdf_eval_and_compact_receiver_state() -> anyhow::Result<()> {
        use crate::slang_forward::{PHOTON_GATHER_STAGE, PathTarget, SlangScene};
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let programs = crate::programs::Programs::default();

        // Issue #6252: keep PHOTON_GATHER_STAGE (mode 20) within the 128-reg (33.3% Ada occ)
        // budget by preventing duplicate RGB+spectral BSDF evaluators, 98-word Layers in
        // PhotonReceiverState, and duplicate photon_grid_has_candidate grid walks.
        let mut scene = SlangScene::queued_mesh();
        scene.setup_catalogue = true;
        scene.native_curves = false;
        let units = scene.path_stage_units(&target, &programs, PHOTON_GATHER_STAGE, false, None, false)?;
        assert_eq!(units.len(), 1);
        let bytes = &units[0].bytes;
        vork_slang::spirv::check_compute_surface(bytes)?;
        vork_slang::spirv::check_engine_loop_bounds(bytes)?;
        assert_eq!(bytes.len() % 4, 0);
        let words: Vec<u32> = bytes.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let mut names = std::collections::HashMap::<u32, String>::new();
        let mut layers_type_ids = std::collections::HashSet::<u32>::new();
        let mut receiver_state_members: Vec<u32> = Vec::new();
        let mut spectral_eval_fns = 0usize;
        let mut prepare_calls_in_gather = 0usize;
        let mut grid_check_calls = 0usize;

        let mut i = 5;
        let mut current_fn = String::new();
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xffff;
            assert!(wc > 0 && i + wc <= words.len());
            match op {
                5 if wc >= 3 => { // OpName
                    let mut raw = Vec::new();
                    for &w in &words[i + 2..i + wc] {
                        for b in w.to_le_bytes() {
                            if b == 0 { break; }
                            raw.push(b);
                        }
                    }
                    if let Ok(s) = String::from_utf8(raw) {
                        if s == "Layers" { layers_type_ids.insert(words[i + 1]); }
                        names.insert(words[i + 1], s);
                    }
                }
                30 if wc >= 2 => { // OpTypeStruct
                    if names.get(&words[i + 1]).is_some_and(|n| n == "PhotonReceiverState") {
                        receiver_state_members.extend_from_slice(&words[i + 2..i + wc]);
                    }
                }
                54 if wc >= 5 => { // OpFunction
                    current_fn = names.get(&words[i + 2]).cloned().unwrap_or_default();
                    if current_fn == "photon_receiver_eval_spectral" {
                        spectral_eval_fns += 1;
                    }
                }
                56 => current_fn.clear(),
                57 if wc >= 4 => { // OpFunctionCall
                    if let Some(callee) = names.get(&words[i + 3]) {
                        if current_fn == "photon_gather" && callee == "photon_receiver_prepare" {
                            prepare_calls_in_gather += 1;
                        }
                        if callee == "photon_grid_has_candidate" {
                            grid_check_calls += 1;
                        }
                    }
                }
                _ => {}
            }
            i += wc;
        }
        assert_eq!(spectral_eval_fns, 0, "mode 20 must unify spectral and RGB photon_receiver_eval without photon_receiver_eval_spectral");
        assert!(
            prepare_calls_in_gather <= 1,
            "photon_gather must have at most one photon_receiver_prepare call site (found {prepare_calls_in_gather})",
        );
        assert!(
            grid_check_calls == 1,
            "shade_photon_gather must emit exactly one pre-shade photon_grid_has_candidate fast-skip (found {grid_check_calls})",
        );
        assert!(
            !receiver_state_members.iter().any(|m| layers_type_ids.contains(m)),
            "PhotonReceiverState must use compact TransportLayers instead of 98-word Layers",
        );
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn vulkan_surface_mode0_uses_compact_scatter_point_and_transport_layers() -> anyhow::Result<()> {
        use crate::slang_forward::{PathTarget, SlangScene, SURFACE_STAGE, SurfaceResponse};
        let store = tempfile::tempdir()?;
        let target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        let programs = crate::programs::Programs::default();

        // Issue #6252: prevent driver-620 mode 0 register bloat (255 regs on Bitterli's
        // no-local-sources variant and 168 regs on Wooden Stool's Base variant) by keeping
        // scatter_surface on compact ScatterPoint and unifying transport_eval_and_pdf_mask
        // on compact TransportLayers.
        for (label, response, no_local) in [
            ("no-local", SurfaceResponse::Full, true),
            ("base", SurfaceResponse::Base, false),
        ] {
            let mut scene = SlangScene::queued_mesh();
            scene.setup_catalogue = true;
            scene.native_curves = false;
            scene.surface_response = response;
            scene.no_local_surface_sources = no_local;
            let units = scene.path_stage_units(&target, &programs, SURFACE_STAGE, false, None, false)?;
            assert_eq!(units.len(), 1, "{label}");
            let bytes = &units[0].bytes;
            vork_slang::spirv::check_compute_surface(bytes)?;
            vork_slang::spirv::check_engine_loop_bounds(bytes)?;
            assert_eq!(bytes.len() % 4, 0);
            let words: Vec<u32> = bytes.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();

            let mut names = std::collections::HashMap::<u32, String>::new();
            let mut hit_surface_ids = std::collections::HashSet::<u32>::new();
            let mut ptr_to_hit_surface = std::collections::HashSet::<u32>::new();
            let mut scatter_hit_surface_params = 0usize;
            let mut eval_pdf_mask_fns = 0usize;
            let mut layers_calls_in_eval_pdf_mask = 0usize;

            let mut i = 5;
            let mut current_fn = String::new();
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = words[i] & 0xffff;
                assert!(wc > 0 && i + wc <= words.len());
                match op {
                    5 if wc >= 3 => { // OpName
                        let mut raw = Vec::new();
                        for &w in &words[i + 2..i + wc] {
                            for b in w.to_le_bytes() {
                                if b == 0 { break; }
                                raw.push(b);
                            }
                        }
                        if let Ok(s) = String::from_utf8(raw) {
                            if s == "HitSurface" { hit_surface_ids.insert(words[i + 1]); }
                            names.insert(words[i + 1], s);
                        }
                    }
                    32 if wc >= 4 => { // OpTypePointer
                        if hit_surface_ids.contains(&words[i + 3]) {
                            ptr_to_hit_surface.insert(words[i + 1]);
                        }
                    }
                    54 if wc >= 5 => { // OpFunction
                        current_fn = names.get(&words[i + 2]).cloned().unwrap_or_default();
                        if current_fn == "transport_eval_and_pdf_mask" {
                            eval_pdf_mask_fns += 1;
                        }
                    }
                    55 if current_fn == "scatter_surface" && wc >= 3 => { // OpFunctionParameter
                        let ty = words[i + 1];
                        if hit_surface_ids.contains(&ty) || ptr_to_hit_surface.contains(&ty) {
                            scatter_hit_surface_params += 1;
                        }
                    }
                    56 => current_fn.clear(),
                    57 if current_fn == "transport_eval_and_pdf_mask" && wc >= 4 => { // OpFunctionCall
                        if names.get(&words[i + 3]).is_some_and(|callee| callee == "layers") {
                            layers_calls_in_eval_pdf_mask += 1;
                        }
                    }
                    _ => {}
                }
                i += wc;
            }
            assert_eq!(
                scatter_hit_surface_params, 0,
                "{label}: scatter_surface must accept compact ScatterPoint rather than 193-word HitSurface",
            );
            assert!(
                eval_pdf_mask_fns <= 1,
                "{label}: transport_eval_and_pdf_mask must not duplicate bool-specialized copies (found {eval_pdf_mask_fns})",
            );
            assert_eq!(
                layers_calls_in_eval_pdf_mask, 0,
                "{label}: transport_eval_and_pdf_mask must use compact TransportLayers instead of 98-word Layers",
            );
        }
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn opaque_endpoint_stage_inlines_first_guides_on_vulkan_compute_target() -> anyhow::Result<()> {
        use crate::passes::path::stages::FIRST_OUTPUTS_STAGE;
        use crate::slang_forward::{PathTarget, SlangScene};
        let store_compute = tempfile::tempdir()?;
        let store_raygen = tempfile::tempdir()?;
        let store_metal = tempfile::tempdir()?;
        let target_compute = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store_compute.path().into()));
        let target_raygen = PathTarget::for_keys(false, false, crate::disk_cache::Store::for_test(store_raygen.path().into()));
        let target_metal = PathTarget::for_keys(true, false, crate::disk_cache::Store::for_test(store_metal.path().into()));
        assert!(target_compute.inline_first_guides());
        assert!(!target_raygen.inline_first_guides());
        assert!(target_metal.inline_first_guides());
        let programs = crate::programs::Programs::default();
        let scene = SlangScene::queued_mesh();
        let endpoint_compute = scene.path_stage_units(&target_compute, &programs, 27, false, None, false)?;
        let endpoint_raygen = scene.path_stage_units(&target_raygen, &programs, 27, false, None, false)?;
        assert_eq!(endpoint_compute.len(), 1);
        assert_eq!(endpoint_raygen.len(), 1);
        assert_ne!(endpoint_compute[0].digest, endpoint_raygen[0].digest,
            "stage 27 must compile with VORK_INLINE_FIRST_GUIDES when Vulkan supports built-in compute");
        let outputs_compute = scene.path_stage_units(&target_compute, &programs, FIRST_OUTPUTS_STAGE, false, None, false)?;
        let outputs_raygen = scene.path_stage_units(&target_raygen, &programs, FIRST_OUTPUTS_STAGE, false, None, false)?;
        assert_ne!(outputs_compute[0].digest, outputs_raygen[0].digest,
            "FIRST_OUTPUTS_STAGE must match VORK_INLINE_FIRST_GUIDES with SURFACE_STAGE and stage 27");
        Ok(())
    }

    #[cfg(any(target_os="linux",target_os="windows"))]
    #[test]
    fn callable_free_boundary_and_upkeep_stages_compile_as_vulkan_compute() -> anyhow::Result<()> {
        use crate::slang_forward::{PathTarget, SlangScene};
        let store = tempfile::tempdir()?;
        let mut target = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store.path().into()));
        target.check_spirv_shape = true;
        let programs = crate::programs::Programs::default();
        let mut scene = SlangScene::queued_mesh();
        scene.boundary_compute = true;
        let boundary = scene.path_stage_units(&target, &programs, 14, false, None, false)?;
        assert_eq!(boundary.len(), 1);
        assert!(boundary[0].builtin_compute, "callable-free mode 14 must compile as Vulkan compute");
        let prefix = scene.path_stage_units(&target, &programs, 10, false, None, false)?;
        assert_eq!(prefix.len(), 1);
        assert!(prefix[0].builtin_compute, "mode 10 must compile as Vulkan compute");
        let mut resolve_scene = SlangScene::queued_mesh();
        resolve_scene.thin_sheet_connection = true;
        resolve_scene.pane_connection = true;
        let resolve = resolve_scene.path_stage_units(&target, &programs, 9, false, None, false)?;
        assert_eq!(resolve.len(), 1);
        assert!(resolve[0].builtin_compute, "mode 9 with thin_sheet/pane ray queries must pass SPIR-V checks on Vulkan compute");
        let jobs = setup_jobs(wgpu::Backend::Vulkan, &[], false)?;
        assert!(jobs.iter().any(|(s, m, _)| *m == 14 && s.boundary_compute && !s.boundary_constant_only), "Vulkan setup must warm compute mode 14");
        assert!(jobs.iter().any(|(s, m, _)| *m == 14 && s.boundary_constant_only && !s.boundary_no_contacts), "Vulkan setup must warm constant-only mode 14");
        assert!(jobs.iter().any(|(s, m, _)| *m == 14 && s.boundary_no_contacts), "Vulkan setup must warm contact-free constant mode 14");
        assert!(jobs.iter().any(|(s, m, _)| *m == 14 && !s.boundary_compute), "Vulkan setup must warm callable mode 14");
        assert!(jobs.iter().any(|(s, m, _)| *m == crate::slang_forward::BOUNDARY_CONTACT_STAGE && s.boundary_constant_only), "Vulkan setup must warm constant boundary contact stage");
        let metal_jobs = setup_jobs(wgpu::Backend::Metal, &[], false)?;
        assert!(metal_jobs.iter().any(|(s, m, _)| *m == 14 && s.boundary_compute && !s.boundary_constant_only), "Metal setup must warm NoPrograms mode 14");
        assert!(metal_jobs.iter().any(|(s, m, _)| *m == 14 && s.boundary_constant_only && !s.boundary_no_contacts), "Metal setup must warm constant-only mode 14");
        assert!(metal_jobs.iter().any(|(s, m, _)| *m == 14 && s.boundary_no_contacts), "Metal setup must warm contact-free constant mode 14");
        assert!(metal_jobs.iter().any(|(s, m, _)| *m == crate::slang_forward::BOUNDARY_CONTACT_STAGE && s.boundary_constant_only), "Metal setup must warm constant boundary contact stage");

        let mut const_scene = scene.clone();
        const_scene.boundary_constant_only = true;
        let boundary_const = const_scene.path_stage_units(&target, &programs, 14, false, None, false)?;
        assert_eq!(boundary_const.len(), 1);
        assert!(boundary_const[0].builtin_compute);
        assert!(boundary_const[0].bytes.len() < boundary[0].bytes.len(),
            "constant-only mode 14 ({} B) must be smaller than general compute mode 14 ({} B)",
            boundary_const[0].bytes.len(), boundary[0].bytes.len());

        let mut no_contact_scene = const_scene.clone();
        no_contact_scene.boundary_no_contacts = true;
        let boundary_no_contacts = no_contact_scene.path_stage_units(&target, &programs, 14, false, None, false)?;
        assert_eq!(boundary_no_contacts.len(), 1);
        assert!(boundary_no_contacts[0].builtin_compute);

        let boundary_contact = const_scene.path_stage_units(&target, &programs, crate::slang_forward::BOUNDARY_CONTACT_STAGE, false, None, false)?;
        assert_eq!(boundary_contact.len(), 1);
        assert!(boundary_contact[0].builtin_compute);
        assert!(boundary_const[0].bytes.len() < boundary_contact[0].bytes.len(),
            "ray-query-free mode 14 ({} B) must be smaller than contact-capable stage 28 ({} B)",
            boundary_const[0].bytes.len(), boundary_contact[0].bytes.len());
        let attenuate = scene.path_stage_units(&target, &programs, 16, false, None, false)?;
        assert_eq!(attenuate.len(), 1);
        assert!(attenuate[0].builtin_compute, "mode 16 attenuate_connection must compile as Vulkan compute");

        let metal_target = PathTarget::for_keys(true, false, crate::disk_cache::Store::for_test(store.path().into()));
        let metal_const = const_scene.path_stage_units(&metal_target, &programs, 14, false, None, false)?;
        assert_eq!(metal_const.len(), 1);
        assert!(!metal_const[0].callable_table, "callable-free mode 14 on Metal must not emit a callable table");
        let metal_contact = const_scene.path_stage_units(&metal_target, &programs, crate::slang_forward::BOUNDARY_CONTACT_STAGE, false, None, false)?;
        assert_eq!(metal_contact.len(), 1);
        assert!(!metal_contact[0].callable_table, "boundary contact stage on Metal must not emit a callable table");
        let metal_attenuate = scene.path_stage_units(&metal_target, &programs, 16, false, None, false)?;
        assert_eq!(metal_attenuate.len(), 1);
        assert!(!metal_attenuate[0].callable_table, "mode 16 attenuate_connection on Metal must not emit a callable table");
        eprintln!(
            "mode14 SPV bytes: compute={} const_defer={} const_no_contacts={} contact28={} metal_const={}",
            boundary[0].bytes.len(),
            boundary_const[0].bytes.len(),
            boundary_no_contacts[0].bytes.len(),
            boundary_contact[0].bytes.len(),
            metal_const[0].bytes.len(),
        );
        Ok(())
    }

    #[cfg(vork_private_tests)]
    #[test]
    fn installed_concentric_glass_shells_retain_positive_surface_clearance() -> anyhow::Result<()> {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/scoreboard3d/fixtures/glass/glass-8.json");
        let mut doc = vork_scene::v2::Scene::from_json(&std::fs::read(&fixture)?)?;
        let mut renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        doc.render.settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Metal] {
            renderer.adapter_info.backend = backend;
            super::INSTALLED_STAGES.set(Some(Vec::new()));
            super::INSTALLED_SOLID_CLEARANCES.set(Some(Vec::new()));
            let _installed = renderer.install(doc.clone(), fixture.parent().unwrap())?;
            let stages = super::INSTALLED_STAGES.take().unwrap();
            let clearances = super::INSTALLED_SOLID_CLEARANCES.take().unwrap();
            assert!(!stages.is_empty());
            assert!(stages.iter().all(|(s, _, _)| s.boundary_compute), "{backend:?}: glass-8 must use callable-free boundary compute");
            assert!(stages.iter().all(|(s, _, _)| s.boundary_constant_only), "{backend:?}: glass-8 must use constant-boundary-only mode 14");
            assert_eq!(clearances.len(), 8);
            for (i, &c) in clearances.iter().enumerate() {
                assert!(c > 0.01, "{backend:?}: concentric glass shell {i} must prove positive surface clearance, got {c}");
            }
            if backend == wgpu::Backend::Vulkan {
                eprintln!("glass-8 clearances: {clearances:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn surface_bvh_distance_separates_concentric_shells_and_detects_contacts() {
        let cube_tris = |half: f32, offset: Vec3| -> Vec<[Vec3; 3]> {
            let v = [
                Vec3::new(-half, -half, -half) + offset, Vec3::new(half, -half, -half) + offset,
                Vec3::new(half, half, -half) + offset, Vec3::new(-half, half, -half) + offset,
                Vec3::new(-half, -half, half) + offset, Vec3::new(half, -half, half) + offset,
                Vec3::new(half, half, half) + offset, Vec3::new(-half, half, half) + offset,
            ];
            let faces = [
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
            ];
            faces.iter().map(|&[a, b, c]| [v[a], v[b], v[c]]).collect()
        };
        // Concentric cubes: AABBs overlap completely, surfaces are separated by 0.2.
        let outer = SolidSurfaceBvh::build(cube_tris(1.0, Vec3::ZERO)).unwrap();
        let inner = SolidSurfaceBvh::build(cube_tris(0.8, Vec3::ZERO)).unwrap();
        let d = bvh_min_dist_sq(&outer, &inner, 65_536).sqrt();
        assert!((d - 0.2).abs() < 1e-4, "expected 0.2 surface distance, got {d}");

        // Piercing cubes (overlapping faces): exact distance must be 0.
        let piercing = SolidSurfaceBvh::build(cube_tris(1.0, Vec3::new(0.5, 0.0, 0.0))).unwrap();
        assert_eq!(bvh_min_dist_sq(&outer, &piercing, 65_536), 0.0);

        // Touching face-to-face cubes: exact distance must be 0.
        let touching = SolidSurfaceBvh::build(cube_tris(1.0, Vec3::new(2.0, 0.0, 0.0))).unwrap();
        assert_eq!(bvh_min_dist_sq(&outer, &touching, 65_536), 0.0);

        // Coplanar overlapping triangles: exact distance must be 0.
        let t_outer = SolidSurfaceBvh::build(vec![[Vec3::new(-2., -2., 0.), Vec3::new(2., -2., 0.), Vec3::new(0., 2., 0.)]]).unwrap();
        let t_inner = SolidSurfaceBvh::build(vec![[Vec3::new(-0.5, -0.5, 0.), Vec3::new(0.5, -0.5, 0.), Vec3::new(0., 0.5, 0.)]]).unwrap();
        assert_eq!(bvh_min_dist_sq(&t_outer, &t_inner, 65_536), 0.0);

        // Parallel offset triangles: distance equals z gap.
        let t_shift = SolidSurfaceBvh::build(vec![[Vec3::new(-0.5, -0.5, 0.35), Vec3::new(0.5, -0.5, 0.35), Vec3::new(0., 0.5, 0.35)]]).unwrap();
        let dz = bvh_min_dist_sq(&t_outer, &t_shift, 65_536).sqrt();
        assert!((dz - 0.35).abs() < 1e-5, "expected 0.35, got {dz}");
    }

    #[test]
    fn stage_callable_mask_and_replace_surface_handle_multi_program_scenes() -> anyhow::Result<()> {
        use crate::passes::path::stages::FIRST_OUTPUTS_STAGE;
        use crate::slang_forward::{AUTHORED_SURFACE_STAGE, CLOSEST_STAGE, SHADOW_SHADING_STAGE};
        use serde_json::json;
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false })))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let mut programs_json = serde_json::Map::new();
        let mut materials_json = serde_json::Map::new();
        let mut nodes = vec![
            json!({"type":"camera", "translation":[0,0,5]}),
            json!({"type":"light", "shape":"environment", "energy":1}),
        ];
        for i in 0..4 {
            let name = format!("p{i}");
            let src = if i == 0 {
                "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = float3(0.5); c.transmission_weight = 1.0; c.specular_ior = 1.5; c.geometry_opacity = 1.0; return c; }".to_string()
            } else if i == 1 {
                "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = float3(0.2); c.emission_luminance = 2.0; c.emission_color = float3(1.0); c.geometry_opacity = 1.0; return c; }".to_string()
            } else {
                format!("import vork; struct Inputs {{}}; Closure surface(ShadingContext ctx, Inputs i) {{ Closure c = {{}}; c.base_color = float3(0.{i}, 0.2, 0.3); c.geometry_opacity = 1.0; return c; }}")
            };
            programs_json.insert(name.clone(), json!({"source": src}));
            materials_json.insert(name.clone(), json!({"program": name}));
            nodes.push(json!({"type":"mesh", "geometry":"tri", "materials":[name], "translation":[i as f32 * 2.0, 0.0, 0.0]}));
        }
        let mut doc: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "geometry": {"tri": {"topology": "triangles", "attributes": {"POSITION": {
                "type": "vec3", "data": [[-0.5, -0.5, 0], [0.5, -0.5, 0], [0, 0.5, 0]]}}}},
            "programs": programs_json,
            "materials": materials_json,
            "nodes": nodes
        }))?;
        doc.render.settings = settings;
        super::INSTALLED_STAGES.set(Some(Vec::new()));
        let res = renderer.install(doc, std::path::Path::new("."));
        let installed = super::INSTALLED_STAGES.take().unwrap();
        res?;
        let (scene, programs, queues) = installed.into_iter().next().expect("installed path stage");
        assert!(queues.authored_surface);
        // CLOSEST_STAGE, shadow_trace (3), and AOV-free FIRST_OUTPUTS_STAGE (with inline first guides) need zero callables.
        for stage in [CLOSEST_STAGE, 3, FIRST_OUTPUTS_STAGE] {
            let mask = programs.stage_callable_mask(stage, queues, scene.procedural_hits, false, true,
                &scene.shadow_surface_programs, &scene.solid_surface_programs, &scene.endpoint_surface_programs);
            assert!(mask.iter().all(|&keep| !keep), "stage {stage} should need 0 callables, got {mask:?}");
        }
        // Without inline first guides or when scene AOVs are requested, every authored
        // surface can reach first_hit_outputs and invoke CallShader(tag - 1).
        for (has_aovs, inline_first_guides) in [(false, false), (true, true), (true, false)] {
            let mask = programs.stage_callable_mask(FIRST_OUTPUTS_STAGE, queues,
                scene.procedural_hits, has_aovs, inline_first_guides,
                &scene.shadow_surface_programs, &scene.solid_surface_programs, &scene.endpoint_surface_programs);
            assert_eq!(mask.iter().take(4).filter(|&&k| k).count(), 4,
                "FIRST_OUTPUTS_STAGE must keep all authored surface callables when has_aovs={has_aovs}, inline_first_guides={inline_first_guides}: {mask:?}");
        }
        // AUTHORED_SURFACE_STAGE needs all 4 surface callables; stage 22 needs only the emission callable.
        let authored_mask = programs.stage_callable_mask(AUTHORED_SURFACE_STAGE, queues,
            scene.procedural_hits, false, true,
            &scene.shadow_surface_programs, &scene.solid_surface_programs, &scene.endpoint_surface_programs);
        assert_eq!(authored_mask.iter().take(4).filter(|&&k| k).count(), 4);
        let shadow_mask = programs.stage_callable_mask(SHADOW_SHADING_STAGE, queues,
            scene.procedural_hits, false, true,
            &scene.shadow_surface_programs, &scene.solid_surface_programs, &scene.endpoint_surface_programs);
        assert!(shadow_mask.iter().filter(|&&k| k).count() <= 1, "only glass should remain in shadow_shade: {shadow_mask:?}");
        // active_stage_slots and mask_stage_units match stage_callable_mask + stage_active_callables.
        assert_eq!(
            super::active_stage_slots(&scene, &programs, queues, true, AUTHORED_SURFACE_STAGE),
            vec![1, 2, 3, 4]
        );
        assert!(super::active_stage_slots(&scene, &programs, queues, true, CLOSEST_STAGE).is_empty());
        let mut restricted = scene.clone();
        restricted.shadow_shade_active_slots = Some([2, 3].into());
        let filtered_shadow = super::active_stage_slots(&restricted, &programs, queues, true, SHADOW_SHADING_STAGE);
        assert!(filtered_shadow.iter().all(|&slot| slot == 2 || slot == 3));
        let mut units: Vec<_> = (0..=programs.callable_count()).map(|i| super::StageCode::new(vec![i as u8 + 1], true)).collect();
        super::mask_stage_units(&scene, &programs, queues, true, CLOSEST_STAGE, CLOSEST_STAGE, &mut units);
        assert!(!units[0].is_unused(), "raygen unit at slot 0 must never be masked");
        assert!(units[1..].iter().all(super::StageCode::is_unused), "masked-out closest callables must become unused");
        let mut authored_units: Vec<_> = (0..=programs.callable_count()).map(|i| super::StageCode::new(vec![i as u8 + 1], true)).collect();
        super::mask_stage_units(&scene, &programs, queues, true, AUTHORED_SURFACE_STAGE, AUTHORED_SURFACE_STAGE, &mut authored_units);
        assert!(authored_units[1..=4].iter().all(|u| !u.is_unused()), "kept authored surface slots must stay active");
        // In-place surface replacement succeeds on every compiled slot regardless of new identity order.
        let compiled_len = programs.compiled_surface_count();
        assert_eq!(compiled_len, 4);
        let original: Vec<_> = (1..=compiled_len as u32).map(|id| programs.compiled_surface(id)).collect();
        for idx in 0..compiled_len {
            let mut copy = programs.callable_bank();
            let replacement = original[(idx + 1) % compiled_len].clone();
            let replaced = copy.replace_surface(&original[idx], replacement);
            assert!(replaced.is_some(), "replace_surface must succeed for slot {idx} regardless of blake3 hash order");
        }
        Ok(())
    }

    #[test]
    fn medium_first_outputs_coverage_uses_mesh_coverage_call_for_triangles() -> anyhow::Result<()> {
        use super::MediumFirstOutputs;
        use serde_json::json;
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false })))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let opacity_src = r#"
            import vork;
            struct Inputs { Attribute<float2> uv; };
            Closure surface(ShadingContext ctx, Inputs i) {
                float2 uv = read_attribute(i.uv, ctx).value;
                Closure c = {};
                c.base_color = float3(uv.x, uv.y, 0.5);
                c.geometry_thin_walled = true;
                c.geometry_opacity = 0.5;
                return c;
            }
        "#;
        let mist_src = r#"
            import vork;
            struct Inputs {};
            MediumCoefficients medium(MediumContext ctx, Inputs i) {
                MediumCoefficients m = {};
                m.scattering = float3(0.05);
                m.absorption = float3(0.01);
                return m;
            }
        "#;
        let mut doc: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "geometry": {
                "sheet": {
                    "topology": "triangles",
                    "attributes": {
                        "POSITION": {"type": "vec3", "data": [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]},
                        "TEXCOORD_0": {"type": "vec2", "data": [[0, 0], [1, 0], [0.5, 1]]}
                    }
                },
                "mist_box": {
                    "topology": "triangles",
                    "attributes": {
                        "POSITION": {"type": "vec3", "data": [
                            [-5, -5, -5], [5, -5, -5], [0, 5, -5], [0, 0, 5]
                        ]}
                    },
                    "indices": {"type": "u32", "data": [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]}
                },
                "water_box": {
                    "topology": "triangles",
                    "attributes": {
                        "POSITION": {"type": "vec3", "data": [
                            [-1, -1, -1], [1, -1, -1], [0, 1, -1], [0, 0, 1]
                        ]}
                    },
                    "indices": {"type": "u32", "data": [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]}
                },
                "pts": {
                    "topology": "points",
                    "attributes": {"POSITION": {"type": "vec3", "data": [[0, 0, 50]]}},
                    "widths": {"type": "f32", "data": [0.1]}
                }
            },
            "programs": {
                "waterfall": {"source": opacity_src},
                "mist": {"source": mist_src}
            },
            "materials": {
                "mat_waterfall": {"program": "waterfall", "inputs": {"uv": {"attribute": "TEXCOORD_0"}}},
                "mat_mist": {"program": "mist"},
                "mat_water": {"program": "std/openpbr", "inputs": {"transmission_weight": 1.0, "specular_ior": 1.333}},
                "mat_pt": {"program": "std/openpbr"}
            },
            "nodes": [
                {"type": "camera", "translation": [0, 0, 4]},
                {"type": "light", "shape": "environment", "energy": 1},
                {"type": "mesh", "geometry": "mist_box", "materials": ["mat_mist"]},
                {"type": "mesh", "geometry": "water_box", "translation": [0, -1, 0], "materials": ["mat_water"]},
                {"type": "mesh", "geometry": "sheet", "materials": ["mat_waterfall"]},
                {"type": "mesh", "geometry": "pts", "materials": ["mat_pt"]}
            ]
        }))?;
        doc.render.settings = settings;
        super::INSTALLED_STAGES.set(Some(Vec::new()));
        let guides = renderer.install(doc.clone(), std::path::Path::new("."));
        let installed = super::INSTALLED_STAGES.take().unwrap();
        drop(guides?);
        let (_, _, guides) = installed.into_iter().next().expect("installed path stage");
        assert!(guides.medium && guides.solid);
        assert_eq!(guides.first_output_stage(), super::stages::FIRST_OUTPUTS_STAGE);
        assert_eq!(guides.interior_copies(true), 1);

        let mut unwritten = doc.clone();
        unwritten.render.settings.disable_denoiser();
        unwritten.render.aovs.push(vork_scene::v2::from_test_value(json!({"name":"unused","type":"value"}))?);
        let mut readback = crate::InstallOptions::default();
        readback.readback.aovs = true;
        // Merely listing a matte type does not request its readback.
        readback.cryptomatte.push(crate::CryptoType::Object);
        readback.readback.cryptomatte = false;
        super::INSTALLED_STAGES.set(Some(Vec::new()));
        let result = renderer.install_with_options(unwritten, std::path::Path::new("."), readback);
        let installed = super::INSTALLED_STAGES.take().unwrap();
        drop(result?);
        let (_, _, queues) = installed.into_iter().next().expect("installed path stage");
        assert!(!queues.installs(super::stages::FIRST_OUTPUTS_STAGE, true));

        super::INSTALLED_STAGES.set(Some(Vec::new()));
        let mut options = crate::InstallOptions::default();
        options.cryptomatte.push(crate::CryptoType::Object);
        options.readback.cryptomatte = true;
        let res = renderer.install_with_options(doc, std::path::Path::new("."), options);
        let installed = super::INSTALLED_STAGES.take().unwrap();
        res?;
        let (scene, programs, queues) = installed.into_iter().next().expect("installed path stage");
        assert!(queues.medium && queues.solid && scene.procedural_hits);
        assert!(queues.first_outputs == Some(MediumFirstOutputs::Coverage));
        let stage55 = MediumFirstOutputs::Coverage as u32;
        let mask = programs.stage_callable_mask(stage55, queues,
            scene.procedural_hits, false, true,
            &scene.shadow_surface_programs, &scene.solid_surface_programs, &scene.endpoint_surface_programs);
        let cov_slot = programs.callable_slots()[0][0];
        assert_ne!(cov_slot, u32::MAX, "fractional authored opacity material must emit a MeshCoverageCall slot");
        assert!(mask[0], "stage 55 must keep surface callable slot");
        assert!(mask[cov_slot as usize], "stage 55 must keep MeshCoverageCall slot for triangle candidates");

        let store = tempfile::tempdir()?;
        let target = crate::slang_forward::PathTarget::for_keys(false, true,
            crate::disk_cache::Store::for_test(store.path().into()));
        let keys = scene.path_stage_unit_keys(&target, &programs, stage55, false)?;
        let raygen_key = keys[0].as_deref().expect("fixed stage 55 raygen key");
        assert!(!raygen_key.contains("VORK_MEDIUM_CAMERA_COVERAGE"),
            "stage 55 must not route triangle coverage through SurfaceCall while CandidateQuery is live: {raygen_key}");
        Ok(())
    }

    #[test]
    fn medium_first_outputs_stage_callable_mask_drops_emission_and_lit_slots() -> anyhow::Result<()> {
        use super::{MediumFirstOutputs, stages::FIRST_OUTPUTS_STAGE};
        use serde_json::json;
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false })))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let cov_src = r#"
            import vork;
            struct Inputs {};
            Closure surface(ShadingContext ctx, Inputs i) {
                Closure c = {};
                c.base_color = float3(0.4, 0.5, 0.6);
                c.geometry_thin_walled = true;
                c.geometry_opacity = 0.5;
                return c;
            }
        "#;
        let emit_src = r#"
            import vork;
            struct Inputs {};
            Closure surface(ShadingContext ctx, Inputs i) {
                Closure c = {};
                c.base_color = float3(0.2);
                c.emission_luminance = 2.0;
                c.emission_color = float3(1.0);
                c.geometry_opacity = 1.0;
                return c;
            }
        "#;
        let lit_src = r#"
            import vork;
            struct Inputs {};
            Closure surface(ShadingContext ctx, Inputs i) {
                Closure c = {};
                c.base_color = float3(0.7, 0.3, 0.2);
                c.geometry_opacity = 1.0;
                return c;
            }
            Closure lit(ShadingContext ctx, Inputs i, Lighting l) {
                return unlit(l.color);
            }
        "#;
        let mut doc: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "geometry": {"tri": {"topology": "triangles", "attributes": {"POSITION": {
                "type": "vec3", "data": [[-0.5, -0.5, 0], [0.5, -0.5, 0], [0, 0.5, 0]]}}}},
            "programs": {
                "p_cov": {"source": cov_src},
                "p_emit": {"source": emit_src},
                "p_lit": {"source": lit_src}
            },
            "materials": {
                "m_cov": {"program": "p_cov"},
                "m_emit": {"program": "p_emit"},
                "m_lit": {"program": "p_lit"}
            },
            "nodes": [
                {"type": "camera", "translation": [0, 0, 5]},
                {"type": "light", "shape": "environment", "energy": 1},
                {"type": "mesh", "geometry": "tri", "materials": ["m_cov"], "translation": [-2.0, 0.0, 0.0]},
                {"type": "mesh", "geometry": "tri", "materials": ["m_emit"], "translation": [0.0, 0.0, 0.0]},
                {"type": "mesh", "geometry": "tri", "materials": ["m_lit"], "translation": [2.0, 0.0, 0.0]}
            ]
        }))?;
        doc.render.settings = settings;
        super::INSTALLED_STAGES.set(Some(Vec::new()));
        let res = renderer.install(doc, std::path::Path::new("."));
        let installed = super::INSTALLED_STAGES.take().unwrap();
        res?;
        let (scene, programs, queues) = installed.into_iter().next().expect("installed path stage");
        let compiled_len = programs.compiled_surface_count();
        assert_eq!(compiled_len, 3);
        let slots = programs.callable_slots();
        let cov_slots: Vec<usize> = slots.iter().filter_map(|s| (s[0] != u32::MAX).then_some(s[0] as usize)).collect();
        let emit_slots: Vec<usize> = slots.iter().filter_map(|s| (s[1] != u32::MAX).then_some(s[1] as usize)).collect();
        let lit_slots: Vec<usize> = slots.iter().filter_map(|s| (s[2] != u32::MAX).then_some(s[2] as usize)).collect();
        assert!(!cov_slots.is_empty(), "expected at least one coverage callable slot: {slots:?}");
        assert!(!emit_slots.is_empty(), "expected at least one emission callable slot: {slots:?}");
        assert!(!lit_slots.is_empty(), "expected at least one lit callable slot: {slots:?}");

        // Stage 55 (MediumFirstOutputs::Coverage): keeps surface + coverage slots, drops emission + lit slots.
        let mask55 = programs.stage_callable_mask(MediumFirstOutputs::Coverage as u32, queues,
            scene.procedural_hits, false, true,
            &scene.shadow_surface_programs, &scene.solid_surface_programs, &scene.endpoint_surface_programs);
        for i in 0..compiled_len {
            assert!(mask55[i], "stage 55 must keep surface slot {i}: {mask55:?}");
        }
        for &slot in &cov_slots {
            assert!(mask55[slot], "stage 55 must keep coverage slot {slot}: {mask55:?}");
        }
        for &slot in &emit_slots {
            assert!(!mask55[slot], "stage 55 must drop emission slot {slot}: {mask55:?}");
        }
        for &slot in &lit_slots {
            assert!(!mask55[slot], "stage 55 must drop lit slot {slot}: {mask55:?}");
        }

        // Stage 56 (MediumFirstOutputs::Opaque): material_table is false, keeps zero callables.
        let mask56 = programs.stage_callable_mask(MediumFirstOutputs::Opaque as u32, queues,
            scene.procedural_hits, false, true,
            &scene.shadow_surface_programs, &scene.solid_surface_programs, &scene.endpoint_surface_programs);
        assert!(mask56.iter().all(|&keep| !keep), "stage 56 (Opaque) must keep 0 callables: {mask56:?}");

        // Stage 57 (MediumFirstOutputs::TriangleGuides): Coverage = NoPrograms, keeps only surface slots.
        let mask57 = programs.stage_callable_mask(MediumFirstOutputs::TriangleGuides as u32, queues,
            scene.procedural_hits, false, true,
            &scene.shadow_surface_programs, &scene.solid_surface_programs, &scene.endpoint_surface_programs);
        for i in 0..compiled_len {
            assert!(mask57[i], "stage 57 must keep surface slot {i}: {mask57:?}");
        }
        for &slot in cov_slots.iter().chain(&emit_slots).chain(&lit_slots) {
            assert!(!mask57[slot], "stage 57 must drop non-surface slot {slot}: {mask57:?}");
        }

        // Stage 30 (FIRST_OUTPUTS_STAGE): keeps surface slots only when !inline_first_guides || has_aovs.
        let mask30_inline = programs.stage_callable_mask(FIRST_OUTPUTS_STAGE, queues,
            scene.procedural_hits, false, true,
            &scene.shadow_surface_programs, &scene.solid_surface_programs, &scene.endpoint_surface_programs);
        assert!(mask30_inline.iter().all(|&keep| !keep), "stage 30 inline without AOVs must keep 0 callables: {mask30_inline:?}");
        let mask30_aov = programs.stage_callable_mask(FIRST_OUTPUTS_STAGE, queues,
            scene.procedural_hits, true, true,
            &scene.shadow_surface_programs, &scene.solid_surface_programs, &scene.endpoint_surface_programs);
        for i in 0..compiled_len {
            assert!(mask30_aov[i], "stage 30 with AOVs must keep surface slot {i}: {mask30_aov:?}");
        }
        for &slot in cov_slots.iter().chain(&emit_slots).chain(&lit_slots) {
            assert!(!mask30_aov[slot], "stage 30 with AOVs must drop non-surface slot {slot}: {mask30_aov:?}");
        }
        Ok(())
    }

    #[test]
    fn medium_slots_balance_locality_and_refill_within_device_limits() {
        use super::medium_slots;
        assert_eq!(medium_slots(120000, 800000, None), 120000);
        assert_eq!(medium_slots(120000, 800000, Some(8)), 120000);
        assert!(medium_slots(120000, 800000, Some(48)) > 120000);
        assert_eq!(medium_slots(1000, 3000, Some(48)), 3000);
        assert_eq!(medium_slots(0, 0, Some(u32::MAX)), 0);
    }

    #[test]
    fn batched_live_slots_bound_multi_sample_frames_without_shrinking_single_sample_tiles() {
        let bound = SlotBound { dispatch: MAX_LIVE_SLOTS, batch: 64 };
        // Small preview frames still batch multiple samples within MAX_BATCHED_LIVE_SLOTS.
        assert_eq!(bound.batch_for(512 * 288), 5);
        assert_eq!(bound.live(512 * 288), 5 * 512 * 288);
        assert_eq!(bound.batch_for(640 * 360), 3);
        assert_eq!(bound.live(640 * 360), 3 * 640 * 360);
        // 960x540 already fills the batched slot bound with a single sample plane.
        assert_eq!(bound.batch_for(960 * 540), 1);
        assert_eq!(bound.live(960 * 540), 960 * 540);
        // Large frames keep the full single-sample MAX_LIVE_SLOTS tiling capacity.
        assert_eq!(bound.batch_for(1280 * 720), 1);
        assert_eq!(bound.live(1280 * 720), 1280 * 720);
        assert_eq!(bound.batch_for(1920 * 1080), 1);
        assert_eq!(bound.live(1920 * 1080), u64::from(MAX_LIVE_SLOTS));
        // Dispatch limits smaller than MAX_BATCHED_LIVE_SLOTS and single-sample frames are respected.
        let small = SlotBound { dispatch: 262_144, batch: 16 };
        assert_eq!(small.batch_for(512 * 288), 1);
        assert_eq!(small.live(512 * 288), 512 * 288);
        assert_eq!(small.batch_for(320 * 180), 4);
        assert_eq!(small.live(320 * 180), 4 * 320 * 180);
        assert_eq!(SlotBound { dispatch: MAX_LIVE_SLOTS, batch: 1 }.batch_for(512 * 288), 1);
        assert_eq!(bound.batch_for(0), 1);
        assert_eq!(bound.live(0), 0);

        // StateLayout::batch_size under MAX_BATCHED_LIVE_SLOTS agrees with SlotBound::batch_for.
        let layout = pool::StateLayout { planes: 204, buckets: 2, header_words: 1000 };
        let state_budget = u64::from(u32::MAX);
        let capacity = layout.capacity(MAX_LIVE_SLOTS, state_budget);
        assert_eq!(capacity, MAX_LIVE_SLOTS);
        let batched_capacity = capacity.min(MAX_BATCHED_LIVE_SLOTS);
        assert_eq!(layout.batch_size(batched_capacity, 512 * 288, 12, state_budget, bound.batch_for(512 * 288)), 5);
        assert_eq!(layout.batch_size(batched_capacity, 960 * 540, 12, state_budget, bound.batch_for(960 * 540)), 1);
    }
    #[test]
    fn shadow_filter_program_without_coverage_callable_installs_without_overflow() -> anyhow::Result<()> {
        use serde_json::json;
        let mut renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let cases = [
            (
                "thin_transmissive",
                "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { \
                 Closure c = {}; c.base_weight = 0.0; c.transmission_weight = 1.0; \
                 c.specular_roughness = 0.0; c.specular_ior = 1.0; \
                 c.geometry_thin_walled = true; c.geometry_opacity = 1.0; return c; }",
            ),
            (
                "surface_and_lit",
                "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { \
                 return unlit(float3(0.0)); } \
                 Closure lit(ShadingContext ctx, Inputs i, Lighting light) { \
                 return unlit(ctx.POSITION.x > 0.5 ? float3(1.0) : float3(0.0)); }",
            ),
        ];
        for (label, source) in cases {
            let mut doc: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
                "version": 2,
                "geometry": {"tri": {"topology": "triangles", "attributes": {"POSITION": {
                    "type": "vec3", "data": [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]}}}},
                "programs": {"p": {"source": source}},
                "materials": {"m": {"program": "p"}},
                "nodes": [
                    {"type": "camera", "translation": [0, 0, 3]},
                    {"type": "light", "shape": "environment", "energy": 1},
                    {"type": "mesh", "geometry": "tri", "materials": ["m"]}
                ]
            }))?;
            doc.render.settings = settings.clone();
            super::INSTALLED_STAGES.set(Some(Vec::new()));
            let res = renderer.install(doc, std::path::Path::new("."));
            let installed = super::INSTALLED_STAGES.take().unwrap_or_default();
            res?;
            let (scene, programs, _) = installed
                .into_iter()
                .next()
                .expect("installed path stage");
            assert_eq!(
                programs.callable_slots()[0][0],
                u32::MAX,
                "{label}: expected no coverage callable slot"
            );
            assert!(
                scene.shadow_filter_programs.contains(&1),
                "{label}: expected program 1 in shadow_filter_programs"
            );
            assert_eq!(
                scene.shadow_active_slots,
                Some(Default::default()),
                "{label}: shadow trace slots should stay empty without a coverage callable"
            );
            assert_eq!(
                scene.shadow_shade_active_slots,
                Some([1].into()),
                "{label}: shadow shade slots should keep the surface program slot"
            );
        }
        Ok(())
    }

    #[test]
    fn photon_caustics_requires_matte_receiver_and_allows_batching() -> anyhow::Result<()> {
        use serde_json::json;
        let mut renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let tri = json!({
            "topology": "triangles",
            "attributes": {"POSITION": {"type": "vec3", "data": [[-1, 0, -1], [1, 0, -1], [0, 0, 1]]}}
        });
        let tet = json!({
            "topology": "triangles",
            "attributes": {"POSITION": {"type": "vec3", "data": [
                [-0.5, 0.3, -0.5], [0.5, 0.3, -0.5], [0.0, 0.3, 0.5],
                [-0.5, 0.3, -0.5], [0.0, 0.6, 0.0], [0.5, 0.3, -0.5],
                [0.5, 0.3, -0.5], [0.0, 0.6, 0.0], [0.0, 0.3, 0.5],
                [0.0, 0.3, 0.5], [0.0, 0.6, 0.0], [-0.5, 0.3, -0.5]
            ]}}
        });
        let mut glass_only: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "geometry": {"slab": tet},
            "programs": {
                "hero": {
                    "source": "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_weight = 0.; c.transmission_weight = 1.; c.specular_roughness = 0.02; return c; }"
                }
            },
            "materials": {"glass": {"program": "hero"}},
            "nodes": [
                {"type": "camera", "translation": [0, 0, 5]},
                {"type": "light", "shape": "sun", "energy": 2},
                {"type": "mesh", "geometry": "slab", "materials": ["glass"]}
            ]
        }))?;
        glass_only.render.settings = settings.clone();
        super::INSTALLED_STAGES.set(Some(Vec::new()));
        let installed_glass = renderer.install(glass_only, std::path::Path::new("."))?;
        let _ = super::INSTALLED_STAGES.take();
        assert!(!installed_glass.photon_caustics, "glass-only scene without matte receivers must not enable photon caustics");

        let mut glass_and_floor: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "geometry": {"slab": tet, "floor": tri},
            "materials": {
                "glass": {"inputs": {"transmission_weight": 1, "specular_roughness": 0, "specular_ior": 1.5}},
                "white": {"inputs": {"base_color": [0.7, 0.7, 0.7], "specular_roughness": 0.9}}
            },
            "nodes": [
                {"type": "camera", "translation": [0, 1.1, 2.2]},
                {"type": "light", "shape": "point", "translation": [0, 1.6, 0], "radius": 0.03, "energy": 40},
                {"type": "mesh", "geometry": "slab", "materials": ["glass"]},
                {"type": "mesh", "geometry": "floor", "materials": ["white"]}
            ],
            "render": {"resolution": [512, 288]}
        }))?;
        glass_and_floor.render.settings = settings;
        let installed_slab = renderer.install(glass_and_floor, std::path::Path::new("."))?;
        assert!(installed_slab.photon_caustics, "glass slab over matte floor with point lamp must enable photon caustics");
        let view = &installed_slab.graph.views.entries[0];
        let batch = super::batch_limit(&installed_slab, &renderer, view);
        assert!(batch > 1, "photon caustics should allow multi-sample batching, got {batch}");
        assert!(batch <= 4, "photon caustics batch should stay bounded for progressive passes, got {batch}");

        let mut gold_and_floor: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "geometry": {"ring": tet, "floor": tri},
            "materials": {
                "gold": {"inputs": {"base_color": [0.97, 0.80, 0.42], "base_metalness": 1.0, "specular_roughness": 0.02}},
                "paper": {"inputs": {"base_color": [0.8, 0.8, 0.8], "specular_roughness": 0.9}}
            },
            "nodes": [
                {"type": "camera", "translation": [0, 1.1, 2.2]},
                {"type": "light", "shape": "sun", "energy": 6},
                {"type": "light", "shape": "point", "translation": [0, 1.5, 0], "energy": 20},
                {"type": "mesh", "geometry": "ring", "materials": ["gold"]},
                {"type": "mesh", "geometry": "floor", "materials": ["paper"]}
            ],
            "render": {"resolution": [512, 288]}
        }))?;
        gold_and_floor.render.settings = installed_slab.render.settings.clone();
        super::INSTALLED_STAGES.set(Some(Vec::new()));
        let installed_gold = renderer.install(gold_and_floor, std::path::Path::new("."))?;
        let stages_gold = super::INSTALLED_STAGES.take().unwrap_or_default();
        assert!(installed_gold.photon_caustics, "polished metal over matte floor with sun must enable photon caustics");
        assert!(!stages_gold.is_empty() && stages_gold.iter().all(|(scene, _, _)| !scene.shared_lamp_hits),
            "multi-light metal photon scene must clear shared_lamp_hits so boundary records stay disjoint");

        let mut semi_metal_and_floor: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "geometry": {"ring": tet, "floor": tri},
            "materials": {
                "semi": {"inputs": {"base_color": [0.8, 0.8, 0.8], "base_metalness": 0.7, "specular_roughness": 0.02}},
                "paper": {"inputs": {"base_color": [0.8, 0.8, 0.8], "specular_roughness": 0.9}}
            },
            "nodes": [
                {"type": "camera", "translation": [0, 1.1, 2.2]},
                {"type": "light", "shape": "sun", "energy": 6},
                {"type": "mesh", "geometry": "ring", "materials": ["semi"]},
                {"type": "mesh", "geometry": "floor", "materials": ["paper"]}
            ],
            "render": {"resolution": [512, 288]}
        }))?;
        semi_metal_and_floor.render.settings = installed_slab.render.settings.clone();
        let installed_semi = renderer.install(semi_metal_and_floor, std::path::Path::new("."))?;
        assert!(!installed_semi.photon_caustics, "semi-metal receiver (metalness 0.7) must not be a reflective caster");

        let mut rough_metal_and_floor: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "geometry": {"ring": tet, "floor": tri},
            "materials": {
                "brushed": {"inputs": {"base_color": [0.8, 0.8, 0.8], "base_metalness": 1.0, "specular_roughness": 0.45}},
                "paper": {"inputs": {"base_color": [0.8, 0.8, 0.8], "specular_roughness": 0.9}}
            },
            "nodes": [
                {"type": "camera", "translation": [0, 1.1, 2.2]},
                {"type": "light", "shape": "sun", "energy": 6},
                {"type": "mesh", "geometry": "ring", "materials": ["brushed"]},
                {"type": "mesh", "geometry": "floor", "materials": ["paper"]}
            ],
            "render": {"resolution": [512, 288]}
        }))?;
        rough_metal_and_floor.render.settings = installed_slab.render.settings.clone();
        let installed_rough = renderer.install(rough_metal_and_floor, std::path::Path::new("."))?;
        assert!(!installed_rough.photon_caustics, "rough metal (roughness 0.45) must not trigger photon caustics");

        let make_multi_light_gold = |settings| -> anyhow::Result<vork_scene::v2::Scene> {
            let mut s: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
                "version": 2,
                "geometry": {"ring": tet, "floor": tri},
                "materials": {
                    "gold": {"inputs": {"base_color": [0.97, 0.80, 0.42], "base_metalness": 1.0, "specular_roughness": 0.02}},
                    "paper": {"inputs": {"base_color": [0.8, 0.8, 0.8], "specular_roughness": 0.9}}
                },
                "nodes": [
                    {"type": "camera", "translation": [0, 1.1, 2.2]},
                    {"type": "light", "shape": "sun", "energy": 6},
                    {"type": "light", "shape": "point", "translation": [0, 1.5, 0], "energy": 20},
                    {"type": "mesh", "geometry": "ring", "materials": ["gold"]},
                    {"type": "mesh", "geometry": "floor", "materials": ["paper"]}
                ],
                "render": {"resolution": [512, 288]}
            }))?;
            s.render.settings = settings;
            Ok(s)
        };
        let mut reflective_off_settings = installed_slab.render.settings.clone();
        reflective_off_settings.integrator.path_mut().unwrap().quality.caustics.reflective = false;
        super::INSTALLED_STAGES.set(Some(Vec::new()));
        let installed_reflective_off = renderer.install(make_multi_light_gold(reflective_off_settings)?, std::path::Path::new("."))?;
        let stages_reflective_off = super::INSTALLED_STAGES.take().unwrap_or_default();
        assert!(!installed_reflective_off.photon_caustics,
            "conductor-only scene must not enable photon caustics when caustics.reflective=false");
        assert!(stages_reflective_off.iter().any(|(scene, _, _)| scene.shared_lamp_hits),
            "multi-light conductor scene should retain shared_lamp_hits when photon caustics are off");

        let mut zero_glossy_settings = installed_slab.render.settings.clone();
        zero_glossy_settings.integrator.path_mut().unwrap().quality.bounces.glossy = 0;
        let installed_zero_glossy = renderer.install(make_multi_light_gold(zero_glossy_settings)?, std::path::Path::new("."))?;
        assert!(!installed_zero_glossy.photon_caustics,
            "conductor-only scene must not enable photon caustics when bounces.glossy=0");
        Ok(())
    }

    #[test]
    fn split_shadow_keeps_shadow_trace_callable_free_for_alpha_and_opaque_curves() -> anyhow::Result<()> {
        use serde_json::json;
        let mut renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let tri = json!({
            "topology": "triangles",
            "attributes": {"POSITION": {"type": "vec3", "data": [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]}}
        });
        let curves = json!({
            "topology": "curves",
            "attributes": {"POSITION": {"type": "vec3", "data": [[0, 0, -1], [0, 1, -1]]}},
            "widths": {"type": "f32", "data": [0.05, 0.01]},
            "curve_vertex_counts": {"type": "u32", "data": [2]}
        });
        let alpha_source = "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { \
            Closure c = {}; c.base_color = float3(0.2, 0.6, 0.2); c.geometry_opacity = ctx.POSITION.x > 0.0 ? 1.0 : 0.0; return c; }";
        let glass_source = "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { \
            Closure c = {}; c.base_weight = 0.0; c.transmission_weight = 1.0; c.specular_roughness = 0.0; c.geometry_thin_walled = true; return c; }";
        let mut alpha_doc: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "geometry": {"leaf": tri},
            "programs": {"leaf_prog": {"source": alpha_source}},
            "materials": {"leaf_mat": {"program": "leaf_prog"}},
            "nodes": [
                {"type": "camera", "translation": [0, 0, 4]},
                {"type": "light", "shape": "sun", "energy": 2},
                {"type": "mesh", "geometry": "leaf", "materials": ["leaf_mat"]}
            ]
        }))?;
        alpha_doc.render.settings = settings.clone();
        super::INSTALLED_STAGES.set(Some(Vec::new()));
        renderer.install(alpha_doc, std::path::Path::new("."))?;
        let (scene, _, _) = super::INSTALLED_STAGES.take().unwrap_or_default().into_iter().next().expect("alpha install");
        assert!(scene.split_shadow, "alpha-tested triangle scene should use split_shadow on Vulkan");
        assert!(!scene.opaque_procedural_shadow);
        assert_eq!(scene.shadow_active_slots, Some(Default::default()), "split_shadow mode 3 must link zero callables");
        assert!(scene.shadow_shade_active_slots.as_ref().is_some_and(|s| !s.is_empty()));

        let mut curve_doc: vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "geometry": {"pane": tri, "fur": curves},
            "programs": {"glass_prog": {"source": glass_source}},
            "materials": {
                "glass_mat": {"program": "glass_prog"},
                "fur_mat": {"inputs": {"base_color": [0.4, 0.3, 0.2]}}
            },
            "nodes": [
                {"type": "camera", "translation": [0, 0, 4]},
                {"type": "light", "shape": "sun", "energy": 2},
                {"type": "mesh", "geometry": "pane", "materials": ["glass_mat"]},
                {"type": "mesh", "geometry": "fur", "materials": ["fur_mat"]}
            ]
        }))?;
        curve_doc.render.settings = settings;
        super::INSTALLED_STAGES.set(Some(Vec::new()));
        renderer.install(curve_doc, std::path::Path::new("."))?;
        let (scene, _, _) = super::INSTALLED_STAGES.take().unwrap_or_default().into_iter().next().expect("curve install");
        assert!(scene.split_shadow, "opaque-curve + glass scene should use split_shadow on Vulkan");
        assert!(scene.opaque_procedural_shadow, "opaque curves should enable VORK_OPAQUE_PROCEDURAL in split_shadow");
        assert_eq!(scene.shadow_active_slots, Some(Default::default()), "split_shadow curve mode 3 must link zero callables");
        assert!(scene.shadow_shade_active_slots.as_ref().is_some_and(|s| !s.is_empty()));
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn environment_unit_scene_enables_prepass_even_for_constant_setup_image() -> anyhow::Result<()> {
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        let constant_camera = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("constant camera"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let primary = crate::environment_program::Primary {
            spatial: false,
            uses_time: false,
            builtin_image: true,
            modules: vec![("camera_environment".into(), String::new())],
            include: Vec::new(),
            words: Vec::new(),
            layout: vork_slang::InputLayout { fields: Vec::new(), words: 0 },
            material: "world".into(),
            image_data: None,
            constant_camera: Some(constant_camera),
        };
        let slang = super::environment_unit_scene(primary);
        assert!(slang.path_environment_prepass(), "setup environment unit must clear constant_camera so path_environment_unit compiles");
        let mut raygen = super::StageCode::new(vec![1], true);
        raygen.unit = "path_raygen";
        let mut unrelated = super::StageCode::new(vec![2], false);
        unrelated.unit = "path_camera_unit";
        assert!(
            super::ensure_environment_unit_warmed(&[raygen.clone(), unrelated]).is_err(),
            "two unrelated units must not satisfy warm_environment_unit",
        );
        let mut empty_env = super::StageCode::unused();
        empty_env.unit = crate::slang_forward::PATH_ENVIRONMENT_UNIT;
        assert!(
            super::ensure_environment_unit_warmed(&[raygen.clone(), empty_env]).is_err(),
            "unused environment unit must not satisfy warm_environment_unit",
        );
        let mut env_unit = super::StageCode::new(vec![3], false);
        env_unit.unit = crate::slang_forward::PATH_ENVIRONMENT_UNIT;
        super::ensure_environment_unit_warmed(&[raygen, env_unit])?;
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn fixed_surface_photon_and_miss_stages_share_keys_across_curves_and_thin_sheet() -> anyhow::Result<()> {
        let store = tempfile::tempdir()?;
        let programs = crate::programs::Programs::default();
        for metal in [false, true] {
            let target = crate::slang_forward::PathTarget::for_keys(
                metal,
                true,
                crate::disk_cache::Store::for_test(store.path().into()),
            );
            for mode in [
                crate::slang_forward::SURFACE_STAGE,
                crate::slang_forward::AUTHORED_SURFACE_STAGE,
                crate::slang_forward::PHOTON_SURFACE_STAGE,
                crate::slang_forward::PHOTON_GATHER_STAGE,
            ] {
                let mut no_curves = crate::slang_forward::SlangScene::queued_mesh();
                no_curves.native_curves = false;
                let mut with_curves = no_curves.clone();
                with_curves.native_curves = true;
                assert_eq!(
                    no_curves.path_stage_engine_key(&target, &programs, mode, false)?,
                    with_curves.path_stage_engine_key(&target, &programs, mode, false)?,
                    "metal={metal} stage {mode} must share one fixed engine key across native_curves",
                );
            }
            let mut plain_miss = crate::slang_forward::SlangScene::queued_mesh();
            plain_miss.thin_sheet_connection = false;
            let mut thin_miss = plain_miss.clone();
            thin_miss.thin_sheet_connection = true;
            assert_eq!(
                plain_miss.path_stage_engine_key(&target, &programs, 4, false)?,
                thin_miss.path_stage_engine_key(&target, &programs, 4, false)?,
                "metal={metal} stage 4 (shade_miss) must share one fixed engine key across thin_sheet_connection",
            );
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn cancelled_path_stage_build_aborts_before_slang() -> anyhow::Result<()> {
        let store = tempfile::tempdir()?;
        let target = crate::slang_forward::PathTarget::for_keys(
            false,
            true,
            crate::disk_cache::Store::for_test(store.path().into()),
        );
        let programs = crate::programs::Programs::default();
        let scene = crate::slang_forward::SlangScene::queued_mesh();
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let cancel = crate::pipelines::VariantCancel::for_test(flag);
        let err = scene
            .path_stage_units_cancellable(
                &target,
                &programs,
                crate::slang_forward::SURFACE_STAGE,
                false,
                None,
                &cancel,
            )
            .err()
            .expect("pre-cancelled build must abort");
        assert!(err.to_string().contains("cancelled"), "unexpected error: {err:#}");
        assert!(std::fs::read_dir(store.path())?.next().is_none(), "cancelled build must not compile or write cache");
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn vulkan_compute_dispatch_back_covers_live_compute_stages_only() {
        use crate::slang_forward::{AUTHORED_SURFACE_STAGE, CLOSEST_STAGE, PHOTON_GATHER_STAGE, PHOTON_SURFACE_STAGE, SHADOW_STAGE, SURFACE_STAGE};
        assert_eq!(
            super::vulkan_compute_dispatch_back(false, true, false, SURFACE_STAGE, false),
            None
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, false, SURFACE_STAGE, false),
            Some(super::layout::COMPUTE_SURFACE_BACK)
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, false, 14, false),
            None
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, true, false, 14, false),
            Some(super::layout::COMPUTE_BOUNDARY_BACK)
        );
        for rt_stage in [AUTHORED_SURFACE_STAGE, CLOSEST_STAGE, SHADOW_STAGE] {
            assert_eq!(
                super::vulkan_compute_dispatch_back(true, true, false, rt_stage, false),
                None,
                "RT stage {rt_stage} must not receive a compute indirect dispatch slot"
            );
        }
        // Issues #6291, #6302, #6303: non-Blackwell Vulkan keeps compute surface (0/19)
        // and photon gather (20/21), while NVIDIA Blackwell Vulkan dispatches those four
        // stages as ray-generation libraries while keeping PHOTON_SURFACE_STAGE and the
        // other compute stages (5/9/10/11/14/15/16/28) on compute.
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, false, 19, false),
            Some(super::layout::COMPUTE_WALK_EXIT_BACK)
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, false, PHOTON_GATHER_STAGE, false),
            Some(super::layout::COMPUTE_SURFACE_BACK)
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, false, super::layout::MARKER_WALK_EXIT_PHOTON_GATHER, false),
            Some(super::layout::COMPUTE_WALK_EXIT_BACK)
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, true, SURFACE_STAGE, false),
            None
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, true, 19, false),
            None
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, true, PHOTON_GATHER_STAGE, false),
            None
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, true, super::layout::MARKER_WALK_EXIT_PHOTON_GATHER, false),
            None
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, true, PHOTON_SURFACE_STAGE, false),
            Some(super::layout::COMPUTE_SURFACE_BACK)
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, false, true, 9, false),
            Some(super::layout::COMPUTE_SURFACE_BACK)
        );
        assert_eq!(
            super::vulkan_compute_dispatch_back(true, true, true, 14, false),
            Some(super::layout::COMPUTE_BOUNDARY_BACK)
        );
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn blackwell_vulkan_compiles_surface_and_photon_gather_stages_as_raygen() -> anyhow::Result<()> {
        use crate::slang_forward::{PHOTON_GATHER_STAGE, PHOTON_SURFACE_STAGE, PathTarget, SURFACE_STAGE, SlangScene};
        let store_default = tempfile::tempdir()?;
        let store_bw = tempfile::tempdir()?;
        let target_default = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store_default.path().into()));
        let target_bw = PathTarget::for_keys(false, true, crate::disk_cache::Store::for_test(store_bw.path().into()))
            .with_blackwell_vulkan(true);
        let programs = crate::programs::Programs::default();

        let mut scene = SlangScene::queued_mesh();
        scene.setup_catalogue = true;
        scene.native_curves = false;
        scene.path_field_sources = true;

        let entry_execution_model = |bytes: &[u8]| -> Option<u32> {
            let words: Vec<u32> = bytes.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut i = 5;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = words[i] & 0xffff;
                if op == 15 && wc >= 3 { // OpEntryPoint
                    return Some(words[i + 1]);
                }
                i += wc;
            }
            None
        };

        // Non-Blackwell Vulkan keeps GLCompute (5) for SURFACE_STAGE and PHOTON_GATHER_STAGE.
        for (stage, flight) in [(SURFACE_STAGE, false), (SURFACE_STAGE, true), (PHOTON_GATHER_STAGE, false)] {
            let units = scene.path_stage_units(&target_default, &programs, stage, flight, None, false)?;
            assert_eq!(units.len(), 1);
            assert!(units[0].builtin_compute, "non-Blackwell stage {stage} flight={flight} stays compute");
            assert_eq!(entry_execution_model(&units[0].bytes), Some(5)); // GLCompute
        }

        // Blackwell Vulkan compiles SURFACE_STAGE (both flight modes) and PHOTON_GATHER_STAGE
        // as callable-free RayGenerationKHR (5313) while keeping PHOTON_SURFACE_STAGE on GLCompute (5).
        for (stage, flight) in [(SURFACE_STAGE, false), (SURFACE_STAGE, true), (PHOTON_GATHER_STAGE, false)] {
            let units = scene.path_stage_units(&target_bw, &programs, stage, flight, None, false)?;
            assert_eq!(units.len(), 1);
            assert!(!units[0].builtin_compute, "Blackwell stage {stage} flight={flight} must compile as raygen");
            assert_eq!(entry_execution_model(&units[0].bytes), Some(5313)); // RayGenerationKHR
        }

        let bw_photon_surface = scene.path_stage_units(&target_bw, &programs, PHOTON_SURFACE_STAGE, false, None, false)?;
        assert_eq!(bw_photon_surface.len(), 1);
        assert!(bw_photon_surface[0].builtin_compute);
        assert_eq!(entry_execution_model(&bw_photon_surface[0].bytes), Some(5)); // GLCompute
        Ok(())
    }

    #[test]
    fn photon_reservation_checks_actual_minimum_budget() {
        let set = super::pool::StateLayout { planes: 8, buckets: 1, header_words: 4 };
        let map = super::photon_map_words(1, 1, 1);
        let minimum = set.output_start(1) + map;
        let reserve = |budget| super::reserve_photons(0, || super::admit_path_slots(
            1, &set, budget, 1, u64::MAX, 1, false, |_| map));
        assert!(reserve(minimum - 1).is_err());
        assert_eq!(reserve(minimum).unwrap(), 1);
    }

    #[test]
    fn photon_admission_and_allocation_share_resolution_target() {
        use vork_slang::registry::{PHOTON_IDS, PHOTON_RECORD_WORDS};

        // Resolution, sample-count, and spectral sizing branches, including the
        // 2M-pixel and 32-spp HD quality boundaries.
        let ordinary_target = super::photon_target_count(640 * 360, 64, false);
        let spectral_target = super::photon_target_count(640 * 360, 64, true);
        let hd_target = super::photon_target_count(1920 * 1080, 32, false);
        assert_eq!(ordinary_target, 131_072);
        assert_eq!(super::photon_target_count(1600 * 900, 8, false), 131_072);
        assert_eq!(super::photon_target_count(1_999_999, 64, false), 131_072);
        assert_eq!(super::photon_target_count(1920 * 1080, 8, false), 131_072);
        assert_eq!(super::photon_target_count(1920 * 1080, 31, false), 131_072);
        assert_eq!(spectral_target, 262_144);
        assert_eq!(super::photon_target_count(1_999_999, 64, true), 262_144);
        assert_eq!(super::photon_target_count(1920 * 1080, 8, true), 262_144);
        assert_eq!(super::photon_target_count(2_000_000, 32, false), PHOTON_IDS);
        assert_eq!(super::photon_target_count(2_000_000, 32, true), PHOTON_IDS);
        assert_eq!(hd_target, PHOTON_IDS);
        assert_eq!(super::photon_target_count(1920 * 1080, 64, true), PHOTON_IDS);

        // At 524,288 candidate slots (and above), ordinary preview saves 21 MiB
        // and spectral/dispersive preview saves 14 MiB relative to PHOTON_IDS.
        let light_cap = 16usize;
        for candidate in [PHOTON_IDS, PHOTON_IDS + 65_536] {
            let hd_words = super::photon_map_words(light_cap, hd_target, candidate);
            let spectral_words = super::photon_map_words(light_cap, spectral_target, candidate);
            let ordinary_words = super::photon_map_words(light_cap, ordinary_target, candidate);
            assert_eq!(
                (hd_words - ordinary_words) * 4,
                u64::from(PHOTON_IDS - 131_072) * u64::from(PHOTON_RECORD_WORDS) * 4,
            );
            assert_eq!((hd_words - ordinary_words) * 4, 21 << 20);
            assert_eq!(
                (hd_words - spectral_words) * 4,
                u64::from(PHOTON_IDS - 262_144) * u64::from(PHOTON_RECORD_WORDS) * 4,
            );
            assert_eq!((hd_words - spectral_words) * 4, 14 << 20);
        }

        // Admission accounting and buffer allocation agree identically for every
        // sizing branch and candidate slot count.
        let branches = [
            ("ordinary_preview", 800u64 * 600, 64u32, false, 131_072u32),
            ("low_spp_1600x900", 1600u64 * 900, 8u32, false, 131_072u32),
            ("low_spp_1080p", 1920u64 * 1080, 8u32, false, 131_072u32),
            ("spectral_preview", 800u64 * 600, 64u32, true, 262_144u32),
            ("hd_1080p_quality", 1920u64 * 1080, 32u32, false, PHOTON_IDS),
        ];
        for (label, pixels, spp, spectral, expected_target) in branches {
            let target = super::photon_target_count(pixels, spp, spectral);
            assert_eq!(target, expected_target, "{label}");
            for slots in [0u32, 65_536, 131_072, 262_144, 480_000, PHOTON_IDS, 786_432] {
                let admission = super::photon_map_words(light_cap, target, slots);
                let photon_slots = target.min(slots);
                let allocation = super::photon_map_words(light_cap, target, photon_slots);
                assert_eq!(
                    admission, allocation,
                    "{label}: slots={slots} admission words ({admission}) != allocation words ({allocation})"
                );
            }
        }

        // Both non-streaming and streaming capacity searches admit the full
        // candidate count when the budget matches the branch's real allocation,
        // without overcharging for unallocated PHOTON_IDS records.
        let non_stream_ws = super::pool::StateLayout {
            planes: 210,
            buckets: 1,
            header_words: 1_200,
        };
        let stream_ws = super::pool::StateLayout {
            planes: 212,
            buckets: 1,
            header_words: 300,
        };
        let blocker_words = 42u64;
        let transfer_words = 32u64;
        let candidate = PHOTON_IDS;
        let generous_storage = u64::from(u32::MAX);

        for (ws_label, ws) in [("non_stream", &non_stream_ws), ("stream", &stream_ws)] {
            let ord_photons = super::photon_map_words(light_cap, ordinary_target, candidate);
            let spec_photons = super::photon_map_words(light_cap, spectral_target, candidate);
            let hd_photons = super::photon_map_words(light_cap, hd_target, candidate);

            let ord_plan = ws.output_start(candidate) + ord_photons;
            let spec_plan = ws.output_start(candidate) + spec_photons;
            let hd_plan = ws.output_start(candidate) + hd_photons;

            // Plan-memory bound: each branch fits its own exact budget; larger
            // targets drop below candidate on a smaller branch's budget.
            let ord_at_ord = super::admit_path_slots(
                candidate, ws, ord_plan, blocker_words, generous_storage, transfer_words, false,
                |s| super::photon_map_words(light_cap, ordinary_target, s),
            );
            let spec_at_ord = super::admit_path_slots(
                candidate, ws, ord_plan, blocker_words, generous_storage, transfer_words, false,
                |s| super::photon_map_words(light_cap, spectral_target, s),
            );
            let spec_at_spec = super::admit_path_slots(
                candidate, ws, spec_plan, blocker_words, generous_storage, transfer_words, false,
                |s| super::photon_map_words(light_cap, spectral_target, s),
            );
            let hd_at_spec = super::admit_path_slots(
                candidate, ws, spec_plan, blocker_words, generous_storage, transfer_words, false,
                |s| super::photon_map_words(light_cap, hd_target, s),
            );
            let hd_at_hd = super::admit_path_slots(
                candidate, ws, hd_plan, blocker_words, generous_storage, transfer_words, false,
                |s| super::photon_map_words(light_cap, hd_target, s),
            );
            assert_eq!(ord_at_ord, candidate, "{ws_label}: ordinary preview must fit exact ordinary budget");
            assert!(spec_at_ord < candidate, "{ws_label}: spectral preview allocates +7 MiB and must not fit ordinary budget");
            assert_eq!(spec_at_spec, candidate, "{ws_label}: spectral preview must fit exact spectral budget");
            assert!(hd_at_spec < candidate, "{ws_label}: HD allocates +14 MiB and must not fit spectral budget");
            assert_eq!(hd_at_hd, candidate, "{ws_label}: HD must fit exact HD budget");

            // Blocker storage-binding bound: same separation under storage / 4.
            let generous_plan = u64::MAX / 4;
            let ord_storage = (1 + blocker_words * u64::from(candidate) + ord_photons) * 4;
            let spec_storage = (1 + blocker_words * u64::from(candidate) + spec_photons) * 4;
            let hd_storage = (1 + blocker_words * u64::from(candidate) + hd_photons) * 4;

            assert_eq!(
                super::admit_path_slots(
                    candidate, ws, generous_plan, blocker_words, ord_storage, transfer_words, false,
                    |s| super::photon_map_words(light_cap, ordinary_target, s),
                ),
                candidate,
                "{ws_label}: ordinary preview must fit exact blocker storage budget"
            );
            assert!(
                super::admit_path_slots(
                    candidate, ws, generous_plan, blocker_words, ord_storage, transfer_words, false,
                    |s| super::photon_map_words(light_cap, spectral_target, s),
                ) < candidate,
                "{ws_label}: spectral preview must not fit ordinary storage budget"
            );
            assert_eq!(
                super::admit_path_slots(
                    candidate, ws, generous_plan, blocker_words, spec_storage, transfer_words, false,
                    |s| super::photon_map_words(light_cap, spectral_target, s),
                ),
                candidate,
                "{ws_label}: spectral preview must fit exact blocker storage budget"
            );
            assert!(
                super::admit_path_slots(
                    candidate, ws, generous_plan, blocker_words, spec_storage, transfer_words, false,
                    |s| super::photon_map_words(light_cap, hd_target, s),
                ) < candidate,
                "{ws_label}: HD must not fit spectral storage budget"
            );
            assert_eq!(
                super::admit_path_slots(
                    candidate, ws, generous_plan, blocker_words, hd_storage, transfer_words, false,
                    |s| super::photon_map_words(light_cap, hd_target, s),
                ),
                candidate,
                "{ws_label}: HD must fit exact blocker storage budget"
            );
        }
    }

    #[test]
    fn deferred_first_output_matches_the_next_install_without_entering_the_current_trace() {
        for medium in [false, true] {
            for propagation in [false, true] {
                let mut unused = super::StageQueues { medium, propagation, skip_first_stage: true, ..Default::default() };
                unused.plan_first_outputs(false, false, || false);
                let mode = super::stages::FIRST_OUTPUTS_STAGE;
                assert!(!unused.stages(medium).any(|s| s.0 == mode));
                let mut crypto = super::StageQueues { skip_first_stage: false, ..unused };
                crypto.plan_first_outputs(true, false, || false);
                let stage = crypto.stages(medium).find(|s| s.0 == mode).unwrap();
                assert_eq!(unused.deferred_first, Some(stage.1));
                assert_eq!(crypto.deferred_first, None);
                assert_eq!(unused.interior_copies(true), 1);
            }
        }
    }

    #[test]
    fn first_outputs_follow_consumers() {
        let empty = super::FirstOutputs::default();
        assert!(!empty.requested());
        assert!(!empty.stage(false, true, true));
        let guides = super::FirstOutputs { guides: true, ..empty };
        assert!(guides.requested());
        assert!(!guides.replay());
        assert!(!guides.stage(true, false, false));
        assert!(guides.stage(false, false, false));
        assert!(guides.stage(true, true, false));
        assert!(guides.stage(true, false, true));
        for base in [empty, guides] {
            for output in [super::FirstOutputs { authored: true, ..base },
                           super::FirstOutputs { crypto: true, ..base }] {
                assert!(output.replay());
                assert!(output.stage(true, false, false));
            }
        }
    }

    #[test]
    fn photon_light_pass_clears_first_outputs_when_packed_direct_guides_is_active() {
        // Photon light passes clear DIRECT_ACCUMULATE and DIRECT_GUIDES; when packed direct guides
        // omitted FIRST_OUTPUT_PLANES from tail_planes, FIRST_OUTPUTS must also clear on light_pass
        // so reset_all's tail_start check agrees with host queue_layout.z.
        assert!(!super::photon_stage_first_outputs(true, true, true));
        // Camera pass keeps FIRST_OUTPUTS so inline guide accumulation stays active.
        assert!(super::photon_stage_first_outputs(true, false, true));
        // Non-packed first_outputs keeps FIRST_OUTPUT_PLANES in tail_planes, so light_pass keeps FIRST_OUTPUTS.
        assert!(super::photon_stage_first_outputs(true, true, false));
        assert!(!super::photon_stage_first_outputs(false, true, true));
        assert!(!super::photon_stage_first_outputs(false, false, false));
    }

    #[test]
    fn direct_accumulate_keeps_1080p_and_4k_stream_batch_at_64() {
        let output_cap = 64u64 << 20;
        let hd = 1920u64 * 1080;
        let uhd = 3840u64 * 2160;
        // Without direct accumulation, GUIDE_PLANES (11 words/sample) collapses 1080p to 2.
        assert_eq!(super::stream_batch_limit(hd, 11, output_cap, 0), 2);
        // With direct guides only (4 words/sample), 1080p stays at 8.
        assert_eq!(super::stream_batch_limit(hd, 4, output_cap, 0), 8);
        // With direct beauty (4 words/pixel) or packed direct beauty+guides (8 words/pixel), 1080p and 4K reach 64.
        assert_eq!(super::stream_batch_limit(hd, 0, output_cap, 4), 64);
        assert_eq!(super::stream_batch_limit(hd, 0, output_cap, 8), 64);
        assert_eq!(super::stream_batch_limit(uhd, 0, output_cap, 8), 64);
        // Extreme 8K (4 * 35.4M > 64M cap) safely falls back to 1.
        assert_eq!(super::stream_batch_limit(8192 * 4320, 0, output_cap, 4), 1);
        assert_eq!(super::stream_batch_limit(8192 * 4320, 0, output_cap, 8), 1);
    }

    #[test]
    fn spatial_film_windows_keep_photon_intervals_across_resume() {
        let pixels = 1920u64 * 1080;
        let guides = super::layout::GUIDE_PLANES;
        let limit = super::transport_limit(18, true);
        let deferred = super::plan_film(pixels, limit, 64 << 20, false, false, 3,
            guides, 8 + u64::from(guides), true);
        assert_eq!(deferred.batch, 4);
        assert_eq!(deferred.words, pixels * 4 * (8 + u64::from(guides)));
        let launches = |plan: &super::FilmPlan, direct: bool, mut sample: usize| {
            let mut starts = Vec::new();
            let batch = plan.batch as usize;
            while sample < 18 {
                let count = direct.then(|| crate::graph::delivery_count(sample, 18, batch));
                let planes = crate::graph::transport_planes(sample, 18, batch, count);
                if planes > 0 {
                    starts.push((sample, planes));
                    let work = crate::graph::film_windows(pixels, plan.resident)
                        .map(|(_, live)| live * planes as u64).sum::<u64>();
                    assert_eq!(work, pixels * planes as u64);
                }
                sample += count.unwrap_or(1);
            }
            starts
        };
        let full = [(0, 4), (4, 4), (8, 4), (12, 4), (16, 2)];
        assert_eq!(launches(&deferred, false, 0), full);
        // Samples 6 and 7 already have deferred rows from the launch at 4.
        assert_eq!(launches(&deferred, false, 6), full[2..]);
        for (g, packed) in [(0, false), (0, true), (guides, false)] {
            let direct = super::plan_film(pixels, limit, 16 << 20, true, packed, 3, g, 0, true);
            assert!(direct.resident < pixels && direct.words <= 16 << 20);
            assert_eq!(launches(&direct, true, 0), full);
            assert_eq!(launches(&direct, true, 6), [(6, 2), (8, 4), (12, 4), (16, 2)]);
        }
    }

    #[test]
    fn tile_major_stream_work_id_is_exact_bijection() {
        let decode = |id: u32, pixels: u32, batch_planes: u32| -> (u32, u32) {
            let tile_pixels = 32768u32.min(pixels);
            let full_tile_work = tile_pixels * batch_planes;
            let tile = id / full_tile_work;
            let tile_start = tile * tile_pixels;
            let rem_pixels = tile_pixels.min(pixels - tile_start);
            let in_tile = id - tile * full_tile_work;
            (tile_start + (in_tile % rem_pixels), in_tile / rem_pixels)
        };
        for &(pixels, planes) in &[(1920 * 1080u32, 64u32), (32769, 7), (32768, 4), (100, 16), (1, 64)] {
            if pixels <= 40_000 {
                let total = pixels * planes;
                let mut seen = vec![false; total as usize];
                for id in 0..total {
                    let (local, plane) = decode(id, pixels, planes);
                    assert!(local < pixels && plane < planes, "id={id} -> ({local}, {plane})");
                    let key = (plane * pixels + local) as usize;
                    assert!(!seen[key], "duplicate ({local}, {plane}) for pixels={pixels} planes={planes}");
                    seen[key] = true;
                }
                assert!(seen.into_iter().all(|v| v));
            } else {
                // Spot-check first tile, tile boundary, and partial remainder tile at 1080p.
                let total = pixels * planes;
                assert_eq!(decode(0, pixels, planes), (0, 0));
                assert_eq!(decode(32768, pixels, planes), (0, 1));
                assert_eq!(decode(32768 * planes, pixels, planes), (32768, 0));
                let rem_start = (pixels / 32768) * 32768;
                let rem_pixels = pixels - rem_start;
                assert_eq!(decode(rem_start * planes, pixels, planes), (rem_start, 0));
                assert_eq!(decode(rem_start * planes + rem_pixels, pixels, planes), (rem_start, 1));
                assert_eq!(decode(total - 1, pixels, planes), (pixels - 1, planes - 1));
            }
        }
    }
}

#[cfg(test)]
mod film_tests;
