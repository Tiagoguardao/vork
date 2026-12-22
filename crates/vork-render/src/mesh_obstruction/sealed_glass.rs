//! Temporary install diagnostic. Remove once automatic photon transport lights
//! enclosed receivers through solid glass (e-causticbuild, #4283).
use super::*;
use crate::{
    constants::RAY_TRANSMISSION,
    materials::{ClosestCoverage, MaterialRecord},
};
use std::collections::{BTreeSet, HashMap};

const LIGHT_EVENTS: u32 = RAY_DIFFUSE | RAY_SPECULAR | RAY_TRANSMISSION;
const SHELL_RAYS: u32 = RAY_CAMERA | RAY_SHADOW | LIGHT_EVENTS;
const MATTE: u32 = vork_slang::registry::OBJECT_HOLDOUT | vork_slang::registry::OBJECT_CATCHER;

#[derive(Clone, Copy)]
struct Bounds {
    lo: DVec3,
    hi: DVec3,
}

impl Bounds {
    fn corners(self) -> [DVec3; 8] {
        std::array::from_fn(|i| {
            DVec3::new(
                if i & 1 == 0 { self.lo.x } else { self.hi.x },
                if i & 2 == 0 { self.lo.y } else { self.hi.y },
                if i & 4 == 0 { self.lo.z } else { self.hi.z },
            )
        })
    }

    fn transformed(self, model: DMat4) -> Self {
        let corners = self.corners().map(|p| model.transform_point3(p));
        Self {
            lo: corners.into_iter().reduce(DVec3::min).unwrap(),
            hi: corners.into_iter().reduce(DVec3::max).unwrap(),
        }
    }

    fn contains(self, other: Self) -> bool {
        other.lo.cmpgt(self.lo).all() && other.hi.cmplt(self.hi).all()
    }

    fn disjoint(self, other: Self) -> bool {
        other.lo.cmpgt(self.hi).any() || other.hi.cmplt(self.lo).any()
    }

    /// The winding of each component around these bounds. A closed glass wall
    /// can have an inward-facing cavity boundary (-1); +1 proves containment.
    fn windings(self, components: &[Component], budget: &mut usize) -> Option<Vec<i64>> {
        let center = (self.lo + self.hi) * 0.5;
        let radius = (self.hi - center).length();
        components.iter().map(|component| {
            *budget = budget.checked_sub(component.triangles.len())?;
            let winding = winding(center, component.triangles.iter().copied(), |center, triangle| {
                clears_emitter(center, triangle, DMat4::IDENTITY, radius)
            })?;
            (-1..=1).contains(&winding).then_some(winding)
        }).collect()
    }
}

impl From<(Vec3, Vec3)> for Bounds {
    fn from((lo, hi): (Vec3, Vec3)) -> Self {
        Self {
            lo: lo.as_dvec3(),
            hi: hi.as_dvec3(),
        }
    }
}

/// One welded closed component of a glass shell.
struct Component {
    triangles: Vec<[[f32; 3]; 3]>,
    panes: Vec<Pane>,
}

#[derive(Clone, Copy)]
struct Pane {
    normal: DVec3,
    positions: [DVec3; 3],
    plane_normal: DVec3,
}

impl Pane {
    fn new(normal: DVec3, positions: [[f32; 3]; 3]) -> Option<Self> {
        let positions = positions.map(|p| Vec3::from(p).as_dvec3());
        let [a, b, c] = positions;
        let plane_normal = (b - a).cross(c - a).try_normalize()?;
        Some(Self { normal, positions, plane_normal })
    }

    fn separated_from(&self, other: &Self) -> bool {
        let leaves_plane = |face: &Self, plane: &Self| {
            let origin = plane.positions[0];
            face.positions.into_iter().any(|point| {
                // Positions arrive as f32. Allow their rounding error in the
                // normal direction so subdividing a tilted face keeps one plane.
                let tolerance = point.abs().max(origin.abs()).dot(plane.plane_normal.abs())
                    * f64::from(f32::EPSILON);
                (point - origin).dot(plane.plane_normal).abs() > tolerance
            })
        };
        leaves_plane(self, other) || leaves_plane(other, self)
    }
}

// The pane connection (passes/pane_connection.slang) enters one flat face of a
// pane-candidate solid, leaves through a parallel flat face of the same solid,
// then meets nothing else. A ray from inside crosses every component that
// encloses the receiver, so both faces lie on the one or two enclosing walls.
fn pane_route(components: &[Component], windings: &[i64]) -> bool {
    let mut enclosing = components.iter().zip(windings).filter(|&(_, &winding)| winding != 0);
    match (enclosing.next(), enclosing.next(), enclosing.next()) {
        (Some((wall, _)), None, None) => parallel(&wall.panes, None),
        // A cavity wall and the outer wall: one face on each.
        (Some((first, _)), Some((second, _)), None) => parallel(&first.panes, Some(&second.panes)),
        _ => false,
    }
}

// The shader matches unit normals within 1e-6 after the instance transform.
// Neighbouring cells of a coarser grid keep this test conservative.
const PARALLEL_CELL: f64 = 1e-4;

fn parallel(first: &[Pane], second: Option<&[Pane]>) -> bool {
    let cell = |normal: DVec3| (normal / PARALLEL_CELL).round().as_i64vec3();
    let separated = |pane: Pane, cells: &HashMap<_, (Pane, Option<Pane>)>| {
        let center = cell(pane.normal);
        (0..27).any(|offset| {
            let step = glam::I64Vec3::new(offset % 3 - 1, offset / 3 % 3 - 1, offset / 9 - 1);
            cells.get(&(center + step)).is_some_and(|&(first, second)| {
                pane.separated_from(&first) || second.is_some_and(|face| pane.separated_from(&face))
            })
        })
    };
    let mut cells = HashMap::<_, (Pane, Option<Pane>)>::new();
    for &pane in first {
        if second.is_none() && separated(pane, &cells) {
            return true;
        }
        for direction in [pane.normal, -pane.normal] {
            let (first, second) = cells.entry(cell(direction)).or_insert((pane, None));
            // A face on the other wall can share one of these planes. Two
            // distinct planes per normal cell suffice to find a separated face.
            if second.is_none() && pane.separated_from(first) {
                *second = Some(pane);
            }
        }
    }
    second.is_some_and(|panes| panes.iter().any(|&pane| separated(pane, &cells)))
}

struct Emitter {
    analytic: Option<usize>,
    bounds: Option<Bounds>,
}

// Winding of a hollow shell is zero in its cavity. Probe each welded
// component independently so the outward wall can prove containment.
fn closed_components(triangles: Vec<([[f32; 3]; 3], Option<Pane>)>) -> Option<Vec<Component>> {
    if !closed(triangles.iter().map(|&(triangle, _)| triangle)) {
        return None;
    }
    let mut vertices = HashMap::<_, Vec<usize>>::new();
    for (index, (triangle, _)) in triangles.iter().enumerate() {
        for corner in triangle.map(geometry::weld_key) {
            vertices.entry(corner).or_default().push(index);
        }
    }
    let mut visited = vec![false; triangles.len()];
    let mut components = Vec::new();
    let mut pending = Vec::new();
    for start in 0..triangles.len() {
        pending.push(start);
        let mut component = Component { triangles: Vec::new(), panes: Vec::new() };
        while let Some(index) = pending.pop() {
            if std::mem::replace(&mut visited[index], true) {
                continue;
            }
            let (triangle, pane) = triangles[index];
            component.triangles.push(triangle);
            component.panes.extend(pane);
            for corner in triangle.map(geometry::weld_key) {
                pending.extend(vertices.remove(&corner).into_iter().flatten());
            }
        }
        if !component.triangles.is_empty() {
            components.push(component);
        }
    }
    Some(components)
}

/// The installation proved enclosure for a static receiver and shell.
pub(crate) struct SealedReceiver {
    bounds: Bounds,
    model: Mat4,
    warning: RenderWarning,
}

#[derive(Default)]
pub(crate) struct SealedGlass {
    pub(crate) receivers: Vec<SealedReceiver>,
    pub(crate) materials: BTreeSet<usize>,
}

impl crate::InstalledScene {
    pub(crate) fn warn_sealed_glass(&self, request: &vork_time::Request) {
        if self.sealed_glass.is_empty() {
            return;
        }
        let Ok(camera) = self.animation.camera_at_request(request, self.camera) else { return };
        let mut samples = self.animation.samples();
        let mut values = crate::values::sample_storage(&self.nodes);
        let mut worlds: Vec<_> = self.nodes.iter().map(|node| node.world).collect();
        if crate::values::sample_pose_inputs(&self.nodes, &self.assets, &self.animation, &self.targets,
            request, &mut samples, &mut values, &mut worlds).is_err()
            || self.animation.absent(&samples, camera)
        {
            return;
        }
        let nodes = SampledNodes::new(&self.nodes, &values);
        if !crate::camera_program::default_optics(&nodes[camera]) {
            return;
        }
        let Ok(view) = crate::values::node_view(camera, &nodes, &worlds) else { return };
        let [width, height] = self.render.camera_film();
        let Ok(Some(projection)) = crate::values::try_camera_projection(&nodes[camera], width as f32 / height as f32)
        else { return };
        let clip_from_world = projection * view;
        for receiver in &self.sealed_glass {
            if on_screen(receiver.bounds, clip_from_world * receiver.model) {
                let warning = &receiver.warning;
                crate::warnings::dropped(warning.code, warning.requested.clone(), warning.dropped.clone());
            }
        }
    }

    pub(crate) fn warn_view_enclosures(&self, request: &vork_time::Request) {
        self.warn_sealed_glass(request);
        self.warn_enclosing_lights(request);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sealed_glass(
    scene: &vork_scene::Scene,
    nodes: &SampledNodes<'_>,
    worlds: &[Mat4],
    lights: &LightPlan,
    environment: &crate::environment::Environment,
    links: &Links,
    // Per material: its flat faces can carry the sun pane connection.
    // Empty when the installed Surface has no pane connection.
    pane: &[bool],
    draws: &[Draw],
    roots: &[MeshRoot],
    objects: &[Object],
    materials: &[Material],
    records: &[MaterialRecord],
    animated: &BTreeSet<usize>,
    included: Option<&[bool]>,
    animation: &Plan,
    samples: &crate::animation::Samples,
) -> SealedGlass {
    let solid_glass = |id: usize| {
        let material = &materials[id];
        material.solid_transmission
            && !material.thin_transmission
            && !material.medium_boundary
            && !material.null_connection
            && !material.subsurface
            && material.closest_coverage == ClosestCoverage::Full
            && !material.surface_coverage
            && !material.source_emission
            && !animated.contains(&id)
            && records[id].has_constant_dielectric_transmission()
    };
    let mut sealed = SealedGlass::default();
    if !(0..materials.len()).any(solid_glass) {
        return sealed;
    }
    let Some(emitters) = collect_emitters(
        scene,
        nodes,
        worlds,
        lights,
        environment,
        draws,
        roots,
        objects,
        materials,
        included,
        animation,
        samples,
    ) else {
        return sealed;
    };
    if emitters.is_empty() {
        return sealed;
    }
    let meshes = meshes(draws, roots, included);
    let mut placements = PLACEMENT_BUDGET;
    let mut budget = LIGHT_TRIANGLE_BUDGET;
    let mut receivers = Vec::new();
    for (&(node, imported), mesh) in &meshes {
        // The proof keeps the installed model across frames. A dynamic node
        // can move through its own tracks, a parent, or a pose dependency.
        if nodes[node].dynamic
            || animation.absent(samples, node)
            || crate::compute::places_instances(scene, &nodes[node].node)
            || mesh.draws.iter().any(|draw| draw.evaluated())
            || !mesh
                .draws
                .iter()
                .any(|draw| materials[draw.material].receives_lighting)
        {
            continue;
        }
        let bounds = Bounds::from((mesh.lo, mesh.hi));
        for (offset, row) in mesh.draws[0].instances.clone().enumerate() {
            let Some(left) = placements.checked_sub(1) else {
                return sealed;
            };
            placements = left;
            let root = &roots[row as usize];
            let object = &objects[row as usize];
            if root.imported_pose.is_none()
                && root.time_offset == 0.
                && object.metadata[1] & MATTE == 0
                && mesh.matches_placement(
                    offset,
                    object.model,
                    root.placement_index(),
                    roots,
                    objects,
                    RAY_CAMERA | RAY_TRANSMISSION,
                )
            {
                receivers.push((
                    (node, imported),
                    root.placement_index(),
                    object.model.as_dmat4(),
                    bounds,
                    &mesh.draws,
                ));
            }
        }
    }
    if receivers.is_empty() {
        return sealed;
    }

    let mut reported = BTreeSet::new();
    for (&(node, imported), shell) in &meshes {
        if nodes[node].dynamic
            || animation.absent(samples, node)
            || crate::compute::places_instances(scene, &nodes[node].node)
        {
            continue;
        }
        let Some(ranges) = shell.triangle_ranges(|draw| solid_glass(draw.material)) else {
            continue;
        };
        let count = ranges
            .iter()
            .map(|(_, indices)| indices.len() / 3)
            .sum::<usize>();
        if count == 0 || count > budget {
            continue;
        }
        let bounds = Bounds::from((shell.lo, shell.hi));
        let mut components = None;
        'placement: for (offset, row) in shell.draws[0].instances.clone().enumerate() {
            let Some(left) = placements.checked_sub(1) else {
                return sealed;
            };
            placements = left;
            let root = &roots[row as usize];
            let object = &objects[row as usize];
            let inverse = object.model.as_dmat4().inverse();
            if !root.closed_solid
                || root.imported_pose.is_some()
                || root.time_offset != 0.
                || !inverse.is_finite()
                || object.metadata[1] & MATTE != 0
                || !shell.matches_placement(
                    offset,
                    object.model,
                    root.placement_index(),
                    roots,
                    objects,
                    SHELL_RAYS,
                )
            {
                continue;
            }
            let mut emitters_outside = None;
            for &(receiver, instance, model, receiver_bounds, receiver_draws) in &receivers {
                let Some(left) = placements.checked_sub(1) else {
                    return sealed;
                };
                placements = left;
                let key = (receiver.0, receiver.1.identity(), instance);
                if key == (node, imported.identity(), root.placement_index())
                    || reported.contains(&key)
                {
                    continue;
                }
                let local = receiver_bounds.transformed(inverse * model);
                if !bounds.contains(local) {
                    continue;
                }
                let parts = match &components {
                    Some(parts) => parts,
                    None => {
                        let Some(left) = budget.checked_sub(count) else {
                            return sealed;
                        };
                        budget = left;
                        let Some(parts) = closed_components(faces(&shell.draws, &ranges, pane)) else {
                            break 'placement;
                        };
                        components.insert(parts)
                    }
                };
                let Some(windings) = local.windings(parts, &mut budget) else {
                    continue;
                };
                if !windings.contains(&1) || pane_route(parts, &windings) {
                    continue;
                }
                if !*emitters_outside.get_or_insert_with(|| {
                    emitters.iter().all(|emitter| {
                        let Some(left) = placements.checked_sub(1) else {
                            return false;
                        };
                        placements = left;
                        if emitter.analytic.is_some_and(|id| {
                            !crate::rt::traces_shadows(&nodes[id].node.kind)
                                || !links.casts_on(id, object.metadata[0])
                        }) {
                            return false;
                        }
                        emitter.bounds.is_none_or(|source| {
                            let source = source.transformed(inverse);
                            bounds.disjoint(source)
                                || source.windings(parts, &mut budget)
                                    .is_some_and(|windings| !windings.contains(&1))
                        })
                    })
                }) {
                    break;
                }
                reported.insert(key);
                sealed.materials.extend(
                    shell.draws.iter().chain(receiver_draws).map(|draw| draw.material),
                );
                let receiver = mesh_name(&nodes[receiver.0].node.name, receiver.1, instance);
                let shell = mesh_name(&nodes[node].node.name, imported, root.placement_index());
                let warning = RenderWarning {
                    code: "object_sealed_in_glass",
                    requested: json!({"object": receiver, "mesh": shell}),
                    dropped: format!(
                        "{receiver:?} is inside solid glass {shell:?} and every light is outside it, so std/path will render it dark or noisy. \
                         For a display case, set geometry_thin_walled: true on {shell:?}; otherwise put a light inside it."
                    ),
                };
                sealed.receivers.push(SealedReceiver { bounds: receiver_bounds, model: model.as_mat4(), warning });
            }
        }
    }
    sealed
}

// Glass triangles with the unit normal of each face the pane connection can
// use: a pane-candidate material and equal vertex normals (pane_transmittance).
fn faces(draws: &[&Draw], ranges: &[(&Geometry, &[u32])], pane: &[bool]) -> Vec<([[f32; 3]; 3], Option<Pane>)> {
    draws.iter().zip(ranges).flat_map(|(draw, (geometry, indices))| {
        let pane = pane.get(draw.material).copied().unwrap_or(false);
        indices.chunks_exact(3).map(move |face| {
            let vertices = [face[0], face[1], face[2]].map(|i| &geometry.vertices[i as usize]);
            let normal = vertices[0].NORMAL;
            let flat = pane && vertices[1..].iter().all(|vertex| vertex.NORMAL == normal);
            let normal = Vec3::from(normal).as_dvec3().normalize_or_zero();
            let positions = vertices.map(|vertex| vertex.POSITION);
            let pane = if flat && normal != DVec3::ZERO { Pane::new(normal, positions) } else { None };
            (positions, pane)
        })
    }).collect()
}

fn on_screen(bounds: Bounds, clip_from_object: Mat4) -> bool {
    bounds.corners().into_iter().all(|p| {
        let clip = clip_from_object * p.as_vec3().extend(1.);
        clip.is_finite()
            && clip.w > 0.
            && clip.x.abs() < clip.w
            && clip.y.abs() < clip.w
            && clip.z > 0.
            && clip.z < clip.w
    })
}

#[allow(clippy::too_many_arguments)]
fn collect_emitters(
    scene: &vork_scene::Scene,
    nodes: &SampledNodes<'_>,
    worlds: &[Mat4],
    lights: &LightPlan,
    environment: &crate::environment::Environment,
    draws: &[Draw],
    roots: &[MeshRoot],
    objects: &[Object],
    materials: &[Material],
    included: Option<&[bool]>,
    animation: &Plan,
    samples: &crate::animation::Samples,
) -> Option<Vec<Emitter>> {
    let present = |node| included.is_none_or(|mask| mask[node]) && !animation.absent(samples, node);
    let mut emitters = Vec::new();
    let world = environment.node;
    if world.is_none_or(present) {
        let sample = crate::environment_node::sample(world, nodes, worlds).ok()?;
        if sample.intensity > 0.
            && sample.color.iter().any(|&value| value > 0.)
            && world.is_none_or(|id| {
                crate::buffers::node_visibility_mask(nodes, id) & LIGHT_EVENTS != 0
            })
        {
            emitters.push(Emitter {
                analytic: None,
                bounds: None,
            });
        }
    }
    for &id in &lights.nodes {
        let node = &nodes[id].node;
        let NodeKind::Light {
            shape,
            radius,
            size,
            size_y,
            energy,
            color,
            temperature,
            ..
        } = &node.kind
        else {
            continue;
        };
        // A local emitter can enter or turn on inside the shell after installation.
        if nodes[id].dynamic && !matches!(shape, LightShape::Sun) {
            return None;
        }
        if !present(id)
            || lights.evaluated_power(id, &node.name, shape, *energy, *color, *temperature).ok()? == [0.; 3]
            || crate::buffers::node_visibility_mask(nodes, id) & LIGHT_EVENTS == 0
        {
            continue;
        }
        let bounds = if matches!(shape, LightShape::Sun) {
            None
        } else {
            let world = worlds[id];
            let center = world.w_axis.truncate().as_dvec3();
            let radius = f64::from(emitter_radius(shape, *radius, *size, *size_y, world)?);
            if !center.is_finite() || !radius.is_finite() {
                return None;
            }
            Some(Bounds {
                lo: center - radius,
                hi: center + radius,
            })
        };
        emitters.push(Emitter {
            analytic: Some(id),
            bounds,
        });
        if emitters.len() >= PLACEMENT_BUDGET {
            return None;
        }
    }
    for draw in draws
        .iter()
        .filter(|draw| materials[draw.material].source_emission)
    {
        for row in draw.instances.clone().map(|row| row as usize) {
            let root = &roots[row];
            let object = &objects[row];
            if nodes[root.node].dynamic {
                return None;
            }
            if !present(root.node) || object.metadata[1] & LIGHT_EVENTS == 0 {
                continue;
            }
            if emitters.len() >= PLACEMENT_BUDGET
                || draw.evaluated()
                || root.imported_pose.is_some()
                || root.time_offset != 0.
                || crate::compute::places_instances(scene, &nodes[root.node].node)
            {
                return None;
            }
            let source = Bounds::from(draw.bounds).transformed(object.model.as_dmat4());
            if !source.lo.is_finite() || !source.hi.is_finite() {
                return None;
            }
            emitters.push(Emitter {
                analytic: None,
                bounds: Some(source),
            });
        }
    }
    Some(emitters)
}
