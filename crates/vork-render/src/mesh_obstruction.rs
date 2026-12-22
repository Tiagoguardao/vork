//! Bounded CPU obstruction checks at the initial scene pose, while decoded triangles
//! are still available. A room's inward walls or cavity do not contain solid
//! material: an oriented ray crossing counts entrances against exits.
use crate::{
    Object,
    animation::Plan,
    constants::{RAY_CAMERA, RAY_DIFFUSE, RAY_SHADOW, RAY_SPECULAR},
    geometry::{self, Geometry},
    install::{Draw, EvalNode, MeshRoot},
    lights::{LightPlan, links::Links},
    materials::{Material, MaterialRecord},
    values::SampledNodes,
    warnings::RenderWarning,
};
use glam::{DMat4, DVec3, Mat4, Vec3};
use vork_scene::{LightShape, NodeKind};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

mod sealed_glass;
pub(crate) use sealed_glass::{SealedReceiver, sealed_glass};

/// Install-time enclosure warnings and the material records their proofs read.
/// A kept world retains them across edits that cannot change those proofs.
#[derive(Default)]
pub(crate) struct Sealed {
    pub(crate) warnings: Vec<RenderWarning>,
    pub(crate) materials: BTreeSet<usize>,
}

// Bound triangle work, including the edge map, on heavy imported scenes.
const TRIANGLE_BUDGET: usize = 250_000;
// Limit placement tests even when every local bounding box misses.
const PLACEMENT_BUDGET: usize = 16_384;
const DIRECTIONS: [DVec3; 3] = [
    DVec3::new(1., 0.31, -0.47),
    DVec3::new(-0.37, 1., 0.19),
    DVec3::new(0.23, -0.41, 1.),
];

#[derive(Clone)]
pub(crate) struct Obstruction {
    pub(crate) request: vork_time::Request,
    camera: String,
    mesh: String,
}

impl Obstruction {
    pub(crate) fn warn_inside(&self) {
        crate::warnings::dropped(
            "camera_inside_mesh",
            json!({"camera":self.camera,"mesh":self.mesh}),
            format!(
                "Camera {:?} appears to be inside solid mesh {:?}. Move the camera outside the mesh if the view is obstructed.",
                self.camera, self.mesh
            ),
        );
    }
}

struct Mesh<'a> {
    lo: Vec3,
    hi: Vec3,
    draws: Vec<&'a Draw>,
}

#[derive(Default)]
pub(crate) struct Obstructions {
    time: Option<vork_time::Request>,
    hits: BTreeMap<usize, Option<Obstruction>>,
}

impl Obstructions {
    pub(crate) fn covers(&self, camera: usize, request: &vork_time::Request) -> bool {
        self.hits.contains_key(&camera) && self.time.as_ref().is_none_or(|time| time == request)
    }

    pub(crate) fn remove(&mut self, camera: usize) {
        self.hits.remove(&camera);
    }

    pub(crate) fn get(&self, camera: usize, request: &vork_time::Request) -> Option<Obstruction> {
        if !self.covers(camera, request) { return None; }
        let mut hit = self.hits[&camera].clone()?;
        hit.request = request.clone();
        Some(hit)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn detect_views(
    scene: &vork_scene::Scene,
    nodes: &[EvalNode],
    cameras: impl IntoIterator<Item = usize>,
    draws: &[Draw],
    roots: &[MeshRoot],
    objects: &[Object],
    materials: &[Material],
    included: Option<&[bool]>,
    animation: &Plan,
    request: &vork_time::Request,
    fixed_visibility: bool,
) -> Obstructions {
    let moving = animation.has_clocks() || !scene.animation.is_empty()
        || roots.iter().any(|root| root.imported_pose.is_some());
    let meshes = if fixed_visibility { meshes(draws, roots, included) } else { Meshes::default() };
    let mut remaining = TRIANGLE_BUDGET;
    let mut placements = PLACEMENT_BUDGET;
    let mut hits = BTreeMap::new();
    for (index, camera) in cameras.into_iter().enumerate() {
        let mut complete = true;
        let hit = detect(scene, nodes, camera, &meshes, roots, objects, materials, animation,
            request, &mut remaining, &mut placements, &mut complete);
        // The selected view received the full bounded check. An alternative
        // skipped through exhaustion must get that check when selected.
        if index == 0 || complete || hit.is_some() {
            hits.insert(camera, hit);
        }
    }
    Obstructions { time: (moving && fixed_visibility).then(|| request.clone()), hits }
}

/// Draws grouped per (root node, imported node), in the order of each group's
/// first draw. Draws of one imported node share its path link, so grouping by
/// the link's identity costs one step per draw; ordering by the path itself
/// compared whole ancestries, quadratic in a deep imported hierarchy.
#[derive(Default)]
struct Meshes<'a>(Vec<((usize, &'a crate::import::NodePath), Mesh<'a>)>);

impl<'m, 'a> IntoIterator for &'m Meshes<'a> {
    type Item = (&'m (usize, &'a crate::import::NodePath), &'m Mesh<'a>);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'m, ((usize, &'a crate::import::NodePath), Mesh<'a>)>,
        fn(&'m ((usize, &'a crate::import::NodePath), Mesh<'a>)) -> Self::Item,
    >;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter().map(|(key, mesh)| (key, mesh))
    }
}

impl<'a> IntoIterator for Meshes<'a> {
    type Item = ((usize, &'a crate::import::NodePath), Mesh<'a>);
    type IntoIter = std::vec::IntoIter<Self::Item>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

fn meshes<'a>(draws: &'a [Draw], roots: &[MeshRoot], included: Option<&[bool]>) -> Meshes<'a> {
    let mut meshes = Meshes::default();
    let mut groups = std::collections::HashMap::new();
    for draw in draws {
        if draw.instances.is_empty() {
            continue;
        }
        let root = &roots[draw.instances.start as usize];
        if included.is_some_and(|included| !included[root.node]) {
            continue;
        }
        let group = *groups.entry((root.node, draw.gltf_path.identity())).or_insert_with(|| {
            meshes.0.push(((root.node, &draw.gltf_path), Mesh {
                lo: Vec3::splat(f32::INFINITY),
                hi: Vec3::splat(f32::NEG_INFINITY),
                draws: Vec::new(),
            }));
            meshes.0.len() - 1
        });
        let mesh = &mut meshes.0[group].1;
        mesh.lo = mesh.lo.min(draw.bounds.0);
        mesh.hi = mesh.hi.max(draw.bounds.1);
        mesh.draws.push(draw);
    }
    meshes
}

impl Mesh<'_> {
    fn ranges(&self, materials: &[Material]) -> Option<Vec<(&Geometry, &[u32])>> {
        self.triangle_ranges(|draw| {
            let material = &materials[draw.material];
            !material.may_filter_connection() && !material.medium_boundary
        })
    }

    fn triangle_ranges(&self, eligible: impl Fn(&Draw) -> bool) -> Option<Vec<(&Geometry, &[u32])>> {
        self.draws.iter().map(|&draw| {
            eligible(draw).then(|| triangle_range(draw)).flatten()
        }).collect()
    }

    fn matches_placement(&self, offset: usize, model: Mat4, instance: Option<u32>,
        roots: &[MeshRoot], objects: &[Object], ray: u32,
    ) -> bool {
        self.draws.iter().all(|draw| {
            let Some(row) = draw.instances.clone().nth(offset).map(|row| row as usize) else {
                return false;
            };
            roots[row].placement_index() == instance
                && objects[row].model == model
                && objects[row].metadata[1] & ray == ray
        })
    }
}

fn triangle_range(draw: &Draw) -> Option<(&Geometry, &[u32])> {
    if draw.evaluated() { return None; }
    let geometry = draw.exit_geometry.as_ref().filter(|g| g.point_centers.is_empty())?;
    let start = draw.primitive_start as usize * 3;
    Some((geometry, geometry.indices.get(start..start + draw.count as usize)?))
}

/// Material slots and BLAS partitions of one placement share local coordinates.
pub(crate) fn coplanar_surfaces(draws: &[&Draw]) -> bool {
    let ranges: Option<Vec<_>> = draws.iter().map(|draw| {
        if draw.curves.is_some() || draw.pulled_points || draw.procedural_points.is_some()
            || draw.implicit.is_some() { return None; }
        triangle_range(draw)
    }).collect();
    let Some(ranges) = ranges else { return false; };
    let faces = || triangles(&ranges).map(|face| face.map(|p| Vec3::from_array(p).as_dvec3()));
    coplanar_faces(faces)
}

fn coplanar_faces<I: Iterator<Item = [DVec3; 3]>>(faces: impl Fn() -> I) -> bool {
    // Prefer the largest face so tiny or degenerate leading triangles cannot set the normal.
    let Some((origin, normal)) = faces().map(|[a, b, c]| (a, (b - a).cross(c - a)))
        .max_by(|a, b| a.1.length_squared().total_cmp(&b.1.length_squared())) else { return true; };
    let tolerance = 4. * f64::from(f32::EPSILON) * normal.length();
    faces().flatten().all(|point| {
        let delta = point - origin;
        normal.dot(delta).abs() <= tolerance * delta.length()
    })
}

fn triangles<'a>(ranges: &'a [(&Geometry, &[u32])]) -> impl Iterator<Item = [[f32; 3]; 3]> + 'a {
    ranges.iter().flat_map(|(geometry, indices)| {
        indices.chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]].map(|i| geometry.vertices[i as usize].POSITION))
    })
}

fn mesh_name(name: &str, imported: &crate::import::NodePath, instance: Option<u32>) -> String {
    let mut name = name.to_owned();
    if let Some((index, imported_name)) = imported.last() {
        if imported_name.is_empty() {
            name.push_str(&format!("/node {index}"));
        } else {
            name.push_str(&format!("/{imported_name}"));
        }
    }
    if let Some(index) = instance {
        name.push_str(&format!(" (instance {index})"));
    }
    name
}

#[allow(clippy::too_many_arguments)]
fn detect(
    scene: &vork_scene::Scene,
    nodes: &[EvalNode],
    camera: usize,
    meshes: &Meshes<'_>,
    roots: &[MeshRoot],
    objects: &[Object],
    materials: &[Material],
    animation: &Plan,
    request: &vork_time::Request,
    remaining: &mut usize,
    placements: &mut usize,
    complete: &mut bool,
) -> Option<Obstruction> {
    // A programmed camera can place its rays away from the node's origin.
    if !nodes[camera].camera.as_ref().is_some_and(|camera| camera.standard_camera) {
        return None;
    }
    let eye = nodes[camera].world.w_axis.truncate();
    for (&(node, imported), mesh) in meshes {
        if crate::compute::places_instances(scene, &nodes[node].node) {
            continue;
        }
        let Some(ranges) = mesh.ranges(materials) else { continue };
        let count: usize = ranges.iter().map(|(_, indices)| indices.len() / 3).sum();
        if count > *remaining && count <= TRIANGLE_BUDGET { *complete = false; }
        if count == 0 || count > *remaining {
            continue;
        }
        // Draws for a mesh share instance order. Confirm the matching rows
        // before treating their triangle ranges as one shell.
        for (offset, row) in mesh.draws[0].instances.clone().enumerate() {
            if *placements == 0 {
                *complete = false;
                return None;
            }
            *placements -= 1;
            let row = row as usize;
            let model = objects[row].model;
            let local_eye = model.inverse().transform_point3(eye);
            if !local_eye.cmpgt(mesh.lo).all() || !local_eye.cmplt(mesh.hi).all() {
                continue;
            }
            let instance = roots[row].placement_index();
            if !mesh.matches_placement(offset, model, instance, roots, objects, RAY_CAMERA) {
                continue;
            }
            if count > *remaining {
                *complete = false;
                break;
            }
            *remaining -= count;
            if !inside(local_eye.as_dvec3(), || triangles(&ranges), |_, _| true) {
                continue;
            }
            // Static object masks do not include rule 1 node presence.
            if !animation
                .node_present_at_offset(request, node, roots[row].time_offset)
                .unwrap_or(false)
            {
                continue;
            }
            return Some(Obstruction {
                camera: nodes[camera].node.name.clone(),
                mesh: mesh_name(&nodes[node].node.name, imported, instance),
                request: request.clone(),
            });
        }
    }
    None
}

fn inside<I: Iterator<Item = [[f32; 3]; 3]>>(
    eye: DVec3,
    triangles: impl Fn() -> I,
    clear: impl Fn(DVec3, [DVec3; 3]) -> bool,
) -> bool {
    winding(eye, triangles(), clear) == Some(1) && closed(triangles())
}

fn winding(
    eye: DVec3,
    triangles: impl Iterator<Item = [[f32; 3]; 3]>,
    clear: impl Fn(DVec3, [DVec3; 3]) -> bool,
) -> Option<i64> {
    let mut winding = [0i64; DIRECTIONS.len()];
    for triangle in triangles {
        let [a, b, c] = triangle.map(|p| Vec3::from(p).as_dvec3());
        if !clear(eye, [a, b, c]) {
            return None;
        }
        let ab = b - a;
        let ac = c - a;
        let offset = eye - a;
        for (direction, winding) in DIRECTIONS.into_iter().zip(&mut winding) {
            let cross = direction.cross(ac);
            let det = ab.dot(cross);
            if det == 0. {
                continue;
            }
            let u = offset.dot(cross) / det;
            let q = offset.cross(ab);
            let v = direction.dot(q) / det;
            let w = 1. - u - v;
            let distance = ac.dot(q) / det;
            if u < 0. || v < 0. || w < 0. || distance < 0. {
                continue;
            }
            // Ambiguous edge hits are insufficient evidence for a warning.
            if u.min(v).min(w) < 1e-9 || distance == 0. {
                return None;
            }
            *winding += if det < 0. { 1 } else { -1 };
        }
    }
    winding.iter().all(|&crossings| crossings == winding[0]).then_some(winding[0])
}

fn closed(triangles: impl Iterator<Item = [[f32; 3]; 3]>) -> bool {
    let (edges, collapsed) =
        geometry::triangle_edge_uses(triangles.map(|t| t.map(geometry::weld_key)));
    !collapsed && edges.values().all(|&uses| uses == (2, 0))
}

// Bound diagnostic work independently of the number of lights in the scene.
const LIGHT_TRIANGLE_BUDGET: usize = 16_384;

#[allow(clippy::too_many_arguments)]
pub(crate) fn sealed_lights(
    scene: &vork_scene::Scene,
    nodes: &SampledNodes<'_>,
    worlds: &[Mat4],
    lights: &LightPlan,
    links: &Links,
    draws: &[Draw],
    roots: &[MeshRoot],
    objects: &[Object],
    materials: &[Material],
    final_records: Option<&[MaterialRecord]>,
    included: Option<&[bool]>,
    animation: &Plan,
    samples: &crate::animation::Samples,
    request: &vork_time::Request,
) -> Sealed {
    let mut emitters: Vec<_> = lights.nodes.iter().copied().filter_map(|id| {
        let node = &nodes[id].node;
        let NodeKind::Light { shape, radius, size, size_y, energy, color, temperature, .. } = &node.kind else {
            return None;
        };
        if nodes[id].dynamic
            || matches!(shape, LightShape::Sun | LightShape::Environment)
            || !node.kind.casts_shadows()
            || (!links.illuminates(id).all && links.illuminates(id).mask == 0)
            || lights.evaluated_power(id, &node.name, shape, *energy, *color, *temperature).is_ok_and(|rgb| rgb == [0.; 3])
            || animation.absent(samples, id)
            || included.is_some_and(|mask| !mask[id])
            || crate::buffers::node_visibility_mask(nodes, id) & (RAY_DIFFUSE | RAY_SPECULAR) == 0
        {
            return None;
        }
        let world = worlds[id];
        let radius = emitter_radius(shape, *radius, *size, *size_y, world)?;
        let center = world.w_axis.truncate().as_dvec3();
        (center.is_finite() && radius.is_finite()).then_some((id, center, f64::from(radius)))
    }).collect();
    let mut sealed = Sealed::default();
    if emitters.is_empty() { return sealed; }

    let mut placements = PLACEMENT_BUDGET;
    let mut shades = std::collections::BTreeMap::new();
    let mut remaining = LIGHT_TRIANGLE_BUDGET;
    'meshes: for ((node, imported), mesh) in meshes(draws, roots, included) {
        if nodes[node].dynamic || crate::compute::places_instances(scene, &nodes[node].node) {
            continue;
        }
        let thin_scattering = final_records.is_some_and(|records| mesh.draws.iter().all(|draw| {
            !materials[draw.material].surface_coverage && records[draw.material].has_constant_thin_scattering()
        }));
        let Some(ranges) = mesh.triangle_ranges(|draw| {
            let material = &materials[draw.material];
            !material.medium_boundary && (thin_scattering || (!material.hair
                && !material.subsurface && !material.null_connection && !material.may_filter_connection()))
        }) else { continue };
        let count: usize = ranges.iter().map(|(_, indices)| indices.len() / 3).sum();
        if count == 0 || count > remaining { continue; }
        for (offset, row) in mesh.draws[0].instances.clone().enumerate() {
            if placements == 0 || remaining == 0 { break 'meshes; }
            placements -= 1;
            let row = row as usize;
            let object = &objects[row];
            let root = &roots[row];
            let matte = vork_slang::registry::OBJECT_HOLDOUT | vork_slang::registry::OBJECT_CATCHER;
            if root.imported_pose.is_some() || root.time_offset != 0.
                || object.metadata[1] & RAY_SHADOW == 0 || object.metadata[1] & matte != 0
            {
                continue;
            }
            let model = object.model.as_dmat4();
            let inverse = model.inverse();
            if !inverse.is_finite() { continue; }
            let mut index = 0;
            while let Some(&(id, center, radius)) = emitters.get(index) {
                if placements == 0 || remaining == 0 { break 'meshes; }
                placements -= 1;
                let local = inverse.transform_point3(center);
                if count > remaining
                    || (thin_scattering && shades.contains_key(&id))
                    || !local.cmpgt(mesh.lo.as_dvec3()).all()
                    || !local.cmplt(mesh.hi.as_dvec3()).all()
                    || !links.casts_on(id, object.metadata[0])
                    || !mesh.matches_placement(offset, object.model, root.placement_index(), roots, objects, RAY_SHADOW)
                    || !animation.node_present_at_offset(request, node, root.time_offset).unwrap_or(false)
                {
                    index += 1;
                    continue;
                }
                remaining -= count;
                if !inside(local, || triangles(&ranges), |center, triangle| {
                    radius == 0. || clears_emitter(center, triangle, model, radius)
                }) {
                    index += 1;
                    continue;
                }
                let light = &nodes[id].node.name;
                let name = mesh_name(&nodes[node].node.name, imported, root.placement_index());
                if thin_scattering {
                    shades.insert(id, (name, mesh.draws.iter().map(|draw| draw.material).collect::<Vec<_>>()));
                    index += 1;
                    continue;
                }
                emitters.swap_remove(index);
                shades.remove(&id);
                sealed.materials.extend(mesh.draws.iter().map(|draw| draw.material));
                let mesh = name;
                sealed.warnings.push(RenderWarning {
                    code: "light_sealed_in_mesh",
                    requested: json!({"light": light, "mesh": mesh}),
                    dropped: format!(
                        "Light {light:?} is sealed inside opaque mesh {mesh:?} and lights nothing outside it. \
                         Move the light outside, set visible_shadow: false on {mesh:?}, make {mesh:?} transmissive, \
                         or give {mesh:?} an emissive material."
                    ),
                });
                if emitters.is_empty() { return sealed; }
            }
        }
    }
    for (id, (mesh, materials)) in shades {
        let light = &nodes[id].node.name;
        sealed.materials.extend(materials);
        sealed.warnings.push(RenderWarning {
            code: "raster_light_through_shade",
            requested: json!({"light": light, "mesh": mesh}),
            dropped: format!("std/final omits light from {light:?} scattered through its thin translucent enclosure {mesh:?}. Use std/path to render it."),
        });
    }
    sealed
}

fn emitter_radius(shape: &LightShape, radius: f32, size: f32, size_y: Option<f32>, world: Mat4) -> Option<f32> {
    if matches!(shape, LightShape::Rectangle | LightShape::Ellipse) {
        let width = size * world.x_axis.truncate().length();
        let height = size_y.unwrap_or(size) * world.y_axis.truncate().length();
        (width > 0. && height > 0.).then(|| 0.5 * width.hypot(height))
    } else {
        Some(radius)
    }
}

pub(crate) fn clears_emitter(center: DVec3, triangle: [DVec3; 3], model: DMat4, radius: f64) -> bool {
    let [a, b, c] = triangle.map(|point| model.transform_vector3(point - center));
    let lo = a.min(b).min(c);
    let hi = a.max(b).max(c);
    // First exclude distant triangles by bounds. For the rest, require the
    // entire emitter's bounding sphere to lie strictly off the triangle plane.
    let closest = DVec3::ZERO.clamp(lo, hi);
    if closest.length_squared() > radius * radius {
        return true;
    }
    let normal = (b - a).cross(c - a);
    a.dot(normal).abs() > radius * normal.length()
}

/// Uses the existing final-colour reduction. Alpha weighting alone could
/// mistake a tiny covered region of an otherwise transparent frame for black.
pub(crate) fn warn_frame(
    exposure: Option<crate::Exposure>,
    frame: u32,
    request: &vork_time::Request,
    obstruction: Option<&Obstruction>,
) -> bool {
    let obstruction = obstruction.filter(|hit| hit.request == *request);
    let Some(exposure) = exposure else {
        // Float-only colour output has no display reduction. Report a proven
        // obstruction without treating scene-linear values as display luma.
        if let Some(hit) = obstruction {
            hit.warn_inside();
            return true;
        }
        return false;
    };
    let black_area = exposure.coverage * exposure.near_black;
    if !black_area.is_finite() || black_area < 0.99 {
        return false;
    }
    let share = black_area * 100.;
    let (mesh, cause) = if let Some(hit) = obstruction {
        (
            Some(hit.mesh.as_str()),
            format!(
                "Camera {:?} appears to be inside solid mesh {:?}. Try moving the camera outside the mesh.",
                hit.camera, hit.mesh
            ),
        )
    } else {
        (
            None,
            "Check the camera view, lighting, and exposure.".into(),
        )
    };
    crate::warnings::dropped(
        "near_black_frame",
        json!({"frame":frame,"near_black":exposure.near_black,"coverage":exposure.coverage,"mesh":mesh}),
        format!("Frame {frame} is almost entirely black ({share:.1}% near-black). {cause}"),
    );
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_aligned_panel_tolerates_one_ulp_at_a_corner() {
        let at = |x, y, z: f32| Vec3::new(x, y, z).as_dvec3();
        let faces = |z| [
            [at(0., 0., 1.), at(2., 0., 1.), at(0., 2., 1.)],
            [at(2., 0., 1.), at(2., 1., z), at(0., 2., 1.)],
        ];
        assert!(coplanar_faces(|| faces(1.0f32.next_up()).into_iter()));
        assert!(!coplanar_faces(|| faces(1.01).into_iter()));
    }

    #[test]
    fn only_closed_outward_shells_contain_solid_material() {
        let vertices = [[0., 0., 0.], [4., 0., 0.], [0., 4., 0.], [0., 0., 4.]];
        let shell = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
            .map(|face| face.map(|index| vertices[index]));
        let eye = DVec3::new(0.74, 0.81, 0.85);
        assert!(inside(eye, || shell.into_iter(), |_, _| true));
        assert!(!inside(eye, || shell.into_iter().skip(1), |_, _| true));

        let inward = shell.map(|[a, b, c]| [a, c, b]);
        assert!(!inside(eye, || inward.into_iter(), |_, _| true));
        let cavity = inward.map(|face| face.map(|p| p.map(|v| (v + 2.) * 0.25)));
        assert!(!inside(eye, || shell.into_iter().chain(cavity), |_, _| true));
    }
}
