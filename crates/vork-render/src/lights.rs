//! Light records, distributions and per-frame light evaluation.
pub(crate) mod distribution;
pub(crate) mod tree;
#[cfg(test)]
mod spread_tests;
use super::*;
pub(crate) mod links;

/// Whether a light is eligible for automatic photon caustic transport: small
/// angular extent as seen from `caster_bounds` (or delta / narrow beam), with
/// unrestricted lighting links and shadow tracing enabled.
pub(crate) fn photon_lamp(
    node: &EvalNode,
    id: usize,
    mask: u32,
    links: &links::Links,
    world: Mat4,
    caster_bounds: Option<[f32; 4]>,
    conservative_dynamic: bool,
) -> bool {
    let events = constants::RAY_DIFFUSE | constants::RAY_SPECULAR | constants::RAY_TRANSMISSION;
    if mask & events != events
        || !links.illuminates(id).all
        || !links.shadowed_by(id).all
        || !crate::rt::traces_shadows(&node.node.kind)
    {
        return false;
    }
    // Receiver-dependent emission has no corresponding forward photon launch.
    // Keep these paths with the ordinary path estimator. The existing angular
    // extent bound admits two-sided spheres only when the caster is outside.
    if let NodeKind::Light { emitter_shape, radius, .. } = &node.node.kind
        && *radius > 0. && matches!(emitter_shape,
            Some(vork_scene::EmitterShape::ReceiverFacingDisk))
    {
        return false;
    }
    let no_range = node.embedded.and_then(|entry| entry.3).unwrap_or(0.) <= 0.;
    let position = world.transform_point3(Vec3::ZERO);
    let distance_to_caster = |min_scale: f32| {
        caster_bounds.map_or(f32::INFINITY, |[cx, cy, cz, cr]| {
            ((position - Vec3::new(cx, cy, cz)).length() - cr).max(min_scale)
        })
    };
    match &node.node.kind {
        NodeKind::Light { shape: vork_scene::LightShape::Sun, angle, .. } => {
            *angle <= 0.25 || (conservative_dynamic && node.dynamic)
        }
        NodeKind::Light { shape: vork_scene::LightShape::Point | vork_scene::LightShape::Spot, radius, .. } => {
            if !no_range { return false; }
            if *radius <= 0. || (conservative_dynamic && node.dynamic) { return true; }
            let d = distance_to_caster(*radius);
            (*radius / d) <= 0.25
        }
        NodeKind::Light { shape: vork_scene::LightShape::Rectangle | vork_scene::LightShape::Ellipse, size, size_y, spread, .. } => {
            if !no_range { return false; }
            if *spread <= 0.35 || (conservative_dynamic && node.dynamic) { return true; }
            let w = *size * world.x_axis.truncate().length();
            let h = size_y.unwrap_or(*size) * world.y_axis.truncate().length();
            let area = w * h * if matches!(&node.node.kind, NodeKind::Light { shape: vork_scene::LightShape::Ellipse, .. }) {
                std::f32::consts::FRAC_PI_4
            } else { 1. };
            if area <= 0. { return false; }
            let d = distance_to_caster(area.sqrt());
            area / (d * d) <= 0.15
        }
        _ => false,
    }
}

pub(crate) fn sun_powered(energy: Option<f32>, color: Option<[f32; 3]>) -> bool {
    let sun = vork_scene::LightShape::Sun;
    energy.unwrap_or(sun.default_energy()) > 0.
        && color.unwrap_or(sun.default_color(false)).iter().any(|&v| v > 0.)
}

pub(crate) fn needs_receiver_masks(lights: &[Light]) -> bool {
    let unrestricted = constants::RAY_DIFFUSE | constants::RAY_SPECULAR | constants::LIGHT_LINK_ALL;
    lights.iter().any(|light| {
        light.shadow_offsets[constants::LIGHT_CONTRIBUTION_WORD] & unrestricted != unrestricted
    })
}

pub(crate) fn has_camera_emitters(lights: &[Light]) -> u32 {
    u32::from(lights.iter().any(|light| light.camera_sphere_radius().is_some()))
}
impl InstalledScene {
    /// Diagnose the pose at this request. Planar area emitters have no interior.
    pub(crate) fn warn_enclosing_lights(&self, request: &vork_time::Request) {
        use vork_scene::LightShape;
        let spherical = |shape: &LightShape, emitter| matches!(shape, LightShape::Point | LightShape::Spot)
            && !matches!(emitter, Some(vork_scene::EmitterShape::ReceiverFacingDisk));
        if !self.light_plan.nodes.iter().any(|&id| {
            let node = &self.nodes[id];
            matches!(&node.node.kind, NodeKind::Light { shape, radius, emitter_shape, .. }
                if spherical(shape, *emitter_shape) && (*radius > 0. || node.dynamic))
        }) {
            return;
        }
        let Ok(camera) = self.animation.camera_at_request(request, self.camera) else { return };
        let mut samples = self.animation.samples();
        let mut values = values::sample_storage(&self.nodes);
        let mut worlds: Vec<_> = self.nodes.iter().map(|node| node.world).collect();
        if values::sample_pose_inputs(&self.nodes, &self.assets, &self.animation, &self.targets,
            request.clone(), &mut samples, &mut values, &mut worlds).is_err() {
            return;
        }
        let camera_position = worlds[camera].transform_point3(Vec3::ZERO);
        let emitters = self.light_plan.nodes.iter().filter_map(|&id| {
            let node = &values[id].as_ref().unwrap_or(&self.nodes[id]).node;
            let NodeKind::Light { shape, radius, energy, color, emitter_shape, .. } = &node.kind else { return None };
            (spherical(shape, *emitter_shape) && *radius > 0. && energy.unwrap_or(shape.default_energy()) > 0.
                && color.is_none_or(|rgb| rgb.iter().any(|&value| value > 0.)))
                .then(|| (&node.name, *radius, worlds[id].transform_point3(Vec3::ZERO)))
        }).collect::<Vec<_>>();
        if emitters.is_empty() { return; }
        let bounds = self.draws.iter().flat_map(|draw| draw.instances.clone().map(move |id| (draw, id)))
            .filter_map(|(draw, id)| {
                let world = self.roots[id as usize].world(&worlds);
                let (lo, hi) = crate::shadow_envelope::transformed(world, draw.bounds);
                (lo.is_finite() && hi.is_finite() && lo.cmple(hi).all()).then_some((lo, hi))
            }).reduce(|(lo, hi), (other_lo, other_hi)| (lo.min(other_lo), hi.max(other_hi)));
        for (name, radius, position) in emitters {
            let camera_distance = position.distance(camera_position);
            let enclosed = if camera_distance < radius {
                Some((format!("camera {:?}", self.nodes[camera].node.name), camera_distance))
            } else {
                bounds.and_then(|(lo, hi)| {
                    let center = (lo + hi) * 0.5;
                    // Estimate how much of the bounds is inside using the centers of
                    // 27 equal cells. This also works for planar or degenerate bounds.
                    let step = (hi - lo) / 3.;
                    let mut inside = 0;
                    for x in [-1., 0., 1.] {
                        for y in [-1., 0., 1.] {
                            for z in [-1., 0., 1.] {
                                let point = center + step * Vec3::new(x, y, z);
                                inside += usize::from(position.distance_squared(point) < radius * radius);
                            }
                        }
                    }
                    (inside >= 14).then(|| ("a large share of the scene bounds".into(), position.distance(center)))
                })
            };
            if let Some((subject, distance)) = enclosed {
                crate::warnings::dropped_once("light_encloses_scene",
                    serde_json::json!({"light": name, "radius_m": radius, "subject": subject, "distance_m": distance}),
                    format!("light {name:?} has radius {radius} m and encloses {subject} (center distance {distance:.3} m); this is usually a unit error"));
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Light {
    pub shadow_offsets: [u32; constants::LIGHT_SHADOW_OFFSET_WORDS],
    pub position: [f32; 4],   // xyz, kind (sun=0, point=1, spot=2, area=3)
    pub direction: [f32; 4],  // xyz, spot outer cosine or area parallelogram area
    pub radiance: [f32; 4],   // rgb, spot inner cosine or area face address + 1 (sign bit mirrors X)
    pub params: [f32; 4],     // score run end, emitter size, inclusive power prefix, run power
    pub emitter_u: [f32; 4],  // area edge + ellipse flag
    pub emitter_v: [f32; 4],  // area edge + spread tangent
    pub emission: [f32; 4], // source rotation quaternion xyz (positive w), profile table address
    pub falloff: [f32; 4], // smoothing in squared metres, finite shape, reserved, reserved
    pub projection: [f32; 4], // world width/tan(half angle), range, glTF flag, min/max offset
}
impl Light {
    pub(super) fn selection_power(&self) -> f64 {
        let peak = f32::from_bits(self.shadow_offsets[vork_slang::registry::LIGHT_PROFILE_GUIDE_WORD]);
        let scale = if peak > 0. { f64::from(peak) } else { 1. };
        let power = self.radiance[..3].iter().zip(crate::constants::LUMINANCE_REC709)
            .map(|(&v,c)| f64::from(v)*f64::from(c)).sum::<f64>();
        (power.max(0.) * scale).min(f64::from(f32::MAX))
    }
    pub(super) fn camera_sphere_radius(&self) -> Option<f32> {
        (matches!(self.position[3], 1. | 2.)
            && self.params[1] > 0.
            && self.shadow_offsets[constants::LIGHT_CONTRIBUTION_WORD] & constants::RAY_CAMERA != 0
            && self.radiance[..3].iter().any(|&value| value > 0.))
        .then_some(self.params[1])
    }
}
#[derive(Clone, Copy)]
pub(super) struct FaceImage {
    pub tag: u32,
    pub mean: [f64; 3],
    pub peak_ratio: [f64; 3],
    pub angular_peak: f32,
}
#[derive(Clone)]
pub(super) struct LightPlan {
    pub nodes: Vec<usize>,
    pub limit: Option<u32>,
    volume: bool,
    pub camera_spheres: bool,
    pub blackbody: Option<crate::light_temperature::Table>,
    pub face_images: std::collections::HashMap<usize, FaceImage>,
    pub profile_peaks: std::collections::HashMap<usize,f32>,
    pub photon_caustics: bool,
    pub light_groups: Vec<String>,
}
impl LightPlan {
    pub fn logical(nodes: &[EvalNode], limits: &wgpu::Limits, volume: bool, animated_radii: &std::collections::HashSet<usize>, limit: Option<u32>) -> Result<Self> {
        let mut camera_spheres = false;
        let nodes: Vec<_> = nodes.iter().enumerate().filter_map(|(id, node)| {
            if !matches!(&node.node.kind, NodeKind::Light { shape, .. }
                if !matches!(shape, vork_scene::LightShape::Environment)) {
                return None;
            }
            let mut ancestor = Some(id);
            let mut dynamic = false;
            while let Some(i) = ancestor {
                dynamic |= nodes[i].dynamic;
                ancestor = nodes[i].parent;
            }
            let mask = buffers::node_visibility_mask(nodes, id);
            let sphere = matches!(&node.node.kind,
                NodeKind::Light { shape: vork_scene::LightShape::Point | vork_scene::LightShape::Spot, radius, .. } if *radius > 0. || animated_radii.contains(&id)
            );
            camera_spheres |= sphere && (dynamic || mask & constants::RAY_CAMERA != 0);
            let camera_body = sphere || matches!(&node.node.kind,
                NodeKind::Light { shape: vork_scene::LightShape::Sun, angle, .. } if *angle > 0.
            );
            let consumers = constants::RAY_DIFFUSE | constants::RAY_SPECULAR
                | if camera_body { constants::RAY_CAMERA } else { 0 }
                | if volume { constants::RAY_VOLUME } else { 0 };
            (dynamic || mask & consumers != 0).then_some(id)
        }).collect();
        let plan = Self { nodes, limit, volume, camera_spheres, blackbody: None, face_images: Default::default(), profile_peaks: Default::default(), photon_caustics: false, light_groups: Vec::new() };
        let capacity = plan.capacity();
        let storage = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let bytes = capacity.max(1) as u64 * std::mem::size_of::<Light>() as u64;
        ensure!(bytes <= storage,
            crate::gpu_memory::device_limit("light buffer", format_args!("{bytes} bytes"),
                format_args!("storage buffer limit={storage} bytes"), "reduce light count"));
        Ok(plan)
    }
    pub fn capacity(&self) -> usize {
        self.limit.map_or(self.nodes.len(), |limit| self.nodes.len().min(limit as usize))
    }

    pub fn for_view(&self, evaluated: &[Light], included: Option<&[bool]>) -> Vec<Light> {
        let included = |index| included.is_none_or(|nodes| nodes[index]);
        let Some(limit) = self.limit else {
            return evaluated.iter().copied().enumerate().map(|(index, mut light)| {
                if !included(index) { light.radiance[..3].fill(0.); }
                light
            }).collect();
        };
        let mut lights: Vec<_> = evaluated.iter().copied().enumerate()
            .filter(|(index, light)| included(*index) && self.contributes(light))
            .take(limit as usize)
            .map(|(_, light)| light)
            .collect();
        publish_volume_slots(&mut lights);
        lights
    }

    fn contributes(&self, light: &Light) -> bool {
        let mask = light.shadow_offsets[constants::LIGHT_CONTRIBUTION_WORD];
        let surface = mask & (constants::RAY_DIFFUSE | constants::RAY_SPECULAR) != 0
            && (mask & constants::LIGHT_LINK_ALL != 0 || light.shadow_offsets[constants::LIGHT_LINK_WORD] != 0);
        let camera_body = mask & constants::RAY_CAMERA != 0 && light.params[1] > 0. && light.position[3] != 3.;
        let volume = self.volume && mask & constants::RAY_VOLUME != 0;
        (surface || camera_body || volume) && light.radiance[..3].iter().any(|&value| value > 0.)
    }
    pub fn evaluate(
        &self,
        nodes: &(impl std::ops::Index<usize, Output = EvalNode> + ?Sized),
        worlds: &[Mat4],
        links: &links::Links,
    ) -> Result<Vec<Light>> {

        let mut lights = (0..self.nodes.len())
            .map(|slot| self.evaluate_one(slot, nodes, worlds, links))
            .collect::<Result<Vec<_>>>()?;
        publish_volume_slots(&mut lights);
        Ok(lights)
    }

    pub(super) fn evaluated_power(&self, id: usize, name: &str, shape: &vork_scene::LightShape,
        intensity: Option<f32>, color: Option<[f32; 3]>, temperature: Option<f32>) -> Result<[f32; 3]> {
        let intensity = intensity.unwrap_or(shape.default_energy());
        let color = color.unwrap_or(shape.default_color(false));
        let mut tint = [1.; 3];
        if let Some(kelvin) = temperature {
            let table = self.blackbody.as_deref().context("light temperature without an installed blackbody table")?;
            tint = crate::light_temperature::blackbody(table, kelvin)?;
        }
        if self.profile_peaks.get(&id) == Some(&0.) { return Ok([0.; 3]); }
        if let Some(face) = self.face_images.get(&id) {
            let power: [f64; 3] = std::array::from_fn(|c|
                f64::from(color[c]) * f64::from(tint[c]) * f64::from(intensity) * face.mean[c]);
            let minimum = f64::from(f32::MIN_POSITIVE);
            let maximum = f64::from(f32::MAX);
            if power.iter().any(|&v| v != 0. && !(minimum..=maximum).contains(&v.abs())) {
                crate::warnings::first_approximation("rectangle_face_power_range", serde_json::json!({"light":name}),
                    format!("rectangle light {name:?}: face-filtered power outside the GPU range; channels below {minimum:e} W use zero and channels above {maximum:e} W use the maximum. Adjust the light energy or face image intensity"));
            }
            Ok(power.map(|v| if v.abs() < minimum { 0. } else { v.clamp(-maximum, maximum) as f32 }))
        } else {
            Ok(std::array::from_fn(|c| color[c] * tint[c] * intensity))
        }
    }

    pub(super) fn evaluate_one(
        &self,
        slot: usize,
        nodes: &(impl std::ops::Index<usize, Output = EvalNode> + ?Sized),
        worlds: &[Mat4],
        links: &links::Links,
    ) -> Result<Light> {
        let id = self.nodes[slot];
        use vork_scene::LightShape;
        let NodeKind::Light {
            shape,
            color,
            temperature,
            energy: intensity,
            falloff_smooth,
            emitter_shape,
            angle,
            radius,
            spot_size,
            spot_blend,
            spread,
            size: width,
            size_y: height,
            lightgroup,
            ..
        } = &nodes[id].node.kind
        else {
            unreachable!()
        };
        let height = height.as_ref().unwrap_or(width);
        let color = self.evaluated_power(id, &nodes[id].node.name, shape, *intensity, *color, *temperature)?;
        let (size, kind, inner, outer) = match shape {
            LightShape::Sun => (angle * 0.5, 0., 0., 0.),
            LightShape::Point => (*radius, 1., 0., std::f32::consts::FRAC_PI_4),
            LightShape::Spot => (
                *radius,
                2.,
                vork_scene::spot_inner_angle(*spot_size, *spot_blend),
                spot_size * 0.5,
            ),
            LightShape::Rectangle | LightShape::Ellipse => (
                0.5 * width.hypot(*height),
                3.,
                0.,
                std::f32::consts::FRAC_PI_4,
            ),
            LightShape::Environment => unreachable!(),
        };
        let frame = values::node_view(id, nodes, worlds)?.inverse();
        let direction = frame.transform_vector3(Vec3::NEG_Z);
        let position = worlds[id].transform_point3(Vec3::ZERO);
        let mut emitter_u = [0.; 4];
        let mut emitter_v = [0.; 4];
        if kind == 3. {
            let u =
                frame.transform_vector3(Vec3::X) * worlds[id].x_axis.truncate().length();
            let v =
                frame.transform_vector3(Vec3::Y) * worlds[id].y_axis.truncate().length();
            emitter_u = (u * *width)
                .extend(if matches!(shape, LightShape::Ellipse) {
                    1.
                } else {
                    0.
                })
                .to_array();
            emitter_v = (v * *height).extend(0.).to_array();
        }
        let size = if kind == 3. {
            0.5 * (Vec3::from_slice(&emitter_u[..3]).length_squared()
                + Vec3::from_slice(&emitter_v[..3]).length_squared())
            .sqrt()
        } else {
            size
        };
        let mut face_tag = 0;
        if let Some(face) = self.face_images.get(&id) {
            let tag = face.tag;
            // The right-handed emitter frame follows local Y and forward.
            let mirrored = tag != 0 && frame.x_axis.truncate().dot(worlds[id].x_axis.truncate()) < 0.;
            face_tag = tag | (u32::from(mirrored) << 31);
        }
        let mut light = Light {
            shadow_offsets: [0; constants::LIGHT_SHADOW_OFFSET_WORDS],
            emitter_u,
            emitter_v,
            emission: [0.;4],
            position: position.extend(kind).to_array(),
            direction: direction.extend(outer.cos()).to_array(),
            radiance: [
                color[0],
                color[1],
                color[2],
                if kind == 3. { f32::from_bits(face_tag) } else { inner.cos() },
            ],
            params: [0., size, 0., 0.],
            falloff: [*falloff_smooth, match emitter_shape {
                None => 0.,
                Some(vork_scene::EmitterShape::OutwardSphere) => vork_slang::registry::EMITTER_OUTWARD_SPHERE,
                Some(vork_scene::EmitterShape::TwoSidedSphere) => vork_slang::registry::EMITTER_TWO_SIDED_SPHERE,
                Some(vork_scene::EmitterShape::ReceiverFacingDisk) => vork_slang::registry::EMITTER_RECEIVER_DISK,
            }, 0., 0.],
            projection: [
                outer.tan(),
                nodes[id].embedded.and_then(|e| e.3).unwrap_or(0.),
                if nodes[id].embedded.is_some() { 1. } else { 0. },
                0.,
            ],
        };

        if kind == 3. && *spread < std::f32::consts::PI {
            let half = f64::from(*spread) * 0.5;
            // Below eight f32 ulps at unit scale, projecting and subtracting
            // emitter coordinates can consume most of the cone radius.
            let parallel = half <= 8. * f64::from(f32::EPSILON);
            let tangent = half.tan();
            light.emitter_v[3] = if parallel { -1. } else { tangent as f32 };
            // tan(h) - h loses precision near zero.
            light.projection[3] = if parallel { std::f32::consts::PI }
                else if half < 0.001 { (3. / (half * half) - 0.2) as f32 }
                else { (tangent / (tangent - half)) as f32 };
        }
        // A collapsed area has no emitting surface. Other analytic shapes
        // ignore node scale, including their authored radius/angle.
        if kind == 3. {
            let area = Vec3::from_slice(&emitter_u).cross(Vec3::from_slice(&emitter_v)).length();
            light.direction[3] = area;
            if area == 0. {
                light.radiance[..3].fill(0.);
            } else if let Some(face) = self.face_images.get(&id).filter(|face| face.tag != 0) {
                let gain = if light.emitter_v[3] != 0. { f64::from(light.projection[3]) } else { 1. };
                let gain = gain * f64::from(face.angular_peak) / (std::f64::consts::PI * f64::from(area));
                if (0..3).any(|c| f64::from(color[c]).abs() * face.peak_ratio[c] * gain > f64::from(f32::MAX)) {
                    crate::warnings::first_approximation("rectangle_face_radiance_range", serde_json::json!({"light":nodes[id].node.name}),
                        format!("rectangle light {:?}: peak face radiance exceeds the finite GPU range; out-of-range radiance is capped. Reduce light energy or the image intensity", nodes[id].node.name));
                }
            }
        }
        if let Some(&peak) = self.profile_peaks.get(&id) {
            light.shadow_offsets[vork_slang::registry::LIGHT_PROFILE_GUIDE_WORD] = peak.to_bits();
        }
        light.shadow_offsets[vork_slang::registry::LIGHT_FIBRE_SLOT_WORD] = slot as u32;
        light.shadow_offsets[constants::LIGHT_CONTRIBUTION_WORD] =
            buffers::node_visibility_mask(nodes, id);
        let selection = links.illuminates(id);
        light.shadow_offsets[constants::LIGHT_LINK_WORD] = selection.mask;
        if selection.all {
            light.shadow_offsets[constants::LIGHT_CONTRIBUTION_WORD] |=
                constants::LIGHT_LINK_ALL;
        }
        if crate::rt::traces_shadows(&nodes[id].node.kind) {
            let casters = links.shadowed_by(id);
            light.shadow_offsets[constants::LIGHT_RAY_WORD] = constants::LIGHT_RAY_SHADOWED
                | if casters.all {
                    constants::LIGHT_RAY_SHADOWED_BY_ALL
                } else {
                    0
                };
            light.shadow_offsets[constants::LIGHT_RAY_LINK_WORD] = casters.mask;
        }
        if self.photon_caustics
            && photon_lamp(&nodes[id], id, light.shadow_offsets[constants::LIGHT_CONTRIBUTION_WORD], links, worlds[id], None, false)
        {
            if let Some(face) = self.face_images.get(&id) {
                // A source can own a single ticket in the 24-bit launch distribution.
                let max_inverse_probability = f64::from(1u32 << 24);
                // The cap proposal is bounded by twice the peak of the beam.
                // The tangent proposal is used only for tan² <= 3, where its
                // cos⁴ tan² / 3 factor is at most one.
                let max_direction_weight = 2. * f64::from(light.projection[3]).max(1.);
                if (0..3).any(|c| f64::from(color[c]).abs() * face.peak_ratio[c] * f64::from(face.angular_peak)
                    * max_direction_weight * max_inverse_probability > f64::from(f32::MAX)) {
                    crate::warnings::first_approximation("rectangle_face_photon_range", serde_json::json!({"light":nodes[id].node.name}),
                        format!("rectangle light {:?}: source weighting can exceed the finite GPU photon power range; overflowing photon channels are capped. Reduce the light energy or face image intensity", nodes[id].node.name));
                }
            }
            // Mark static/mask eligibility; photon_bounds::Frame resolves the
            // distance-dependent LIGHT_RAY_PHOTON bit against the sampled aperture.
            light.shadow_offsets[constants::LIGHT_RAY_WORD] |= vork_slang::registry::LIGHT_RAY_PHOTON_CANDIDATE;
        }
        light.shadow_offsets[constants::LIGHT_GROUP_WORD] = if self.light_groups.is_empty() {
            u32::MAX
        } else {
            let target = lightgroup.as_deref().unwrap_or(vork_scene::v2::LIGHTGROUP_UNGROUPED);
            self.light_groups.iter().position(|g| g == target).map_or(u32::MAX, |i| i as u32)
        };
        Ok(light)
    }
}

/// Publish once with the current masks through the existing light upload path.
fn publish_volume_slots(lights: &mut [Light]) {
    let mut slot=0u32;
    for light in lights {
        let visible=light.shadow_offsets[constants::LIGHT_CONTRIBUTION_WORD]&constants::RAY_VOLUME!=0;
        light.shadow_offsets[vork_slang::registry::LIGHT_VOLUME_SLOT_WORD]=if visible {slot} else {u32::MAX};
        slot+=u32::from(visible);
    }
}

#[test]
fn photon_lamp_admits_small_and_delta_lights_and_rejects_broad_sources() {
    let make = |value: serde_json::Value| EvalNode {
        camera: None,
        node: vork_scene::v2::from_test_value(value).unwrap(),
        parent: None,
        world: Mat4::IDENTITY,
        dynamic: false,
        embedded: None,
    };
    let mask = constants::RAY_DIFFUSE | constants::RAY_SPECULAR | constants::RAY_TRANSMISSION;
    let aperture = Some([0., 0., 0., 0.5]);
    let pos_2m = Mat4::from_translation(Vec3::new(0., 2., 0.));
    let cases = [
        (serde_json::json!({"type":"light","shape":"point","energy":100,"radius":0}), true),
        (serde_json::json!({"type":"light","shape":"point","energy":100,"radius":0.1}), true),
        (serde_json::json!({"type":"light","shape":"spot","radius":0.1,"emitter_shape":"two_sided_sphere"}), true),
        (serde_json::json!({"type":"light","shape":"spot","radius":0.8,"emitter_shape":"two_sided_sphere"}), false),
        (serde_json::json!({"type":"light","shape":"point","radius":0.1,"emitter_shape":"receiver_facing_disk"}), false),
        (serde_json::json!({"type":"light","shape":"point","radius":0.1,"falloff_smooth":1}), true),
        (serde_json::json!({"type":"light","shape":"point","energy":100,"radius":0.8}), false),
        (serde_json::json!({"type":"light","shape":"spot","energy":100,"radius":0,"spot_size":0.7,"spot_blend":0.2}), true),
        (serde_json::json!({"type":"light","shape":"sun","energy":5,"angle":0.05}), true),
        (serde_json::json!({"type":"light","shape":"sun","energy":5,"angle":1.0}), false),
        (serde_json::json!({"type":"light","shape":"rectangle","energy":50,"size":0.4,"size_y":0.4}), true),
        (serde_json::json!({"type":"light","shape":"rectangle","energy":50,"size":2.0,"size_y":2.0}), false),
        (serde_json::json!({"type":"light","shape":"ellipse","energy":50,"size":0.4,"size_y":0.4}), true),
    ];
    let nodes: Vec<_> = cases.iter().map(|(v, _)| make(v.clone())).collect();
    let links = links::Links::new(&nodes).unwrap();
    for (id, (_, expected)) in cases.iter().enumerate() {
        assert_eq!(
            photon_lamp(&nodes[id], id, mask, &links, pos_2m, aperture, false),
            *expected,
            "case {id}"
        );
    }
}

#[test]
fn packed_volume_slots_follow_current_masks() {
    let mut lights=vec![Light::zeroed();5];
    for masks in [[true,false,true,false,true],[false,true,false,true,false]] {
        for (light,visible) in lights.iter_mut().zip(masks) {
            light.shadow_offsets[constants::LIGHT_CONTRIBUTION_WORD]=if visible {constants::RAY_VOLUME} else {constants::RAY_CAMERA};
        }
        publish_volume_slots(&mut lights);
        let mut packed=0;
        for (light,visible) in lights.iter().zip(masks) {
            let slot=light.shadow_offsets[vork_slang::registry::LIGHT_VOLUME_SLOT_WORD];
            assert_eq!(slot,if visible {packed} else {u32::MAX});
            if visible {packed+=1;}
        }
        // Clustered/random access observes the same mapping as ordered traversal.
        for index in [4,1,3,0,2] {
            let expected=masks[..index].iter().filter(|&&v|v).count() as u32;
            if masks[index] {assert_eq!(lights[index].shadow_offsets[vork_slang::registry::LIGHT_VOLUME_SLOT_WORD],expected);}
        }
    }
}

pub(crate) fn visibility_from_mask(mask: u32) -> ::vork_scene::v2::Visibility {
    ::vork_scene::v2::Visibility {
        visible: mask != 0,
        camera: mask & constants::RAY_CAMERA != 0,
        shadow: mask & constants::RAY_SHADOW != 0,
        diffuse: mask & constants::RAY_DIFFUSE != 0,
        glossy: mask & constants::RAY_SPECULAR != 0,
        transmission: mask & constants::RAY_TRANSMISSION != 0,
    }
}

pub(super) fn imported_camera_inputs(camera: &gltf::Camera<'_>, name: &str) -> serde_json::Value {
    match camera.projection() {
        gltf::camera::Projection::Perspective(p) => {
            let far = p.zfar();
            if far.is_none() {
                crate::warnings::dropped(
                    "camera_far_clip",
                    serde_json::json!({"camera":name,"clip_end":"infinite"}),
                    format!(
                        "warning: camera {name}: ignored infinite far clip; using the camera default"
                    ),
                );
            }
            let mut inputs = serde_json::json!({"lens":24. / (2. * (p.yfov() * 0.5).tan()),"fit":"vertical","clip_start":p.znear()});
            if let Some(far) = far {
                inputs["clip_end"] = far.into();
            }
            inputs
        }
        gltf::camera::Projection::Orthographic(o) => {
            let mut inputs = serde_json::json!({"projection":"ortho", "fit":"vertical", "ortho_scale":2. * o.ymag(),"clip_end":o.zfar()});
            if o.znear() > 0. {
                inputs["clip_start"] = o.znear().into();
            } else {
                crate::warnings::dropped(
                    "camera_near_clip",
                    serde_json::json!({"camera":name,"clip_start":0}),
                    format!(
                        "warning: camera {name}: ignored zero near clip; using the camera default"
                    ),
                );
            }
            inputs
        }
    }
}

/// glTF photometric units: lux for suns, candela for local lights. The
/// renderer uses radiometric irradiance / isotropic power (Blender convention).
/// LUMENS_PER_WATT is the photometric conversion used for punctual-light import.
pub(super) fn import(
    doc: &gltf::Document,
    root: usize,
    asset: usize,
    world: Mat4,
    names: &[String],
    targets: &std::collections::HashSet<&str>,
    overrides: &::vork_scene::v2::Table<::vork_scene::v2::AssetNodeOverrides>,
    out: &mut Vec<EvalNode>,
    camera_materials: &mut vork_scene::v2::Table<vork_scene::v2::Material>,
) -> Result<()> {
    let selected = crate::import::SelectedNodes::new(doc)?;
    import_selected(doc, &selected, root, asset, world, names, targets, overrides, out, camera_materials)
}

pub(super) fn import_selected(
    doc: &gltf::Document,
    selected: &crate::import::SelectedNodes,
    root: usize,
    asset: usize,
    world: Mat4,
    names: &[String],
    targets: &std::collections::HashSet<&str>,
    overrides: &::vork_scene::v2::Table<::vork_scene::v2::AssetNodeOverrides>,
    out: &mut Vec<EvalNode>,
    camera_materials: &mut vork_scene::v2::Table<vork_scene::v2::Material>,
) -> Result<()> {
    let animated = doc.animations().next().is_some();
    // Each node's imported visibility mask, ANDed parent first.
    let mut masks: Vec<u32> = Vec::new();
    let mut transforms = Vec::new();
    for (node, depth) in selected.nodes(doc) {
        masks.truncate(depth);
        transforms.truncate(depth);
        let parent = transforms.last().copied().unwrap_or(Mat4::IDENTITY);
        let local = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        let own = buffers::imported_override(overrides, node.index(), node.name().unwrap_or(""))
            .and_then(|own| own.visibility.as_ref())
            .map_or(constants::RAY_VISIBILITY_ALL, object_visibility_mask);
        let mask = masks.last().copied().unwrap_or(constants::RAY_VISIBILITY_ALL) & own;
        masks.push(mask);
        transforms.push(local);
        let name = &names[node.index()];
        if node.camera().is_none() && node.light().is_none() && targets.contains(name.as_str()) {
            out.push(EvalNode {
                node: serde_json::from_value(serde_json::json!({"name":name}))?,
                parent: Some(root), world: world * local, dynamic: animated, camera: None,
                embedded: Some((asset, node.index(), root, None)),
            });
        }
        if let Some(camera) = node.camera() {
            let lens = imported_camera_inputs(&camera, &name);
            let mut value = serde_json::json!({"type":"camera", "name":name});
            let material=format!("{name}/camera");
            camera_materials.insert(material.clone(),serde_json::from_value(serde_json::json!({"program":"std/camera","inputs":lens}))?);
            value["material"]=material.into();
            let mut imported: Node = serde_json::from_value(value)?;
            imported.visibility = visibility_from_mask(mask);
            out.push(EvalNode { camera: None,
                node: imported, parent: Some(root), world: world * local, dynamic: animated,
                embedded: Some((asset, node.index(), root, None)),
            });
        }
        if let Some(light) = node.light() {
            use gltf::khr_lights_punctual::Kind;
            let (shape, intensity, cone) = match light.kind() {
                Kind::Directional => (
                    vork_scene::LightShape::Sun,
                    light.intensity() / constants::LUMENS_PER_WATT,
                    None,
                ),
                Kind::Point => (
                    vork_scene::LightShape::Point,
                    light.intensity() * (4. * std::f32::consts::PI / constants::LUMENS_PER_WATT),
                    None,
                ),
                Kind::Spot {
                    inner_cone_angle,
                    outer_cone_angle,
                } => (
                    vork_scene::LightShape::Spot,
                    light.intensity() * (4. * std::f32::consts::PI / constants::LUMENS_PER_WATT),
                    Some((outer_cone_angle * 2., (inner_cone_angle.cos() - outer_cone_angle.cos()) / (1. - outer_cone_angle.cos()))),
                ),
            };
            // An imported light is a v2 light node with glTF's values; it casts
            // shadows like an authored light (Blender's import default).
            let mut fields = serde_json::json!({
                "type": "light",
                "name": name,
                "shape": shape,
                "color": light.color(),
                "energy": intensity,
                // Punctual: glTF lights have no angular size.
                "angle": 0,
            });
            if let Some((size, blend)) = cone {
                fields["spot_size"] = size.into();
                fields["spot_blend"] = blend.into();
            }
            let mut imported: Node = serde_json::from_value(fields)?;
            imported.visibility = visibility_from_mask(mask);
            out.push(EvalNode { camera: None,
                node: imported,
                parent: Some(root),
                world: world * local,
                dynamic: animated,
                embedded: Some((asset, node.index(), root, light.range())),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    // Scaling a batch of individually faint lights must scale scene-linear
    // illumination even when every receiver lies outside the old cutoff.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn faint_lights_preserve_energy_under_display_gain() -> Result<()> {
        let r = crate::test_renderer()?;
        let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let mut input:serde_json::Value=serde_json::from_str(include_str!("../tests/fixtures/analytic.json"))?;
        input["animation"]=serde_json::json!([]);
        input["render"]=serde_json::json!({"resolution":[8,8],"settings":{"samples":1,"integrator":"raster","probes":null,"denoiser":null}});
        input["materials"]=serde_json::json!({"mat":{"inputs":{"base_color":[1,1,1],"specular_weight":0}}});
        input["nodes"]=serde_json::json!([
            {"type":"camera","translation":[0,0,5],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":1}}},
            {"type":"mesh","geometry":"shape_box","materials":["mat"]},
            {"type":"light","shape":"point","translation":[0,0,3],"energy":1,"shadowed_by":[]},
            {"type":"light","shape":"point","translation":[1,0,3],"energy":1,"shadowed_by":[]},
            {"type":"light","shape":"environment","energy":0}]);
        let mut frames=Vec::new();
        for power in [1.,0.01] {
            input["nodes"][2]["energy"]=serde_json::json!(power);
            input["nodes"][3]["energy"]=serde_json::json!(power);
            let scene=r.install(vork_scene::v2::from_test_value(input.clone())?,&root)?;
            let mut frame=scene.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
            frame.submit_outputs(&scene,&r,0.,crate::ReadbackOutputs {float:crate::FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            frames.push(frame.collect(&r)?.linear_rgba.unwrap());
        }
        assert!(frames[0].iter().any(|p|p[0]>0.001));
        for (bright,faint) in frames[0].iter().zip(&frames[1]) {
            for c in 0..3 {assert!((bright[c]-faint[c]*100.).abs()<bright[c]*0.002+1e-6,"lost faint illumination: {bright:?} vs {faint:?}");}
        }
        Ok(())
    }

    use super::*;
    #[test]
    fn receiver_masks_follow_evaluated_visibility_and_explicit_selection() {
        let mut light = Light::zeroed();
        let word = constants::LIGHT_CONTRIBUTION_WORD;
        let default = constants::RAY_VISIBILITY_ALL | constants::LIGHT_LINK_ALL;
        light.shadow_offsets[word] = default & !constants::RAY_SHADOW;
        assert!(!needs_receiver_masks(&[light]));
        light.shadow_offsets[word] = default & !constants::RAY_DIFFUSE;
        assert!(needs_receiver_masks(&[light]));
        light.shadow_offsets[word] = default & !constants::RAY_SPECULAR;
        assert!(needs_receiver_masks(&[light]));
        // An explicit selection of every named group still excludes ungrouped receivers.
        light.shadow_offsets[word] = default & !constants::LIGHT_LINK_ALL;
        light.shadow_offsets[constants::LIGHT_LINK_WORD] = u32::MAX;
        assert!(needs_receiver_masks(&[light]));
        light.shadow_offsets[word] = default;
        assert!(!needs_receiver_masks(&[light]));
        assert!(!needs_receiver_masks(&[]));
    }

    #[test]
    fn nearly_parallel_area_lights_use_the_zero_spread_record() {
        for shape in ["rectangle", "ellipse"] {
            for spread in [0., 1e-6, 1e-20] {
                let input = serde_json::json!({"type":"light","shape":shape,"spread":spread});
                let nodes = [EvalNode { camera: None,
                    node: vork_scene::v2::from_test_value(input).unwrap(), parent: None,
                    world: Mat4::IDENTITY, dynamic: false, embedded: None,
                }];
                let links = links::Links::new(&nodes).unwrap();
                let plan = LightPlan::logical(&nodes, &wgpu::Limits::default(), false, &Default::default(), None).unwrap();
                let lights = plan.evaluate(&nodes, &[Mat4::IDENTITY], &links).unwrap();
                assert_eq!(lights[0].emitter_v[3], -1.);
                assert_eq!(lights[0].projection[3], std::f32::consts::PI);
            }
        }
    }

    #[test]
    fn area_height_follows_size_unless_explicit() {
        for shape in ["rectangle", "ellipse"] {
            for authored_height in [None, Some(2.)] {
                let mut input = serde_json::json!({"type":"light","shape":shape,"size":4.});
                if let Some(height) = authored_height { input["size_y"] = height.into(); }
                let mut nodes = vec![EvalNode { camera: None,
                    node: vork_scene::v2::from_test_value(input).unwrap(), parent: None,
                    world: Mat4::IDENTITY, dynamic: false, embedded: None,
                }];
                for width in [4., 6.] {
                    let NodeKind::Light { size, .. } = &mut nodes[0].node.kind else { unreachable!() };
                    *size = width;
                    let links = links::Links::new(&nodes).unwrap();
                    let plan = LightPlan::logical(&nodes, &wgpu::Limits::default(), false, &Default::default(), None).unwrap();
                    let lights = plan.evaluate(
                        &nodes, &[Mat4::IDENTITY], &links).unwrap();
                    assert_eq!(Vec3::from_slice(&lights[0].emitter_u).length(), width);
                    assert_eq!(Vec3::from_slice(&lights[0].emitter_v).length(), authored_height.unwrap_or(width));
                }
            }
        }
    }

    #[test]
    fn punctual_units_hierarchy_and_cones() {
        let doc = gltf::Gltf::from_slice(
            br#"{
            "asset":{"version":"2.0"}, "extensionsUsed":["KHR_lights_punctual"],
            "extensions":{"KHR_lights_punctual":{"lights":[
                {"type":"directional","intensity":683},
                {"type":"point","intensity":683,"range":7},
                {"type":"spot","intensity":683,"spot":{"innerConeAngle":0.2,"outerConeAngle":0.6}}
            ]}},
            "scene":0,"scenes":[{"nodes":[0]}],"nodes":[
                {"translation":[2,3,4],"children":[1,2,3]},
                {"extensions":{"KHR_lights_punctual":{"light":0}}},
                {"translation":[1,0,0],"extensions":{"KHR_lights_punctual":{"light":1}}},
                {"extensions":{"KHR_lights_punctual":{"light":2}}}
            ]}"#,
        )
        .unwrap()
        .document;
        let mut nodes = Vec::new();
        let names = crate::import::identity::scene_names(&doc, false, "rig").unwrap();
        import(
            &doc,
            0,
            0,
            Mat4::from_translation(Vec3::X),
            &names, &Default::default(),
            &Default::default(),
            &mut nodes, &mut Default::default(),
        )
        .unwrap();
        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[1].node.name, "rig/#2");
        assert_eq!(
            nodes[1].world.transform_point3(Vec3::ZERO),
            Vec3::new(4., 3., 4.)
        );
        assert_eq!(nodes[1].embedded.unwrap().3, Some(7.));
        let overrides = vork_scene::v2::from_test_value(serde_json::json!({"#0":{"visible_diffuse":false},"#2":{"visible_glossy":false}})).unwrap();
        let mut masked = Vec::new();
        import(&doc, 0, 0, Mat4::IDENTITY, &names, &Default::default(), &overrides, &mut masked, &mut Default::default()).unwrap();
        assert!(!masked[1].node.visibility.diffuse && !masked[1].node.visibility.glossy);
        assert!(!masked[0].node.visibility.diffuse && masked[0].node.visibility.glossy);
        use vork_scene::LightShape;
        assert!(
            matches!(nodes[0].node.kind, NodeKind::Light { shape: LightShape::Sun, energy: Some(intensity), .. } if (intensity-1.).abs()<1e-5)
        );
        assert!(
            matches!(nodes[1].node.kind, NodeKind::Light { shape: LightShape::Point, energy: Some(intensity), .. } if (intensity-4.*std::f32::consts::PI).abs()<1e-5)
        );
        assert!(
            matches!(nodes[2].node.kind, NodeKind::Light { shape: LightShape::Spot, spot_size: size, spot_blend: blend, .. } if (size - 1.2).abs() < 1e-6 && (vork_scene::spot_inner_angle(size, blend) - 0.2).abs() < 1e-6)
        );
    }
}

/// Shared install-time packing for object ray visibility (light contributions are separate).
/// Per-ray refinements keep volume scattering; `visible` disables every ray.
pub(crate) fn object_visibility_mask(v: &::vork_scene::v2::Visibility) -> u32 {
    if !v.visible { return 0; }
    constants::RAY_VOLUME | [
        (v.camera, constants::RAY_CAMERA),
        (v.shadow, constants::RAY_SHADOW),
        (v.diffuse, constants::RAY_DIFFUSE),
        (v.glossy, constants::RAY_SPECULAR),
        (v.transmission, constants::RAY_TRANSMISSION),
    ]
    .into_iter()
    .fold(0, |bits, (visible, flag)| {
        bits | if visible { flag } else { 0 }
    })
}

pub(crate) fn visibility_warnings(nodes: &[::vork_scene::v2::Node]) -> Vec<crate::warnings::RenderWarning> {
    fn visit(nodes: &[::vork_scene::v2::Node], inherited: bool, warnings: &mut Vec<crate::warnings::RenderWarning>) {
        for node in nodes {
            let transmission = inherited && node.visibility.transmission;
            if matches!(node.kind, ::vork_scene::v2::NodeKind::Light { .. }) && (!transmission || !node.visibility.shadow) {
                warnings.push(crate::warnings::RenderWarning {
                    code: "light_visibility",
                    requested: serde_json::json!({"node":node,"inherited_transmission":inherited}),
                    dropped: format!("warning: light {:?}: visible_shadow and visible_transmission are reserved on lights; use shadowed_by for shadows and keep visible_transmission true for consistent results across profiles", node.name),
                });
            }
            visit(&node.children, transmission, warnings);
        }
    }
    let mut warnings = Vec::new();
    visit(nodes, true, &mut warnings);
    warnings
}

/// Admit object transmission masks where transport consumes them: path transport
/// or raster ray-refraction objects. Light transmission masks remain reserved.
pub(crate) fn validate_visibility(scene: &::vork_scene::v2::Scene) -> Result<()> {
    use ::vork_scene::v2::{NodeKind, Visibility};
    if scene.delivery {
        let warnings = visibility_warnings(&scene.nodes);
        if !warnings.is_empty() {
            crate::warnings::refreshable(crate::warnings::WarningSource::LightVisibility, warnings);
        }
        for target in scene.track_targets()?.into_iter().flatten() {
            if let ::vork_scene::TrackTarget::Node {node,property: ::vork_scene::NodeProperty::Visibility(::vork_scene::Ray::Shadow|::vork_scene::Ray::Transmission)}=target {
                fn light(nodes:&[::vork_scene::v2::Node],name:&str)->bool {nodes.iter().any(|n|n.name==name && matches!(n.kind,NodeKind::Light {..}) || light(&n.children,name))}
                if light(&scene.nodes,&node) {crate::warnings::dropped("light_visibility_track", serde_json::json!({"node":node,"tracks":scene.animation}), format!("warning: light {node:?}: shadow/transmission visibility tracks are unsupported on lights"));}
            }
        }
        return Ok(());
    }
    fn reserved(name: &str, value: &Visibility, transmission: bool) -> Result<()> {
        ensure!(
            value.transmission || transmission,
            "node {name}: visible_transmission is not yet supported by this renderer"
        );
        Ok(())
    }
    fn visit(nodes: &[::vork_scene::v2::Node], parent: &Visibility, transmission: bool) -> Result<()> {
        for node in nodes {
            let mut effective = node.visibility.clone();
            crate::buffers::inherit_visibility(&mut effective, parent);
            if matches!(node.kind, NodeKind::Light { .. }) {
                ensure!(
                    effective.transmission,
                    "light transmission visibility is not yet supported by this renderer"
                );
            } else {
                reserved(&node.name, &effective, transmission)?;
            }
            if matches!(node.kind, NodeKind::Light { .. }) {
                ensure!(
                    node.visibility.shadow,
                    "light {}: visible_shadow is not a light contribution field",
                    node.name
                );
            }
            if let NodeKind::Asset {
                nodes: overrides, ..
            } = &node.kind
            {
                for (name, node) in overrides {
                    if let Some(visibility) = &node.visibility {
                        reserved(name, visibility, transmission)?;
                    }
                }
            }
            visit(&node.children, &effective, transmission)?;
        }
        Ok(())
    }
    let path = matches!(scene.render.settings.integrator, vork_scene::Integrator::Path(_));
    let transmission = path || scene.render.settings.integrator.raster().is_some_and(|r|matches!(r.refraction, vork_scene::Refraction::Ray | vork_scene::Refraction::Auto));
    visit(&scene.nodes, &Visibility::default(), transmission)?;
    use ::vork_scene::{NodeProperty, Ray, TrackTarget};
    for target in scene.track_targets()?.into_iter().flatten() {
        let TrackTarget::Node {
            node: name,
            property: NodeProperty::Visibility(ray),
        } = target
        else {
            continue;
        };
        let path = format!("[\"nodes\",{name:?},\"visibility\",{ray:?}]").to_lowercase();
        ensure!(
            matches!(
                ray,
                Ray::All | Ray::Camera | Ray::Shadow | Ray::Diffuse | Ray::Glossy
            ) || (transmission && matches!(ray, Ray::Transmission)),
            "{path} is not yet supported by this renderer"
        );
        fn find<'a>(
            nodes: &'a [::vork_scene::v2::Node],
            name: &str,
        ) -> Option<&'a ::vork_scene::v2::Node> {
            nodes.iter().find_map(|node| {
                if node.name == name {
                    Some(node)
                } else {
                    find(&node.children, name)
                }
            })
        }
        if let Some(node) = find(&scene.nodes, &name) {
            ensure!(
                ray != Ray::Shadow || !matches!(node.kind, NodeKind::Light { .. }),
                "light visibility shadow is not a light contribution field: {path}"
            );
            ensure!(
                ray != Ray::Transmission || !matches!(node.kind, NodeKind::Light { .. }),
                "light transmission visibility is not yet supported by this renderer"
            );
        }
    }
    Ok(())
}
#[cfg(test)]
mod visibility_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn visibility_payload_survives_half_float_storage() {
        // CPU mirror of visibility.wgsl: exhaustive packed RGB5/roughness payloads
        // check the actual f16 attachment precision, including -2048 at the edge.
        let constant = |name: &str| -> f32 {
            include_str!(concat!(env!("OUT_DIR"), "/constants.wgsl"))
                .lines()
                .find(|line| line.starts_with(&format!("const {name}:")))
                .unwrap()
                .split('=')
                .nth(1)
                .unwrap()
                .trim()
                .trim_end_matches(';')
                .parse()
                .unwrap()
        };
        let base = constant("REG_REFLECTION_PACK_BASE");
        let specular_offset = constant("REG_WORLD_SPECULAR_OFFSET");
        let offset = base * base;
        for payload in 0..offset as u32 {
            let encoded = -(payload as f32 + specular_offset);
            let stored = half::f16::from_f32(encoded).to_f32();
            assert!(stored < -1.);
            assert_eq!(-stored - specular_offset, payload as f32);
            for diffuse in [false, true] {
                for specular in [false, true] {
                    let value = payload as f32 + if diffuse { 0. } else { offset };
                    let encoded = if specular { value } else { -value - 1. };
                    let stored = half::f16::from_f32(encoded).to_f32();
                    assert_eq!(stored, encoded);
                    assert_eq!(stored >= 0., specular);
                    let decoded = if stored < 0. { -stored - 1. } else { stored };
                    assert_eq!(decoded < offset, diffuse);
                    assert_eq!(decoded % offset, payload as f32);
                }
            }
        }
    }

    #[test]
    fn reserved_ray_masks_fail_after_native_producer_activation() -> Result<()> {
        for field in ["transmission"] {
            let mut node = json!({"type":"node","name":"cube"});
            node[format!("visible_{field}")] = false.into();
            let scene = vork_scene::v2::from_test_value(json!({"version":2,"nodes":[node],"render":{"settings":{"integrator":"raster","refraction":"screen"}}}))?;
            assert!(
                validate_visibility(&scene)
                    .unwrap_err()
                    .to_string()
                    .contains(field)
            );
        }
        Ok(())
    }

    #[test]
    fn path_accepts_object_transmission_visibility() -> Result<()> {
        let mut document = json!({"version":2,
            "render":{"settings":{"integrator":"path","denoiser":null}},
            "nodes":[{"type":"node","name":"rig","visible_transmission":false}],
            "animation":[{"tracks":[{"path":["nodes","rig","visible_transmission"],
                "keys":[[0,false],[1,true]],"interpolation":"STEP"}]}]});
        let scene = vork_scene::v2::from_test_value(document.clone())?;
        validate_visibility(&scene)?;
        document["nodes"][0] = json!({"type":"light","name":"rig","shape":"environment"});
        let scene = vork_scene::v2::from_test_value(document)?;
        assert!(validate_visibility(&scene).unwrap_err().to_string().contains("light transmission visibility"));
        Ok(())
    }

    #[test]
    fn environment_accepts_inherited_contribution_mask() -> Result<()> {
        let scene = vork_scene::v2::from_test_value(
            json!({"version":2,"nodes":[{"type":"node","visible_glossy":false,"children":[{"type":"light","shape":"environment"}]}]}),
        )?;
        validate_visibility(&scene)?;
        Ok(())
    }

    #[test]
    fn light_mask_inherits_and_fully_disabled_static_light_installs_no_record() -> Result<()> {
        let parent: Node =
            vork_scene::v2::from_test_value(json!({"type":"node","visible_glossy":false}))?;
        let lamp: Node =
            vork_scene::v2::from_test_value(json!({"type":"light","shape":"sun","shadowed_by":[]}))?;
        let mut nodes = vec![
            EvalNode { camera: None,
                node: parent,
                parent: None,
                world: Mat4::IDENTITY,
                dynamic: false,
                embedded: None,
            },
            EvalNode { camera: None,
                node: lamp,
                parent: Some(0),
                world: Mat4::IDENTITY,
                dynamic: false,
                embedded: None,
            },
        ];
        let plan = LightPlan::logical(&nodes, &wgpu::Limits::default(), false, &Default::default(), None)?;
        let lights = plan.evaluate(
            &nodes,
            &[Mat4::IDENTITY; 2],
            &links::Links::new(&nodes).unwrap())?;
        assert_eq!(
            lights[0].shadow_offsets[constants::LIGHT_CONTRIBUTION_WORD]
                & constants::RAY_VISIBILITY_ALL,
            constants::RAY_VISIBILITY_ALL & !constants::RAY_SPECULAR & !constants::RAY_CAMERA
        );
        nodes[0].node.visibility.diffuse = false;
        let plan = LightPlan::logical(&nodes, &wgpu::Limits::default(), false, &Default::default(), None)?;
        assert!(plan.nodes.is_empty());
        Ok(())
    }

    #[test]
    fn capped_views_admit_only_the_reserved_light_table() -> Result<()> {
        let scene: Scene = vork_scene::v2::from_test_value(serde_json::json!({"version":2,
            "nodes":[{"type":"light","shape":"sun","name":"dark","energy":0},{"type":"light","shape":"sun","name":"bright","energy":1}]
        }))?;
        let nodes: Vec<_> = scene.nodes.iter().cloned().map(|node| EvalNode {
            node, parent: None, world: Mat4::IDENTITY, dynamic: false, camera: None, embedded: None,
        }).collect();
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: std::mem::size_of::<Light>() as u64,
            ..Default::default()
        };
        let plan = LightPlan::logical(&nodes, &limits, false, &Default::default(), Some(1))?;
        assert_eq!(plan.capacity(), 1);
        assert_eq!(plan.nodes.len(), 2);
        let mut evaluated = [Light::zeroed(); 2];
        for light in &mut evaluated {
            light.shadow_offsets[constants::LIGHT_CONTRIBUTION_WORD] = constants::RAY_DIFFUSE | constants::LIGHT_LINK_ALL;
        }
        evaluated[1].radiance[0] = 1.;
        assert_eq!(plan.for_view(&evaluated, None)[0].radiance[0], 1.);
        assert!(plan.for_view(&evaluated, Some(&[true, false])).is_empty());
        Ok(())
    }

    #[test]
    fn light_camera_inheritance_and_own_shadow_semantics() -> Result<()> {
        let mut scene: ::vork_scene::v2::Scene = vork_scene::v2::from_test_value(json!({
            "version":2,"nodes":[{"name":"rig","type":"node",
            "visible_camera":false,"visible_shadow":false,
            "children":[{"name":"lamp","type":"light","shape":"point"}]}]}))?;
        validate_visibility(&scene)?;
        scene.nodes[0].children[0].visibility.shadow = false;
        assert!(
            validate_visibility(&scene)
                .unwrap_err()
                .to_string()
                .contains("not a light contribution field")
        );
        Ok(())
    }

    #[test]
    fn animated_shadow_visibility_reaches_the_native_uploader() -> Result<()> {
        let scene = vork_scene::v2::from_test_value(
            json!({"version":2,
            "nodes":[{"type":"node","name":"cube"}],
            "animation":[{"tracks":[{"path":["nodes","cube","visible_shadow"],"keys":[[0,true],[1,false]],"interpolation":"STEP"}]}]}),
        )?;
        validate_visibility(&scene)?;
        Ok(())
    }
}

#[cfg(test)]
mod imported_camera_tests {
    use super::*;
    /// Imported cameras and lights inherit visibility overrides parent first:
    /// a branch's override reaches its own descendants and not a sibling's.
    #[test]
    fn imported_cameras_inherit_overrides_along_their_own_branch() -> Result<()> {
        let document = gltf::Gltf::from_slice(serde_json::to_string(&serde_json::json!({
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
            "nodes":[{"name":"root","children":[1,3]},{"name":"mid","children":[2]},
                {"name":"leaf","camera":0},{"name":"side","camera":0}],
            "cameras":[{"type":"perspective","perspective":{"yfov":0.5,"znear":0.1}}]}))?.as_bytes())?.document;
        let names = crate::import::identity::scene_names(&document, false, "rig")?;
        let overrides = vork_scene::v2::from_test_value(serde_json::json!({
            "#0":{"visible_glossy":false},"mid":{"visible_camera":false}}))?;
        let (mut nodes, mut materials) = (Vec::new(), Default::default());
        import(&document, 0, 0, Mat4::IDENTITY, &names, &Default::default(), &overrides, &mut nodes, &mut materials)?;
        let visibility = |name: &str| nodes.iter().find(|n| n.node.name == name).map(|n| n.node.visibility.clone());
        let leaf = visibility("rig/leaf").context("leaf camera")?;
        let side = visibility("rig/side").context("side camera")?;
        assert!(!leaf.camera && !leaf.glossy && leaf.diffuse);
        assert!(side.camera && !side.glossy && side.diffuse);
        Ok(())
    }
    #[test]
    fn gltf_cameras_keep_vertical_framing_clips_and_node_transforms() -> Result<()> {
        let document = gltf::Gltf::from_slice(include_bytes!("../tests/fixtures/imported-camera.gltf"))?.document;
        let mut nodes = Vec::new();
        let mut materials=Default::default();
        let names = crate::import::identity::scene_names(&document, false, "rig")?;
        import(&document, 0, 0, Mat4::from_translation(Vec3::X), &names, &Default::default(), &Default::default(), &mut nodes, &mut materials)?;
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].node.name, "rig/shot");
        assert_eq!(nodes[1].node.name, "rig/#2");
        assert_eq!(nodes[0].world.transform_point3(Vec3::ZERO), Vec3::new(3., 3., 9.));
        let inputs=serde_json::to_value(&materials["rig/shot/camera"].inputs)?;
        assert_eq!(inputs["fit"],"vertical");
        assert!((inputs["lens"].as_f64().unwrap() as f32-24./(2.*0.5f32.tan())).abs()<1e-5);
        assert_eq!(inputs["clip_start"],0.2f32);assert_eq!(inputs["clip_end"],50.);
        let inputs=serde_json::to_value(&materials["rig/#2/camera"].inputs)?;
        assert_eq!(inputs["projection"],"ortho");assert_eq!(inputs["ortho_scale"],4.);
        Ok(())
    }
}
    #[test]
    fn delivery_light_masks_warn_for_static_and_tracked_requests() -> Result<()> {
        let mut scene = vork_scene::v2::Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera"},
            {"type":"light","name":"lamp","shape":"point","visible_shadow":false}],
            "animation":[{"tracks":[{"path":["nodes","lamp","visible_shadow"],"keys":[[0,true],[1,false]]}]}]}"#)?;
        scene.delivery = true;
        let collector = crate::warnings::Collector::default();
        let _scope = collector.enter();
        validate_visibility(&scene)?;
        let warnings = collector.snapshot();
        for code in ["light_visibility", "light_visibility_track"] {
            assert!(warnings.iter().any(|warning|warning.code == code), "{warnings:?}");
        }
        Ok(())
    }
