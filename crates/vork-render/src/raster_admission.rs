//! Qualify path-only look features against the selected raster profile.
use crate::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(crate) struct Unsupported(BTreeMap<&'static str, BTreeSet<String>>);

impl Unsupported {
    pub(crate) fn add(&mut self, feature: &'static str, object: impl Into<String>) {
        self.0.entry(feature).or_default().insert(object.into());
    }
    pub(crate) fn extend(&mut self, reasons: impl IntoIterator<Item = (&'static str, String)>) {
        for (feature, object) in reasons { self.add(feature, object); }
    }
    pub(crate) fn refuse(self) -> Result<()> {
        if self.0.is_empty() { return Ok(()); }
        let reasons = self.0.into_iter().map(|(feature, objects)| (feature.to_owned(), objects.into_iter().collect())).collect();
        Err(failure::scene(anyhow::Error::new(failure::RasterRefused(reasons))))
    }
}

/// A node's name with its ancestors', as an author finds it in the document.
pub(crate) fn node_path(parent: &str, node: &Node) -> String {
    if parent.is_empty() { node.name.clone() } else { format!("{parent}/{}", node.name) }
}

/// How a refusal names a node: its path, or for an unnamed node what it is and where.
pub(crate) fn node_label(parent: &str, node: &Node, origins: &BTreeMap<String, Vec<String>>) -> String {
    if !node.name.is_empty() { return format!("`{}`", node_path(parent, node)); }
    let what = match &node.kind {
        NodeKind::Light { shape: vork_scene::LightShape::Environment, medium: Some(medium), .. } => {
            let location = medium.starts_with('~').then(|| origins.get(&format!("materials.{medium}"))).flatten();
            match location {
                Some(paths) => format!("the World medium at {}", paths.join(", ")),
                None => format!("the World medium `{medium}`"),
            }
        },
        NodeKind::Light { shape, .. } => format!("an unnamed {} light", format!("{shape:?}").to_lowercase()),
        NodeKind::Mesh { geometry, .. } => format!("an unnamed mesh of geometry `{geometry}`"),
        NodeKind::Asset { file, .. } => format!("an unnamed asset `{file}`"),
        NodeKind::Camera { .. } => "an unnamed camera".to_owned(),
        _ => "an unnamed node".to_owned(),
    };
    if parent.is_empty() { what } else { format!("{what} under `{parent}`") }
}

pub(crate) fn warn(feature: &str, object: &str, fallback: &str) {
    warnings::approximated("raster_approximation",
        serde_json::json!({"feature": feature, "node": object}),
        format!("raster: {feature} on {object}: {fallback}"));
}

pub(crate) fn approximates(scene: &Scene) -> bool {
    scene.render.settings.approximate_path_looks && !scene.render.settings.integrator.is_path()
}

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct Placement {
    name: String,
    pub address: String,
    unnamed: bool,
}

impl Placement {
    pub(crate) fn new(parent: &str, address: String, node: &Node, origins: &BTreeMap<String, Vec<String>>) -> Self {
        let unnamed = node.name.is_empty();
        let name = if unnamed { node_label(parent, node, origins) } else { node_path(parent, node) };
        Self {name, address, unnamed}
    }

    pub(crate) fn label(&self) -> String {
        if self.unnamed { self.name.clone() } else { format!("`{}`", self.name) }
    }

    fn warning_label(&self) -> String {
        let label = self.label();
        if self.unnamed { format!("{label} at {}", self.address) } else { label }
    }
}

pub(crate) fn node_address(parent: &str, index: usize) -> String {
    let mut address = parent.to_owned();
    append_node_address(&mut address, index);
    address
}

pub(crate) fn append_node_address(address: &mut String, index: usize) {
    use std::fmt::Write as _;
    let prefix = if address.is_empty() { "nodes" } else { ".children" };
    write!(address, "{prefix}[{index}]").unwrap();
}

pub(crate) fn warn_node(feature: &str, object: &Placement, fallback: &str) {
    let label = object.warning_label();
    let node = if object.unnamed { &label } else { &object.name };
    warnings::approximated("raster_approximation",
        serde_json::json!({"feature": feature, "node": node, "address": object.address}),
        format!("raster: {feature} on {label}: {fallback}"));
}

pub(crate) fn warn_camera_fallback(camera: &Placement, time: Option<f32>) {
    let label = camera.warning_label();
    let node = if camera.unnamed { &label } else { &camera.name };
    let sample = time.map_or_else(String::new, |t| format!(" at sample time {t} s"));
    warnings::first_approximation("raster_approximation",
        serde_json::json!({"feature": "camera without a projective calibration", "node": node, "address": camera.address}),
        format!("raster: camera without a projective calibration on {label}{sample}: drawn with a standard perspective lens"));
}

#[derive(Clone, Copy)]
pub(crate) enum BoundEffect {
    PhysicalHair,
    ParticipatingMedia,
}
impl BoundEffect {
    pub(crate) fn feature(self) -> &'static str {
        match self {
            Self::PhysicalHair => "physical hair",
            Self::ParticipatingMedia => "participating media",
        }
    }

    pub(crate) fn fallback(self) -> &'static str {
        match self {
            Self::PhysicalHair => "drawn as lit curves",
            Self::ParticipatingMedia => "omitted",
        }
    }
}

pub(crate) fn authored(scene: &mut Scene) -> Result<()> {
    if scene.render.settings.integrator.is_path() { return Ok(()); }
    let mut unsupported = Unsupported::default();
    let approximate_path_looks = scene.render.settings.approximate_path_looks;
    if let Some(propagation) = &scene.propagation {
        let object = format!("program `{}`", propagation.program);
        if approximate_path_looks { warn("curved propagation", &object, "drawn with straight rays"); }
        else { unsupported.add("curved propagation", object); }
    }
    let mut feature = |feature, object: Placement, fallback: Option<&'static str>| {
        if let Some(message) = fallback.filter(|_| approximate_path_looks) { warn_node(feature, &object, message); }
        else { unsupported.add(feature, object.label()); }
    };
    fn visit(nodes: &mut [Node], geometry: &BTreeMap<String, vork_scene::v2::Geometry>,
        materials: &BTreeMap<String, vork_scene::v2::Material>, parent: &str, parent_address: &str, approximate_path_looks: bool,
        origins: &BTreeMap<String, Vec<String>>,
        feature: &mut impl FnMut(&'static str, Placement, Option<&'static str>)) {
        for (index, node) in nodes.iter_mut().enumerate() {
            let address = node_address(parent_address, index);
            let label = Placement::new(parent, address.clone(), node, origins);
            if node.is_holdout {
                feature("holdouts", label.clone(), Some("drawn as ordinary geometry"));
                if approximate_path_looks { node.is_holdout = false; }
            }
            if node.is_shadow_catcher {
                feature("shadow catchers", label.clone(), Some("drawn as ordinary geometry"));
                if approximate_path_looks { node.is_shadow_catcher = false; }
            }
            match &node.kind {
                NodeKind::Asset {file, materials, ..} if splats::is_file(file) => {
                    let fallback = if materials.is_empty() {
                        "drawn as opaque low-poly ellipsoids with view-independent colour"
                    } else {
                        "drawn as low-poly ellipsoids without Gaussian opacity or falloff"
                    };
                    feature("Gaussian splats", label, Some(fallback));
                }
                NodeKind::Light {shape: vork_scene::LightShape::Environment, medium: Some(_), ..} =>
                    feature("participating media", label, Some("omitted")),
                NodeKind::Light {shape, image, face_image, ..} if !matches!(shape, vork_scene::LightShape::Environment) => {
                    if face_image.is_some() {
                        feature("rectangle face images", label.clone(), None);
                    }
                    if image.is_some() {
                        feature("image or IES lights", label, Some("drawn with analytic lighting"));
                    }
                }
                NodeKind::Mesh {geometry: name, materials: slots, ..} => {
                    let g = &geometry[name];
                    if matches!(g.topology, vork_scene::v2::Topology::Volume) {
                        feature("participating media", label.clone(), Some("omitted"));
                    }
                    // Previs reports both stock and custom hair from resolved bindings.
                    if !approximate_path_looks && install::native_material_slots(g).into_iter().any(|slot|
                        slots.get(slot).is_some_and(|m| materials[m].program == "std/hair")) {
                        feature("physical hair", label, Some("drawn as lit curves"));
                    }
                }
                _ => {}
            }
            let path = node_path(parent, node);
            visit(&mut node.children, geometry, materials, &path, &address, approximate_path_looks, origins, feature);
        }
    }
    let fields = scene.fields_mut();
    visit(&mut fields.nodes, &fields.geometry, &fields.materials, "", "", approximate_path_looks, &fields.origins, &mut feature);
    unsupported.refuse()
}

/// Skip replay when the only consumers of its output are volumes this
/// profile omits. Scene admission still validates the full simulation.
pub(crate) fn omits_simulation_replay(scene: &Scene) -> bool {
    use vork_scene::v2::{Geometry, Input, Keys, Topology};

    let Some(sim) = &scene.simulation else { return false; };
    // Scene validation requires every simulation write to belong to state.
    let reads_state = |name: &String| sim.state.contains(name);
    let geometry_reads_state = |g: &Geometry| g.buffer_dependencies().any(reads_state);
    let nodes = |visit: &mut dyn FnMut(&Node) -> bool| {
        let mut pending = scene.nodes.iter().collect::<Vec<_>>();
        while let Some(node) = pending.pop() {
            if visit(node) { return true; }
            pending.extend(&node.children);
        }
        false
    };
    let mut omitted_materials = BTreeSet::new();
    let mut retained_materials = BTreeSet::new();
    let mut state_meshes = BTreeSet::new();
    nodes(&mut |node| {
        match &node.kind {
            NodeKind::Mesh { geometry, materials, .. } => {
                let geometry = scene.geometry.get(geometry);
                if geometry.is_some_and(geometry_reads_state) {
                    state_meshes.insert(node.name.clone());
                }
                if geometry.is_some_and(|g| matches!(g.topology, Topology::Volume)) {
                    omitted_materials.extend(materials.iter().cloned());
                } else {
                    retained_materials.extend(materials.iter().cloned());
                }
            }
            NodeKind::Asset { materials, nodes, .. } =>
                retained_materials.extend(vork_scene::v2::AssetNodeOverrides::material_names(materials, nodes).cloned()),
            _ => {}
        }
        false
    });
    if omitted_materials.is_empty() {
        return false;
    }
    !scene.materials.iter().any(|(name, material)| {
        if sim.init.contains(&material.program) || sim.steps.contains(&material.program) {
            return false;
        }
        material.inputs.values().any(|input| match input {
            Input::Buffer(binding) => reads_state(&binding.buffer),
            Input::Grid(binding) => reads_state(&binding.grid)
                && (!omitted_materials.contains(name) || retained_materials.contains(name)),
            Input::Geometry(binding) => state_meshes.contains(binding.geometry.as_str()),
            Input::Geometries(binding) => binding.geometries.iter().any(|g| state_meshes.contains(g.as_str())),
            _ => false,
        })
    }) && !scene.geometry.values().any(|g| {
        !matches!(g.topology, Topology::Volume) && geometry_reads_state(g)
    }) && !nodes(&mut |node| {
        let NodeKind::Mesh { instances, skin, .. } = &node.kind else { return false; };
        instances.as_ref().is_some_and(|i| i.attributes.values().chain(i.count.iter())
            .chain(i.ids.iter()).any(reads_state))
            || skin.as_ref().is_some_and(|s| reads_state(&s.inverse_bind_matrices))
    }) && !scene.animation.iter().flat_map(|layer| layer.tracks.iter().flatten())
        .any(|track| matches!(&track.keys, Keys::Buffers { times, values } if reads_state(times) || reads_state(values)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulation_replay_requires_a_consumer_outside_omitted_volumes() -> Result<()> {
        use serde_json::json;
        let request = json!({"scene":{"version":2,"nodes":[{"type":"camera"}]},
            "options":{"name":"fire"}});
        let mut expanded = vork_std::sim::evaluate("smoke", &request.to_string())?["scene"].take();
        let mut scene = Scene::from_json(&serde_json::to_vec(&expanded)?)?;
        assert!(omits_simulation_replay(&scene));

        let material = serde_json::from_value(json!({"program":"std/openpbr",
            "inputs":{"reader":{"buffer":"fire_density"}}}))?;
        scene.fields_mut().materials.insert("reader".into(), material);
        assert!(!omits_simulation_replay(&scene));
        expanded["buffers"]["custom_result"] = json!({"type":"u32", "data":[0]});
        expanded["programs"]["fire_custom"] = json!({
            "schedule":"simulation", "dispatch":1,
            "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { result_store(0, 1u); }"
        });
        expanded["materials"]["fire_custom"] = json!({
            "program":"fire_custom", "inputs":{"result":{"buffer":"custom_result"}}
        });
        expanded["simulation"]["state"].as_array_mut().unwrap().push(json!("custom_result"));
        // An authored init-only program can coexist with generated solver steps.
        let mut mixed = expanded.clone();
        mixed["simulation"]["init"].as_array_mut().unwrap().push(json!("fire_custom"));
        let mixed = Scene::from_json(&serde_json::to_vec(&mixed)?)?;
        programs::solvers::admit(&mixed, std::path::Path::new("."))?;
        assert!(omits_simulation_replay(&mixed));
        expanded["simulation"]["steps"].as_array_mut().unwrap().push(json!("fire_custom"));
        // The simulation also works as an authored schedule without a solver record.
        expanded["simulation"].as_object_mut().unwrap().remove("solvers");
        let mut scene = Scene::from_json(&serde_json::to_vec(&expanded)?)?;
        assert!(omits_simulation_replay(&scene));
        scene.fields_mut().materials.insert("reader".into(), serde_json::from_value(json!({
            "program": "std/openpbr", "inputs": {"reader": {"buffer": "custom_result"}}
        }))?);
        assert!(!omits_simulation_replay(&scene));
        Ok(())
    }

    #[test]
    fn geometry_reader_retains_the_simulation_it_depends_on() -> Result<()> {
        use serde_json::json;
        let request = json!({"scene":{
            "version":2,
            "nodes":[{"type":"camera"},{"type":"node","children":[
                {"type":"mesh","name":"floor","geometry":"triangle"}
            ]}],
            "geometry":{"triangle":{"attributes":{"POSITION":{"type":"vec3","data":[
                [0,0,0],[1,0,0],[0,0,1]
            ]}}}},
            "buffers":{"scratch":{"type":"vec3","data":[[0,0,0]]}},
            "programs":{"read_mesh":{"schedule":"frame","dispatch":1,
                "source":"import vork; struct Inputs { Geometry mesh; }; void compute(ComputeContext c, Inputs i) { scratch_store(0, geometry_POSITION_load(i.mesh, 0)); }"}},
            "materials":{"reader":{"program":"read_mesh",
                "inputs":{"mesh":{"geometry":"floor"},"scratch":{"buffer":"scratch"}}}}
        },"options":{"name":"fire"}});
        let value = vork_std::sim::evaluate("smoke", &request.to_string())?;
        let mut scene = Scene::from_json(&serde_json::to_vec(&value["scene"])?)?;
        let volume_node = scene.nodes.iter().find(|node| {
            matches!(&node.kind, NodeKind::Mesh {geometry, ..}
                if matches!(scene.geometry[geometry].topology, vork_scene::v2::Topology::Volume))
        }).unwrap().name.clone();
        assert!(omits_simulation_replay(&scene));
        *scene.fields_mut().materials.get_mut("reader").unwrap().inputs.get_mut("mesh").unwrap() =
            serde_json::from_value(json!({"geometry":volume_node}))?;
        assert!(!omits_simulation_replay(&scene));
        Ok(())
    }

    #[test]
    fn resolved_approximations_distinguish_unnamed_nested_siblings() -> Result<()> {
        use serde_json::json;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("siblings.json");
        let mesh = json!({"type":"mesh","geometry":"strands","materials":["hair"]});
        let scene = json!({
            "version":2, "render":{"resolution":[8,8]},
            "geometry":{"strands":{"topology":"curves","attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[0,1,0],[0,2,0],[0,3,0]]}},
                "widths":{"type":"f32","data":[0.1,0.1,0.1,0.1]},"curve_vertex_counts":{"type":"u32","data":[4]}}},
            "materials":{"hair":{"program":"std/hair"}},
            "nodes":[{"type":"camera"},{"type":"node","children":[mesh.clone(), mesh]}]
        });
        std::fs::write(&path, serde_json::to_vec(&scene)?)?;
        let collector = warnings::Collector::quiet();
        let _scope = collector.enter();
        Renderer::check(&path, &vork_scene::Profile::load("std/previs")?, false)?;
        let warnings = collector.snapshot();
        let hair: Vec<_> = warnings.iter().filter(|w| w.dropped.contains("drawn as lit curves")).collect();
        assert_eq!(hair.len(), 2, "{warnings:?}");
        for (index, warning) in hair.iter().enumerate() {
            let address = format!("nodes[1].children[{index}]");
            assert_eq!(warning.requested["address"], address);
            assert!(warning.requested["node"].as_str().unwrap().ends_with(&address));
        }
        Ok(())
    }
}
