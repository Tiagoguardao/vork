//! Version 2 authoring contract: the one scene model the renderer installs.
mod output;
mod paint_reads;
pub use paint_reads::{PaintInput, PaintRead, PaintReads, PaintRole};
pub use image_plan::{CompositeReads, sampled_compositor_images, trace_compositor};
pub use output::{
    ColorConversion, LUMINANCE_REC709, OutputDestination, OutputDisplay, SRGB_DECODE_CURVE,
    SRGB_ENCODE_CUTOFF, WorkingColorSpace, linear_to_srgb, linear_to_srgb_f64, luminance_rec709,
    luminance_rec709_f64, srgb_to_linear, srgb_to_linear_f64,
};
pub use vork_time::Time;
pub mod animation;
mod buffer_words;
pub use buffer_words::{FileSpans, RowNumber};
pub mod canvas;
mod compose;
mod constants;
pub mod diagnostics;
pub mod geometry;
mod inline;
mod resources;
pub use resources::ResourceRead;
mod image_plan;
pub mod light;
pub mod material;
pub mod material_graph;
mod sim_callback;
mod sim_receipt;
pub use sim_receipt::{ReceiptContract, ReceiptDiagnostic, SimReceipt};
pub mod node;
mod node_index;
use node_index::NodeIndex;
pub mod profile;
pub mod render;
mod schema;
pub mod experimental;
pub mod targets;
pub mod text;
pub mod time;
mod validate;
mod writers;
pub use writers::document_writes;
pub use animation::*;
pub use canvas::{AspectRatio, Composition, DashArray, FillRule, Fit, ImagePaint, MaterialPaint, LineCap, LineJoin, NoDash, NoPaint, Paint, PaintLayer, PaintOrder, Space};
pub use text::{Content, Direction, FontFiles, FontStyle, FontWeight, FontWeightKeyword, LineBreak, LineHeight, LineHeightNormal, Run, TabSize, TextAlign, TextUnit, UnitProperty, WhiteSpace, WordBreak, laid_out_runs, laid_out_text, transform_origin, unit_ranges};
use anyhow::{Context, Result, bail, ensure};
pub use constants::{OPENPBR, OPENPBR_TABLE};
pub use inline::{definitions, named_references};
pub use geometry::*;
pub use light::*;
pub use material::*;
pub use node::*;
pub use profile::*;
pub use render::*;
pub use time::*;
pub use schema::{api_field, documents, full_help_reference, lookup_only_field, schema};
pub use validate::{validate_openpbr_input, CanvasRead, MediaReaders};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};
pub use targets::{StyleProperty, StyleInterpolation, NodeProperty, Ray, RenderProperty, TrackTarget, TrackValue, display_path};

// Serde buffers untagged/flattened fields through deserialize_any. Restore
// JSON's exact-number representation before lowering a numeric field to f32/f64.
pub(crate) fn numeric<'de, D: serde::Deserializer<'de>, T: serde::de::DeserializeOwned>(d: D) -> std::result::Result<T, D::Error> {
    serde_json::from_value(serde_json::Value::deserialize(d)?).map_err(serde::de::Error::custom)
}

pub(crate) fn lower_numeric_json(value: &mut serde_json::Value) -> std::result::Result<(), &'static str> {
    match value {
        serde_json::Value::Number(number) if !number.is_i64() && !number.is_u64() => {
            *number = serde_json::Number::from_f64(number.as_f64().ok_or("numeric input must be finite")?)
                .ok_or("numeric input must be finite")?;
        }
        serde_json::Value::Array(values) => for value in values { lower_numeric_json(value)?; },
        serde_json::Value::Object(values) => for value in values.values_mut() { lower_numeric_json(value)?; },
        _ => {}
    }
    Ok(())
}

pub type Table<T> = BTreeMap<String, T>;
/// A resource name or inline definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum NameOr<T> {
    Name(String),
    Inline(T),
}
// Paint reads belong to these exact nodes and resolved tracks. Any edit starts
// a new revision. A cloned scene owns new node addresses and builds its own index.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(transparent)]
pub struct Scene {
    fields: SceneFields,
    #[serde(skip)]
    omitted_delivery: DeliveryOmissions,
    /// Immutable file inputs shared by export identity and installation.
    #[doc(hidden)]
    #[serde(skip)]
    pub export_snapshot: Option<std::sync::Arc<ExportSnapshot>>,
    #[serde(skip)]
    paint_reads: std::sync::OnceLock<PaintReads>,
    #[serde(skip)]
    take_destinations: std::sync::OnceLock<std::collections::BTreeSet<String>>,
    #[serde(skip)]
    simulation_state_set: std::sync::OnceLock<std::collections::HashSet<String>>,
    #[serde(skip)]
    written_buffers: std::sync::OnceLock<std::collections::HashSet<String>>,
    /// Solver admission result from document load; cleared on any mutation via `fields_mut`.
    #[serde(skip)]
    admitted_solvers: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

impl Clone for Scene {
    fn clone(&self) -> Self {
        let mut copy = self.clone_with(self.nodes.clone(), self.animation.clone());
        copy.admitted_solvers = self.admitted_solvers.clone();
        copy
    }
}

/// A scene serializes as a document that loads back to the same content:
/// generated columns as their rows and deferred geometry as its definition.
/// Node extras are tool data, not content, and are left out ([`Node::extras`]).
/// [`SceneFields`] serializes as stored, naming generated columns by their
/// descriptors; that is the form identity hashes.
impl Serialize for Scene {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        if self.generated_buffer_words.is_empty() && self.deferred_geometry.is_empty() {
            return self.fields.serialize(serializer);
        }
        let mut value = serde_json::to_value(&self.fields).map_err(serde::ser::Error::custom)?;
        for (name, words) in &self.generated_buffer_words {
            let (Some(buffer), Some(descriptor)) = (value["buffers"].get_mut(name).and_then(serde_json::Value::as_object_mut),
                self.buffers.get(name)) else { continue };
            buffer.remove("count");
            buffer.insert("data".into(), descriptor.element_type.rows(words).into());
        }
        for (name, definition) in &self.deferred_geometry {
            value["geometry"][name] = (**definition).clone();
        }
        value.serialize(serializer)
    }
}

impl std::ops::Deref for Scene {
    type Target = SceneFields;
    fn deref(&self) -> &SceneFields { &self.fields }
}

impl std::ops::DerefMut for Scene {
    fn deref_mut(&mut self) -> &mut SceneFields { self.fields_mut() }
}

impl Scene {
    pub fn instance_takes(&self) -> impl Iterator<Item = (&str, &Instances)> {
        let mut pending = self.nodes.iter().rev().collect::<Vec<_>>();
        std::iter::from_fn(move || {
            while let Some(node) = pending.pop() {
                pending.extend(node.children.iter().rev());
                if let NodeKind::Mesh { instances: Some(instances), .. } = &node.kind {
                    if instances.take.is_some() {
                        return Some((node.name.as_str(), instances));
                    }
                }
            }
            None
        })
    }

    /// Every authored `lightgroup` name across light nodes and materials (excluding reserved `"ungrouped"`).
    pub fn light_groups(&self) -> std::collections::BTreeSet<String> {
        let mut groups = std::collections::BTreeSet::new();
        let mut pending = self.nodes.iter().collect::<Vec<_>>();
        while let Some(node) = pending.pop() {
            pending.extend(&node.children);
            if let NodeKind::Light { lightgroup: Some(group), .. } = &node.kind {
                groups.insert(group.clone());
            }
        }
        for material in self.materials.values() {
            if let Some(group) = &material.lightgroup {
                groups.insert(group.clone());
            }
        }
        groups
    }

    /// Recorded buffers are inputs shared by all solver scopes. Cache the
    /// ownership lookup for the many geometry and material consumers at install.
    pub fn take_destinations(&self) -> &std::collections::BTreeSet<String> {
        self.take_destinations.get_or_init(|| self.geometry.values().flat_map(Geometry::take_destinations)
            .chain(self.instance_takes().flat_map(|(_, inst)| inst.take_destinations()))
            .cloned().collect())
    }

    /// Volume takes publish sparse grids instead of rows in the named storage buffers.
    pub fn is_volume_take_destination(&self, name: &str) -> bool {
        self.geometry.values().filter(|g| matches!(g.topology, Topology::Volume))
            .any(|g| g.take_destinations().any(|destination| destination == name))
    }

    /// Whether anything in the scene writes `buffer`: a take playing into it,
    /// or a compute material binding it writable. [`document_writes`] applies
    /// the same rule to a document that has not loaded.
    pub fn writes_buffer(&self, buffer: &str) -> bool {
        self.written_buffers.get_or_init(|| {
            let mut written: std::collections::HashSet<String> = self.take_destinations().iter().cloned().collect();
            for (_, material, program) in self.compute_materials() {
                for (alias, bound) in material.buffer_inputs() {
                    if (program.sim_callback.is_some() || !self.solver_ownership.reads(&material.program, bound))
                        && program.binding_writes(alias, self.is_simulation_state(bound))
                    {
                        written.insert(bound.clone());
                    }
                }
            }
            written
        }).contains(buffer)
    }

    /// Whether a compute material selected by the consumer writes this buffer.
    pub fn compute_writes_buffer(&self, buffer: &str, relevant: impl Fn(&Program) -> bool) -> bool {
        self.compute_materials().any(|(_, material, program)|
            relevant(program) && (program.sim_callback.is_some() || !self.solver_ownership.reads(&material.program, buffer))
                && material.buffer_inputs().any(|(alias, bound)|
                bound == buffer && program.binding_writes(alias, self.is_simulation_state(buffer))))
    }

    /// Solver columns that hold no state between ticks: the recorded solver
    /// initializes them before first use on every attempt, so they are left out
    /// of checkpoints. A column some other consumer observes (a material outside
    /// the solver's units, a geometry or instance column, a take) is kept.
    /// Install's checkpoint columns and ask's admission both use this.
    pub fn attempt_scratch(&self) -> Result<std::collections::BTreeSet<String>> {
        let mut scratch = BTreeMap::new();
        for (occurrence, material, program) in self.compute_materials() {
            let Some(owner) = self.solver_ownership.solver_materials.get(occurrence) else { continue; };
            let Some(unit) = program.bundled_compute.as_deref() else { continue; };
            for &alias in crate::libraries::attempt_scratch(unit) {
                let Some(Input::Buffer(binding)) = material.inputs.get(alias) else {
                    bail!("compute program {unit}: attempt scratch {alias} requires a buffer binding");
                };
                scratch.insert(binding.buffer.clone(), owner);
            }
        }
        if scratch.is_empty() {
            return Ok(Default::default());
        }
        for name in self.take_destinations() { scratch.remove(name); }
        for (occurrence, material) in &self.materials {
            let owner = self.solver_ownership.solver_materials.get(occurrence);
            for input in material.inputs.values() {
                let name = match input {
                    Input::Buffer(binding) => &binding.buffer,
                    Input::Grid(binding) => &binding.grid,
                    _ => continue,
                };
                if scratch.get(name).copied() != owner {
                    scratch.remove(name);
                }
            }
        }
        for geometry in self.geometry.values() {
            for name in geometry.buffer_dependencies() {
                scratch.remove(name);
            }
        }
        self.visit_space_nodes(|node, _| {
            if let NodeKind::Mesh { instances: Some(instances), .. } = &node.kind {
                for name in instances.attributes.values().chain(&instances.ids).chain(&instances.count) {
                    scratch.remove(name);
                }
            }
        });
        Ok(scratch.into_keys().collect())
    }

    /// Whether a compute program writes any of `columns` of the node's instances.
    pub fn writes_instance_attributes(&self, node: &Node, columns: &[&str]) -> bool {
        matches!(&node.kind, NodeKind::Mesh { instances: Some(inst), .. } if inst.attributes.iter()
            .any(|(key, name)| columns.contains(&key.as_str()) && self.writes_buffer(name)))
    }

    /// A mesh whose instances a compute program places: it writes their
    /// transforms or count on the GPU.
    pub fn places_instances(&self, node: &Node) -> bool {
        matches!(&node.kind, NodeKind::Mesh { instances: Some(inst), .. }
            if inst.count.is_some() || inst.ids.as_ref().is_some_and(|ids| self.writes_buffer(ids)))
            || self.writes_instance_attributes(node, &["TRANSLATION", "ROTATION", "SCALE"])
    }

    /// Geometry whose rows are produced while the scene runs: a take, a
    /// solver receipt, a counted row set or any column a program writes.
    pub fn computed_geometry(&self, g: &Geometry) -> bool {
        if matches!(g.topology, Topology::Volume | Topology::Implicit) {
            return false;
        }
        g.take.is_some() || g.status.is_some() || g.count.is_some()
            || g.attributes.values().chain(g.widths.iter()).chain(g.ids.iter()).any(|name| self.writes_buffer(name))
    }

    /// What a geometry reference (a mesh a compute program samples, such as a
    /// collider) must be. Solver builders and installation share this rule,
    /// so a builder refuses what publication would refuse, with the same reason.
    pub fn admit_geometry_reference(&self, node: &Node) -> Result<()> {
        let name = &node.name;
        let NodeKind::Mesh { geometry, .. } = &node.kind else {
            bail!("geometry reference {name:?}: use a native mesh node with named geometry");
        };
        ensure!(!self.places_instances(node),
            "geometry reference {name:?}: GPU instance placement/counts require canonical placement sampling; use node animation tracks on a separately named native mesh collider");
        let shape = self.geometry.get(geometry)
            .with_context(|| format!("geometry reference {name:?}: geometry {geometry:?} does not exist"))?;
        ensure!(
            matches!(shape.topology, Topology::Triangles) && shape.subdivision.is_none() && shape.face_vertex_counts.is_none(),
            "geometry reference {name:?}: use fixed triangles or a triangle collision proxy"
        );
        ensure!(!self.computed_geometry(shape),
            "geometry reference {name:?}: computed collider dependencies need an ordered state snapshot; use an animated mesh collision proxy");
        ensure!(shape.attributes.contains_key("NORMAL"),
            "geometry reference {name:?}: source-row NORMAL is required; author NORMAL (split triangle vertices for face normals) before binding this collider");
        Ok(())
    }

    fn clone_with(&self, nodes: Vec<Node>, animation: Vec<Layer>) -> Self {
        Self {
            fields: SceneFields {
                composite_reads: self.composite_reads.clone(),
                solver_ownership: self.solver_ownership.clone(),
                generated_buffer_words: self.generated_buffer_words.clone(),
                deferred_geometry: self.deferred_geometry.clone(),
                gaussian_proxy_geometry: self.gaussian_proxy_geometry.clone(),
                origins: self.origins.clone(),
                expansion_files: self.expansion_files.clone(),
                library_files: self.library_files.clone(),
                schema: self.schema.clone(),
                delivery: self.delivery,
                version: self.version,
                composition: self.composition.clone(),
                render: self.render.clone(),
                nodes,
                animation,
                buffers: self.buffers.clone(),
                geometry: self.geometry.clone(),
                images: self.images.clone(),
                programs: self.programs.clone(),
                geometry_stages: self.geometry_stages.clone(),
                simulation: self.simulation.clone(),
                materials: self.materials.clone(),
                propagation: self.propagation.clone(),
            },
            paint_reads: Default::default(),
            take_destinations: Default::default(),
            simulation_state_set: Default::default(),
            written_buffers: Default::default(),
            admitted_solvers: None,
            omitted_delivery: self.omitted_delivery,
            export_snapshot: self.export_snapshot.clone(),
        }
    }

    #[doc(hidden)]
    pub fn omitted_delivery(&self) -> DeliveryOmissions {
        DeliveryOmissions {
            resolution: self.omitted_delivery.resolution && self.render.resolution == constants::RESOLUTION,
            fps: self.omitted_delivery.fps && self.render.fps == constants::FPS,
        }
    }

    pub fn is_simulation_state(&self, buffer: &str) -> bool {
        self.simulation_state_set.get_or_init(|| {
            self.simulation.iter().flat_map(|sim| sim.state.iter().cloned()).collect()
        }).contains(buffer)
    }

    /// Frame bindings to simulation-owned buffers expose only reads, and so
    /// does every binding of a recorded solver's buffer outside the solver
    /// (the [`Self::solver_ownership`] admission found).
    pub fn compute_binding_writable(&self, program_name: &str, buffer: &str) -> bool {
        self.compute_binding_writable_under(&self.solver_ownership, program_name, buffer)
    }

    /// [`Self::compute_binding_writable`] with the ownership admission is
    /// establishing for this scene.
    pub fn compute_binding_writable_under(&self, owned: &SolverOwnership, program_name: &str, buffer: &str) -> bool {
        let program = &self.programs[program_name];
        let state = self.is_simulation_state(buffer);
        if program.sim_callback.is_none() {
            return !owned.reads(program_name, buffer) && program.binding_writes("", state);
        }
        // A callback writes the buffer when any of its instances binds it to
        // a slot of its role.
        self.materials.values().any(|material| {
            material.program == program_name && material.buffer_inputs().any(|(alias, bound)| {
                bound == buffer && program.binding_writes(alias, state)
            })
        })
    }

    pub fn frame_reads_simulation(&self) -> bool {
        self.compute_materials().any(|(_, material, program)|
            program.schedule == Some(ComputeSchedule::Frame) &&
                material.buffer_inputs().any(|(_, name)| self.is_simulation_state(name)))
    }

    pub fn compute_materials(&self) -> impl Iterator<Item = (&String, &Material, &Program)> {
        self.materials.iter().filter_map(|(name, material)| {
            let program = self.programs.get(&material.program)?;
            program.is_compute().then_some((name, material, program))
        })
    }

    /// Borrow several disjoint fields for one edit.
    pub fn fields_mut(&mut self) -> &mut SceneFields {
        self.paint_reads.take();
        self.take_destinations.take();
        self.simulation_state_set.take();
        self.written_buffers.take();
        self.admitted_solvers = None;
        &mut self.fields
    }

    /// Mutable access to render settings without invalidating solver admission.
    #[doc(hidden)]
    pub fn render_mut(&mut self) -> &mut Render {
        &mut self.fields.render
    }

    #[doc(hidden)]
    pub fn set_admitted_solvers(&mut self, admitted: std::sync::Arc<dyn std::any::Any + Send + Sync>) {
        self.admitted_solvers = Some(admitted);
    }

    #[doc(hidden)]
    pub fn admitted_solvers(&self) -> Option<&std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        self.admitted_solvers.as_ref()
    }
}

/// Per-substep collider column work budget declared by a simulation solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColliderColumnBudget {
    pub candidates: u32,
    pub per_tick_limit: u32,
}

/// The buffers and passes of the scene's recorded solvers. Outside its record
/// a solver is only read: a pass that is not one of its own binds its buffers
/// read-only, with loads and no stores or atomics. A simulation callback's
/// role slots are writes by contract and stay writable, so admission refuses
/// a foreign callback that binds a solver buffer to one. Empty until
/// admission fills it, which every load and installation runs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SolverOwnership {
    pub buffers: std::collections::BTreeSet<String>,
    pub programs: std::collections::BTreeSet<String>,
    /// Material occurrence to owning solver name, from admitted expansions.
    pub solver_materials: BTreeMap<String, String>,
    /// Tick-control buffer to admitted per-substep collider column work budget.
    pub collider_column_budgets: BTreeMap<String, ColliderColumnBudget>,
}

impl SolverOwnership {
    /// Whether the binding is outside the solver that supplies the buffer.
    fn reads(&self, program_name: &str, buffer: &str) -> bool {
        self.buffers.contains(buffer) && !self.programs.contains(program_name)
    }
}

/// File bytes consumed during native geometry expansion and their authored origin.
#[derive(Clone, Debug)]
pub struct ExpansionFile {
    pub digest: [u8; 32],
    pub owner: String,
    pub authored: String,
}

/// File revisions and decoded numeric views retained by an identified export.
#[doc(hidden)]
#[derive(Debug, Default)]
pub struct ExportSnapshot {
    pub inputs: vork_inputs::ExportBytes,
    pub numeric: BTreeMap<String, std::sync::Arc<Vec<u32>>>,
    pub files: BTreeMap<std::path::PathBuf, ExportFile>,
}

#[doc(hidden)]
#[derive(Debug)]
pub struct ExportFile {
    pub whole_asset: bool,
    pub digest: [u8; 32],
    pub grids: BTreeMap<(String, u32), CapturedGrid>,
}

#[doc(hidden)]
#[derive(Debug)]
pub struct CapturedGrid {
    pub digest: [u8; 32],
    pub words: std::sync::Arc<Vec<u32>>,
    pub bounds: (glam::Vec3, glam::Vec3),
    pub range: (f32, f32),
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(rename = "Scene", deny_unknown_fields)]
#[schemars(extend("x-help-extra" = "coordinates: glTF right-handed Y-up; cameras look along local -Z"))]
pub struct SceneFields {
    /// Compiler-observed pixel reads for media-clock admission.
    #[serde(skip)]
    pub composite_reads: Table<CompositeReads>,
    /// The resources recorded solvers build, as admission found them.
    #[serde(skip)]
    pub solver_ownership: SolverOwnership,
    /// Installation-generated numeric columns, keyed by their buffer descriptors.
    #[serde(skip)]
    pub generated_buffer_words: Table<std::sync::Arc<Vec<u32>>>,
    /// Named generator geometry this load left unbuilt because nothing drew
    /// it, as authored. It is absent from `geometry` until a reader or an edit
    /// builds it; serializing the scene writes the definition back.
    #[serde(skip)]
    pub deferred_geometry: Table<std::sync::Arc<serde_json::Value>>,
    /// Geometry whose material POSITION comes from the instance translation.
    #[serde(skip)]
    pub gaussian_proxy_geometry: Option<String>,
    /// Authored locations for diagnostics; never scene content or resource identity.
    #[serde(skip)]
    pub origins: std::collections::BTreeMap<String, Vec<String>>,
    /// Paths and byte digests consumed by native geometry expansion.
    #[serde(skip)]
    pub expansion_files: std::collections::BTreeMap<std::path::PathBuf, ExpansionFile>,
    /// Private copies of executable-relative display data for an installed revision.
    #[serde(skip)]
    pub library_files: std::collections::BTreeMap<std::path::PathBuf, std::path::PathBuf>,
    /// Editor JSON Schema address; metadata only, never fetched by the renderer.
    #[serde(rename = "$schema", default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-help-path" = "scene.$schema", "x-help" = "string; editor schema URL"))]
    pub schema: Option<String>,
    /// Internal delivery admission/approximation policy; never scene content.
    #[serde(skip)]
    pub delivery: bool,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "scene.version", "x-help" = "2"))]
    pub version: u32,
    /// `{space: "2d"}`: the document is a 2D canvas. Absent: a 3D world.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "END-STATE-API §7", "x-help-path" = "scene.composition", "x-help" = "composition|null; space 2d = canvas, 3d = world; null = 3D world"))]
    pub composition: Option<Composition>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "scene.render", "x-help" = "render"))]
    pub render: Render,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "scene.nodes", "x-help" = "node[]"))]
    pub nodes: Vec<Node>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "scene.animation", "x-help" = "layer[]"))]
    pub animation: Vec<Layer>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "scene.buffers", "x-help" = "{name:buffer}"))]
    pub buffers: Table<Buffer>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "scene.geometry", "x-help" = "{name:geometry}"))]
    pub geometry: Table<Geometry>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "scene.images", "x-help" = "{name:image}"))]
    pub images: Table<Image>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "scene.programs", "x-help" = "{name:program}"))]
    pub programs: Table<Program>,
    /// Ordered geometry lowerings; compute contains ordinary geometry programs.
    #[serde(default = "constants::geometry_stages")]
    #[schemars(extend("x-source" = "vork geometry chain", "x-help-path" = "scene.geometry_stages", "x-help" = "(deform|compute|displace)[]; ordered, each at most once; default [deform,compute,displace]"))]
    pub geometry_stages: Vec<GeometryStage>,
    /// Fixed-clock retained compute state, independent of output FPS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "scene.simulation", "x-help" = "simulation|null; fixed-clock ordered retained compute"))]
    pub simulation: Option<Simulation>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "scene.materials", "x-help" = "{name:material}"))]
    pub materials: Table<Material>,
    /// Authored straight segments inside a world-space box.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork authored propagation", "x-help-path" = "scene.propagation", "x-help" = "{program,bounds}|null; authored straight ray segments inside world-space bounds"))]
    pub propagation: Option<Propagation>,
}
/// Native deformation (including subdivision), geometry compute, and displacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GeometryStage { Deform, Compute, Displace }
impl GeometryStage {
    pub const DEFAULT: [Self;3] = [Self::Deform,Self::Compute,Self::Displace];
    pub fn name(self)-> &'static str {match self {Self::Deform=>"deform",Self::Compute=>"compute",Self::Displace=>"displace"}}
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Propagation {
    /// Program exporting PropagationStep propagation(PropagationContext, Inputs).
    pub program: String,
    /// World-space minimum and maximum in metres; rays leaving continue straight.
    pub bounds: [[f32; 3]; 2],
}
use vork_limits::{MAX_OBJECT_ID, MIN_OBJECT_ID};
pub use vork_limits::{MAX_JSON_DEPTH, MAX_NODE_DEPTH, MAX_RENDER_SAMPLES, MIN_RENDER_SAMPLES};
/// The stack a thread needs to read, check, build and draw a document nested [`MAX_JSON_DEPTH`] deep. The
/// loader and the walks over a scene's nodes recurse once per level; the deepest of them, the typed read of a
/// node's children, was measured at between 4.2 and 8.4 KB a level in a release build (2,000 levels overflow
/// 8 MiB, 1,000 do not) and takes several times that unoptimised. The stack is reserved, not committed: a
/// shallow document touches a few pages of it.
pub const LOAD_STACK_BYTES: usize = 256 << 20;
/// The builder for a thread that reads, walks, hashes, installs or drops a scene: it has the stack a scene nested
/// to its limit needs ([`LOAD_STACK_BYTES`]). Scene-owning workers start here (`.spawn(..)` or
/// `.spawn_scoped(scope, ..)`): the 3D install worker and the worker that hashes a canvas's scene. CLI commands
/// use the same budget for an independent command stack. This goes when a scene holds its nodes as a table
/// and no walk recurses.
pub fn scene_thread() -> std::thread::Builder {
    std::thread::Builder::new().stack_size(LOAD_STACK_BYTES)
}

impl Scene {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read scene {}", path.display()))?;
        Self::from_json_with_source(&bytes, &bytes, Some(path))
            .with_context(|| format!("load scene {}", path.display()))
    }
    /// A scene document; a leading UTF-8 byte-order mark (PowerShell 5.1 writes one) is ignored.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        Self::from_json_with_source(bytes, bytes, None)
    }
    /// Decode expanded geometry while retaining the original document's locations.
    pub fn from_json_with_source(bytes: &[u8], authored: &[u8], file: Option<&Path>) -> Result<Self> {
        Self::decode_with_source(bytes,authored,file,true)
    }
    /// Offline asset consumer: validate content without requiring a render camera.
    pub fn from_json_for_export(bytes:&[u8],authored:&[u8],file:Option<&Path>)->Result<Self> {
        Self::decode_with_source(bytes,authored,file,false)
    }
    fn decode_with_source(bytes:&[u8],authored:&[u8],file:Option<&Path>,require_camera:bool)->Result<Self> {
        let scene = Self::parse_json_with_source(bytes, authored, file)?;
        scene.validate_content(require_camera).map_err(|error| scene.authored_error(error))?;
        Ok(scene)
    }
    /// Decode resource slots and locations before independent admission checks.
    /// Callers must validate before using references or installing the scene.
    #[doc(hidden)]
    pub fn parse_json_with_source(bytes:&[u8],authored:&[u8],file:Option<&Path>)->Result<Self> {
        let bytes = diagnostics::without_bom(bytes);
        if let Some(refusal) = diagnostics::too_deep(bytes, MAX_JSON_DEPTH, "scene") { return Err(refusal); }
        let value = diagnostics::read_value(bytes).map_err(|error| diagnostics::decode_error(bytes, error))?;
        Self::parse_value(value, &Table::new(), authored, file, |error| diagnostics::decode_error(bytes, error))
    }
    /// Admit an expanded document without encoding and parsing it again. The document is consumed. When a
    /// field fails to decode, `pre_lowering` makes the same document once more, for the diagnostics byte
    /// admission gives: no copy of it is held for an error that does not happen.
    #[doc(hidden)]
    pub fn parse_value_with_source(value: serde_json::Value, authored: &[u8], file: Option<&Path>,
        pre_lowering: impl FnOnce() -> Result<serde_json::Value>) -> Result<Self> {
        Self::parse_loaded(value, Table::new(), authored, file, pre_lowering)
    }
    /// [`Self::parse_value_with_source`] for a load that left named geometry
    /// unbuilt (`deferred`, by authored key). Each key stays reserved while
    /// inline resources are named, exactly as a built entry's would, so no
    /// inline geometry can take it; the scene keeps the definitions in
    /// [`SceneFields::deferred_geometry`].
    #[doc(hidden)]
    pub fn parse_loaded(value: serde_json::Value, deferred: Table<std::sync::Arc<serde_json::Value>>, authored: &[u8],
        file: Option<&Path>, pre_lowering: impl FnOnce() -> Result<serde_json::Value>) -> Result<Self> {
        // Expansion can add nesting to input that was admitted as bytes: the expanded document keeps the same
        // limit, with the refusal byte admission gives. The walk stops at the limit.
        fn reaches_input_limit(value: &serde_json::Value, remaining: usize) -> bool {
            match value {
                serde_json::Value::Array(values) => remaining == 1
                    || values.iter().any(|value| reaches_input_limit(value, remaining - 1)),
                serde_json::Value::Object(values) => remaining == 1
                    || values.values().any(|value| reaches_input_limit(value, remaining - 1)),
                _ => false,
            }
        }
        if reaches_input_limit(&value, MAX_JSON_DEPTH + 1) {
            return Err(diagnostics::nesting_refusal(MAX_JSON_DEPTH, "scene"));
        }
        let mut scene = Self::parse_value(value, &deferred, authored, file, |error| {
            match pre_lowering().and_then(|value| Ok(serde_json::value_to_vec(&value)?)) {
                Ok(bytes) => diagnostics::decode_error(&bytes, error),
                Err(_) => error.into(),
            }
        })?;
        scene.deferred_geometry = deferred;
        Ok(scene)
    }
    fn parse_value(mut value: serde_json::Value, deferred: &Table<std::sync::Arc<serde_json::Value>>, authored: &[u8], file: Option<&Path>,
        decode_error: impl FnOnce(serde_json::Error) -> anyhow::Error) -> Result<Self> {
        // Inline resource names and admission diagnostics must not depend on map storage.
        value.sort_all_objects();
        experimental::admit(&value, file)?;
        ensure!(value.pointer("/render/settings").is_none(),
            "render.settings: render settings are not scene content; choose them with --profile (vork help profiles)");
        // Tests switch final dither off on a parsed document (Render::dither); authored scenes cannot.
        #[cfg(not(any(test, feature = "test-support")))]
        ensure!(value.pointer("/render/dither").is_none(), "render.dither: output encoding owns dither; it is not scene content");
        ensure!(value.pointer("/render/integrator").is_none() && value.pointer("/render/samples").is_none(),
            "render.integrator and render.samples are render settings, not scene content; choose --profile std/previs, std/final or std/path (vork help profiles)");
        fn refuse_sound(nodes: Option<&serde_json::Value>) -> Result<()> {
            if let Some(nodes) = nodes.and_then(serde_json::Value::as_array) {
                for node in nodes {
                    ensure!(
                        node.get("audio").and_then(|a| a.get("program")).is_none(),
                        "node {}: sound programs are not built yet",
                        node.get("name")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("<unnamed>")
                    );
                    refuse_sound(node.get("children"))?;
                }
            }
            Ok(())
        }
        refuse_sound(value.get("nodes"))?;
        // The view and the image graph belong to a composition: the scene's, or a rendered image's.
        // One line names every move, so an old scene is rewritten in one pass. The authored document is walked
        // before inline resources are hoisted, so each path is the one the author wrote: an image may be inline
        // in any material input. A scene's own composition must also say its space, which an old scene never
        // wrote: a scene without a composition is a world.
        // `node` marks a node object, or a list of them.
        fn moved_fields(value: &serde_json::Value, path: &str, node: bool, moved: &mut Vec<String>) {
            match value {
                serde_json::Value::Object(fields) => {
                    if let Some(render) = fields.get("render").filter(|render| render.is_object()) {
                        if path.is_empty() {
                            if render.get("display").is_some() { moved.push(crate::migration::message("render.display", &[])); }
                            if render.get("view").is_some() { moved.push(crate::migration::message("render.view", &[])); }
                        }
                        if render.get("compositor").is_some() {
                            let field = |owner: &str| diagnostics::member(&diagnostics::member(path, owner), "compositor");
                            moved.push(crate::migration::message("render.compositor", &[("old", &field("render")), ("new", &field("composition"))]));
                        }
                    }
                    for (name, field) in fields {
                        // A node's extras belong to tools, not to the scene format.
                        if node && name == "extras" { continue; }
                        let nodes = field.is_array() && ((path.is_empty() && name == "nodes") || (node && name == "children"));
                        moved_fields(field, &diagnostics::member(path, name), nodes, moved);
                    }
                }
                serde_json::Value::Array(items) => {
                    for (index, item) in items.iter().enumerate() {
                        if item.is_object() || item.is_array() {
                            moved_fields(item, &format!("{path}[{index}]"), node, moved);
                        }
                    }
                }
                _ => {}
            }
        }
        fn refuse_moved_fields(value: &serde_json::Value) -> Result<()> {
            let mut moved = Vec::new();
            moved_fields(value, "", false, &mut moved);
            if moved.is_empty() { return Ok(()); }
            anyhow::bail!("{}", crate::migration::message("moved fields", &[("moved", &moved.join("; "))]))
        }
        ensure!(value.get("output").is_none() && value.get("outputs").is_none(),
            "outputs are render-call destinations; use --out with a path or output descriptor");
        refuse_moved_fields(&value)?;
        canvas::refuse_unbuilt(&value)?;
        // Deferred geometry holds its key while inline resources are named, as
        // a built entry would: a different definition takes a suffixed name.
        if !deferred.is_empty() {
            let table = value.as_object_mut().context("supply a scene object")?
                .entry("geometry").or_insert_with(|| serde_json::Value::Object(Default::default()));
            let table = table.as_object_mut().context("geometry must be a table")?;
            for name in deferred.keys() {
                ensure!(table.insert(name.clone(), serde_json::Value::Null).is_none(), "geometry {name:?}: deferred and built");
            }
        }
        let mut origins = inline::lower(&mut value);
        if let Some(table) = value.get_mut("geometry").and_then(serde_json::Value::as_object_mut).filter(|_| !deferred.is_empty()) {
            table.retain(|name, _| !deferred.contains_key(name));
        }
        if let Some(programs) = value.get("programs").and_then(serde_json::Value::as_object) {
            for (name, program) in programs {
                ensure!(program.get("bindings").is_none(),
                    r#"program {name}: program.bindings was removed; use material.inputs.NAME = {{"buffer": "..."}} on each compute instance; see vork help upgrade --all"#);
            }
        }
        render::refuse_node_bindings(&value)?;
        inline::locate(diagnostics::without_bom(authored), &mut origins);
        if let Some(file) = file {
            for path in origins.values_mut().flatten() { *path = format!("{}: {path}", file.display()); }
        }
        let omitted_delivery = DeliveryOmissions {
            resolution: value.pointer("/render/resolution").is_none(),
            fps: value.pointer("/render/fps").is_none(),
        };
        // Admission already owns these JSON rows. Move them into the typed
        // buffers instead of deserializing every Value into another Value.
        let rows = value.get_mut("buffers").and_then(serde_json::Value::as_object_mut)
            .into_iter().flatten().filter_map(|(name, buffer)| {
                let data = buffer.get_mut("data").filter(|data| data.is_array())?;
                let serde_json::Value::Array(rows) = data.take() else { unreachable!() };
                Some((name.clone(), rows))
            }).collect::<Vec<_>>();
        let mut scene: Self = serde_json::from_value(value)
            .map_err(decode_error)?;
        for (name, rows) in rows {
            scene.buffers.get_mut(&name).expect("buffer descriptor was decoded").data = Some(rows);
        }
        ensure!(!scene.materials.keys().any(|name| name.starts_with("__vork_")),
            "material names starting with __vork_ are reserved for the renderer");
        for material in scene.materials.values() {
            ensure!(!matches!(material.program.as_str(), "std/agx" | "std/standard" | "blender/filmic") || !material.inputs.contains_key("dither_intensity"),
                "{}", crate::migration::message("view.inputs.dither_intensity", &[("name", &material.program)]));
        }
        // Resolve only instances. Keep a slot's authored source in one place in the scene;
        // two instances can bind the same program to independent grids.
        let mut resolved = Vec::new();
        for (name, entry) in &scene.programs {
            let Some(target) = &entry.program else { continue };
            ensure!(entry.source.is_none() && entry.file.is_none() && entry.source_origin.is_none(),
                "program {name}: use exactly one named program, source or file");
            if let Some(message) = crate::libraries::removed_module(target) { bail!("{message}"); }
            let location = if let Some(source) = crate::libraries::compute_program(target) {
                (Some(source.to_owned()), None, None)
            } else {
                let template = scene.programs.get(target)
                    .with_context(|| format!("program {name}: supply a bundled compute name or a program defined in scene.programs; unknown {target}"))?;
                ensure!(template.program.is_none() && (template.source.is_some() ^ template.file.is_some()),
                    "program {name}: give source program {target} one file or source");
                (template.source.clone(), template.file.clone(), template.source_origin.clone())
            };
            resolved.push((name.clone(), location));
        }
        for (name, (source, file, origin)) in resolved {
            let entry = scene.programs.get_mut(&name).unwrap();
            if entry.sim_callback.is_some() { entry.callback_origin = entry.program.clone(); }
            entry.bundled_compute = entry.program.as_ref().filter(|name|crate::libraries::compute_program(name).is_some()).cloned();
            entry.program = None;
            entry.source = source;
            entry.file = file;
            entry.source_origin = origin;
        }
        scene.origins = origins;
        scene.omitted_delivery = omitted_delivery;
        Ok(scene)
    }
    /// Add authored users to errors without changing normalized resource identity.
    pub fn authored_error(&self, error: anyhow::Error) -> anyhow::Error {
        let text = format!("{error:#}");
        let programs = self.materials.iter().filter(|(name, _)| text.contains(&format!("material {name}:")) || text.contains(&format!("material {name} ")))
            .map(|(_, material)| format!("program {}", material.program)).collect::<Vec<_>>();
        let error = if programs.is_empty() { error } else { error.context(programs.join("; ")) };
        diagnostics::authored_error(&self.origins, error)
    }

    pub fn validate(&self) -> Result<()> { self.validate_content(true) }
    /// Validate graph content; sample-only consumers do not require a camera.
    pub fn validate_content(&self,require_camera:bool)->Result<()> {
        self.validate_with_camera(require_camera, require_camera)
    }
    /// A kept document can be opened before a render call selects its main camera.
    #[doc(hidden)]
    pub fn validate_for_session_open(&self) -> Result<()> {
        self.validate_content(false)
    }
    fn validate_with_camera(&self, require_camera: bool, require_selection: bool) -> Result<()> {
        self.validate_compositions()?;
        if self.has_composition_parts() { return self.validate_parts(require_camera, require_selection); }
        if let Some(p) = &self.propagation {
            ensure!(self.programs.contains_key(&p.program), "unknown propagation program {}", p.program);
            ensure!(p.bounds.iter().flatten().all(|v|v.is_finite()) && (0..3).all(|i|p.bounds[0][i]<p.bounds[1][i]), "propagation.bounds must have finite ordered endpoints");
        }

        ensure!(
            self.version == 2,
            "version {}: only scene version 2 is supported; rewrite the scene using version 2 fields (vork help)",
            self.version
        );
        for names in [
            self.buffers.keys().collect::<Vec<_>>(),
            self.geometry.keys().collect(),
            self.images.keys().collect(),
            self.programs.keys().collect(),
            self.materials.keys().collect(),
        ] {
            for n in names {
                validate_name(n)?;
            }
        }
        let mut names = NodeIndex::default();
        let mut groups = std::collections::HashSet::new();
        let mut cameras = 0;
        let mut has_assets = false;
        fn visit<'a>(
            nodes: &'a [Node],
            canvas: bool,
            names: &mut NodeIndex<'a>,
            groups: &mut std::collections::HashSet<&'a str>,
            cameras: &mut usize,
            has_assets: &mut bool,
        ) -> Result<()> {
            for n in nodes {
                let (id, unique) = names.push(n, canvas);
                if !n.name.is_empty() {
                    if !n.is_session_view() { validate_name(&n.name)?; }
                    ensure!(
                        unique,
                        "duplicate node name {:?}; node names must be unique",
                        n.name
                    );
                }
                ensure!(
                    n.pass_index.is_none_or(|v| (MIN_OBJECT_ID..=MAX_OBJECT_ID).contains(&v)),
                    "node {:?}: pass_index 0 is reserved for background; use {MIN_OBJECT_ID}..{MAX_OBJECT_ID}",
                    n.name
                );
                if let NodeKind::Asset {
                    nodes: overrides, ..
                } = &n.kind
                {
                    *has_assets = true;
                    for (name, node) in overrides {
                        groups.extend(node.light_link_tags.iter().flatten().map(String::as_str));
                        ensure!(
                            node.pass_index.is_none_or(|v| (MIN_OBJECT_ID..=MAX_OBJECT_ID).contains(&v)),
                            "asset override {name:?}: pass_index 0 is reserved for background; use {MIN_OBJECT_ID}..{MAX_OBJECT_ID}"
                        );
                    }
                }
                groups.extend(n.light_link_tags.iter().map(String::as_str));
                if matches!(n.kind, NodeKind::Camera { .. }) {
                    *cameras += 1;
                }
                visit(&n.children, n.composition.as_ref().map_or(canvas, |c| c.space == Space::Canvas), names, groups, cameras, has_assets)?;
                names.end[id] = names.nodes.len();
            }
            Ok(())
        }
        visit(&self.nodes, self.is_canvas(), &mut names, &mut groups, &mut cameras, &mut has_assets)?;
        let drawing = self.media_readers();
        self.validate_canvas(&names, &drawing)?;
        ensure!(!require_camera || cameras > 0 || has_assets || self.is_canvas(), "scene requires at least one camera");
        fn validate_links(nodes: &[Node], groups: &std::collections::HashSet<&str>) -> Result<()> {
            for node in nodes {
                if let NodeKind::Light {
                    illuminates,
                    shadowed_by,
                    ..
                } = &node.kind
                {
                    for name in illuminates.iter().chain(shadowed_by.iter()).flatten() {
                        ensure!(
                            groups.contains(name.as_str()),
                            "{}",
                            diagnostics::unknown("light_link_tags entry", name, groups.iter().copied())
                        );
                    }
                }
                validate_links(&node.children, groups)?;
            }
            Ok(())
        }
        validate_links(&self.nodes, &groups)?;
        let mut errors = Vec::new();
        errors.extend(self.buffers.iter().map(|(name, b)| -> Result<()> {
            if b.dims.is_some() || b.data.is_some() != b.file.is_some()
                || self.generated_buffer_words.contains_key(name) {
                return Ok(());
            }
            // A buffer a program fills needs only its size; count belongs to files.
            match (b.count, b.data.is_some()) {
                (Some(count), false) => bail!(
                    "buffers.{name}: count is for file buffers only; for {count} zero-filled elements use \"dims\": [{count}, 1, 1]"),
                (_, false) => bail!(
                    "buffers.{name}: supply dims for a zero-filled array (for N elements in one dimension, \"dims\": [N, 1, 1]), or exactly one of data or file"),
                _ => bail!("buffers.{name}: supply exactly one of data or file"),
            }
        }).filter_map(Result::err));
        errors.extend(self.programs.values().map(|p| -> Result<()> {
            ensure!(
                p.source.is_some() != p.file.is_some(),
                "program requires exactly one of source or file"
            );
            Ok(())
        }).filter_map(Result::err));
        errors.extend(self.geometry.values().map(|g| -> Result<()> {
            ensure!(
                matches!(g.topology, Topology::Volume | Topology::Implicit) || g.attributes.contains_key("POSITION"),
                "geometry requires POSITION"
            );
            for b in g.attributes.values().chain(g.indices.iter()) {
                ensure!(
                    self.buffers.contains_key(b),
                    "{}",
                    diagnostics::unknown("buffer", b, self.buffers.keys().map(String::as_str))
                );
            }
            Ok(())
        }).filter_map(Result::err));
        errors.extend(self.animation.iter().map(|l| -> Result<()> {
            ensure!(
                l.tracks.is_some() != l.clip.is_some(),
                "layer requires exactly one of tracks or clip"
            );
            Ok(())
        }).filter_map(Result::err));
        if let Err(error) = self.validate_image_sources(&names) {errors.push(error);}
        if let Err(error) = self.validate_media_clocks(&drawing) {errors.push(error);}
        if let Err(error) = self.validate_resources(&names, require_selection, &drawing) {errors.push(error);}
        diagnostics::joined(errors)
    }
}

pub(super) fn validate_name(s: &str) -> Result<()> {
    ensure!(!s.is_empty(), "name must not be empty");
    // '/' joins an asset name and an imported node name in diagnostics and IDs.
    ensure!(!s.contains('/'), "name {s:?}: '/' is not allowed in names");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expanded_buffer_rows_keep_their_exact_numbers_and_shape() -> Result<()> {
        let authored = br#"{"version":2,"nodes":[],"buffers":{"position":{
            "type":"vec3","data":[[0.84551240822557006,-0.0,1e-1000]]
        }}}"#;
        let scene = Scene::parse_value_with_source(diagnostics::read_document(authored)?, authored,
            None, || diagnostics::read_document(authored))?;
        let rows = scene.buffers["position"].data.as_ref().unwrap();
        let row = rows[0].as_array().unwrap();
        assert_eq!(row.len(), 3);
        assert_eq!(row[0].as_number().unwrap().as_str(), "0.84551240822557006");
        assert!(row[1].as_f64().unwrap().is_sign_negative());
        assert_eq!(row[2].as_number().unwrap().as_str(), "1e-1000");
        Ok(())
    }

    #[test]
    fn expanded_value_admission_preserves_numbers_names_and_locations() {
        let authored = br#"{
            "version":2,
            "render":{"duration":1.2300},
            "nodes":[{"type":"camera","name":"camera","translation":[0.1,-0.0,0.84551240822557006],
                "material":{"program":"std/camera","inputs":{"lens":35,"exact":9007199254740993,"tiny":1e-1000,"exponent":1.234e+20}}}]
        }"#;
        let value: serde_json::Value = serde_json::from_slice(authored).unwrap();
        let bytes = serde_json::to_vec(&value).unwrap();
        for file in [None, Some(Path::new("project/scene.json"))] {
            let from_bytes = Scene::parse_json_with_source(&bytes, authored, file).unwrap();
            let from_value = Scene::parse_value_with_source(value.clone(), authored, file, || Ok(value.clone())).unwrap();
            assert_eq!(serde_json::to_vec(&from_value).unwrap(), serde_json::to_vec(&from_bytes).unwrap());
            assert_eq!(from_value.origins, from_bytes.origins);
            assert!(!from_value.origins.is_empty());
        }
    }

    /// A test body on a thread with the stack a document at the nesting limit needs, as `vork`'s commands run.
    fn on_load_stack(body: impl FnOnce() + Send + 'static) {
        scene_thread().spawn(body).unwrap().join().unwrap();
    }
    /// JSON text nested `depth` arrays and objects deep under a scene's `expanded` key, written without a value
    /// tree: the scene object is the first level.
    fn nested_text(depth: usize) -> Vec<u8> {
        let mut text = String::from(r#"{"version":2,"render":{"settings":{}},"expanded":"#);
        for level in 1..depth { text.push_str(if level % 2 == 0 { r#"{"nested":"# } else { "[" }); }
        text.push_str("null");
        for level in (1..depth).rev() { text.push(if level % 2 == 0 { '}' } else { ']' }); }
        text.push('}');
        text.into_bytes()
    }

    #[test]
    fn expanded_value_admission_preserves_input_depth_and_error_precedence() {
        on_load_stack(|| {
            let authored = br#"{"version":2,"nodes":[]}"#;
            let file = Some(Path::new("project/scene.json"));
            for depth in [127, 128, MAX_JSON_DEPTH, MAX_JSON_DEPTH + 1, MAX_JSON_DEPTH + 2, 2 * MAX_JSON_DEPTH] {
                let bytes = nested_text(depth);
                let expected = Scene::parse_json_with_source(&bytes, authored, file).unwrap_err();
                let refused = expected.to_string().contains("nests arrays and objects more than");
                assert_eq!(refused, depth > MAX_JSON_DEPTH, "depth {depth}: {expected:#}");
                if refused {
                    assert!(expected.to_string().contains(&format!("more than {MAX_JSON_DEPTH} deep (a node hierarchy about {MAX_NODE_DEPTH} deep)")), "{expected:#}");
                    // Bytes past the limit are refused before a value is made; a value one level past it, as
                    // expansion can make from admitted bytes, is refused in the same words.
                    if depth == MAX_JSON_DEPTH + 1 {
                        let mut value = diagnostics::read_value(&nested_text(MAX_JSON_DEPTH)).unwrap();
                        value["expanded"] = serde_json::Value::Array(vec![value["expanded"].take()]);
                        let again = value.clone();
                        let actual = Scene::parse_value_with_source(value, authored, file, || Ok(again)).unwrap_err();
                        assert_eq!(format!("{actual:#}"), format!("{expected:#}"));
                    }
                } else {
                    assert!(expected.to_string().contains("render.settings"), "depth {depth}: {expected:#}");
                    let value = diagnostics::read_value(&bytes).unwrap();
                    let again = value.clone();
                    let actual = Scene::parse_value_with_source(value, authored, file, || Ok(again)).unwrap_err();
                    assert_eq!(format!("{actual:#}"), format!("{expected:#}"), "depth {depth}");
                }
            }
        });
    }

    #[test]
    fn a_node_hierarchy_at_the_stated_depth_loads_and_one_past_the_document_limit_is_refused() {
        on_load_stack(|| {
            // `groups` nested groups over a path, as text: each group is its object and its children array.
            let chain = |groups: usize| {
                let mut text = String::from(r#"{"version":2,"composition":{"space":"2d"},"nodes":["#);
                for depth in 0..groups { text.push_str(&format!(r#"{{"name":"g{depth}","children":["#)); }
                text.push_str(r##"{"type":"path","name":"leaf","d":"M0 0H16V16H0Z","fill":"#38bdf8","translation":[1,2,0]}"##);
                for _ in 0..groups { text.push_str("]}"); }
                text.push_str("]}");
                text.into_bytes()
            };
            for groups in [64, MAX_NODE_DEPTH] {
                let scene = Scene::from_json(&chain(groups)).unwrap_or_else(|error| panic!("{groups} groups: {error:#}"));
                let mut depth = 0;
                let mut node = &scene.nodes[0];
                while let Some(child) = node.children.first() { depth += 1; node = child; }
                assert_eq!(depth, groups);
                assert_eq!(node.name, "leaf");
                assert!(scene.origins.contains_key("nodes.leaf"));
            }
            // The leaf's translation array is the deepest container: 2 + 2 * groups + 2 levels.
            let past = (MAX_JSON_DEPTH - 4) / 2 + 1;
            assert!(Scene::from_json(&chain(past - 1)).is_ok());
            let error = Scene::from_json(&chain(past)).unwrap_err().to_string();
            assert!(error.contains(&format!("nests arrays and objects more than {MAX_JSON_DEPTH} deep")) && error.contains("flatten the hierarchy"), "{error}");
        });
    }

    #[test]
    fn expanded_value_admission_accepts_deep_nodes_below_input_limit() {
        let authored = br#"{"version":2,"nodes":[]}"#;
        // Root object + nodes array + 62 pairs of group/children containers +
        // the camera object reach depth 127, immediately below the parser limit.
        let mut node = serde_json::json!({"type":"camera"});
        for _ in 0..62 { node = serde_json::json!({"type":"node","children":[node]}); }
        let value = serde_json::json!({"version":2,"nodes":[node]});
        let bytes = serde_json::to_vec(&value).unwrap();
        let expected = Scene::parse_json_with_source(&bytes, authored, None).unwrap();
        let again = value.clone();
        let actual = Scene::parse_value_with_source(value, authored, None, || Ok(again)).unwrap();
        assert_eq!(serde_json::to_vec(&actual).unwrap(), serde_json::to_vec(&expected).unwrap());
        assert_eq!(actual.origins, expected.origins);
    }

    #[test]
    fn expanded_value_admission_preserves_pre_lowering_errors() {
        let authored = br#"{"version":2,"nodes":[{"type":"camera","material":{"program":"std/camera"}}]}"#;
        for extra in [
            serde_json::json!({"geometry":{"expanded":{"attributes":{"POSITION":42}}}}),
            serde_json::json!({"nodes":[{"type":"camera","material":{"program":42}}]}),
            serde_json::json!({"animation":[{"blend":"add"}]}),
        ] {
            let mut value: serde_json::Value = serde_json::from_slice(authored).unwrap();
            value.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let bytes = serde_json::to_vec(&value).unwrap();
            let file = Some(Path::new("project/scene.json"));
            let expected = Scene::parse_json_with_source(&bytes, authored, file).unwrap_err();
            let again = value.clone();
            let actual = Scene::parse_value_with_source(value, authored, file, || Ok(again)).unwrap_err();
            assert_eq!(format!("{actual:#}"), format!("{expected:#}"));
        }
    }

    #[test]
    fn object_key_order_does_not_change_admission_diagnostics() {
        let first = br#"{"version":2,"nodes":[{"zzz":1,"aaa":2}]}"#;
        let second = br#"{"nodes":[{"aaa":2,"zzz":1}],"version":2}"#;
        assert_eq!(
            format!("{:#}", Scene::from_json(first).unwrap_err()),
            format!("{:#}", Scene::from_json(second).unwrap_err()),
        );
    }

    #[test]
    fn composition_defaults_to_a_world_and_points_canvas_fields_to_2d() -> Result<()> {
        let scene = Scene::from_json(br#"{"version":2,"composition":{"view":{"program":"std/standard"}},"nodes":[{"type":"camera"}]}"#)?;
        scene.validate()?;
        assert_eq!(scene.composition.as_ref().unwrap().space, Space::World);

        for (document, path) in [
            (r#"{"version":2,"composition":{"viewBox":[0,0,8,8]}}"#, "scene.composition:"),
            (r#"{"version":2,"composition":{},"nodes":[{"type":"path","d":"M0 0H8","fill":"red"}]}"#, "scene.nodes[0]:"),
            (r#"{"version":2,"composition":{},"nodes":[{"fill":"red"}]}"#, "scene.nodes[0].fill:"),
            (r#"{"version":2,"nodes":[{"composition":{"viewBox":[0,0,8,8]}}]}"#, "scene.nodes[0].composition:"),
        ] {
            let error = Scene::from_json(document.as_bytes()).unwrap_err().to_string();
            assert!(error.starts_with(path) && error.ends_with("Did you mean \"space\": \"2d\" in composition?"), "{error}");
        }
        Ok(())
    }

    #[test]
    fn unbuilt_two_d_fields_are_refused_in_one_line() {
        let camera = serde_json::json!({"type":"camera"});
        let text = serde_json::json!({"type":"text","content":"Hi","font":"a.ttf"});
        for (document, line) in [
            (serde_json::json!({"version":2,"nodes":[camera,text]}), "scene.nodes[1]: type \"text\" belongs to a 2D canvas. Did you mean \"space\": \"2d\" in composition?"),
            (serde_json::json!({"version":2,"nodes":[camera,{"type":"path","d":"M0 0H1"}]}), "scene.nodes[1]: type \"path\" belongs to a 2D canvas. For 3D geometry, extrude it with std extrude. Did you mean \"space\": \"2d\" in composition?"),
            (serde_json::json!({"version":2,"nodes":[camera,{"children":[{"opacity":0.5}]}]}), "scene.nodes[1].children[0].opacity: a 2D field in a 3D world. Did you mean \"space\": \"2d\" in composition?"),
            (serde_json::json!({"version":2,"nodes":[camera,{"clip-path":"shape"}]}), "scene.nodes[1].clip-path: a 2D field in a 3D world. Did you mean \"space\": \"2d\" in composition?"),
            (serde_json::json!({"version":2,"nodes":[camera,{"mask":"shape"}]}), "scene.nodes[1].mask: a 2D field in a 3D world. Did you mean \"space\": \"2d\" in composition?"),
            (serde_json::json!({"version":2,"nodes":[camera,{"composition":{"space":"3d"}}]}), "scene.nodes[1].composition: a world inside a 3D world is not built yet; its nodes are already in the world. Did you mean \"space\": \"2d\" in composition?"),
            (serde_json::json!({"version":2,"composition":{"space":"2d"},"nodes":[{"type":"group"}]}), "scene.nodes[0]: type \"group\": use type \"node\" for a canvas group, or omit type"),
            (serde_json::json!({"version":2,"composition":{"space":"2d"},"nodes":[camera]}), "scene.nodes[0]: type \"camera\": a 2D canvas accepts node (group), text and path types; camera in a canvas is not built yet; put it in a world (composition {space: \"3d\"})"),
            (serde_json::json!({"version":2,"composition":{"space":"2d"},"nodes":[{"type":"text","content":[{"content":"a","fill":{"program":"p"}}],"font":"a.ttf"}]}), "scene.nodes[0].content[0].fill: put the program in a material: {\"material\": {\"program\": name}}"),
            (serde_json::json!({"version":2,"composition":{"space":"2d"},"render":{"background":[0,0,0]},"nodes":[text]}), "render.background: a 2D canvas's background is \"transparent\" or a CSS colour"),
            (serde_json::json!({"version":2,"composition":{"space":"2d"},"render":{"camera":"c"},"nodes":[text]}), "render.camera: a canvas has no camera; set composition.camera on the world placed in the canvas"),
            (serde_json::json!({"version":2,"composition":{"space":"2d"},"nodes":[{"type":"text","content":"a","font":"a.ttf","white-space":"break-spaces"}]}), "node \"\": white-space \"break-spaces\" is not built yet; normal, nowrap, pre-line, pre and pre-wrap are"),
        ] {
            let error = Scene::from_json(&serde_json::to_vec(&document).unwrap()).unwrap_err().to_string();
            assert_eq!(error, line);
        }
        let canvas = Scene::from_json(&serde_json::to_vec(&serde_json::json!({"version":2,"composition":{"space":"2d"},"nodes":[{"name":"group","children":[text]}]})).unwrap()).unwrap();
        assert!(canvas.is_canvas());
    }
    #[test]
    fn node_extras_are_any_object_and_outside_serialized_content() {
        // Words other fields reserve, such as a moved render compositor, mean nothing inside extras.
        let extras = serde_json::json!({"vp_id":"obj_a","n":0.84551240822557006,"render":{"compositor":["x"]},"children":[{"extras":1}]});
        let document = serde_json::json!({"version":2,"nodes":[{"type":"camera","name":"cam","extras":{}},
            {"name":"group","children":[{"name":"leaf","extras":extras}]}]});
        let scene = Scene::from_json(&serde_json::to_vec(&document).unwrap()).unwrap();
        assert_eq!(scene.nodes[0].extras, Some(Default::default()));
        assert_eq!(serde_json::Value::Object(scene.nodes[1].children[0].extras.clone().unwrap()), extras);
        let written = serde_json::to_string(&scene).unwrap();
        assert!(!written.contains("extras") && !written.contains("obj_a"), "{written}");
        for value in ["1", "[1]", "\"obj_a\"", "true"] {
            let document = format!(r#"{{"version":2,"nodes":[{{"type":"camera","name":"cam","extras":{value}}}]}}"#);
            let error = format!("{:#}", Scene::from_json(document.as_bytes()).unwrap_err());
            assert!(error.contains("extras"), "{value}: {error}");
        }
    }
    #[test]
    fn an_ordinary_node_serializes_without_node_time() {
        // The release refuses `active` at parse, so a written scene must not gain a default one.
        let scene = Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera","name":"cam"},{"name":"n"}]}"#).unwrap();
        let written = serde_json::to_value(&scene).unwrap();
        assert!(written["nodes"].as_array().unwrap().iter().all(|node| node.get("active").is_none()), "{written}");
        let window: Node = serde_json::from_value(serde_json::json!({"name": "n", "active": [0, 2]})).unwrap();
        assert_eq!(serde_json::to_value(&window).unwrap()["active"], serde_json::json!([0, 2]));
    }
    #[test]
    fn node_time_is_read_from_the_document() {
        // Section 3's `active`, `time` and node `animation`, and scene tracks keying a node's clock (rule 8).
        let scene = Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera","name":"cam"},
            {"name":"shot","active":[1,3],"time":{"offset":2,"speed":2},"animation":[{"tracks":[{"path":["translation"],"keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}]},
            {"name":"n","time":{}}],
            "animation":[{"tracks":[{"path":["nodes","n","active"],"keys":[[0,true],[1,false]]},{"path":["nodes","n","time","speed"],"keys":[[0,1],[2,3]]}]}]}"#).unwrap();
        let shot = scene.nodes.iter().find(|node| node.name == "shot").unwrap();
        assert!(shot.has_clock() && shot.time.is_some() && shot.animation.len() == 1);
        let schema = crate::v2::schema().to_value().to_string();
        for field in ["active", "time", "animation"] {
            assert!(schema.contains(&format!("node.{field}")), "{field} is in the schema");
        }
    }
    #[test]
    fn editor_schema_is_optional_metadata() {
        for url in [crate::SCHEMA_URL, "https://voyager.so/vork/schema/scene.schema.json", "custom editor metadata"] {
            let input = serde_json::json!({"version": 2, "nodes": [], "$schema": url});
            let scene: Scene = serde_json::from_value(input).unwrap();
            assert_eq!(scene.schema.as_deref(), Some(url));
            assert_eq!(serde_json::to_value(scene).unwrap()["$schema"], url);
        }
        assert!(serde_json::from_value::<Scene>(serde_json::json!({"version": 2, "nodes": [], "$schem": "typo"})).is_err());
    }

    #[test]
    fn propagation_is_only_program_and_ordered_bounds() {
        let scene=serde_json::json!({"version":2,"nodes":[{"type":"camera"}],
            "programs":{"step":{"source":"struct Inputs {};"}},
            "propagation":{"program":"step","bounds":[[-1,-1,-1],[1,1,1]]}});
        assert!(Scene::from_json(&serde_json::to_vec(&scene).unwrap()).is_ok());
        for (field,value) in [("capture_distance",serde_json::json!(1)),("physical_scale",serde_json::json!(1)),
            ("radiance_scale",serde_json::json!(1)),("program",serde_json::json!("missing")),
            ("bounds",serde_json::json!([[1,-1,-1],[1,1,1]]))] {
            let mut invalid=scene.clone();invalid["propagation"][field]=value;
            assert!(Scene::from_json(&serde_json::to_vec(&invalid).unwrap()).is_err(),"{invalid}");
        }
    }

    #[test]
    fn camera_cut_tracks_defer_start_selection_to_animation_evaluation() {
        let text = br#"{"version":2,"nodes":[{"type":"camera","name":"wide"},{"type":"camera","name":"close"}],
            "animation":[{"tracks":[{"path":["render","camera"],"keys":[[0,"close"],[2,"wide"]]}]}]}"#;
        assert_eq!(Scene::from_json(text).unwrap().render.camera, None);
        let without = br#"{"version":2,"nodes":[{"type":"camera","name":"wide"},{"type":"camera","name":"close"}]}"#;
        assert!(Scene::from_json(without).unwrap_err().to_string().contains("requires render.camera"));
    }
    #[test]
    fn inactive_cut_layers_leave_the_unambiguous_camera_default() {
        for weight in [0., 0.25] {
            let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({"version":2,
                "nodes":[{"type":"camera","name":"main"},{"type":"asset","name":"rig","file":"imported-camera.gltf"}],
                "animation":[{"weight":weight,"tracks":[{"path":["render","camera"],"keys":[[0,"rig/shot"]]}]}]
            })).unwrap()).unwrap();
            assert_eq!(scene.render.camera, None, "weight={weight}");
        }
    }
    #[test]
    fn offset_cut_layers_still_name_a_camera() {
        for offset in [-2., 2.] {
            let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({"version":2,
                "nodes":[{"type":"camera","name":"a"},{"type":"camera","name":"b"}],
                "animation":[{"offset":offset,"tracks":[{"path":["render","camera"],"keys":[[0,"b"]]}]}]
            })).unwrap()).unwrap();
            assert_eq!(scene.render.camera, None);
        }
    }
    #[test]
    fn scene_json_accepts_a_leading_byte_order_mark() {
        let json = br#"{"version":2,"nodes":[{"type":"camera","name":"camera"}]}"#;
        let scene = Scene::from_json(&[b"\xEF\xBB\xBF".as_slice(), json].concat()).unwrap();
        assert_eq!(scene.nodes[0].name, "camera");
    }
    fn parse(v: serde_json::Value) -> Result<Scene> {
        let scene: Scene = crate::v2::from_test_value(v)?;
        scene.validate()?;
        Ok(scene)
    }
    #[test]
    fn compute_buffer_selections_are_per_instance() -> Result<()> {
        use serde_json::json;
        let mut scene = json!({
            "version":2, "nodes":[{"type":"camera"}],
            "buffers":{"state":{"type":"u32","data":[0]}, "scratch":{"type":"u32","data":[0]}},
            "programs":{
                "advance":{"schedule":"simulation","dispatch":1,"source":"struct Inputs {};"},
                "read":{"schedule":"frame","dispatch":1,"source":"struct Inputs {};"}
            },
            "simulation":{"t0":0,"dt":0.25,"seed":1,"state":["state"],"init":["advance"],"steps":["advance"]},
            "materials":{
                "advance":{"program":"advance","inputs":{"value":{"buffer":"state"}}},
                "first":{"program":"read","inputs":{"value":{"buffer":"scratch"}}},
                "second":{"program":"read","inputs":{"value":{"buffer":"state"}}}
            }
        });
        assert!(parse(scene.clone())?.frame_reads_simulation());
        scene["materials"]["second"]["inputs"]["value"]["buffer"] = json!("scratch");
        assert!(!parse(scene.clone())?.frame_reads_simulation());
        scene["programs"]["read"]["bindings"] = json!({"value":"state"});
        let error = Scene::from_json(&serde_json::to_vec(&scene)?).unwrap_err().to_string();
        assert!(error.contains(r#"material.inputs.NAME = {"buffer": "..."}"#), "{error}");
        Ok(())
    }

    #[test]
    fn profile_reports_misspelled_setting() {
        let error = Profile::parse("test", br#"{"version":1,"base":"std/final","sampling":{"sampls":8}}"#)
            .unwrap_err().to_string();
        assert!(error.contains("sampls") && error.contains("unknown field"), "{error}");
    }
    #[test]
    fn names_report_the_specific_failed_rule() {
        let check = |names: &[&str]| {
            let nodes: Vec<_> = names
                .iter()
                .map(|name| serde_json::json!({"type":"camera","name":name}))
                .collect();
            parse(serde_json::json!({"version":2,"nodes":nodes}))
                .unwrap_err()
                .to_string()
        };
        assert!(check(&["car/wheel"]).contains("'/' is not allowed"));
        assert!(check(&["camera", "camera"]).contains("duplicate node name"));
        parse(serde_json::json!({"version":2,"nodes":[{"type":"camera","name":"Cube.001","material":{"program":"std/camera","inputs":{"projection":"persp"}}}],"materials":{"a.b":{}}}))
            .unwrap();
    }
    #[test]
    fn rejects_unknown_fields_duplicate_names_and_ambiguous_sources() {
        let valid = serde_json::json!({"version":2,"nodes":[{"type":"camera","name":"cam","material":{"program":"std/camera","inputs":{"projection":"persp"}}}]});
        parse(valid.clone()).unwrap();
        for invalid in [
            serde_json::json!({"version":2,"world":{},"nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}}]}),
            serde_json::json!({"version":2,"nodes":[{"type":"camera","look_att":[0,0,0],"material":{"program":"std/camera","inputs":{"projection":"persp"}}}]}),
            serde_json::json!({"version":2,"nodes":[{"type":"camera","name":"a","material":{"program":"std/camera","inputs":{"projection":"persp"}}},{"type":"node","name":"a"}]}),
            serde_json::json!({"version":2,"nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}}],"buffers":{"p":{"type":"vec3","data":[],"file":"p.bin"}}}),
            serde_json::json!({"version":2,"nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}}],"programs":{"p":{}}}),
            serde_json::json!({"version":2,"nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}}],"animation":[{"tracks":[{"path":["render","camera"],"keys":[[1,"a"],[0,"b"]]}]}]}),
        ] {
            assert!(parse(invalid.clone()).is_err(), "accepted {invalid}");
        }
    }
    #[test]
    fn authored_scene_reports_misspelled_fields() {
        for (field, extra) in [
            ("versoin", serde_json::json!({"versoin": 2})),
            ("resoluton", serde_json::json!({"render": {"resoluton": [64, 64]}})),
            ("double_side", serde_json::json!({"materials": {"paint": {"double_side": true}}})),
            ("soruce", serde_json::json!({"programs": {"shade": {"soruce": "import vork;"}}})),
        ] {
            let mut scene = serde_json::json!({"version": 2, "nodes": [{"type": "camera"}]});
            scene.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let error = Scene::from_json(&serde_json::to_vec(&scene).unwrap())
                .unwrap_err().to_string();
            assert!(error.contains(field) && error.contains("unknown field"), "{error}");
        }
    }
    #[test]
    fn aov_names_never_shadow_built_in_channels() {
        let scene = |name: &str| parse(serde_json::json!({"version":2,"nodes":[{"type":"camera"}],
            "render":{"aovs":[{"name":name,"type":"value"}]}}));
        scene("heat").unwrap();
        for name in OUTPUT_CHANNELS {
            let error = scene(name).unwrap_err().to_string();
            assert!(error.contains("reserved"), "{name}: {error}");
        }
    }
    #[test]
    fn standard_material_images_accept_products_and_reject_uv_transforms() {
        let scene = |program: &str, texture: serde_json::Value| {
            parse(serde_json::json!({"version":2,"nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}}],
                "images":{"n":{"file":"n.png"}},"programs":{"p":{"source":"import vork;"}},
                "materials":{"m":{"program":program,"inputs":{"specular_roughness":texture}}}}))
        };
        scene("p", serde_json::json!({"image":"n"})).unwrap();
        scene("std/openpbr", serde_json::json!({"image":"n"})).unwrap();
        let product = serde_json::json!({"image":"n","attribute":"paint","channel":"g","factor":0.25});
        let material = scene("std/openpbr", product.clone()).unwrap();
        assert_eq!(serde_json::to_value(&material.materials["m"].inputs["specular_roughness"]).unwrap(), product);
        assert!(scene("p", product).is_err());
        for option in [serde_json::json!({"factor":0.5}), serde_json::json!({"channel":"r"}), serde_json::json!({"tex_coord":1}),
            serde_json::json!({"scale":[2,2]}), serde_json::json!({"offset":[0.5,0]}), serde_json::json!({"rotation":1})] {
            let mut texture = option.clone();
            texture["image"] = "n".into();
            for program in ["std/openpbr", "p"] {
                let product = option.get("factor").is_some() || option.get("channel").is_some();
                assert_eq!(scene(program, texture.clone()).is_ok(), program == "std/openpbr" && product, "{program}: {texture}");
            }
        }
    }
    #[test]
    fn removed_program_diagnostics_route_to_upgrade() {
        for program in ["std/fog", "blender/principled_volume", "post/vignette", "post/lens_distortion", "post/glare"] {
            // Public builds reject removed programs even in unused definitions.
            assert!(crate::libraries::module_source(program).is_none());
            for field in ["materials", "display"] {
                let mut value = serde_json::json!({"version":2,"nodes":[{"type":"camera"}]});
                if field == "materials" {
                    value["materials"] = serde_json::json!({"unused":{"program":program}});
                } else {
                    value["composition"] = serde_json::json!({"space":"3d","view":{"program":program}});
                }
                let error = parse(value).unwrap_err().to_string();
                assert!(error.contains("vork help upgrade"), "{program} {field}: {error}");
            }
        }
    }
    #[test]
    fn removed_principled_surface_suggests_openpbr() {
        let error = parse(serde_json::json!({"version":2,
            "nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}}],
            "materials":{"m":{"program":"blender/principled"}}})).unwrap_err().to_string();
        assert!(error.contains("unknown program \"blender/principled\"")
            && error.contains("use std/openpbr"), "{error}");
        assert!(crate::libraries::module_source("blender/principled").is_none());
        assert!(crate::libraries::module_source("blender/principled_volume").is_none());
    }
    #[test]
    fn camera_material_uses_shared_inline_material() {
        let scene=Scene::from_json(serde_json::json!({"version":2,
            "nodes":[{"type":"camera","name":"camera","material":{
                "program":{"source":"struct Inputs {float start=0.;}; CameraRay camera(CameraContext c,Inputs i) {CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=0.;r.t_max=1000.;return r;} float3 sensor(SensorContext c,Inputs i) {return c.path_length>=i.start ? 1.:0.;}"},
                "inputs":{"start":2}}}]}).to_string().as_bytes()).unwrap();
        let NodeKind::Camera {material:Some(name),..}=&scene.nodes[0].kind else {panic!("camera material missing")};
        assert_eq!(scene.materials[name].inputs["start"],Input::Number(2.));
        assert!(parse(serde_json::json!({"version":2,"nodes":[{"type":"camera","material":"missing"}]})).is_err());
        assert!(parse(serde_json::json!({"version":2,"nodes":[{"type":"camera"}],"render":{"path_length_gate":{"start":0,"end":1}}})).is_err());
    }

    #[test]
    fn openpbr_inputs_are_exactly_the_specification_table() {
        assert_eq!(OPENPBR.len(), 42);
        assert_eq!(OPENPBR_TABLE.len(), 39);
        assert!(OPENPBR_TABLE.iter().all(|p| !p.approximated));
        let line = include_str!("reference.txt").lines()
            .find(|l| l.starts_with("material.inputs (std/openpbr): OpenPBR Surface; accepted inputs:")).unwrap();
        let listed = line.split("accepted inputs: ").nth(1).unwrap().split_whitespace().collect::<Vec<_>>();
        assert_eq!(listed, OpenPbrParam::supported().map(|p| p.name).collect::<Vec<_>>());
        for param in OPENPBR {
            let path = format!("material.inputs.{}: ", param.name);
            let records = include_str!("reference.txt").lines().filter(|l| l.starts_with(&path)).collect::<Vec<_>>();
            assert_eq!(records.len(), usize::from(param.supported), "{}", param.name);
            if param.supported && param.kind == OpenPbrKind::Vector3 {
                assert!(records[0].contains("constant or texture; animatable"), "{}", records[0]);
            }
        }
        let p = |n| OpenPbrParam::find(n).unwrap();
        assert_eq!(p("specular_roughness").default, &[0.3]);
        assert_eq!(p("coat_ior").default, &[1.6]);
        assert_eq!(p("transmission_dispersion_scale").default, &[0.]);
        assert_eq!(p("transmission_dispersion_abbe_number").default, &[20.]);
        assert!(!p("transmission_dispersion_abbe_number").allows(0.));
        assert!(!p("specular_ior").allows(0.) && p("specular_ior").allows(4.));
        let scene = |inputs: serde_json::Value| {
            parse(serde_json::json!({"version":2,"nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}}],
                "images":{"n":{"file":"n.png"}},"materials":{"m":{"inputs":inputs}}}))
        };
        for valid in [
            serde_json::json!({"base_diffuse_roughness":0.8,"transmission_scatter":[0.1,0.2,0.3],"transmission_scatter_anisotropy":-0.5}),
            serde_json::json!({"geometry_coat_normal":{"image":"n"}}),
            serde_json::json!({"fuzz_weight":1,"base_color":[1,0,0],"geometry_thin_walled":true}),
            serde_json::json!({"geometry_normal":{"image":"n"},"emission_luminance":{"image":"n"}}),
        ] {
            scene(valid.clone()).unwrap_or_else(|e| panic!("{valid}: {e}"));
        }
        for invalid in [
            serde_json::json!({"base_diffuse_roughness":1.01}),
            serde_json::json!({"transmission_scatter":[0,-0.1,0]}),
            serde_json::json!({"transmission_scatter_anisotropy":-1.01}),
            serde_json::json!({"sheen_color":[1,1,1]}),
            serde_json::json!({"geometry_thickness":0.1}),
            serde_json::json!({"specular_anisotropy":0.5}),
            serde_json::json!({"base_color":0.5}),
            serde_json::json!({"base_metalness":2}),
            serde_json::json!({"geometry_thin_walled":1}),
            serde_json::json!({"base_color":"missing"}),
        ] {
            assert!(scene(invalid.clone()).is_err(), "accepted {invalid}");
        }
        for (wrong, meant) in [
            ("roughness", "specular_roughness"),
            ("metallic", "base_metalness"),
            ("sheen_color", "fuzz_color"),
        ] {
            let error = format!("{:#}", scene(serde_json::json!({wrong: 0.5})).unwrap_err());
            assert!(
                error.contains(&format!("did you mean {meant:?}?")),
                "{error}"
            );
        }
    }
}

#[cfg(test)]
mod standard_defaults_tests {
    use super::*;
    #[test]
    fn defaults_match_blender_521_factory_and_add_object_receipts() {
        let b: serde_json::Value = crate::v2::from_test_str(include_str!(
            "../../tests/fixtures/blender-5.2.1-defaults.json"
        ))
        .unwrap();
        let lights: serde_json::Value = crate::v2::from_test_str(include_str!(
            "../../tests/fixtures/blender-5.2.1-light-objects.json"
        ))
        .unwrap();
        let light: Node =
            crate::v2::from_test_value(serde_json::json!({"type":"light","shape":"rectangle"})).unwrap();
        let l = serde_json::to_value(light).unwrap();
        assert_eq!(l["size"], lights["AREA"]["size"]);
        assert!(l.get("shadow").is_none());
        assert_eq!(
            LightShape::Sun.default_energy(),
            lights["SUN"]["energy"].as_f64().unwrap() as f32
        );
        assert_eq!(
            LightShape::Point.default_energy(),
            lights["POINT"]["energy"].as_f64().unwrap() as f32
        );
        for (shape, source) in [("point", "POINT"), ("spot", "SPOT")] {
            let light = serde_json::to_value(crate::v2::from_test_value::<Node>(serde_json::json!({"type":"light","shape":shape})).unwrap()).unwrap();
            assert_eq!(light["radius"], lights[source]["shadow_soft_size"]);
        }
        let spot = serde_json::to_value(crate::v2::from_test_value::<Node>(serde_json::json!({"type":"light","shape":"spot"})).unwrap()).unwrap();
        assert_eq!(LightShape::Spot.default_energy(), lights["SPOT"]["energy"].as_f64().unwrap() as f32);
        assert_eq!(spot["spot_size"].as_f64().unwrap() as f32, b["lights"]["SPOT"]["spot_size"].as_f64().unwrap() as f32);
        assert_eq!(spot["spot_blend"].as_f64().unwrap() as f32, b["lights"]["SPOT"]["spot_blend"].as_f64().unwrap() as f32);
        let r = Render::default();
        assert_eq!(r.fps.as_f32(), b["render"]["fps"].as_f64().unwrap() as f32);
        assert_eq!(r.duration.as_f32(), 250. / r.fps.as_f32());
        assert_eq!((r.duration.exact()*vork_time::exact::decimal(&r.fps.to_string()).unwrap()).ceil().to_integer(),250.into());

        assert_eq!(
            constants::ENVIRONMENT_COLOR[0],
            b["world_background"]["Color"][0].as_f64().unwrap() as f32
        );
    }
}

pub use constants::{
    ENVIRONMENT_COLOR, LIGHTGROUP_UNGROUPED, LIGHT_TEMPERATURE_MAX, LIGHT_TEMPERATURE_MIN,
    OUTPUT_CHANNELS, PATH_PASS_CHANNELS, RENDER_SAMPLES, MOTION_BLUR_SHUTTER, is_reserved_aov_name,
    is_valid_lightgroup_name,
};
pub use validate::format_known_lightgroups;

#[cfg(test)]
mod light_link_tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn all_groups_and_link_names_are_checked_before_install() {
        let mut value = json!({"version":2,"nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}},{"type":"node","light_link_tags":(0..130).map(|i|format!("g{i}")).collect::<Vec<_>>()},{"type":"asset","file":"unused.glb","nodes":{"Wheel":{"light_link_tags":["extra"]}}}]});
        let scene: Scene = crate::v2::from_test_value(value.clone()).unwrap();
        scene.validate().unwrap();
        value["nodes"][2] = json!({"type":"light","shape":"point","illuminates":["missing"]});
        let error = crate::v2::from_test_value::<Scene>(value)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("light_link_tags entry") && error.contains("valid names"),
            "{error}"
        );
    }

    #[test]
    fn lightgroup_validation_and_compositor_channel_migration() {
        // Valid lightgroup on light, environment, emitting material, and compositor channel bindings.
        let good = json!({
            "version": 2,
            "render": {"aovs": [{"name": "ink", "type": "value"}]},
            "composition": {"space": "3d", "compositor": ["relight"]},
            "programs": {"comp": {"source": "import vork; struct Inputs { Image key; Image rest; Image mask; }; float4 composite(CompositeContext c, Inputs i) { return compositor_load(i.key, int2(0)) + compositor_load(i.rest, int2(0)) + compositor_load(i.mask, int2(0)); }"}},
            "materials": {
                "neon": {"program": "std/openpbr", "lightgroup": "sign", "inputs": {"emission_luminance": 5.0}},
                "relight": {"program": "comp", "inputs": {
                    "key": {"channel": "lightgroup:key"},
                    "rest": {"channel": "lightgroup:ungrouped"},
                    "mask": {"channel": "aov:ink", "resolve": "coverage"}
                }}
            },
            "nodes": [
                {"type": "camera"},
                {"type": "light", "name": "k", "shape": "point", "lightgroup": "key"},
                {"type": "light", "name": "w", "shape": "environment", "lightgroup": "sky"}
            ]
        });
        let scene: Scene = crate::v2::from_test_value(good).unwrap();
        scene.validate().unwrap();
        let groups: Vec<_> = scene.light_groups().into_iter().collect();
        assert_eq!(groups, vec!["key", "sign", "sky"]);

        // Reserved "ungrouped" on authored source refuses.
        let bad_ungrouped = json!({
            "version": 2,
            "nodes": [{"type": "camera"}, {"type": "light", "shape": "point", "lightgroup": "ungrouped"}]
        });
        let err = crate::v2::from_test_value::<Scene>(bad_ungrouped).unwrap().validate().unwrap_err().to_string();
        assert!(err.contains("ungrouped") && err.contains("reserved"), "{err}");

        // Invalid grammar refuses.
        let bad_name = json!({
            "version": 2,
            "nodes": [{"type": "camera"}, {"type": "light", "shape": "point", "lightgroup": "1bad"}]
        });
        assert!(crate::v2::from_test_value::<Scene>(bad_name).unwrap().validate().is_err());

        // Environment light with material that also sets lightgroup refuses.
        let conflict = json!({
            "version": 2,
            "programs": {"sky": {"source": "import vork; struct Inputs {}; float3 environment(EnvironmentContext c, Inputs i) { return float3(1); }"}},
            "materials": {"sky_mat": {"program": "sky", "lightgroup": "sky"}},
            "nodes": [{"type": "camera"}, {"type": "light", "shape": "environment", "material": "sky_mat"}]
        });
        let err = crate::v2::from_test_value::<Scene>(conflict).unwrap().validate().unwrap_err().to_string();
        assert!(err.contains("move lightgroup to the light node"), "{err}");

        // Retired compositor {"aov": ...} binding refuses pointing to {"channel": "aov:..."}.
        let old_comp = json!({
            "version": 2,
            "render": {"aovs": [{"name": "ink", "type": "value"}]},
            "composition": {"space": "3d", "compositor": ["c"]},
            "programs": {"p": {"source": "import vork; struct Inputs { Image ink; }; float4 composite(CompositeContext c, Inputs i) { return compositor_load(i.ink, int2(0)); }"}},
            "materials": {"c": {"program": "p", "inputs": {"ink": {"aov": "ink"}}}},
            "nodes": [{"type": "camera"}]
        });
        let err = crate::v2::from_test_value::<Scene>(old_comp).unwrap().validate().unwrap_err().to_string();
        assert!(err.contains("retired") && err.contains("aov:ink"), "{err}");

        // Unknown lightgroup in compositor channel refuses naming known groups.
        let unknown_lg = json!({
            "version": 2,
            "composition": {"space": "3d", "compositor": ["c"]},
            "programs": {"p": {"source": "import vork; struct Inputs { Image x; }; float4 composite(CompositeContext c, Inputs i) { return compositor_load(i.x, int2(0)); }"}},
            "materials": {"c": {"program": "p", "inputs": {"x": {"channel": "lightgroup:missing"}}}},
            "nodes": [{"type": "camera"}, {"type": "light", "shape": "point", "lightgroup": "key"}]
        });
        let err = crate::v2::from_test_value::<Scene>(unknown_lg).unwrap().validate().unwrap_err().to_string();
        assert!(err.contains("unknown lightgroup") && err.contains("key") && err.contains("ungrouped"), "{err}");

        // Reserved AOV names refuse.
        for name in ["noisy_image", "lightgroup_key", "CryptoObject00", "crypto_object"] {
            let bad_aov = json!({"version": 2, "render": {"aovs": [{"name": name, "type": "value"}]}, "nodes": [{"type": "camera"}]});
            assert!(crate::v2::from_test_value::<Scene>(bad_aov).unwrap().validate().is_err(), "{name}");
        }

        // render.cryptomatte_levels accepts even integers 2..=16 (default 6) and refuses invalid values.
        let default_scene: Scene = crate::v2::from_test_value(json!({"version": 2, "nodes": [{"type": "camera"}]})).unwrap();
        assert_eq!(default_scene.render.cryptomatte_levels, constants::CRYPTOMATTE_LEVELS);
        for valid in [2u32, 4, 6, 8, 12, 16] {
            let s: Scene = crate::v2::from_test_value(json!({"version": 2, "render": {"cryptomatte_levels": valid}, "nodes": [{"type": "camera"}]})).unwrap();
            s.validate().unwrap();
            assert_eq!(s.render.cryptomatte_levels, valid);
        }
        for invalid in [0u32, 1, 3, 5, 7, 17, 18] {
            let s: Scene = crate::v2::from_test_value(json!({"version": 2, "render": {"cryptomatte_levels": invalid}, "nodes": [{"type": "camera"}]})).unwrap();
            let err = s.validate().unwrap_err().to_string();
            assert!(err.contains("cryptomatte_levels"), "{invalid}: {err}");
        }
    }
}

#[cfg(test)]
mod launch_api_tests {
    #[test]
    fn one_dimensional_buffers_name_the_three_sizes_they_need() {
        use serde_json::json;
        let error = |buffer: serde_json::Value| {
            let scene = json!({"version": 2, "nodes": [{"type": "camera"}], "buffers": {"stats": buffer}});
            format!("{:#}", super::Scene::from_json(&serde_json::to_vec(&scene).unwrap()).unwrap_err())
        };
        let cases = [
            (json!({"type": "f32", "count": 12}), "buffers.stats: count is for file buffers only; for 12 zero-filled elements use \"dims\": [12, 1, 1]"),
            (json!({"type": "f32"}), "buffers.stats: supply dims for a zero-filled array"),
            (json!({"type": "f32", "dims": [12]}), "scene.buffers.stats.dims: dims takes three sizes [x, y, z], x contiguous; use [12, 1, 1]"),
            (json!({"type": "f32", "dims": [12, 5]}), "use [12, 5, 1]"),
            (json!({"type": "u32", "dims": 3}), "use [3, 1, 1]"),
        ];
        for (buffer, needle) in cases {
            let message = error(buffer.clone());
            assert!(message.contains(needle), "{buffer}: {message}");
        }
        let scene = json!({"version": 2, "nodes": [{"type": "camera"}], "buffers": {"stats": {"type": "f32", "dims": [12, 1, 1]}}});
        super::Scene::from_json(&serde_json::to_vec(&scene).unwrap()).unwrap();
    }
    #[test]
    fn volume_carriers_require_named_grid_attributes() {
        use serde_json::json;

        let mut scene = json!({
            "version": 2,
            "buffers": {"d": {"type": "f32", "dims": [4, 4, 4]}},
            "geometry": {"smoke": {"topology": "volume"}},
            "nodes": [{"type": "camera"}]
        });
        let parse = |scene: &serde_json::Value| super::Scene::from_json(&serde_json::to_vec(scene).unwrap());
        let error = parse(&scene).unwrap_err().to_string();
        assert!(error.contains("scene.geometry.smoke.attributes"), "{error}");

        scene["geometry"]["smoke"]["attributes"] = json!({});
        let error = format!("{:#}", parse(&scene).unwrap_err());
        assert!(error.contains("geometry \"smoke\": attributes must map at least one field name"), "{error}");

        scene["geometry"]["smoke"]["attributes"] = json!({"density": "d"});
        parse(&scene).unwrap();

        let schema = super::schema().to_value();
        let carrier = &schema["$defs"]["Geometry"]["anyOf"][0];
        assert!(carrier["required"].as_array().unwrap().contains(&json!("attributes")));
        assert_eq!(carrier["if"]["properties"]["topology"]["const"], "volume");
        assert_eq!(carrier["then"]["properties"]["attributes"]["minProperties"], 1);
    }

    #[test]
    fn volume_carriers_accept_named_vdb_grids() {
        use serde_json::json;

        let mut scene = json!({
            "version": 2,
            "buffers": {
                "d": {"type": "f32", "file": "density.nvdb", "grid": "density"},
                "c": {"type": "vec3", "file": "color.nvdb", "grid": "color"}
            },
            "geometry": {
                "smoke": {"topology": "volume", "attributes": {"density": "d", "COLOR_0": "c"}}
            },
            "nodes": [{"type": "camera"}]
        });
        let parse = |scene: &serde_json::Value| {
            super::Scene::from_json(&serde_json::to_vec(scene).unwrap())
        };
        parse(&scene).unwrap();

        scene["geometry"]["smoke"]["attributes"]["density"] = json!("missing");
        let error = format!("{:#}", parse(&scene).unwrap_err());
        assert!(
            error.contains("geometry \"smoke\": attributes[\"density\"] references undefined buffer \"missing\""),
            "{error}"
        );
    }

    #[test]
    fn world_medium_is_a_public_inline_material_field() {
        let scene=super::Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera"},{"type":"light","shape":"environment","medium":{"program":{"source":"struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) { return MediumCoefficients(); }"}}}]}"#).unwrap();
        assert!(matches!(&scene.nodes[1].kind,super::NodeKind::Light {medium:Some(_),..}));
        let schema=super::schema().to_value().to_string();
        assert!(schema.contains("light.medium"));
        assert!(schema.contains("\"medium\":"));
        // The former scene-level `volume` field must not come back as a property anywhere.
        // `volume` stays legal as a value: `geometry.topology: "volume"` is the medium-carrier
        // topology, and path bounce counts have a `volume` entry.
        let mut contract = super::schema().to_value();
        contract["$defs"].as_object_mut().unwrap().remove("PathBounces");
        fn property_named(value: &serde_json::Value, name: &str) -> bool {
            match value {
                serde_json::Value::Object(map) => {
                    map.get("properties").and_then(|p| p.as_object()).is_some_and(|p| p.contains_key(name))
                        || map.values().any(|v| property_named(v, name))
                }
                serde_json::Value::Array(items) => items.iter().any(|v| property_named(v, name)),
                _ => false,
            }
        }
        assert!(!property_named(&contract, "volume"), "a schema object declares a `volume` property");
    }
}

#[cfg(test)]
mod geometry_stage_tests {
    use super::*;
    #[test]
    fn stage_list_default_order_roundtrip_and_errors() {
        let empty=serde_json::json!({"version":2,"nodes":[{"type":"camera"}]});
        let baseline=Scene::from_json(&serde_json::to_vec(&empty).unwrap()).unwrap();
        assert_eq!(baseline.geometry_stages,GeometryStage::DEFAULT);
        for names in [vec!["deform","compute","displace"],vec!["displace","deform","compute"],vec![]] {
            let mut value=empty.clone();value["geometry_stages"]=serde_json::json!(names);
            let scene=Scene::from_json(&serde_json::to_vec(&value).unwrap()).unwrap();
            assert_eq!(serde_json::to_value(scene).unwrap()["geometry_stages"],value["geometry_stages"]);
        }
        let mut value=empty.clone();value["geometry_stages"]=serde_json::json!(["compute","compute"]);
        let error=format!("{:#}",Scene::from_json(&serde_json::to_vec(&value).unwrap()).unwrap_err());
        assert!(error.contains("geometry_stages[1]") && error.contains("remove the duplicate"),"{error}");
        value["geometry_stages"]=serde_json::json!(["skin"]);
        let error=format!("{:#}",Scene::from_json(&serde_json::to_vec(&value).unwrap()).unwrap_err());
        assert!(error.contains("deform") && error.contains("compute") && error.contains("displace"),"{error}");
    }
}

#[cfg(test)]
pub(crate) const COPY_COMPOSITOR: &str = "struct Inputs {Image original;Image source;Image texture;}; float4 composite(CompositeContext c,Inputs i){return compositor_sample(c.uv);}";
