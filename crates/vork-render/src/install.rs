//! InstalledScene: the immutable GPU scene built once per shot.
use super::*;
use crate::import::bindings::asset_material_slots;
use vork_slang::registry::{FLAG_LIT_HOOK, FLAG_LIT_IGNORES_RGB, FLAG_TERMINAL_LIT};
use vork_slang::registry::{
    OBJECT_ATTRIBUTE_ROW_WORD, OBJECT_HEADER_WORDS, PRIMITIVE_ID_AFFINE, PRIMITIVE_ID_EXPLICIT,
    PRIMITIVE_ID_LOCAL, PRIMITIVE_ID_STRAND,
};

/// The input pointer follows every optional prefix and both dispatch slots.
struct ProgramMaterialWords {
    slots: [u32; 3],
    lit: bool,
    cached: Option<Vec<u32>>,
    optical: Option<[u32; vork_slang::registry::OPTICAL_WORDS]>,
    inputs: Vec<u32>,
}

impl ProgramMaterialWords {
    fn append(&self, table: &mut Vec<u32>) -> u32 {
        if self.lit {
            table.push(self.slots[2]);
        }
        if let Some(surface) = &self.cached {
            table.extend_from_slice(surface);
        }
        if let Some(optical) = &self.optical {
            table.extend_from_slice(optical);
        }
        table.extend_from_slice(&self.slots[..2]);
        let inputs = table.len() as u32;
        table.extend_from_slice(&self.inputs);
        inputs
    }
}

fn attribute_destination_width(
    scene: &Scene,
    material: &str,
    input: &str,
    programs: Option<&programs::Programs>,
) -> Result<u32> {
    match scene.materials[material].implementation() {
        vork_scene::v2::MaterialImplementation::OpenPbr => {
            match vork_scene::OpenPbrParam::find(input).context("OpenPBR attribute input")?.kind {
                vork_scene::OpenPbrKind::Float => Ok(1),
                vork_scene::OpenPbrKind::Color3 => Ok(3),
                _ => anyhow::bail!("attribute requires a numeric destination"),
            }
        }
        vork_scene::v2::MaterialImplementation::Source(_) => {
            let instance = programs::instance(scene, material)?.context("attribute program instance")?;
            let (width, scalar) = programs.and_then(|p| p.attribute_type(&instance, input))
                .context("attribute bindings require Attribute<T> Inputs")?;
            // Imported mesh and splat streams deliver floating-point values.
            ensure!(scalar == vork_slang::AttributeScalar::Float,
                "material {material}: input {input} requires a matching integer column");
            Ok(width)
        }
    }
}

/// Attribute normalized resources to every authored slot, preserving sharing.
pub(crate) fn medium_use_sites(nodes: &[Node], media: &std::collections::BTreeSet<&str>) -> Vec<String> {
    fn visit(nodes: &[Node], parent: &str, media: &std::collections::BTreeSet<&str>, labels: &mut Vec<String>) {
        for (index, node) in nodes.iter().enumerate() {
            let path = format!("{parent}[{index}]");
            let label = format!("{path} ({:?})", node.name);
            let mut slot = |property: String, material: &str| {
                if media.contains(material) {
                    labels.push(format!("{label}.{property} (medium material {material:?})"));
                }
            };
            match &node.kind {
                NodeKind::Mesh { materials, .. } => for (index, material) in materials.iter().enumerate() {
                    slot(format!("materials[{index}]"), material);
                },
                NodeKind::Asset { materials, nodes, .. } => {
                    for (name, material) in materials {
                        slot(format!("materials[{name:?}]"), material);
                    }
                    for (node, overrides) in nodes {
                        for (name, material) in &overrides.materials {
                            slot(format!("nodes[{node:?}].materials[{name:?}]"), material);
                        }
                    }
                }
                NodeKind::Light { medium: Some(material), .. } => slot("medium (world medium)".into(), material),
                _ => {},
            }
            visit(&node.children, &format!("{path}.children"), media, labels);
        }
    }
    let mut labels = Vec::new();
    visit(nodes, "nodes", media, &mut labels);
    labels
}

/// Resolve delivered bindings before choosing providers. Reflection identifies
/// medium stages; native ranges and selected glTF scenes identify uses. This is
/// the single admission decision for effects with no delivery evaluator, not an
/// authored-scene rewrite. Approximate surface/environment providers remain live.
#[derive(Default)]
pub(crate) struct TransportFacts {
    pub bound_materials: std::collections::BTreeSet<String>,
    bound_surface_materials: std::collections::BTreeSet<String>,
    pub material_nodes: std::collections::BTreeMap<String, std::collections::BTreeSet<crate::raster_admission::Placement>>,
    pub computed_meshes: Vec<crate::raster_admission::Placement>,
    pub media: bool,
    /// Bound features raster transport cannot draw, with the node path using each.
    pub raster_reasons: Vec<(crate::raster_admission::BoundEffect, crate::raster_admission::Placement)>,
    pub hair: bool,
    pub finite_media: std::collections::BTreeSet<String>,
    pub computed_carriers: bool,
}

pub(crate) fn admit_delivery_effects(r:&Renderer,scene:&Scene,base:&Path,allow_media:bool)->Result<(std::collections::BTreeMap<String,programs::Stages>, TransportFacts)> {
    let stages=programs::mesh_stages(r,scene,base)?;
    let mut hair_materials=std::collections::BTreeSet::new();
    let abi=programs::abi();
    let compiler=vork_slang::Compiler::discover();
    let animated=materials::animated_inputs(scene)?;
    // Compile every surface source variant once, in parallel, before the
    // serial admission loop below consumes the results. Retain them directly:
    // cache persistence can be disabled or refused, so prewarming alone would
    // compile twice in that case.
    let mut sources=std::collections::BTreeMap::new();
    for (name,stage) in &stages {
        let material=&scene.materials[name];
        if !stage.surface || material.implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {continue;}
        let source = programs::SurfaceSource::material(material);
        if let std::collections::btree_map::Entry::Vacant(entry) = sources.entry(source) {
            let text = entry.key().source(scene, base)?;
            let compiler = entry.key().compiler(scene, &compiler)?;
            entry.insert((text, compiler));
        }
    }
    let unique:Vec<_>=sources.values().collect();
    let compiled=programs::parallel_map(&unique,|((source,origin),compiler)| programs::compile_shared(r,compiler,&abi,source,origin))?;
    let compiled:std::collections::BTreeMap<_,_>=sources.keys().zip(compiled).collect();
    for (name,stage) in &stages {
        let material=&scene.materials[name];
        if !stage.surface || material.implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {continue;}
        let program = &compiled[&programs::SurfaceSource::material(material)];
        if !program.capabilities.hair {continue;}
        let values=programs::input_values(material)?;
        let dynamic=animated.get(name).cloned().unwrap_or_default();
        let words=program.inputs.effect_words(&values,&dynamic)?;
        // Hair is a closure type; only its bound scattering effect needs a path owner.
        if program.effect_probe_shared()?.capabilities(&words).physical_hair {hair_materials.insert(name.clone());}
    }
    let facts = bound_effects(scene, base, &stages, allow_media, &hair_materials)?;
    Ok((stages,facts))
}

/// Source admission and installation use the same stage and binding decision.
/// Closed-mesh topology can be checked without compiling a surface kernel.
pub(crate) fn admit_stage_effects(scene:&Scene,base:&Path,stages:&std::collections::BTreeMap<String,programs::Stages>)->Result<()> {
    if scene.render.settings.approximate_path_looks && !scene.render.settings.integrator.is_path() { return Ok(()); }
    if !stages.values().any(|stage| stage.medium && stage.surface) { return Ok(()); }
    bound_effects(scene, base, stages, true, &Default::default()).map(|_| ())
}

pub(crate) fn native_material_slots(geometry: &vork_scene::v2::Geometry) -> std::collections::BTreeSet<usize> {
    if geometry.material_ranges.is_empty() { return [0].into_iter().collect(); }
    geometry.material_ranges.iter().filter(|range| range.count > 0)
        .map(|range| range.material_index as usize).collect()
}

#[test]
fn inherited_camera_visibility_names_every_restricting_placement() -> Result<()> {
    let mut document = serde_json::json!({
        "version": 2,
        "render": {"settings": {"integrator": "path"}},
        "nodes": [
            {"type": "camera", "name": "cam"},
            {"type": "node", "name": "parent", "visible_camera": false, "children": [
                {"type": "node", "name": "middle", "children": [
                    {"type": "mesh", "name": "carrier", "geometry": {"std": "sphere"},
                     "materials": ["fog"]}
                ]}
            ]}
        ],
        "materials": {"fog": {"program": "std/height_fog"}}
    });
    let stages = [("fog".to_owned(), programs::Stages { medium: true, ..Default::default() })].into();
    let carrier_address = "nodes[1].children[0].children[0]";
    for hidden in [true, false] {
        document["nodes"][1]["children"][0]["children"][0]["visible_camera"] = (!hidden).into();
        let scene = crate::test_scene(document.clone(), Path::new("."))?;
        let notices = crate::warnings::Collector::quiet();
        let _scope = notices.enter();
        bound_effects(&scene, Path::new("."), &stages, true, &Default::default())?;
        let warnings = notices.snapshot();
        let [warning] = warnings.as_slice() else { bail!("expected one carrier warning, got {warnings:?}"); };
        assert_eq!(warning.code, "medium_hidden_from_camera");
        assert_eq!(warning.requested["address"], carrier_address);
        let mut restrictions = vec![serde_json::json!({"node": "`parent`", "address": "nodes[1]"})];
        if hidden {
            restrictions.push(serde_json::json!({"node": "`parent/middle/carrier`", "address": carrier_address}));
            assert!(warning.dropped.contains(&format!("and `parent/middle/carrier` ({carrier_address})")));
        }
        assert_eq!(warning.requested["restrictions"], serde_json::json!(restrictions));
        assert!(warning.dropped.contains("Enable visible_camera on `parent` (nodes[1])"));
    }
    Ok(())
}

fn bound_effects(scene:&Scene,base:&Path,stages:&std::collections::BTreeMap<String,programs::Stages>,allow_media:bool,hair_materials:&std::collections::BTreeSet<String>)->Result<TransportFacts> {
    let mut refused=std::collections::BTreeSet::new();
    let mut environments=Vec::new();
    let mut documents=std::collections::HashMap::new();
    let mut facts=TransportFacts::default();
    fn visit(nodes:&[Node],scene:&Scene,base:&Path,stages:&std::collections::BTreeMap<String,programs::Stages>,
        documents:&mut std::collections::HashMap<PathBuf,gltf::Document>,environments:&mut Vec<String>,refused:&mut std::collections::BTreeSet<String>,next:&mut usize,allow_media:bool,facts:&mut TransportFacts,hair_materials:&std::collections::BTreeSet<String>,parent:&str,parent_address:&str,
        inherited_visibility:u32,camera_restrictions:&mut Vec<crate::raster_admission::Placement>)->Result<()> {
        for (sibling, node) in nodes.iter().enumerate() {
            let index=*next;*next+=1;
            let label=format!("node {index} ({:?})",node.name);
            let path=crate::raster_admission::node_path(parent,node);
            let address=crate::raster_admission::node_address(parent_address,sibling);
            let object=crate::raster_admission::Placement::new(parent,address.clone(),node,&scene.origins);
            let local_visibility = crate::lights::object_visibility_mask(&node.visibility);
            let effective_visibility = inherited_visibility & local_visibility;
            let hides_camera = local_visibility & crate::constants::RAY_CAMERA == 0;
            if hides_camera {
                camera_restrictions.push(object.clone());
            }
            let mut medium=|slot:String,name:&str| {
                facts.bound_materials.insert(name.to_owned());
                if stages.get(name).is_some_and(|stage| stage.surface) {
                    facts.bound_surface_materials.insert(name.to_owned());
                }
                if scene.render.settings.approximate_path_looks {
                    facts.material_nodes.entry(name.to_owned()).or_default().insert(object.clone());
                }
                if hair_materials.contains(name) {
                    facts.hair = true;
                    facts.raster_reasons.push((crate::raster_admission::BoundEffect::PhysicalHair, object.clone()));
                }
                let carrier = stages.get(name).is_some_and(|stage| stage.medium);
                if carrier {
                    if effective_visibility & crate::constants::RAY_VOLUME != 0
                        && !stages[name].surface && scene.render.settings.integrator.is_path()
                        && effective_visibility & crate::constants::RAY_CAMERA == 0
                    {
                        let node = object.label();
                        let restrictions = camera_restrictions.iter().map(|placement| {
                            serde_json::json!({"node": placement.label(), "address": placement.address})
                        }).collect::<Vec<_>>();
                        let edits = camera_restrictions.iter().map(|placement| {
                            format!("{} ({})", placement.label(), placement.address)
                        }).collect::<Vec<_>>().join(" and ");
                        crate::warnings::dropped(
                            "medium_hidden_from_camera",
                            serde_json::json!({"node": node, "address": object.address,
                                "visible_camera": false, "restrictions": restrictions}),
                            format!("{node}: camera rays skip medium {name:?}. Enable visible_camera on {edits} to let its medium affect camera rays."),
                        );
                    }
                    facts.media = true;
                    facts.raster_reasons.push((crate::raster_admission::BoundEffect::ParticipatingMedia, object.clone()));
                    facts.finite_media.insert(name.to_owned());
                    if !allow_media {
                        refused.insert(format!("{label}.{slot}: participating media are unavailable in delivery (material {name:?}); bake the medium into an image plate and composite it, or render the volume externally"));
                    }
                }
                carrier
            };
            match &node.kind {
                NodeKind::Mesh {geometry,instances,..} => {
                    let geometry=&scene.geometry[geometry];
                    let bindings=MaterialBindings::compile(scene,node,None,stages)?;
                    if scene.render.settings.integrator.probe_volume().is_some() && computed_geometry::dynamic(scene, geometry) {
                        facts.computed_meshes.push(object.clone());
                    }
                    let mut computed_carrier = false;
                    for slot in native_material_slots(geometry) {
                        if let Some(name) = bindings.source.select(Some(slot)) {
                            if stages.get(name).is_some_and(|stage| stage.medium && stage.surface)
                                && !scene.render.settings.approximate_path_looks {
                                ensure!(matches!(geometry.topology, vork_scene::Topology::Triangles),
                                    "{label}: material {name} needs a closed triangle mesh for its interior medium");
                            }
                            computed_carrier |= medium(format!("materials[{slot}]"), name)
                                && instances.as_ref().is_some_and(|instances| instances.count.is_some());
                        }
                    }
                    facts.computed_carriers |= computed_carrier;
                    facts.media |= matches!(geometry.topology,vork_scene::v2::Topology::Volume);
                    if !allow_media && matches!(geometry.topology,vork_scene::v2::Topology::Volume) {
                        refused.insert(format!("{label}: participating media are unavailable in delivery (grid volume); render the volume externally and composite an image plate"));
                    }
                }
                NodeKind::Asset {file,materials,..} if crate::splats::is_file(file) => {
                    if let Some(name) = splat_material(materials)? {medium("materials".into(), &name);}
                }
                NodeKind::Asset {file,materials,nodes} if !materials.is_empty() || nodes.values().any(|n| !n.materials.is_empty()) => {
                    let path=base.join(file);
                    if !documents.contains_key(&path) {
                        let files = scene.export_snapshot.as_ref().map(|_| crate::asset_revision::SourceFiles::for_scene(scene));
                        let gltf = crate::import::open_for_install(&path, files.as_ref(), false)
                            .with_context(||format!("read installed material bindings from {}",path.display()))?;
                        documents.insert(path.clone(), gltf.document);
                    }
                    let doc=&documents[&path];
                    let bindings=MaterialBindings::compile(scene,node,Some(doc),stages)?;
                    let selected = import::SelectedNodes::new(doc)?;
                    for slot in imported_material_slots(doc, &selected, &bindings.source.node_slots) {
                        if let Some(name)=bindings.source.select(slot) {medium(format!("materials[{slot:?}]"),name);}
                    }
                }
                NodeKind::Light {shape:vork_scene::LightShape::Environment,medium,..} => {
                    facts.bound_materials.extend(medium.iter().cloned());
                    facts.media |= medium.is_some();
                    // A world medium has no shared surface/boundary callback.
                    environments.push(label.clone());
                    if let Some(name)=medium.as_ref().filter(|_|!allow_media) {
                        refused.insert(format!("{label}.medium: participating media are unavailable in delivery (world material {name:?}); bake the medium into an image plate and composite it, or render the medium externally"));
                    }
                }
                _=>{}
            }
            visit(&node.children,scene,base,stages,documents,environments,refused,next,allow_media,facts,hair_materials,&path,&address,effective_visibility,camera_restrictions)?;
            if hides_camera {
                camera_restrictions.pop();
            }
        }
        Ok(())
    }
    visit(&scene.nodes,scene,base,stages,&mut documents,&mut environments,&mut refused,&mut 0,allow_media,&mut facts,hair_materials,"","",crate::constants::RAY_VISIBILITY_ALL,&mut Vec::new())?;
    if let Some(first)=environments.first() {
        for extra in &environments[1..] {
            refused.insert(format!("{extra}: additional environment lights are unavailable; combine its contribution with {first} in one environment program or precomposite the environment maps"));
        }
    }
    ensure!(refused.is_empty(),"unsupported effects:\n{}",refused.into_iter().collect::<Vec<_>>().join("\n"));
    Ok(facts)
}

/// Authored material names bound to a mesh's material slots (glTF material
/// indices or native geometry groups); unbound imported slots keep glTF materials.
struct MaterialBindings {
    source: import::bindings::MaterialSlots,
    /// Program instances of the bound non-OpenPBR materials.
    programs: std::collections::BTreeMap<String, std::sync::Arc<programs::Instance>>,
}
pub(crate) fn splat_material(materials: &std::collections::BTreeMap<String, String>) -> Result<Option<String>> {
    let (mut slots, _) = asset_material_slots(materials, None, 1, false)?;
    Ok(slots.pop().flatten())
}

impl MaterialBindings {
    fn compile(input: &Scene, source: &Node, doc: Option<&gltf::Document>, stages: &std::collections::BTreeMap<String, programs::Stages>) -> Result<Self> {
        let source = import::bindings::MaterialSlots::new(&source.kind, doc)?;
        let mut programs = std::collections::BTreeMap::new();
        for name in source.slots.iter().flatten().chain(source.default.iter()) {
            if stages.get(name).is_none_or(|s| s.surface)
                && !programs.contains_key(name)
                && let Some(program) = programs::instance(input, name)?
            {
                programs.insert(name.clone(), std::sync::Arc::new(program));
            }
        }
        Ok(Self { source, programs })
    }
}

#[derive(Clone)]
pub(crate) struct ImplicitField {
    pub source: String,
    pub statuses: Vec<(String, wgpu::Buffer, u64)>,
    pub dims: [u32;3],
    pub acceleration: std::sync::Arc<crate::implicit_acceleration::Acceleration>,
    pub spans: Vec<(wgpu::Buffer, buffers::AttributeSpan)>,
}
#[derive(Clone)]
pub(crate) struct Draw {
    pub(crate) curves: Option<std::sync::Arc<crate::curves::CurveAcceleration>>,
    pub(crate) curve_attribute_stride: u32,
    pub(crate) procedural_points: Option<std::sync::Arc<crate::procedural_points::Geometry>>,
    /// Raster indices are pulled from a shared sphere; the CPU mesh can be released.
    pub(crate) pulled_points: bool,
    /// Per-point GPU projected LOD over the six-level sphere ladder.
    pub(crate) adaptive_point_lod: bool,
    /// An authored point installed as a unit shape with one transform per row.
    pub(crate) point_placement: Option<vork_scene::v2::PointShape>,
    pub(crate) implicit: Option<ImplicitField>,
    pub(crate) sort_order: usize,
    pub(crate) vertices: wgpu::Buffer,
    pub(crate) attributes: wgpu::Buffer,
    pub(crate) layout: crate::geometry::VertexLayout,
    /// Bit n: the geometry has TEXCOORD_n (material taps may read only those).
    pub(crate) uv_sets: u8,
    pub(crate) exit_geometry: Option<std::sync::Arc<crate::geometry::Geometry>>,
    pub(crate) exit_bvh: Option<wgpu::Buffer>,
    pub(crate) indices: wgpu::Buffer,
    /// Immutable topology for validated BLAS refits; shared across frame slots.
    pub(crate) refit_indices: Option<wgpu::Buffer>,
    /// Shared static page; evaluated-layout and compute geometry own their buffers.
    pub(crate) geometry_page: Option<usize>,
    pub(crate) triangle_source: Option<blake3::Hash>,
    pub(crate) vertex_offset: u64,
    pub(crate) index_offset: u64,
    pub(crate) count: u32,
    /// Vertices addressed by this draw's indices (ray BLAS input range).
    pub(crate) vertex_count: u32,
    /// BLAS triangles that must be visited as nonopaque ray candidates.
    pub(crate) ray_nonopaque: bool,
    /// Both UV sets and vertex alpha per index for compact candidate coverage.
    /// Released once install has built the ray table.
    pub(crate) ray_corners: Option<std::sync::Arc<Vec<[f32; 5]>>>,
    pub(crate) material: usize,
    pub(crate) material_slot: Option<usize>,
    pub(crate) object: u32,
    pub(crate) instances: std::ops::Range<u32>,
    pub(crate) sort_stride: usize,
    pub(crate) local: Mat4,
    pub(crate) gltf_node: (usize, String),
    pub(crate) gltf_path: import::NodePath,
    pub(crate) primitive_start: u32,
    pub(crate) center: Vec3,
    pub(crate) bounds: (Vec3, Vec3),
    pub(crate) generated_bounds: (Vec3, Vec3),
    pub(crate) computed: bool,
    pub(crate) deform: Option<Deform>,
    pub(crate) displacement: Option<std::sync::Arc<displacement::Mesh>>,
    pub(crate) final_stage: Option<crate::geometry_chain::Kind>,
    /// Matching complete evaluation inputs may share a frame-private range.
    pub(crate) displacement_leader: Option<usize>,
}
impl Draw {
    pub(crate) fn rasterized(&self) -> bool {self.count>0 || self.computed}
    pub(crate) fn evaluated(&self) -> bool {self.computed || self.deform.is_some() || self.displacement.is_some()}
    pub(crate) fn evaluation_leader(&self) -> Option<usize> {
        self.displacement_leader.or_else(|| self.deform.as_ref().map(|d| d.leader))
    }
    pub(crate) fn bound_words(&self) -> [u32; OBJECT_ATTRIBUTE_ROW_WORD] {
        let (minimum, maximum) = self.generated_bounds;
        let extent = maximum - minimum;
        let (lo, hi) = if self.procedural_points.is_some() { self.generated_bounds } else { self.bounds };
        let bounded = !self.evaluated() && lo.is_finite() && hi.is_finite();
        [minimum.x, minimum.y, minimum.z, extent.x, extent.y, extent.z,
            lo.x, lo.y, lo.z, hi.x, hi.y, hi.z, if bounded { 1. } else { 0. }].map(f32::to_bits)
    }
    pub(crate) fn attribute_offset(&self) -> u64 {
        self.vertex_offset / self.layout.vertex_stride() * self.layout.attribute_stride()
    }
}
#[derive(Clone)]
pub(crate) struct EvalNode {
    pub(crate) camera: Option<crate::camera_program::State>,
    pub(crate) node: Node,
    pub(crate) parent: Option<usize>,
    pub(crate) world: Mat4,
    pub(crate) dynamic: bool,
    pub(crate) embedded: Option<(usize, usize, usize, Option<f32>)>,
}
#[derive(Clone)]
pub(crate) struct MeshRoot {
    pub(crate) node: usize,
    /// Instanced subtree frame and flattened placement row (outer row × child count + child row).
    pub(crate) subtree_placement: Option<(usize, u32)>,
    pub(crate) local: Mat4,
    pub(crate) time_offset: f32,
    pub(crate) instance_index: Option<u32>,
    pub(crate) imported_visibility: u32,
    pub(crate) imported_pose: Option<(usize, usize)>,
    /// Closure proof for the owning solid, carried with the root through draw grouping.
    pub(crate) closed_solid: bool,
}
impl MeshRoot {
    pub(crate) fn time_offset_key(&self) -> u32 {
        if self.time_offset == 0. { 0 } else { self.time_offset.to_bits() }
    }
    /// Placed by the same node, local transform and time offset as `other`.
    pub(crate) fn same_placement(&self, other: &Self) -> bool {
        self.node == other.node && self.frame() == other.frame() && self.local == other.local && self.time_offset == other.time_offset
    }
    pub(crate) fn frame(&self) -> usize {
        self.subtree_placement.map_or(self.node, |(frame, _)| frame)
    }
    pub(crate) fn placement_index(&self) -> Option<u32> {
        self.subtree_placement.map(|(_, index)| index).or(self.instance_index)
    }
    pub(crate) fn world(&self, worlds: &[Mat4]) -> Mat4 {
        worlds[self.frame()] * self.local
    }
}

/// Keep the inputs and storage needed by the simulation consumer. Publication
/// also needs frame passes that write its drawn outputs. If compute depends on
/// drawn geometry, retain the world so object identities and sampling stay intact.
pub(crate) fn simulation_outputs(scene: Scene, base: &std::path::Path, state_reads: Option<&std::collections::BTreeSet<String>>) -> Result<Scene> {
    use std::collections::BTreeSet;
    use vork_scene::v2::{ComputeSchedule, Topology};

    let Some(sim) = &scene.simulation else { return Ok(scene) };
    let state_only = state_reads.is_some();
    let frame_pass = |program: &vork_scene::v2::Program| program.is_compute() && program.schedule == Some(ComputeSchedule::Frame);
    let relevant = |program: &vork_scene::v2::Program| !state_only || !frame_pass(program);
    // A source that cannot be read here is judged at compile time, on the whole scene.
    let reads_drawn = !sim.solvers.is_empty()
        || scene.compute_materials().any(|(_, material, program)|
            relevant(program) && crate::geometry_reference::targets(material).next().is_some())
        || scene.programs.iter().filter(|(_, program)| program.is_compute() && relevant(program)).any(|(name, program)|
            programs::program_source(base, name, program).map_or(true, |(text, _)| crate::rt::source_may_trace(&text)));
    if reads_drawn {
        return Ok(scene);
    }

    let written = |name: &String| scene.take_destinations().contains(name) || scene.compute_writes_buffer(name, relevant);
    let receives = scene.geometry.values().any(|g| g.tile_grid.is_some() || g.take.is_some() || g.output.is_some()
        || g.status.is_some() || g.count.is_some() || matches!(g.topology, Topology::Volume | Topology::Implicit)
        || g.attributes.values().chain(&g.indices).chain(&g.widths).chain(&g.ids).chain(&g.curve_vertex_counts)
            .chain(g.morphs.values().flat_map(|m| std::iter::once(&m.POSITION).chain(&m.NORMAL))).any(written));
    let mut places = false;
    if !state_only {
        scene.visit_space_nodes(|node, _| {
            if let NodeKind::Mesh { instances: Some(instances), .. } = &node.kind {
                places |= instances.take.is_some() || instances.count.is_some()
                    || instances.attributes.values().chain(&instances.ids).any(written);
            }
        });
    }
    let sim_inputs: BTreeSet<_> = crate::take_playback::simulation_bindings(&scene).collect();
    let reads_instance_take = scene.instance_takes().any(|(_, instances)|
        instances.take_destinations().any(|name|
            sim_inputs.contains(name) || state_reads.is_some_and(|reads| reads.contains(name))));
    if receives || places || reads_instance_take {
        return Ok(scene);
    }
    let frame: BTreeSet<_> = scene.programs.iter()
        .filter(|(_, program)| frame_pass(program))
        .map(|(name, _)| name.clone()).collect();
    let kept: BTreeSet<_> = scene.compute_materials()
        .filter(|(_, _, program)| !frame_pass(program))
        .map(|(name, _, _)| name.clone()).collect();
    let mut reduced = scene;
    let fields = reduced.fields_mut();
    fields.nodes = vec![serde_json::from_value(serde_json::json!({"type": "camera"}))?];
    fields.materials.retain(|name, _| kept.contains(name));
    fields.programs.retain(|name, _| !frame.contains(name));
    fields.images.retain(|_, image| image.render.is_none());
    fields.composition = None;
    fields.propagation = None;
    // Selectors named dropped nodes; the one camera left is the default.
    fields.render.camera = None;
    fields.render.root = None;
    // Weight tracks can only target a later named layer. Follow them back
    // from the retained material tracks, preserving each source layer's span.
    let mut layers = BTreeSet::new();
    let mut animation = Vec::new();
    for mut layer in std::mem::take(&mut fields.animation).into_iter().rev() {
        if layer.retain_tracks(|track| match track.path.as_slice() {
            [table, material, ..] if table == "materials" => kept.contains(material),
            [table, layer, property] if table == "animation" && property == "weight" => layers.contains(layer),
            _ => false,
        })? {
            layers.extend(layer.name.iter().cloned());
            animation.push(layer);
        }
    }
    animation.reverse();
    fields.animation = animation;
    Ok(reduced)
}

/// Structural choices fixed for one install, independent of other installs.
pub struct InstallOptions {
    /// Library program whose setup configuration is being prepared.
    pub(crate) preparation_program: Option<String>,
    pub(crate) opened: crate::footage::Opened,
    pub(crate) previous_resources: Option<StaticResources>,
    /// Host loops that need raster transport refuse a path request before allocating path views.
    pub(crate) raster_only: bool,
    /// The publication consumer reads compute outputs without rendering a view.
    pub(crate) simulation_outputs_only: bool,
    /// Asked-for state buffers keep their producers during the output install.
    pub(crate) simulation_state_reads: Option<std::collections::BTreeSet<String>>,
    pub(crate) request_denoise: bool,
    /// Initial requested scene time in seconds, used for pose and camera initialization.
    pub initial_time: vork_time::Request,
    pub(crate) diagnose_camera: bool,
    pub(crate) keep_camera_diagnostics: bool,
    /// Render requests diagnose sealed glass using their own camera and time.
    pub(crate) defer_sealed_glass: bool,
    pub(crate) suppress_camera_cuts: bool,
    /// Per-install render settings; None uses the scene's render settings.
    pub render: Option<vork_scene::Render>,
    /// CPU planes frames may read back. The graph prunes readback, and its
    /// pixel buffer, when nothing is read; frames may request only these planes.
    pub readback: crate::ReadbackOutputs,
    /// Requested `lightgroup:<name>` channels for EXR readback (in addition to compositor reads).
    pub light_groups: Vec<String>,
    /// Requested Cryptomatte channels (`crypto_object`, `crypto_material`, `crypto_asset`).
    pub cryptomatte: Vec<crate::CryptoType>,
    /// Internal delivery intent; library installs retain GPU colour by default.
    pub(crate) gpu_color: bool,
    /// The display the view's result is encoded for: the render call's `output.display`. A world inside a
    /// canvas keeps the default, sRGB: it renders for the canvas, whose encoding that is.
    pub(crate) display: crate::output_device::Target,
    /// The view also keeps its result floating point (dithered, unquantized and unclamped) in the frame's
    /// staging planes: a world inside a canvas hands the canvas that picture.
    pub(crate) view_picture: bool,
    /// Initial frame storage; collection can request growth through `FrameRedo`.
    pub reservations: crate::Reservations,
    /// The pictures of the scene's canvas nodes, by image name, split from the scene before it installs.
    pub(crate) canvases: std::collections::BTreeMap<String, crate::canvas_world::Picture>,
    pub(crate) variants: pipelines::VariantCompile,
    /// Render immediately with shipped fallback evaluators and skip optional
    /// secondary passes while cold shaders compile on background threads.
    pub(crate) provisional_shaders: bool,
    /// Device owner for provisional or retained background path compilation.
    pub(crate) renderer_arc: Option<std::sync::Arc<Renderer>>,
    /// Buffer words solver admission checked, uploaded for those buffers.
    pub(crate) admitted: programs::solvers::Admitted,
    #[cfg(test)]
    pub(crate) test_msaa4: bool,
    #[cfg(test)]
    pub(crate) test_standalone_controls: bool,
    #[cfg(test)]
    pub(crate) test_expanded_point_host_cap: Option<u64>,
    #[cfg(test)]
    pub(crate) test_blas_triangle_limit: Option<std::num::NonZeroU32>,
    /// Internal transport fixtures only; delivery drivers retain release admission.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_participating_media: bool,
    /// Scattering continuation budget for analytic path-medium fixtures.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_volume_bounces: u32,
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_convex_media: bool,
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_force_general_media: bool,
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) test_convex_work_limit: Option<u32>,
}
impl InstallOptions {
    /// Match a one-frame shot: no later frame can use a background variant.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-support"))]
    pub fn single_frame_for_test() -> Self {
        Self { variants: pipelines::VariantCompile::delivery(true), ..Self::default() }
    }

    /// Raster coverage samples, independent of the exposure sample budget.
    pub(crate) fn raster_samples(&self, render: &vork_scene::Render) -> u32 {
        let msaa = matches!(render.settings.integrator.aa(), vork_scene::Antialiasing::Msaa4);
        #[cfg(test)]
        let msaa = msaa || self.test_msaa4;
        if msaa { constants::RASTER_MSAA_SAMPLES } else { 1 }
    }
}

impl Default for InstallOptions {
    fn default() -> Self {
        Self {
            preparation_program: None,
            opened: Default::default(),
            previous_resources: None,
            raster_only: false,
            simulation_outputs_only: false,
            simulation_state_reads: None,
            request_denoise: false,
            initial_time: vork_time::Request::Numeric(0.),
            diagnose_camera: false,
            keep_camera_diagnostics: false,
            defer_sealed_glass: false,
            suppress_camera_cuts: false,
            render: None,
            readback: crate::ReadbackOutputs {
                float: crate::FloatOutputs::ALL,
                ..crate::ReadbackOutputs::ALL
            },
            light_groups: Vec::new(),
            cryptomatte: Vec::new(),
            gpu_color: true,
            display: Default::default(),
            view_picture: false,
            reservations: Default::default(),
            canvases: Default::default(),
            variants: Default::default(),
            provisional_shaders: false,
            renderer_arc: None,
            admitted: Default::default(),
            #[cfg(test)]
            test_msaa4: false,
            #[cfg(test)]
            test_standalone_controls: false,
            #[cfg(test)]
            test_expanded_point_host_cap: None,
            #[cfg(test)]
            test_blas_triangle_limit: None,
            #[cfg(any(test, feature = "test-support"))]
            test_participating_media: cfg!(test),
            #[cfg(any(test, feature = "test-support"))]
            test_volume_bounces: 0,
            #[cfg(any(test, feature = "test-support"))]
            test_convex_media: false,
            #[cfg(any(test, feature = "test-support"))]
            test_force_general_media: false,
            #[cfg(any(test, feature = "test-support"))]
            test_convex_work_limit: None,
        }
    }
}
pub(crate) struct MaterialBufferCopy {
    pub name: String,
    pub source: wgpu::Buffer,
    pub source_bytes: u64,
    pub destination_bytes: u64,
    pub size_bytes: u64,
}


pub(crate) struct GiWavefrontPipelines {
    pub(crate) trace: pipelines::Drawn<wgpu::ComputePipeline>,
    pub(crate) shade: pipelines::Drawn<wgpu::ComputePipeline>,
}

pub(crate) struct ReflectionsWavefrontPipelines {
    pub(crate) trace: pipelines::Drawn<wgpu::ComputePipeline>,
    pub(crate) shade: pipelines::Drawn<wgpu::ComputePipeline>,
    pub(crate) continue_trace: Option<pipelines::Drawn<wgpu::ComputePipeline>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ViewLightGroups {
    pub names: Vec<String>,
    pub table_base: u32,
}

pub struct InstalledScene {
    /// Evaluated index of the request-owned camera, before imported nodes.
    pub(crate) session_view: Option<usize>,
    pub(crate) take_instances: Option<crate::take_capture::InstanceTakeCapture>,
    pub(crate) take_indices: std::collections::BTreeMap<String, std::sync::Arc<Vec<u32>>>,
    pub(crate) pinned_variants: bool,
    pub(crate) ray_history: Option<Box<crate::frame::RayHistory>>,
    pub(crate) reusable_slot: Option<Box<crate::FrameSlot>>,
    spatial_lighting_eligible: bool,
    spatial_lighting_installed: bool,
    pub(crate) initial_pose_time: vork_time::Request,
    /// A nested world may submit while its parent holds the device path pool.
    pub(crate) nested_world: bool,
    pub(crate) warnings: crate::warnings::Notices,
    pub(crate) static_resources: StaticResources,
    pub(crate) editable_poses: Vec<bool>,
    pub(crate) edit_animated_inputs: std::collections::BTreeMap<String, std::collections::BTreeSet<String>>,
    pub(crate) first_program_material: Option<String>,
    pub(crate) authored_normal_warnings: std::sync::Arc<crate::frame::AuthoredNormalWarnings>,
    pub(crate) editable_bindings: std::collections::BTreeMap<String, (usize, materials::BindingSignature, bool, usize)>,
    pub(crate) compiler_inputs: Option<std::sync::Arc<std::sync::Mutex<vork_slang::InstalledInputs>>>,
    pub(crate) geometry_stages: Vec<crate::geometry_chain::Kind>,
    pub(crate) has_subsurface: bool,
    camera_emission_only: bool,
    pub(crate) has_catchers: bool,
    pub(crate) light_groups: Vec<String>,
    pub(crate) main_light_groups: ViewLightGroups,
    pub(crate) surface_tables_base: u32,
    pub(crate) material_ids: std::collections::BTreeMap<u16, Vec<String>>,
    pub(crate) image_light_groups: Vec<ViewLightGroups>,
    pub(crate) cryptomatte: crate::cryptomatte::InstalledCryptomatte,
    pub(crate) footage: std::collections::BTreeMap<String, crate::footage::Installed>,
    pub(crate) file_images: std::collections::BTreeMap<String, wgpu::TextureView>,
    pub(crate) reservations: crate::Reservations,
    pub(crate) sampling: crate::sampling::Parameters,
    /// Shared exposure error word, protected by the normal submission lock.
    pub(crate) displacement: Option<displacement::Pipeline>,
    pub(crate) shadows: crate::residency::Cache<crate::shadows::Persistent>,
    /// Colour history shared by every frame slot for `integrator.aa(): temporal`.
    pub(crate) compute: Option<compute::Compute>,
    pub(crate) dense: Option<crate::dense::Dense>,
    pub(crate) computed_geometry: Vec<Option<crate::computed_geometry::Mesh>>,
    pub(crate) native_simulated_visuals: std::collections::BTreeMap<String, String>,
    pub(crate) simulated_visual_buffers: Option<buffers::ProgramBuffers>,
    pub(crate) compositor: std::collections::HashMap<String, compositor::Program>,
    pub(crate) image_order: Vec<String>,
    /// Installed provider choices in image_order, independent of the main view.
    pub(crate) image_settings: Vec<vork_scene::v2::Settings>,
    pub(crate) main_outputs: compositor::Dependencies,
    pub(crate) main_subset: Option<crate::render_images::Subset>,
    pub(crate) capture_controls: bool,
    /// CPU planes this install may read back.
    pub(crate) readback: crate::ReadbackOutputs,
    pub(crate) animation: std::sync::Arc<animation::Plan>,
    pub(crate) pipelines: std::sync::Arc<CachedPipelines>,
    pub(crate) plan: crate::plan::ScenePlan,
    pub(crate) graph: crate::graph::Graph,
    pub(crate) transients: crate::graph::Transients,
    pub(crate) path: Option<crate::passes::path::Pipeline>,
    pub(crate) reflections: Option<pipelines::Drawn<wgpu::ComputePipeline>>,
    pub(crate) reflections_wavefront: Option<ReflectionsWavefrontPipelines>,
    /// Decoupled shading kernels and the camera's draw table.
    pub(crate) decoupled: Option<crate::passes::decoupled::Install>,
    pub(crate) software_geometry: Option<crate::passes::decoupled::RasterGeometry>,
    pub(crate) gi: Option<pipelines::Drawn<wgpu::ComputePipeline>>,
    pub(crate) gi_wavefront: Option<GiWavefrontPipelines>,
    pub(crate) hit_eval_units: Vec<pipelines::Drawn<wgpu::ComputePipeline>>,
    pub(crate) hit_mesh_emitters: bool,
    pub(crate) gi_budget: [crate::raster_budget::Budget; 2],
    pub(crate) reflection_budget: crate::raster_budget::Budget,
    /// The irradiance volume when the scene enables probes.
    pub(crate) probes: Option<crate::probes::Volume>,
    pub(crate) fibre: Option<crate::fibre_transport::Persistent>,
    pub(crate) geometry_pipelines:
        std::collections::HashMap<pipelines::GeometryKey, pipelines::Drawn<wgpu::RenderPipeline>>,
    pub(crate) control_groups:
        std::collections::HashMap<(bool, crate::forward_variant::FeatureMask, u32), u32>,
    pub(crate) vertex_defaults: wgpu::Buffer,
    /// One zero camera-instance word per object: a draw reads its direct instance ID.
    pub(crate) direct_instances: wgpu::Buffer,
    pub(crate) environment: environment::Environment,
    pub(crate) scattering_fits: wgpu::TextureView,
    pub(crate) spectral: bool,
    pub(crate) dispersion_only: bool,
    pub(crate) photon_caustics: bool,
    // None when the profile did not request photons, before geometry admission.
    photon_geometry: Option<bool>,
    pub(crate) propagation_base: u32,
    pub(crate) shared_connection_visibility: bool,
    pub(crate) glossy_world_permitted: bool,
    pub(crate) full_coverage_masks: u32,
    pub(crate) curve_projection: std::collections::HashMap<usize,crate::curves::ProjectionGeometry>,
    pub(crate) curve_sides: std::collections::HashMap<String,usize>,
    pub(crate) camera_views: std::collections::BTreeMap<String,Vec<[u32;2]>>,
    pub(crate) camera_exterior: bool,
    /// Descriptors in each live staged path's initial interior row
    /// (passes::path::Occupancy::interior_row), and the most solids one path
    /// can retain at once (interior_bound). Collection widens the row toward
    /// the bound through Reservations::path_interior_row.
    pub(crate) path_interior_row: u32,
    pub(crate) path_interior_bound: u32,
    pub(crate) film_radius: Option<f32>,
    pub(crate) camera_solids: Vec<crate::passes::path::PathSolid>,
    pub(crate) camera_obstructions: crate::mesh_obstruction::Obstructions,
    pub(crate) camera_programs: Vec<crate::camera_program::Instance>,
    pub(crate) surface_dependencies: Vec<vork_slang::ProgramDependencies>,
    pub(crate) links: lights::links::Links,
    pub(crate) medium_base: u32,
    pub(crate) medium_edit: Option<medium::EditLayout>,
    pub(crate) medium_vacuum: Vec<medium::VacuumCertificate>,
    /// Environment program input words: the first program words after the records.
    pub(crate) environment_base: u32,
    pub(crate) has_media: bool,
    pub(crate) has_interior_media: bool,
    pub(crate) shadow_skip_solids: bool,
    pub(crate) mesh_source_lighting: bool,
    pub(crate) medium_certified_times: Option<[f32;2]>,
    pub(crate) emitter_profiles: std::collections::HashMap<usize,u32>,
    pub(crate) assets: Vec<Asset>,
    pub(crate) scene: Scene,
    pub(crate) render: vork_scene::Render,
    pub(crate) nodes: Vec<EvalNode>,
    pub(crate) targets: crate::targets::Plan,
    pub(crate) dynamic_objects: Vec<usize>,
    pub(crate) instance_poses: OnceLock<Option<crate::instance_poses::Plan>>,
    pub(crate) roots: Vec<MeshRoot>,
    pub(crate) transmission_nodes: std::sync::Arc<crate::frame::TransmissionNodes>,
    pub(crate) object_ids: std::sync::Arc<serde_json::Value>,
    pub(crate) camera: usize,
    pub(crate) light_plan: LightPlan,
    pub(crate) pane_suns: Vec<usize>,
    /// Material records read by the published sealed-light and sealed-glass proofs.
    pub(crate) sealed_materials: std::collections::BTreeSet<usize>,
    pub(crate) sealed_glass: Vec<crate::mesh_obstruction::SealedReceiver>,
    pub(crate) draws: Vec<Draw>,
    pub(crate) implicit_fields: Vec<ImplicitField>,
    /// Static acceleration structures when the scene chooses a ray technique.
    pub(crate) rays: Option<crate::rt::Rays>,
    /// Placement ranks indexed by regrouped object, empty for ordered opaque draws.
    pub(crate) opaque_ranks: Vec<u32>,
    pub(crate) draw_groups: Vec<std::ops::Range<usize>>,
    pub(crate) materials: Vec<Material>,
    pub(crate) surface_bucket_count: u32,
    pub(crate) authored_surface_bucket_count: u32,
    /// The scene material table: records, texture views and samplers.
    pub(crate) material_table: materials::MaterialTable,
    pub(crate) checked_shader_capacity: bool,
    pub(crate) objects: std::sync::Arc<Vec<Object>>,
    pub(crate) display_program: crate::display_program::Stage,
    /// Unique raster vertex and attribute buffer bytes; excludes indices and deformation workspace.
    pub geometry_vertex_bytes: u64,
    pub install_time: Duration,
    pub(crate) install_stages_ms: Vec<(&'static str, f64)>,
    pub pipeline_ms: f64,
    pub environment_install_ms: f64,
    pub material_bind_ms: f64,
    pub asset_decode_ms: f64,
    pub texture_upload_ms: f64,
    pub texture_cache_hits: usize,
}
fn imported_material_slots(
    doc: &gltf::Document,
    selected: &import::SelectedNodes,
    routing: &import::NodeMaterialSlots,
) -> std::collections::BTreeSet<Option<usize>> {
    selected.primitives(doc).map(|(node, p)| routing.slot(node, p.material().index())).collect()
}

/// A light whose emission reaches receivers through shadow rays. Environment lighting never does; an extracted sun is its own node.
fn shadowed_light(kind: &NodeKind) -> bool {
    matches!(kind, NodeKind::Light { shape, .. } if !matches!(shape, vork_scene::LightShape::Environment)) && kind.casts_shadows()
}

fn clean_meta_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

fn clean_meta_rgb(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(clean_meta_f32)
}

#[allow(clippy::too_many_arguments)]
fn light_groups_meta_for_request(
    light_groups: &[String],
    nodes: &[EvalNode],
    assets: &[Asset],
    animation: &animation::Plan,
    targets: &crate::targets::Plan,
    render: &vork_scene::Render,
    materials: &std::collections::BTreeMap<String, vork_scene::v2::Material>,
    roots: &[MeshRoot],
    blackbody: Option<&[[f32; 3]]>,
    request: &vork_time::Request,
) -> Result<serde_json::Value> {
    use std::collections::{BTreeMap, HashSet};

    let mut samples = animation.samples();
    let mut values = crate::values::sample_storage(nodes);
    let mut worlds: Vec<_> = nodes.iter().map(|node| node.world).collect();
    crate::values::sample_pose_inputs(
        nodes,
        assets,
        animation,
        targets,
        request.clone(),
        &mut samples,
        &mut values,
        &mut worlds,
    )?;
    animation.apply_render(&mut samples, render);
    let evaluated_render = samples.render.as_ref().unwrap_or(render);
    let sampled_nodes = crate::values::SampledNodes::new(nodes, &values);

    let mut groups: BTreeMap<String, Vec<serde_json::Value>> = BTreeMap::new();
    for name in light_groups {
        groups.entry(name.clone()).or_default();
    }
    let mut has_env_node = false;
    let mut world_medium_mat: Option<String> = None;
    for node_index in 0..nodes.len() {
        let eval = &sampled_nodes[node_index];
        if let NodeKind::Light { shape, color, temperature, energy, material, medium, lightgroup, size, size_y, .. } = &eval.node.kind {
            let group = lightgroup.as_deref().unwrap_or(vork_scene::v2::LIGHTGROUP_UNGROUPED).to_owned();
            let mut rgb = color.unwrap_or(shape.default_color(material.is_some()));
            if let Some(kelvin) = temperature
                && let Some(table) = blackbody
                && let Ok(tint) = crate::light_temperature::blackbody(table, *kelvin)
            {
                rgb = std::array::from_fn(|c| rgb[c] * tint[c]);
            }
            rgb = clean_meta_rgb(rgb);
            let e = clean_meta_f32(energy.unwrap_or(shape.default_energy()));
            let visible = !animation.absent(&samples, node_index)
                && buffers::node_visibility_mask(&sampled_nodes, node_index) != 0;
            let collapsed_area = match shape {
                vork_scene::LightShape::Rectangle | vork_scene::LightShape::Ellipse => {
                    let w = *size * worlds[node_index].x_axis.truncate().length();
                    let h = size_y.unwrap_or(*size) * worlds[node_index].y_axis.truncate().length();
                    w == 0. || h == 0.
                }
                _ => false,
            };
            let emission = if visible && !collapsed_area {
                clean_meta_rgb([rgb[0] * e, rgb[1] * e, rgb[2] * e])
            } else {
                [0.0, 0.0, 0.0]
            };
            if matches!(shape, vork_scene::LightShape::Environment) {
                has_env_node = true;
                if let Some(m) = medium {
                    world_medium_mat = Some(m.clone());
                }
                let mut entry = serde_json::json!({
                    "kind": "environment",
                    "node_index": node_index,
                    "color": rgb,
                    "energy": e,
                    "emission": emission,
                });
                if !visible { entry["visible"] = false.into(); }
                if !eval.node.name.is_empty() { entry["name"] = eval.node.name.clone().into(); }
                if let Some(m) = material { entry["material"] = m.clone().into(); }
                groups.entry(group).or_default().push(entry);
            } else {
                let shape_name = match shape {
                    vork_scene::LightShape::Sun => "sun",
                    vork_scene::LightShape::Point => "point",
                    vork_scene::LightShape::Spot => "spot",
                    vork_scene::LightShape::Rectangle => "rectangle",
                    vork_scene::LightShape::Ellipse => "ellipse",
                    vork_scene::LightShape::Environment => unreachable!(),
                };
                let mut entry = serde_json::json!({
                    "kind": "light",
                    "node_index": node_index,
                    "shape": shape_name,
                    "color": rgb,
                    "energy": e,
                    "emission": emission,
                });
                if !visible { entry["visible"] = false.into(); }
                if !eval.node.name.is_empty() { entry["name"] = eval.node.name.clone().into(); }
                groups.entry(group).or_default().push(entry);
            }
        }
    }
    if !has_env_node {
        if let vork_scene::v2::Background::Color(bg) = evaluated_render.background {
            groups
                .entry(vork_scene::v2::LIGHTGROUP_UNGROUPED.to_owned())
                .or_default()
                .push(serde_json::json!({
                    "kind": "background",
                    "emission": clean_meta_rgb(bg),
                }));
        }
    }
    // Map each scene material to the mesh/curve objects that reference it and collect any
    // phased instance time_offsets so animated emitting materials can detect per-instance phasing.
    let mut mat_objects: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    let mut node_mats: Vec<Vec<&str>> = vec![Vec::new(); nodes.len()];
    for (node_index, eval) in nodes.iter().enumerate() {
        let label = if eval.node.name.is_empty() {
            format!("node[{node_index}]")
        } else {
            eval.node.name.clone()
        };
        match &eval.node.kind {
            NodeKind::Mesh { materials, .. } => {
                for m in materials {
                    mat_objects.entry(m.as_str()).or_default().push(label.clone());
                    node_mats[node_index].push(m.as_str());
                }
            }
            NodeKind::Asset { materials, .. } => {
                for m in materials.values() {
                    mat_objects.entry(m.as_str()).or_default().push(label.clone());
                    node_mats[node_index].push(m.as_str());
                }
            }
            _ => {}
        }
    }
    let mut mat_has_nonzero_offset: HashSet<&str> = HashSet::new();
    for root in roots {
        if root.time_offset != 0. {
            for &m in &node_mats[root.node] {
                mat_has_nonzero_offset.insert(m);
            }
        }
    }
    let mut mat_offsets: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
    if !mat_has_nonzero_offset.is_empty() {
        for root in roots {
            for &m in &node_mats[root.node] {
                if mat_has_nonzero_offset.contains(m) {
                    let list = mat_offsets.entry(m).or_default();
                    let off = clean_meta_f32(root.time_offset);
                    if !list.iter().any(|&o| o.to_bits() == off.to_bits()) {
                        list.push(off);
                    }
                }
            }
        }
    }
    let mut offset_samples: BTreeMap<u32, animation::Samples> = BTreeMap::new();
    let eval_scalar = |s: &animation::Samples, mat_name: &str, input: &str, base: f32| -> f32 {
        match animation.evaluate_material_input(s, mat_name, input, animation::Sample::numeric(vec![base])) {
            animation::Sample::Numeric(v) if !v.is_empty() => clean_meta_f32(v[0]),
            _ => clean_meta_f32(base),
        }
    };
    let eval_vec3 = |s: &animation::Samples, mat_name: &str, input: &str, base: [f32; 3]| -> [f32; 3] {
        match animation.evaluate_material_input(s, mat_name, input, animation::Sample::numeric(base.to_vec())) {
            animation::Sample::Numeric(v) if v.len() >= 3 => clean_meta_rgb([v[0], v[1], v[2]]),
            _ => clean_meta_rgb(base),
        }
    };
    for (mat_name, mat) in materials {
        let is_world_medium = world_medium_mat.as_deref() == Some(mat_name.as_str());
        let objects = mat_objects.get(mat_name.as_str()).cloned().unwrap_or_default();
        if objects.is_empty() && !is_world_medium && mat.lightgroup.is_none() {
            continue;
        }
        let group = mat.lightgroup.as_deref().unwrap_or(vork_scene::v2::LIGHTGROUP_UNGROUPED).to_owned();
        if mat.program == "std/openpbr" {
            let lum_input = mat.inputs.get("emission_luminance");
            let col_input = mat.inputs.get("emission_color");
            let lum_base = match lum_input {
                Some(vork_scene::v2::Input::Number(v)) => Some(*v),
                None => Some(0.0),
                _ => None,
            };
            let col_base = match col_input {
                Some(vork_scene::v2::Input::Vector(v)) if v.len() >= 3 => Some([v[0], v[1], v[2]]),
                None => Some([1.0, 1.0, 1.0]),
                _ => None,
            };
            let lum_animated = animation.has_material_track(mat_name, "emission_luminance");
            let col_animated = animation.has_material_track(mat_name, "emission_color");
            let lum_eval = lum_base.map(|base| eval_scalar(&samples, mat_name, "emission_luminance", base));
            let is_emissive = lum_animated || lum_eval.map_or(true, |v| v > 0.0);
            if !is_emissive && mat.lightgroup.is_none() {
                continue;
            }
            let mut entry = serde_json::json!({
                "kind": "material",
                "material": mat_name,
                "objects": objects,
            });
            if let (Some(base_c), Some(base_l)) = (col_base, lum_base) {
                if (lum_animated || col_animated) && let Some(offsets) = mat_offsets.get(mat_name.as_str()) {
                    let mut first_pair: Option<([f32; 3], f32)> = None;
                    let mut uniform = true;
                    for &off in offsets {
                        let s = if off == 0.0 {
                            &samples
                        } else {
                            let bits = off.to_bits();
                            if !offset_samples.contains_key(&bits) {
                                let mut os = animation.samples();
                                animation.sample_all_at_offset(request, off, &mut os)?;
                                offset_samples.insert(bits, os);
                            }
                            &offset_samples[&bits]
                        };
                        let pair = (
                            eval_vec3(s, mat_name, "emission_color", base_c),
                            eval_scalar(s, mat_name, "emission_luminance", base_l),
                        );
                        if let Some(first) = first_pair {
                            if first != pair {
                                uniform = false;
                                break;
                            }
                        } else {
                            first_pair = Some(pair);
                        }
                    }
                    if uniform && let Some((c, l)) = first_pair {
                        entry["emission_color"] = serde_json::json!(c);
                        entry["emission_luminance"] = l.into();
                        entry["emission"] = serde_json::json!(clean_meta_rgb([c[0] * l, c[1] * l, c[2] * l]));
                    } else {
                        entry["emission"] = serde_json::json!("per_instance");
                    }
                } else {
                    let c = eval_vec3(&samples, mat_name, "emission_color", base_c);
                    let l = lum_eval.expect("evaluated luminance");
                    entry["emission_color"] = serde_json::json!(c);
                    entry["emission_luminance"] = l.into();
                    entry["emission"] = serde_json::json!(clean_meta_rgb([c[0] * l, c[1] * l, c[2] * l]));
                }
            } else {
                entry["emission"] = serde_json::json!("textured");
            }
            groups.entry(group).or_default().push(entry);
        } else if is_world_medium
            || mat.lightgroup.is_some()
            || mat.inputs.contains_key("emission")
            || mat.inputs.contains_key("emission_luminance")
            || animation.has_material_track(mat_name, "emission")
            || animation.has_material_track(mat_name, "emission_luminance")
        {
            let mut entry = serde_json::json!({
                "kind": if is_world_medium { "medium" } else { "material" },
                "material": mat_name,
            });
            if is_world_medium {
                entry["scope"] = serde_json::json!("world");
            } else {
                entry["objects"] = serde_json::json!(objects);
            }
            if let Some(vork_scene::v2::Input::Vector(v)) = mat.inputs.get("emission") && v.len() >= 3 {
                let base = [v[0], v[1], v[2]];
                if animation.has_material_track(mat_name, "emission")
                    && let Some(offsets) = mat_offsets.get(mat_name.as_str())
                {
                    let mut first_rgb: Option<[f32; 3]> = None;
                    let mut uniform = true;
                    for &off in offsets {
                        let s = if off == 0.0 {
                            &samples
                        } else {
                            let bits = off.to_bits();
                            if !offset_samples.contains_key(&bits) {
                                let mut os = animation.samples();
                                animation.sample_all_at_offset(request, off, &mut os)?;
                                offset_samples.insert(bits, os);
                            }
                            &offset_samples[&bits]
                        };
                        let rgb = eval_vec3(s, mat_name, "emission", base);
                        if let Some(first) = first_rgb {
                            if first != rgb {
                                uniform = false;
                                break;
                            }
                        } else {
                            first_rgb = Some(rgb);
                        }
                    }
                    if uniform && let Some(rgb) = first_rgb {
                        entry["emission"] = serde_json::json!(rgb);
                    } else {
                        entry["emission"] = serde_json::json!("per_instance");
                    }
                } else {
                    entry["emission"] = serde_json::json!(eval_vec3(&samples, mat_name, "emission", base));
                }
            } else {
                entry["emission"] = serde_json::json!("program");
            }
            groups.entry(group).or_default().push(entry);
        }
    }
    Ok(serde_json::to_value(groups).unwrap_or_else(|_| serde_json::json!({})))
}

/// Summarize per-frame `light_groups` metadata into the clip-level `meta.json` `light_groups`
/// map, returning `(summary, varies)`.
///
/// For stills and sequences where every member's evaluated emission is constant across all
/// rendered frames, `varies` is `false` and `summary` holds the exact evaluated entries.
/// When any member changes across the rendered frames of a sequence, `varies` is `true`,
/// constant members keep their evaluated fields in `summary`, and time-varying members are
/// marked `"emission": "animated"` at clip scope (with full per-frame values recorded on
/// each `frames[]` entry).
pub(crate) fn summarize_light_groups_meta(frames: &[serde_json::Value]) -> (serde_json::Value, bool) {
    let Some(first) = frames.first() else {
        return (serde_json::json!({}), false);
    };
    if frames.len() == 1 || frames[1..].iter().all(|frame| frame == first) {
        return (first.clone(), false);
    }
    let Some(first_groups) = first.as_object() else {
        return (first.clone(), true);
    };
    let mut summary = serde_json::Map::new();
    for (group_name, members_val) in first_groups {
        let Some(members) = members_val.as_array() else {
            summary.insert(group_name.clone(), members_val.clone());
            continue;
        };
        let mut summarized_members = Vec::with_capacity(members.len());
        for (idx, first_member) in members.iter().enumerate() {
            let constant = frames[1..].iter().all(|frame| {
                frame
                    .get(group_name)
                    .and_then(|g| g.as_array())
                    .and_then(|arr| arr.get(idx))
                    .is_some_and(|m| m == first_member)
            });
            if constant {
                summarized_members.push(first_member.clone());
            } else if let Some(obj) = first_member.as_object() {
                let mut animated = obj.clone();
                for key in ["color", "energy", "emission_color", "emission_luminance", "visible"] {
                    animated.remove(key);
                }
                animated.insert("emission".to_owned(), serde_json::Value::String("animated".to_owned()));
                summarized_members.push(serde_json::Value::Object(animated));
            } else {
                summarized_members.push(first_member.clone());
            }
        }
        summary.insert(group_name.clone(), serde_json::Value::Array(summarized_members));
    }
    (serde_json::Value::Object(summary), true)
}

/// Geometry-dependent admission must agree at install and before a retained write.
/// The per-frame reduction only runs if installation allocated the photon stage.
fn photon_eligible<'a>(
    modes: &crate::photon_bounds::CasterModes,
    draws: impl Iterator<Item = &'a Draw> + Clone,
    materials: &[Material],
    roots: &[MeshRoot],
    nodes: &[EvalNode],
    animation: &animation::Plan,
    targets: &crate::targets::Plan,
    compute: Option<&compute::Compute>,
    light_plan: &LightPlan,
    links: &lights::links::Links,
    model: impl Fn(usize) -> Mat4,
) -> bool {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    let mut dynamic_caster = false;
    for (i, draw) in draws.clone().enumerate() {
        let mat = &materials[draw.material];
        let is_caster = modes.includes(mat);
        if !is_caster || draw.instances.is_empty() { continue; }
        if draw.evaluated() || compute.is_some_and(|c| c.computed_draw(i)) {
            dynamic_caster = true;
            continue;
        }
        let local_bounds = if draw.procedural_points.is_some() { draw.generated_bounds } else { draw.bounds };
        for object in draw.instances.clone() {
            let root = &roots[object as usize];
            if !crate::passes::path::position_at_rest(root.frame(), nodes, animation, targets) {
                dynamic_caster = true;
                continue;
            }
            let (a, b) = crate::shadow_envelope::transformed(model(object as usize), local_bounds);
            if !a.is_finite() || !b.is_finite() {
                continue;
            }
            lo = lo.min(a);
            hi = hi.max(b);
        }
    }
    let has_receiver = draws.clone().any(|draw| {
        !draw.instances.is_empty() && materials[draw.material].photon_receiver
    });
    let static_aperture = (!dynamic_caster).then(|| {
        let center = (lo + hi) * 0.5;
        let radius = (hi - lo).length() * 0.5;
        (center.is_finite() && radius.is_finite() && radius > 0.)
            .then_some([center.x, center.y, center.z, radius])
    }).flatten();
    if has_receiver && (dynamic_caster || static_aperture.is_some()) {
        let possible_visibility = animation.possible_visibility_masks(nodes);
        let has_small_lamp = light_plan.nodes.iter().copied().any(|id| {
            crate::lights::photon_lamp(
                &nodes[id], id, possible_visibility[id], links,
                nodes[id].world, static_aperture, true,
            )
        });
        if has_small_lamp { return true; }
        let mut instances = draws.enumerate()
            .flat_map(|(i, d)| d.instances.clone().map(move |row| (i, d, row)));
        return instances.any(|(index, draw, object)| {
            if !materials[draw.material].constant_emission
                || !crate::emitters::supports(draw, &materials[draw.material], false)
            {
                return false;
            }
            let Some([cx, cy, cz, radius]) = static_aperture else { return true; };
            if draw.evaluated() || compute.is_some_and(|c| c.computed_draw(index))
                || !crate::passes::path::position_at_rest(roots[object as usize].frame(), nodes, animation, targets)
            {
                return true;
            }
            let local_bounds = if draw.procedural_points.is_some() { draw.generated_bounds } else { draw.bounds };
            let (a, b) = crate::shadow_envelope::transformed(model(object as usize), local_bounds);
            let ec = (a + b) * 0.5;
            let er = (b - a).length() * 0.5;
            if !ec.is_finite() || !er.is_finite() || er <= 0. { return false; }
            let d = ((ec - Vec3::new(cx, cy, cz)).length() - radius).max(er);
            (std::f32::consts::PI * er * er) / (d * d) <= 0.25
        });
    }
    false
}

impl InstalledScene {
    pub(crate) fn preserves_photon_geometry(&self, replacement: Option<(usize, &Draw)>, model: impl Fn(usize) -> Mat4) -> bool {
        let Some(previous) = self.photon_geometry else { return true; };
        let draws = self.draws.iter().enumerate().map(|(i, draw)| match replacement {
            Some((index, edited)) if i == index => edited,
            _ => draw,
        });
        previous == photon_eligible(
            &crate::photon_bounds::CasterModes::new(&self.render), draws, &self.materials,
            &self.roots, &self.nodes, &self.animation, &self.targets, self.compute.as_ref(),
            &self.light_plan, &self.links, model,
        )
    }

    /// Group membership and render-time emission evaluated at `request` for `meta.json`'s
    /// `light_groups` entry.
    pub(crate) fn light_groups_meta_at_request(&self, request: &vork_time::Request) -> Result<serde_json::Value> {
        light_groups_meta_for_request(
            &self.light_groups,
            &self.nodes,
            &self.assets,
            &self.animation,
            &self.targets,
            &self.render,
            &self.scene.materials,
            &self.roots,
            self.light_plan.blackbody.as_deref(),
            request,
        )
    }

    /// Cryptomatte 1.2.0 installation metadata for `meta.json`.
    pub(crate) fn cryptomatte_meta(&self) -> serde_json::Value {
        let types: Vec<serde_json::Value> = self.cryptomatte.manifests.iter().map(|m| {
            serde_json::json!({
                "channel": m.kind.channel_name(),
                "name": m.kind.type_name(),
                "key": m.key,
                "hash": "MurmurHash3_32",
                "conversion": "uint32_to_float32",
                "manifest_entries": m.entries.len(),
            })
        }).collect();
        let mut obj = serde_json::json!({
            "spec": "1.2.0",
            "levels": self.cryptomatte.levels,
            "layers_per_type": self.cryptomatte.levels / 2,
            "types": types,
        });
        if self.has_media {
            obj["media_limitation"] = "geometric surface visibility only; medium scattering does not become a surface ID or attenuate surface mattes in v1".into();
        }
        obj
    }

    /// Descriptors in each live staged path's interior row: the initial row,
    /// widened by collection after a path filled it, never past the bound.
    pub(crate) fn staged_interior_row(&self) -> u32 {
        self.path_interior_row.max(self.reservations.path_interior_row).min(self.path_interior_bound)
    }
    pub(crate) fn camera_lighting_facts(&self, camera: &crate::passes::decoupled::Install) -> crate::passes::decoupled::LightingFacts<'_> {
        crate::passes::decoupled::LightingFacts {
            scene: &self.scene, plan: &self.plan, cameras: &self.camera_programs, nodes: &self.nodes,
            lights: &self.light_plan, has_catchers: self.has_catchers, has_media: self.has_media,
            spectral: self.spectral, probe_lit: camera.probe_lit(), evaluation_words: camera.evaluation_words, materials: camera.materials, emission_only: self.camera_emission_only,
            mesh_source_lighting: self.mesh_source_lighting,
        }
    }

    fn check_visibility_budget(&self, renderer: &Renderer, render: &vork_scene::Render, samples: u32) -> Result<()> {
        use crate::{graph::Pass, passes::decoupled};
        let Some(camera) = &self.decoupled else { return Ok(()); };
        let graph = crate::graph::Graph::for_view(&self.plan, self.readback.any(), self.main_outputs, &render.settings)?;
        if graph.runs(Pass::Visibility) || (self.pipelines.field_controls && graph.runs(Pass::Forward)) {
            let limits = decoupled::camera_limits(renderer.device.limits());
            let shape = camera.view_shape(&self.plan, self.reservations.visibility_pool);
            let (exposure, _) = crate::plan::sampling_counts(render, true);
            decoupled::admit_camera(renderer.planning_memory(renderer.camera_memory), self.camera_lighting_facts(camera), render, &graph, exposure, samples, None, shape, &limits)?;
        }
        Ok(())
    }

    pub(crate) fn uses_device_path_pool(&self) -> bool {
        !self.nested_world && self.path.is_some()
    }

    /// The frame's passes and the scene's programs, to name a GPU failure. A
    /// lost device reports only the failed submission, which holds the whole frame.
    pub(crate) fn gpu_work(&self) -> String {
        let passes: Vec<_> = self.graph.passes().iter().map(|p| format!("{p:?}")).collect();
        let mut work = format!("passes {}", passes.join(", "));
        if !self.scene.programs.is_empty() {
            work += &format!("; scene programs {}", self.scene.programs.keys().cloned().collect::<Vec<_>>().join(", "));
        }
        work
    }
    pub(crate) fn retain_shadows(&self) -> Result<std::sync::Arc<crate::shadows::Persistent>> {
        self.shadows.get_or_try_init(|| {
            Ok((crate::shadows::Persistent::new(self)?, 0))
        })
    }
    pub(crate) fn shadows(&self) -> std::sync::Arc<crate::shadows::Persistent> {
        self.shadows.get().expect("installed shadows")
    }
    pub(crate) fn new(
        compiler_scope: vork_slang::CompilerScope,
        r: &Renderer,
        scene: Scene,
        base: &Path,
        outputs: compositor::OutputPlan,
        effects: EffectPlan,
        background_pipelines: bool,
        automatic_probes: bool,
        stages: &std::collections::BTreeMap<String, programs::Stages>,
        spectral: Option<bool>,
        transport: &TransportFacts,
        options: &InstallOptions,
        opened: &crate::footage::Opened,
        timing: &mut crate::timing::InstallStages,
    ) -> Result<Box<Self>> {
        std::thread::scope(|scope| Self::new_scoped(compiler_scope, r, scene, base, outputs, effects, background_pipelines, automatic_probes, stages, spectral, transport, options, opened, timing, scope))
    }

    fn new_scoped<'scope>(
        compiler_scope: vork_slang::CompilerScope,
        r: &'scope Renderer,
        scene: Scene,
        base: &Path,
        outputs: compositor::OutputPlan,
        mut effects: EffectPlan,
        _background_pipelines: bool,
        automatic_probes: bool,
        stages: &std::collections::BTreeMap<String, programs::Stages>,
        spectral: Option<bool>,
        transport: &TransportFacts,
        options: &InstallOptions,
        opened: &crate::footage::Opened,
        timing: &mut crate::timing::InstallStages,
        scope: &'scope std::thread::Scope<'scope, '_>,
    ) -> Result<Box<Self>> {
        timing.begin("discover programs and prepare geometry inputs");
        let InstallOptions { readback, ref variants, reservations, .. } = *options;
        let geometry_stages: Vec<_> = scene.geometry_stages.iter().copied()
            .map(crate::geometry_chain::Kind::from_scene).collect();
        for (index,kind) in geometry_stages.iter().enumerate() {
            ensure!(!geometry_stages[..index].contains(kind),"geometry stages[{index}] repeats {kind:?}; remove the duplicate built-in stage");
        }
        let compositor::OutputPlan { programs: compositor, output_dependencies, allocation_dependencies, image_order: planned_image_order } = outputs;
        // Subtree roots select what a view draws. An install that reads only
        // simulation outputs (take publication, ask) draws no view.
        if !options.simulation_outputs_only {
            crate::render_images::require_supported_capture_roots(&scene, &planned_image_order)?;
        }
        effects.outputs = Some(allocation_dependencies);
        // A kept view can enable denoising on a later frame. Install the guide
        // capability once; the per-view graph selects the requested post pass.
        effects.denoise |= options.request_denoise;
        effects.denoise &= allocation_dependencies.beauty;
        if !allocation_dependencies.beauty && !allocation_dependencies.catcher && !allocation_dependencies.light_groups && !allocation_dependencies.noisy_image && !allocation_dependencies.crypto && !allocation_dependencies.path_passes() {
            effects.indirect=false; effects.ray_indirect=false; effects.reflections=false;
            effects.probes=false; effects.fibre=false; effects.subsurface=false; effects.denoise=false;
        }
        if allocation_dependencies.path_passes() || allocation_dependencies.vector {
            ensure!(
                scene.render.settings.integrator.is_path(),
                "path lighting, surface passes other than material_index, Vector, variance, and guide passes require std/path in this build; choose --profile std/path or remove them"
            );
        }
        if allocation_dependencies.lighting_layers {
            ensure!(
                !crate::catcher::has_catchers(&scene),
                "lighting layer passes are not supported in shots with shadow catchers in v1; remove shadow catchers or lighting layer channels"
            );
            let has_holdouts = {
                let mut stack: Vec<&vork_scene::v2::Node> = scene.nodes.iter().collect();
                let mut found = false;
                while let Some(node) = stack.pop() {
                    if node.is_holdout { found = true; break; }
                    stack.extend(&node.children);
                }
                found
            };
            ensure!(
                !has_holdouts,
                "lighting layer passes are not supported in shots with holdouts in v1; remove holdouts or lighting layer channels"
            );
        }
        let input = &scene;
        let active_cryptomatte: Vec<crate::CryptoType> = {
            let mut set = std::collections::BTreeSet::new();
            for &kind in &options.cryptomatte {
                set.insert(kind);
            }
            set.into_iter().collect()
        };
        if !active_cryptomatte.is_empty() {
            ensure!(
                input.render.settings.integrator.is_path(),
                "cryptomatte channels require std/path in this build; choose --profile std/path or remove them"
            );
        }
        let main_light_group_names: Vec<String> = {
            let mut set = std::collections::BTreeSet::new();
            if readback.light_groups {
                for group in &options.light_groups {
                    set.insert(group.clone());
                }
            }
            if output_dependencies.color {
                for group in compositor::light_group_reads(&compositor, input.compositor()) {
                    set.insert(group);
                }
            }
            set.into_iter().collect()
        };
        let image_light_group_names: Vec<Vec<String>> = planned_image_order
            .iter()
            .map(|name| {
                compositor::light_group_reads(&compositor, input.images[name].compositor())
                    .into_iter()
                    .collect()
            })
            .collect();
        let active_light_groups: Vec<String> = {
            let mut set = std::collections::BTreeSet::new();
            set.extend(main_light_group_names.iter().cloned());
            for groups in &image_light_group_names {
                set.extend(groups.iter().cloned());
            }
            set.into_iter().collect()
        };
        if !active_light_groups.is_empty() {
            ensure!(
                input.render.settings.integrator.is_path(),
                "light groups require std/path; the selected profile cannot attribute light to sources yet"
            );
            ensure!(
                !crate::catcher::has_catchers(input),
                "light groups are not supported in shots with shadow catchers in v1; remove shadow catchers or lightgroup channels"
            );
            let has_holdouts = {
                let mut stack: Vec<&vork_scene::v2::Node> = input.nodes.iter().collect();
                let mut found = false;
                while let Some(node) = stack.pop() {
                    if node.is_holdout { found = true; break; }
                    stack.extend(&node.children);
                }
                found
            };
            ensure!(
                !has_holdouts,
                "light groups are not supported in shots with holdouts in v1; remove holdouts or lightgroup channels"
            );
            ensure!(
                active_light_groups.len() <= 1022,
                "at most 1022 active light groups are supported per render"
            );
        }
        if !input.render.aovs.is_empty() {
            if output_dependencies.beauty || output_dependencies.aovs || output_dependencies.catcher {
                crate::aov::check_storage(&r.device.limits(), &input.render)?;
            }
            for name in &planned_image_order {
                let render=input.images[name].resolved_render(&input.render).expect("a rendered image");
                let (d,_)=compositor::dependencies(&compositor,&render.compositor);
                if d.beauty || d.aovs || d.catcher {
                    crate::aov::check_storage(&r.device.limits(), &render)?;
                }
            }
        }
        let mut render = scene.main_render();
        let scene_inputs=options.simulation_outputs_only || allocation_dependencies.beauty || allocation_dependencies.coverage || allocation_dependencies.controls()
            || allocation_dependencies.aovs || allocation_dependencies.catcher || allocation_dependencies.light_groups || allocation_dependencies.noisy_image || allocation_dependencies.crypto || allocation_dependencies.path_passes();
        if !scene_inputs {effects.implicit=false;}
        // Display preparation and environment installation are independent.
        // In particular, cold BRDF qualification must not hold up host shader
        // preparation while it waits for its bounded GPU probes. Scope both
        // jobs so every error path joins before scene/device resources go away.
        let revision_files = vork_slang::RevisionFiles::current();
        let compiler_inputs = programs::session_inputs::current();
        let warnings = crate::warnings::Collector::current();
        let (display_program, mut environment, environment_install_ms) = std::thread::scope(|scope| -> Result<_> {
            let batch = vork_slang::CompilerBatch::current();
            let environment = scope.spawn(|| {
                let _compiler = batch.enter();
                let _revision = revision_files.enter();
                let _inputs = programs::session_inputs::enter(compiler_inputs.clone());
                let _warning_scope = warnings.as_ref().map(|collector| collector.enter());
                crate::warnings::Notices::defer(|| -> Result<_> {
                    let start = Instant::now();
                    let environment = if scene_inputs {environment::Environment::new_in(
                        r, environment_node::Settings::from_scene(&scene)?, &scene, base, opened, effects,
                    )?} else {environment::Environment::unused(r)};
                    Ok((environment, start.elapsed().as_secs_f64() * 1000.))
                })
            });
            let display = crate::display_program::prepare(r, &scene, base, options.display, opened, options.view_picture)
                .and_then(|program| program.install(r));
            let (environment, notices) = environment.join().map_err(|_| anyhow::anyhow!("environment installation worker panicked"))?;
            // Publish after display preparation, in either worker completion order.
            notices.replay();
            let (environment, elapsed) = environment?;
            Ok((display?, environment, elapsed))
        })?;
        // Preorder: an authored node's index is its position in the scene tree walk.
        let mut nodes = Vec::new();
        fn flatten(input: &[Node], parent: Option<usize>, nodes: &mut Vec<EvalNode>) {
            for n in input {
                let id = nodes.len();
                let dynamic = parent.is_some_and(|p| nodes[p].dynamic);
                let world =
                    parent.map_or(Mat4::IDENTITY, |p| nodes[p].world) * n.transform.matrix();
                let mut node = n.without_children();
                if let NodeKind::Light {
                    shape, energy: intensity, ..
                } = &mut node.kind
                {
                    intensity.get_or_insert(shape.default_energy());
                }
                nodes.push(EvalNode { camera: None,
                    node,
                    parent,
                    world,
                    dynamic,
                    embedded: None,
                });
                flatten(&n.children, Some(id), nodes);
            }
        }
        flatten(&scene.nodes, None, &mut nodes);
        let session_view = scene.nodes.last().filter(|node| node.is_session_view()).map(|_| nodes.len() - 1);
        let propagation=crate::propagation::prepare(r,input,base)?;
        let buffer_data = buffers::SceneBuffers::decode_admitted(input, base, &options.admitted)?;
        let mut animation = animation::Plan::compile_in(input, base, Some(&buffer_data.data), opened)?;
        if options.suppress_camera_cuts { animation.suppress_camera_cuts(); }
        let curve_projection = crate::curves::projection_geometry(input,&nodes,&buffer_data)?;
        let mut camera_views=crate::camera_program::views(input,&nodes,&animation,&options.initial_time,&planned_image_order);
        if options.previous_resources.is_some() && render.settings.integrator.probe_volume().is_none()
            && planned_image_order.is_empty() && curve_projection.is_empty() && !animation.plays_camera_cuts() {
            crate::camera_program::retain_stock_views(r, input, &mut camera_views, &nodes, &render)?;
        }
        if session_view.is_some() && planned_image_order.is_empty()
            && curve_projection.is_empty() && !animation.plays_camera_cuts()
        {
            camera_views.entry(vork_scene::v2::Node::SESSION_VIEW_NAME.into())
                .or_insert_with(|| vec![render.camera_film()]);
        }
        let mut camera_programs=crate::camera_program::install(r,input,&mut nodes,base,&camera_views)?;
        let spectral_materials = if spectral == Some(false) { Vec::new() } else {
            crate::camera_program::spectral_requirements(r,input,base,stages,&transport.bound_materials)?
        };
        let spectral = spectral.unwrap_or(!spectral_materials.is_empty());
        let dispersion_only = spectral && !spectral_materials.is_empty() && spectral_materials.iter().all(|(_,requirement)|
            *requirement == vork_slang::SpectralRequirement::DispersiveInterface);
        let camera_native=(spectral || !camera_programs.is_empty()).then(||std::sync::Arc::new(crate::camera_program::native(&mut camera_programs)));
        environment.node = environment.settings.source;
        let mut links = lights::links::Links::new(&nodes)?;
        if render.settings.integrator.probe_volume().is_some() {
            ensure!(environment.node.is_none_or(|world| links.illuminates(world).all),
                "retained indirect lighting cannot represent environment illuminates receiver links: the aggregate field mixes World and local sources; omit illuminates or render with path transport");
        }
        animation::seed_morph_weights(input, &mut nodes);
        let mut node_names: std::collections::HashMap<String, usize> = nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| !node.node.name.is_empty())
            .map(|(index, node)| (node.node.name.clone(), index))
            .collect();
        let curve_sides = crate::curves::installed_sides(input, &nodes, &curve_projection, &animation, &camera_views)?;
        let omitted_point_nodes = if !input.render.settings.integrator.is_path() {
            buffers::admit_points_collect(input, &buffer_data, &curve_sides, input.render.settings.approximate_path_looks)?
        } else {
            std::collections::HashMap::new()
        };
        let target_names: std::collections::HashSet<String> = nodes.iter().flat_map(|n| {
            let aim = match &n.node.target { Some(vork_scene::AimTarget::Node(name)) => Some(name), _ => None };
            let focus = match &n.node.kind { NodeKind::Camera {focus_object, ..} => focus_object.as_ref(), _ => None };
            aim.into_iter().chain(focus).cloned()
        }).collect();
        let target_names = target_names.iter().map(String::as_str).collect();
        let mut embedded = Vec::new();
        let mut imported_camera_materials=vork_scene::v2::Table::new();
        let pipeline_start = Instant::now();
        let mut decoded = std::collections::HashMap::new();
        let mut image_decoders = materials::ImageDecoders::default();
        // Imported glTF keeps its factors and texture taps in the shared material table.
        let image_order = planned_image_order.clone();
        let image_slots = image_order.iter().enumerate().map(|(slot,name)|(name.clone(),slot)).collect();
        let mut textures = TextureInstaller::new(r, &image_slots);
        if let Some(previous) = options.previous_resources.as_ref().filter(|p| p.device.as_ref() == Some(&r.device)) {
            textures.previous_views = Some(previous.views.clone());
        }
        textures.opened = opened.clone();
        textures.canvases = options.canvases.clone();
        textures.fps = render.fps;
        let mut imported_materials=std::collections::BTreeMap::new();
        let mut imported_glass_names = std::collections::BTreeMap::new();
        let mut asset_bindings = std::collections::HashMap::new();
        // Only USD lowering depends on the admitted solver bindings. Group
        // image selection, material discovery and draw upload by the document
        // that a placement will actually use.
        let asset_keys: Vec<_> = nodes.iter().enumerate().map(|(id, node)| {
            let NodeKind::Asset { file, .. } = &node.node.kind else { return None; };
            if crate::splats::is_file(file) { return None; }
            let bound = crate::import::usd::is_file(file.as_ref())
                && options.admitted.simulated_visuals.contains_key(&node.node.name);
            Some((file.clone(), bound.then_some(id)))
        }).collect();
        let embedded_clips: std::collections::HashSet<_> = nodes.iter().zip(&asset_keys)
            .filter_map(|(node, key)| {
                let key = key.as_ref()?;
                animation.clips_for_asset(&node.node.name).any(|(_, clip)| clip.file.is_none()).then_some(key)
            }).collect();
        let mut decoded_assets = std::collections::HashMap::new();
        for (node_id, node) in nodes.iter().enumerate() {
            let NodeKind::Asset {file,..}=&node.node.kind else {continue;};
            let Some(asset_key) = &asset_keys[node_id] else { continue; };
            if !decoded_assets.contains_key(asset_key) {
                let path = base.join(file);
                let mut selection = None;
                let simulated_visuals = options.admitted.simulated_visuals.get(&node.node.name);
                let (doc,buffers,images)=materials::load_cached_selected(&path,&r.disk_cache,&mut image_decoders,r.device.limits().max_texture_dimension_2d, Some(&opened.files), embedded_clips.contains(asset_key), simulated_visuals, |doc| {
                    if !render.settings.object_grey || crate::import::fbx::is_file(path.as_ref()) { return Ok(None); }
                    let selected = selection.insert(import::SelectedNodes::new(doc)?);
                    let mut images = std::collections::BTreeSet::new();
                    // A binding-specific document can serve only its own placement.
                    let placements = asset_key.1.map_or(0..nodes.len(), |id| id..id + 1);
                    for id in placements {
                        if asset_keys[id].as_ref() != Some(asset_key) { continue; }
                        let bindings = MaterialBindings::compile(input, &nodes[id].node, Some(doc), stages)?;
                        let reachable = imported_material_slots(doc, selected, &bindings.source.node_slots);
                        for material in doc.materials().filter(|m| reachable.contains(&m.index()) && bindings.source.select(m.index()).is_none()) {
                            if material.alpha_mode() == gltf::material::AlphaMode::Opaque {
                                continue;
                            }
                            if crate::import::usd::is_file(&path) {
                                if let Some(input) = crate::import::usd::texture_inputs(&material)?.geometry_opacity {
                                    let texture = doc.textures().nth(input.texture).context("missing USD opacity texture")?;
                                    images.insert(texture.source().index());
                                }
                            } else if let Some(texture) = material.pbr_metallic_roughness().base_color_texture() {
                                images.insert(texture.texture().source().index());
                            }
                        }
                    }
                    Ok(Some(images))
                })
                    .map_err(|error| crate::source_error(error,
                        || vork_scene::v2::diagnostics::file_reference(&format!("asset node {:?}.file", node.node.name), file, &path),
                        |error| error))?;
                let selected = match selection {
                    Some(selected) => selected,
                    None => import::SelectedNodes::new(&doc)?,
                };
                let loaded = std::rc::Rc::new(((Some(doc), buffers, images), None));
                decoded_assets.insert(asset_key, (loaded, selected));
            }
            let (loaded, selected) = &decoded_assets[asset_key];
            let ((doc,buffers,images),_)=&**loaded;
            let doc=doc.as_deref().unwrap();
            if !scene_inputs {continue;}
            let bindings=MaterialBindings::compile(input,&node.node,Some(doc), stages)?;
            let reachable=imported_material_slots(doc, selected, &bindings.source.node_slots);
            for source in std::iter::once(None).chain(doc.materials().map(Some)) {
                let slot=source.as_ref().and_then(|m|m.index());
                let key=(file.clone(),slot);
                if !reachable.contains(&slot) || bindings.source.select(slot).is_some() || imported_materials.contains_key(&key) {continue;}
                let path = base.join(file);
                let fbx = crate::import::fbx::is_file(&path).then_some((path.as_path(), buffers.as_slice()));
                let (material, solid_transmission) = materials::install_gltf_surface(&mut textures, doc, source.as_ref(), images, render.settings.object_grey, fbx, crate::import::usd::is_file(&path))?;
                if solid_transmission {
                    let name = source.as_ref().and_then(|m| m.name()).map(str::to_owned)
                        .unwrap_or_else(|| slot.map_or_else(|| "default".to_owned(), |slot| format!("#{slot}")));
                    imported_glass_names.insert(key.clone(), name);
                }
                imported_materials.insert(key,material);
            }
            asset_bindings.insert(node_id, bindings);
        }
        for (node, key) in nodes.iter_mut().zip(&asset_keys) {
            let (NodeKind::Asset {file,nodes: overrides,..}, Some(key)) = (&mut node.node.kind, key) else {continue};
            if overrides.is_empty() {continue;}
            let ((doc,..),..) = &*decoded_assets[key].0;
            let doc=doc.as_ref().context("missing asset document")?;
            crate::import::identity::bind_node_overrides(doc, crate::import::fbx::is_file(file.as_ref()), overrides)?;
        }
        let mut program_material_names = std::collections::BTreeSet::new();
        for node in nodes.iter().filter(|_|scene_inputs) {
            match &node.node.kind {
                NodeKind::Mesh { materials, .. } => program_material_names.extend(materials.iter()),
                NodeKind::Asset { materials, nodes, .. } => {
                    program_material_names.extend(vork_scene::AssetNodeOverrides::material_names(materials, nodes))
                }
                _ => {}
            }
        }
        let native_program_materials = program_material_names
            .iter()
            .filter(|name| stages[name.as_str()].surface)
            .map(|name| Ok(programs::instance(input, name)?.map(|p| (name.as_str(), p))))
            .filter_map(Result::transpose)
            .collect::<Result<Vec<_>>>()?;
        let mut attribute_names = if scene_inputs {crate::attributes::names(input)?} else {Vec::new()};
        // Imported texture bindings can pack a higher source UV set into channel zero.
        // Retain source set zero through the existing named vertex-attribute stream.
        let primary_uv_slot = (readback.path_passes.uv && imported_materials.values().any(|m| m.uv_sources[0] != 0))
            .then(|| {
                attribute_names.iter().position(|name| name == "TEXCOORD_0").unwrap_or_else(|| {
                    attribute_names.push("TEXCOORD_0".into());
                    attribute_names.len() - 1
                })
            });
        let attributes=attribute_names.len() as u32;
        ensure!(attributes <= u32::from(u8::MAX),
            crate::gpu_memory::device_limit("material attribute table", format_args!("{attributes} named attributes"), format_args!("maximum {} named attributes per scene", u8::MAX), "reduce named material attributes"));
        let required_locations=vork_slang::registry::VISIBILITY_LENS_LOCATION+1+attributes.saturating_sub(8);
        let limits=r.device.limits();
        // Raster passes bind custom attributes as vertex inputs and inter-stage
        // varyings; path transport reads them from storage buffers and is only
        // bounded by the 8-bit attribute slot index above.
        let raster_attributes=(!render.settings.integrator.is_path() || options.raster_only)
            && nodes.iter().any(|node|matches!(&node.node.kind,NodeKind::Mesh {..})
                || matches!(&node.node.kind,NodeKind::Asset {file,..} if !crate::splats::is_file(file)));
        // The most named attributes both checks below admit on this device; up
        // to eight take no inter-stage check. Refusals state it (vork help limits).
        let fit=(limits.max_vertex_attributes+8).saturating_sub(vork_slang::registry::VISIBILITY_LENS_LOCATION+1)
            .min(limits.max_inter_stage_shader_variables.saturating_sub(14).max(8));
        ensure!(!raster_attributes || required_locations <= limits.max_vertex_attributes,
            crate::gpu_memory::device_limit("material attribute vertex layout", format_args!("{required_locations} locations ({attributes} named attributes)"), format_args!("max_vertex_attributes={}; this device fits {fit} named attributes on meshes",limits.max_vertex_attributes), "reduce named material attributes"));

        if attributes>8 && raster_attributes {
            let varying_locations=14+attributes;
            ensure!(varying_locations<=limits.max_inter_stage_shader_variables,
                crate::gpu_memory::device_limit("material attribute pipeline", format_args!("{varying_locations} inter-stage locations ({attributes} named attributes)"), format_args!("max_inter_stage_shader_variables={}; this device fits {fit} named attributes on meshes",limits.max_inter_stage_shader_variables), "reduce named material attributes"));
        }
        timing.begin("compile programs and prove bound effects");
        let programs = programs::install(
            r, input, native_program_materials.iter().map(|(name, p)| (*name, p)), base,
            allocation_dependencies.aovs,
        )?;
        timing.begin("plan shader and materials");
        let computed_attribute_sources: std::collections::HashSet<_> = input.compute_materials()
            .flat_map(|(_, m, _)| m.buffer_inputs().map(|(_, b)| b))
            .chain(input.take_destinations()).collect();
        let animated_inputs = materials::animated_inputs(input)?;
        let clay_glass: std::collections::HashSet<_> = if render.settings.object_grey {
            input.materials.iter().filter_map(|(name, material)| {
                let animated = animated_inputs.get(name).is_some_and(|inputs| inputs.contains("transmission_weight"));
                materials::authored_solid_transmission(material, animated).then_some(name.as_str())
            }).collect()
        } else { Default::default() };
        // One installed capability summary drives both graph reservation and
        // material validity. Program outputs need no sentinel input names.
        let mut transmission_materials=std::collections::BTreeSet::new();
        let mut only_lit = imported_materials.is_empty() && nodes.iter().all(|node| match &node.node.kind {
            NodeKind::Mesh {geometry, materials, ..} => native_material_slots(&input.geometry[geometry]).into_iter().all(|slot| slot < materials.len()),
            NodeKind::Asset {file, ..} => !crate::splats::is_file(file),
            _ => true,
        });
        let mut spatial_subsurface = false;
        let mut reflecting_lit_materials = Vec::new();
        let splat_materials:std::collections::HashSet<_>=nodes.iter().filter_map(|node|match &node.node.kind {
            NodeKind::Asset {file,materials,..} if crate::splats::is_file(file)=>Some(materials.values().map(String::as_str)),
            _=>None,
        }).flatten().collect();
        for name in &program_material_names {
            if !stages[*name].surface { continue; }
            let bound = transport.bound_surface_materials.contains(*name);
            if let Some(instance) = programs::instance(input, name)? {
                let capabilities=programs.as_ref().context("material program was not compiled")?.capabilities(&instance)?;
                if splat_materials.contains(name.as_str()) {crate::splats::material_capabilities(&capabilities)?;}
                spatial_subsurface |= bound && capabilities.spatial_subsurface;
                only_lit &= !bound || capabilities.lit;
                if bound && programs::Programs::lit_reflects(&capabilities) {
                    reflecting_lit_materials.push(name.as_str().to_owned());
                }
                if capabilities.transmission && bound {transmission_materials.insert(*name);}
            } else {
                let record=materials::openpbr_values(input, Some(name), animated_inputs.get(*name).unwrap_or(&Default::default()), |_| Ok(0))?;
                if splat_materials.contains(name.as_str()) {crate::splats::material_capabilities(&record.capabilities)?;}
                spatial_subsurface |= bound && record.spatial_subsurface();
                only_lit &= !bound;
                if record.transmissive && bound {transmission_materials.insert(*name);}
            }
        }

        // The lit hook consumes the original diffuse lighting. A returned
        // physical closure can still receive reflections from scene geometry.
        // Refraction's first reflected event also consumes projection.z; keep
        // that transport mode intact whenever a material may transmit.
        if only_lit && transmission_materials.is_empty() && !effects.path {
            effects.indirect=false;
            effects.ray_indirect=false;
            if reflecting_lit_materials.is_empty() {
                effects.reflections=false;
                render.settings.integrator.raster_mut().unwrap().reflections=vork_scene::Reflections::Environment;
            }
        }

        // Solid scattering needs mesh chords. Any transmitting caster needs RGB
        // straight connections for every receiver; scalar depth maps cannot
        // represent its closure throughput. Both use the shared ray providers.
        // Without a shadowed light no receiver issues a light connection, so
        // the caster needs neither provider. Assets may import lights.
        let material_spatial_subsurface=spatial_subsurface;
        let spatial_subsurface=material_spatial_subsurface && !effects.path;
        let transmitting_casters=!effects.path
            && nodes.iter().any(|node| shadowed_light(&node.node.kind) || matches!(node.node.kind, NodeKind::Asset{..}))
            && nodes.iter().enumerate().any(|(id,node)| {
            if buffers::node_visibility_mask(&nodes,id)&constants::RAY_SHADOW==0
                && !crate::plan::shadow_visibility_animated(&nodes,id,&animation) {return false;}
            match &node.node.kind {
                NodeKind::Mesh{materials,..}=>materials.iter().any(|name|transmission_materials.contains(name)),
                NodeKind::Asset{..}=>true,
                _=>false,
            }
        });
        let seed_buffers = input
            .programs
            .values()
            .any(|p| p.is_compute())
            .then_some(()).or_else(|| (input.buffers.values().any(|b| b.dims.is_some()) || input.geometry.values().any(|g|crate::computed_geometry::dynamic(input,g))
                || !input.take_destinations().is_empty()).then_some(()))
            .filter(|_| scene_inputs)
            .map(|_| buffers::ProgramBuffers::seed(r, input, &buffer_data))
            .transpose()?;
        let packed_predecessors = nodes.iter().filter_map(|node| match &node.node.kind {
            NodeKind::Mesh {geometry,materials,..} if materials.iter().any(|name|stages.get(name).is_some_and(|stage|stage.displaces()))=>Some(geometry.clone()),
            _=>None,
        }).collect();
        let (prepared_compute, program_buffers) = match seed_buffers {
            Some(mut seed) => {
                let (programs, pages) = compute::admit_seed(r, input, base, &mut seed,
                    &nodes.iter().map(|node| Some(&node.node)).collect::<Vec<_>>(), &packed_predecessors, |seed| seed.reserve(r))?;
                (programs, Some(seed.install(pages)))
            }
            None => (Default::default(), None),
        };
        let (reference_names, rest_positions, surface_areas)=compute::reference_geometries(input, &prepared_compute)?;
        let compute_trace=prepared_compute.values().any(|p|!p.artifact.queries.is_empty());
        let mut query_identity=compute_trace.then(blake3::Hasher::new);
        if let Some(hash)=&mut query_identity {
            hash.update(&serde_json::to_vec(input)?);
            for (name,data) in &buffer_data.data {hash.update(name.as_bytes());hash.update(&(data.words.len() as u64).to_le_bytes());hash.update(bytemuck::cast_slice(&data.words));}
        }

        let program_trace=programs.as_ref().is_some_and(|p|p.dependencies().trace);
        effects.trace=program_trace;
        ensure!(!program_trace || !input.geometry.values().any(|g|matches!(g.topology,vork_scene::v2::Topology::Implicit)), "trace does not yet support implicit geometry; use evaluated triangle geometry");
        ensure!(!program_trace || !crate::splats::present(input), "trace does not support Gaussian splats; remove trace from the program or the splat asset from the scene");
        let mut promoted_transport=spatial_subsurface || transmitting_casters;
        if promoted_transport {
            let raster=render.settings.integrator.raster_mut().unwrap();
            if spatial_subsurface {raster.subsurface_method=Some(vork_scene::v2::SubsurfaceMethod::Thickness);}
            // Transmitting casters require RGB ray connections.
            if transmitting_casters {raster.shadow_method=vork_scene::ShadowMethod::Ray;}
        }
        effects.subsurface = effects.raster_diffusion(spatial_subsurface);
        let approximate_path_looks = !effects.path && render.settings.approximate_path_looks;
        effects.fibre = !effects.path && programs.as_ref().is_some_and(|p|p.has_physical_hair());

        #[cfg(any(test, feature = "test-support"))]
        let qualified_media = input.delivery || options.test_convex_media;
        #[cfg(not(any(test, feature = "test-support")))]
        let qualified_media = true;
        let mut medium = if scene_inputs && !approximate_path_looks {
            medium::install(r, input, environment.settings.medium.as_deref(), base, transport)?
        } else { None };

        if qualified_media {
            if let Some(medium) = medium.as_mut() {
                // Select a boundary representation after geometry is available; neither
                // representation imposes shape/count admission.
                medium.native.convex = false;
                #[cfg(any(test, feature = "test-support"))]
                if options.test_convex_media {medium.native.convex=true;}
                #[cfg(any(test, feature = "test-support"))]
                if options.test_convex_media || options.test_convex_work_limit.is_some() {medium.native.work_limit = options.test_convex_work_limit;}
            }
        }

        ensure!(medium.is_none() || effects.path,"internal error: participating media require complete-camera path transport");
        if effects.path && let Some(error)=medium.as_ref().and_then(|m|m.native.sampled_error.as_ref()) {return Err(crate::failure::scene(anyhow::Error::new(crate::medium::SampledRefusal(error.clone()))));}
        let raster_samples = options.raster_samples(&scene.render);
        let requested_refraction = crate::rt::ray_refraction(&scene);
        let other_ray_options = crate::rt::installed_rays(&scene, false);
        let geometry_transport = requested_refraction || other_ray_options || crate::rt::installed_shadow_rays(&scene,&nodes) || promoted_transport || program_trace || compute_trace;
        // Decoded mesh emitters can request volume rays after geometry upload.
        let geometry_rays = geometry_transport || (medium.as_ref().is_some_and(|m| !m.native.scattering_free)
            && r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
        // Device preflight treats every unknown program/asset as transmissive.
        // Installation already knows authored surface capabilities; a medium,
        // environment or opaque program must not specialize surface connections.
        let connection_transmission = geometry_transport && (!transmission_materials.is_empty()
            || input.geometry.values().any(|g|matches!(g.topology,vork_scene::v2::Topology::Implicit))
            || nodes.iter().any(|node|matches!(node.node.kind,NodeKind::Asset{..})));
        let field_controls = !effects.path && input.geometry.values().any(|g|matches!(g.topology,vork_scene::v2::Topology::Implicit));
        let mut slang = crate::slang_forward::SlangScene {
            preparation_program: options.preparation_program.clone(),
            no_local_surface_sources: false,
            camera_table_attributes: false,
            object_grey: render.settings.object_grey,
            base_color_emission: render.settings.base_color_emission,
            studio_lighting: false,
            center_lighting: false,
            mesh_surface_calls: false, hit_attribute_table:false,
            area_spread: Some(nodes.iter().any(|node| matches!(node.node.kind, NodeKind::Light { spread, .. } if spread < std::f32::consts::PI))),
            queued: false, batch_shadow_domains:false,
                setup_catalogue: false, surface_calls: None, setup_lit_direction: false,
                revision_files,
                installed_inputs: compiler_inputs.clone(),
                program_trace,
                approximate_field_boundaries: render.settings.approximate_field_boundaries && field_controls,
                propagation: propagation.clone(),
                camera: camera_native,
                environment: environment.primary.clone(),
                programs: programs.as_ref().and_then(|p| p.native.clone()),
                control_programs: Default::default(),
                secondary_shadow_subset: None,
                hit_eval_units: Default::default(),
                hit_prepared_hair: false,
                hit_prepared_physical_hair: false,
                aov_count: input.render.aovs.len(),
                attributes: attribute_names.len() as u32,
                textures: 1, samplers: 1,
                camera_consumers: Default::default(),
                ray_refraction: requested_refraction,
                no_screen_refraction: false, no_solid_transmission_bounces: false,
                connection_transmission, pane_connection:false, thin_sheet_connection:false, ranked_coverage:allocation_dependencies.coverage, surface_coverage:false, attribute_coverage:false, evaluated_coverage:false, opacity_only:false, direct_emission_only:false, shadow_capacity:0,
                no_shadow_containment: false, boundary_compute: false, boundary_constant_only: false, boundary_no_contacts: false, no_camera_optics: false, no_points: false, procedural_hits: false, native_curves:false, unit_ior: false, unit_boundary_ior: false, no_gltf_tint: false, gltf_dielectric_specular: false, surface_response: Default::default(), surface_ranges: None, direct_surface_slots: Vec::new(),
                shadow_surface_programs: Vec::new(), solid_surface_programs: Vec::new(), endpoint_surface_programs: Vec::new(),
                probes: effects.probes,
                fibre: effects.fibre,
                denoise: effects.denoise,
                no_spatial_lighting: false,
                centroid_composition: false,
                opaque_camera_slots: false,
                opaque_camera_composition: false,
                field_controls,
                path_fields: false,
                path_field_sources: false,
                path_photons: false,
                surface_passes: allocation_dependencies.surface_passes() || allocation_dependencies.sample_count,
                path_aov_passes: allocation_dependencies.lighting_layers
                    || allocation_dependencies.surface_passes() || allocation_dependencies.extra_guides
                    || allocation_dependencies.light_groups
                    || !active_light_groups.is_empty(),
                spectral: spectral || camera_programs.iter().any(|p| p.spectral),
                dispersion_only,
                // An uncalibrated camera also sets effects.implicit for control passes.
                // Hardware traversal only needs to exclude actual implicit primitives.
                triangle_flight: !effects.implicit || (effects.path
                    && crate::plan::EffectPlan::hardware_metal_rt(r)
                    && !crate::plan::EffectPlan::implicit_geometry(input)),
                native_triangle_closest: false,
                native_curve_closest: false,
                native_triangle_shadow: false,
                split_shadow: false,
                native_curve_shadow: false,
                opaque_procedural_closest: false,
                opaque_procedural_shadow: false,
                closest_active_slots: None,
                shadow_active_slots: None,
                shadow_shade_active_slots: None,
                opaque_transport_surfaces: false,
                shared_lamp_hits: false,
                face_images: false,
                closest_filter_programs: Default::default(),
                shadow_filter_programs: Default::default(),
                software_raster: r.adapter_info.device_type == wgpu::DeviceType::Cpu,
                medium: medium.as_ref().map(|m|std::sync::Arc::new(m.native.clone())),
            };
        // Program input words follow the material records in one buffer.
        let mut material_words = environment.primary.as_ref().map_or_else(Vec::new,|p|p.words.clone());
        let propagation_offset=material_words.len();
        if let Some(p)=&propagation {material_words.extend_from_slice(&p.words);}
        for camera in &mut camera_programs {camera.offset=material_words.len();material_words.extend_from_slice(&camera.words);}
        let mut animated_program_records = std::collections::HashMap::new();
        let (mut boundary_answers, constant_surfaces) = if let Some(programs) = programs.as_ref()
            && !crate::proofs::Group::Constant.disabled()
        {
            let abi = crate::programs::abi();
            let boundary_ids: Vec<u32> = (1..=programs.compiled_surface_count() as u32)
                .filter(|&id| programs.compiled_surface(id).capabilities.transmission)
                .collect();
            let boundary_answers: std::collections::HashMap<u32, Option<vork_slang::BoundaryFacts>> =
                programs::parallel_map(&boundary_ids, |&id| {
                    Ok((id, programs.compiled_surface(id).constant_boundary(&abi)))
                })?
                .into_iter()
                .collect();
            let constant_surfaces: std::collections::HashMap<&str, Option<Vec<u32>>> = if effects.path {
                let candidates: Vec<(&str, &programs::Instance)> = native_program_materials
                    .iter()
                    .filter(|(name, program)| {
                        program.buffers.is_empty()
                            && !animated_inputs.contains_key(*name)
                            && transport.bound_surface_materials.contains(*name)
                    })
                    .map(|(name, program)| (*name, program))
                    .collect();
                programs::parallel_map(&candidates, |&(name, program)| {
                    // Image handles are opaque and sample_image ignores slot numbers
                    // during constant-surface proof evaluation; placeholder non-NO_IMAGE
                    // descriptors give exact layout offsets without loading textures first.
                    let image_words: std::collections::BTreeMap<String, u64> = program
                        .images
                        .iter()
                        .map(|image| (image.input.clone(), 0u64))
                        .collect();
                    let answer = programs
                        .pack(program, &image_words, input, base)
                        .ok()
                        .map(|(id, words)| programs.compiled_surface(id).constant_surface(&abi, &words));
                    Ok(answer.map(|cached| (name, cached)))
                })?
                .into_iter()
                .flatten()
                .collect()
            } else {
                std::collections::HashMap::new()
            };
            (boundary_answers, constant_surfaces)
        } else {
            (std::collections::HashMap::new(), std::collections::HashMap::new())
        };
        let callable_slots = programs.as_ref().map(|p| p.callable_slots()).unwrap_or_default();
        let mut word_offsets = std::collections::HashMap::<(u32, Vec<u32>), u32>::new();
        let mut pipeline_ms = pipeline_start.elapsed().as_secs_f64() * 1000.;
        let mut asset_decode_ms = 0.;
        let image_order = planned_image_order.clone();
        let mut views: Vec<_> = std::iter::once(render.clone()).chain(image_order.iter()
            .map(|name| input.images[name].resolved_render(&render).expect("a rendered image"))).map(|mut view| {
                if let Some(raster)=view.settings.integrator.raster_mut() {
                    if spatial_subsurface {raster.subsurface_method=Some(vork_scene::v2::SubsurfaceMethod::Thickness);}
                    if transmitting_casters {raster.shadow_method=vork_scene::ShadowMethod::Ray;}
                }
                view
            }).collect();
        slang.studio_lighting = views.iter().any(|view| view.settings.studio_clay.is_some());
        slang.center_lighting = views.iter().any(|view| view.settings.center_lighting);
        let mut assets = Vec::new();
        let mut draws: Vec<Draw> = Vec::new();
        let mut materials = Vec::new();
        let mut objects = Vec::new();
        let mut roots = Vec::new();
        let mut source_cache = animation::SourceCache::new(opened.files.clone());
        let mut animation_sources = std::collections::HashMap::<String, Asset>::new();
        let mut material_ranges = std::collections::HashMap::<String, (Vec<usize>, usize, std::sync::Arc<import::bindings::MaterialSlots>)>::new();
        let mut authored_material_sources = std::collections::HashMap::new();
        let mut material_ids = std::collections::HashMap::new();
        // Record index of each authored material name, shared by all its uses.
        let mut signatures = std::collections::BTreeMap::new();
        let mut native_ids = std::collections::BTreeMap::<String, usize>::new();
        // Install static geometry in shared, bounded vertex/index pages. Draw order and
        // local indices remain unchanged; each draw keeps its byte offsets.
        let mut geometry_pages = import::GeometryPages::default();
        #[cfg(test)]
        let mut expanded_point_budget = crate::points::ExpandedBudget::with_host_cap(options.test_expanded_point_host_cap);
        #[cfg(not(test))]
        let mut expanded_point_budget = crate::points::ExpandedBudget::default();
        drop(compiler_scope);
        timing.begin("assemble geometry and material records");
        let placeholder = init(
            &r.device,
            "geometry placeholder",
            &[0; 96],
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX | wgpu::BufferUsages::STORAGE,
        );
        let mut splat_clouds=std::collections::HashMap::<_,std::sync::Arc<vork_splat::Cloud>>::new();
        let mut rigid_primitives = std::collections::HashMap::new();
        let mut geometry_ranges = std::collections::HashMap::<_, std::ops::Range<usize>>::new();
        let mut point_columns = std::collections::HashMap::new();
        let mut point_placements = std::collections::HashMap::new();
        let mut hashed_query_assets = std::collections::HashSet::new();
        for (node_id, node) in nodes.iter().enumerate() {
            if !scene_inputs && matches!(node.node.kind,NodeKind::Mesh {..}) {continue;}
            let (native_mesh, asset_source) = match &node.node.kind {
                NodeKind::Mesh {
                    geometry,
                    materials,
                    ..
                } => {
                    if approximate_path_looks && matches!(input.geometry[geometry].topology, vork_scene::Topology::Volume) {
                        // A grid has no surface. Its installation bounds are invisible.
                        continue;
                    }
                    if let Some(reason) = omitted_point_nodes.get(&(node.node.name.clone(), geometry.clone())) {
                        crate::warnings::dropped(
                            "point_geometry_omitted",
                            serde_json::json!({"node": node.node.name, "geometry": geometry, "reason": reason}),
                            format!("warning: node {:?}: raster profile omitted point geometry {geometry:?} ({reason}); render with std/path to draw it.", node.node.name),
                        );
                        continue;
                    }
                    (Some((geometry, materials)), None)
                }
                NodeKind::Asset {
                    file,
                    materials,
                    nodes: overrides,
                } => (None, Some((file, materials, overrides))),
                _ => continue,
            };
            let object = objects.len() as u32;
            objects.push(Object::new(node.world));
            let decode_start = Instant::now();
            let simulated_visuals=options.admitted.simulated_visuals.get(&node.node.name);
            let (mut key, mut material_key) = match (native_mesh, asset_source) {
                (Some((geometry, materials)), _) => (
                    format!("mesh:{geometry}"),
                    format!("mesh:{geometry}:{}", serde_json::to_string(materials)?),
                ),
                (_, Some((path, materials, nodes))) => {
                    let local: Vec<_> = nodes.iter().filter(|(_, n)| !n.materials.is_empty())
                        .map(|(node, n)| (node, &n.materials)).collect();
                    (format!("asset:{path}"), format!("asset:{path}:{}", serde_json::to_string(&(materials, local))?))
                }
                _ => unreachable!(),
            };
            if simulated_visuals.is_some() { key.push_str(&format!(":sim:{node_id}"));material_key.push_str(&format!(":sim:{node_id}")); }
            let is_splat=asset_source.is_some_and(|(path,..)|crate::splats::is_file(path));
            let path_curves = native_mesh.is_some_and(|(name,_)|
                matches!(input.geometry[name.as_str()].topology,vork_scene::v2::Topology::Curves));
            let stream_layout = native_mesh.is_some_and(|(name,_)| crate::computed_geometry::dynamic(input, &input.geometry[name.as_str()]));
            if let Some((name,_)) = native_mesh.filter(|(name,_)| input.geometry[name.as_str()].point_shape() == vork_scene::v2::PointShape::Disc) {
                ensure!(!stream_layout, "geometry {name:?}: point_shape disc needs authored point rows (material displace may move them); computed, counted and take-played points support only spheres so far");
            }
            let evaluated_layout=simulated_visuals.is_some() || stream_layout || match (native_mesh,asset_source) {
                (Some((_,materials)),_)=>materials.iter().any(|name|stages.get(name).is_some_and(|s|s.displaces())),
                (_,Some((_,materials,nodes)))=>vork_scene::AssetNodeOverrides::material_names(materials, nodes).any(|name|stages.get(name).is_some_and(|s|s.displaces())),
                _=>false,
            };
            ensure!(!is_splat || !evaluated_layout,"Gaussian splats do not support displacement programs; transform their asset node or replace the surface material");
            let sphere_cloud = input.render.settings.integrator.is_path() && native_mesh.is_some_and(|(name,_)| matches!(input.geometry[name].topology,vork_scene::Topology::Points));
            // Authored displacement translates each point as a unit. Keep one
            // raster shape and one row per point, as for take playback.
            let compact_displaced_points = if let Some((name, [material])) =
                native_mesh.map(|(name, materials)| (name, materials.as_slice()))
            {
                let source = &input.geometry[name];
                let candidate = !sphere_cloud && !stream_layout && evaluated_layout
                    // Retained probe placement still voxelizes the installed
                    // triangle ranges on the host.
                    && scene.render.settings.integrator.probe_volume().is_none()
                    && matches!(source.topology, vork_scene::Topology::Points)
                    && source.point_shape() == vork_scene::v2::PointShape::Sphere
                    && source.material_ranges.is_empty() && source.subdivision.is_none()
                    && source.morphs.is_empty() && simulated_visuals.is_none()
                    && matches!(node.node.kind, NodeKind::Mesh { skin: None, .. })
                    // Screen-space solid exits still consume a triangle tree.
                    && !transmission_materials.contains(material);
                if candidate {
                    let instance = programs::instance(input, material)?
                        .with_context(|| format!("material {material}: displaced surface program instance is missing"))?;
                    programs.as_ref()
                        .with_context(|| format!("material {material}: displaced surface program was not compiled"))?
                        .capabilities(&instance)?
                        .displacement
                } else { false }
            } else { false };
            // Immutable spheres share a mesh. Each placement supplies its point
            // attributes through the same object row used for instance attributes.
            let shared_points = !sphere_cloud && native_mesh.is_some_and(|(name, materials)| {
                let source = &input.geometry[name.as_str()];
                matches!(source.topology, vork_scene::Topology::Points)
                    && !evaluated_layout && !program_trace && !compute_trace
                    && !reference_names.contains(&node.node.name)
                    && matches!(node.node.kind, NodeKind::Mesh { instances: None, skin: None, .. })
                    && source.morphs.is_empty()
                    && source.material_ranges.is_empty() && source.count.is_none()
                    && source.ids.is_none() && source.status.is_none() && source.subdivision.is_none()
                    && materials.iter().all(|name| {
                        let material = &input.materials[name];
                        material.program == "std/openpbr" && material.inputs.values().all(|value|
                            matches!(value, vork_scene::v2::Input::Number(_) | vork_scene::v2::Input::Vector(_)
                                | vork_scene::v2::Input::Bool(_) | vork_scene::v2::Input::Token(_)
                                | vork_scene::v2::Input::Attribute(_)))
                    })
            });
            if shared_points {
                let (name, _) = native_mesh.unwrap();
                let source = &input.geometry[name];
                point_columns.insert(node_id, &source.attributes);
                point_placements.insert(node_id, buffers::point_placements(input, name, source, &buffer_data)?);
            }
            let adaptive_points = !sphere_cloud && stream_layout
                && native_mesh.is_some_and(|(name, _)| matches!(input.geometry[name.as_str()].topology, vork_scene::Topology::Points));
            let expanded_points = native_mesh.and_then(|(name, _)| {
                let source = &input.geometry[name];
                (!sphere_cloud && !shared_points && !compact_displaced_points && !adaptive_points
                    && matches!(source.topology, vork_scene::Topology::Points)).then(|| {
                    let positions = &buffer_data.data[&source.attributes["POSITION"]];
                    crate::points::ExpandedUpload::new(positions.count(), curve_sides[name],
                        source.point_shape(), evaluated_layout, &attribute_names,
                        buffers::retained_point_columns(input, name, &buffer_data, &attribute_names))
                })
            });
            let point_memory = match expanded_points.as_ref()
                .map(|points| points.memory(&node.node.name, &r.device.limits())).transpose()
            {
                Ok(memory) => memory,
                Err(error) if approximate_path_looks => {
                    let (name, _) = native_mesh.unwrap();
                    objects.pop();
                    crate::warnings::dropped(
                        "point_geometry_omitted",
                        serde_json::json!({"node": node.node.name, "geometry": name, "reason": format!("{error:#}")}),
                        format!("warning: node {:?}: raster profile omitted point geometry {name:?} ({error:#}); render with std/path to draw it.", node.node.name),
                    );
                    continue;
                }
                Err(error) => return Err(error),
            };
            let key = (key, shared_points, evaluated_layout, compact_displaced_points);
            let native_deformation = match &node.node.kind {
                NodeKind::Mesh { geometry, skin, .. } => {
                    skin.is_some() || !input.geometry[geometry.as_str()].morphs.is_empty()
                }
                _ => false,
            };
            let native_joints = native_deformation.then(|| match &node.node.kind {
                NodeKind::Mesh { skin: Some(skin), .. } => skin.joints.len(),
                _ => 1,
            });
            if let Some(memory) = &point_memory
                && approximate_path_looks
            {
                let needs_decode = !decoded.contains_key(&key);
                let needs_upload = !geometry_ranges.contains_key(&(
                    key.clone(),
                    native_deformation,
                    native_joints,
                    None,
                ));
                if let Err(error) = expanded_point_budget.check_remaining(
                    &node.node.name,
                    memory,
                    needs_decode,
                    needs_upload,
                    crate::subdivision::host_headroom(),
                    || crate::residency::available(&r.device),
                    r.device_memory,
                ) {
                    let (name, _) = native_mesh.unwrap();
                    objects.pop();
                    crate::warnings::dropped(
                        "point_geometry_omitted",
                        serde_json::json!({"node": node.node.name, "geometry": name, "reason": format!("{error:#}")}),
                        format!("warning: node {:?}: raster profile omitted point geometry {name:?} ({error:#}); render with std/path to draw it.", node.node.name),
                    );
                    continue;
                }
            }
            let imported = asset_keys[node_id].as_ref().map(|key| &decoded_assets[key]);
            let selected = imported.map(|(_, selected)| selected);
            let loaded = if let Some((loaded, _)) = imported {
                if evaluated_layout
                    && let Some(hash) = &mut query_identity
                    && hashed_query_assets.insert(key.clone())
                {
                    let ((doc, buffers, _), ..) = &**loaded;
                    hash.update(&serde_json::to_vec(doc.as_ref().unwrap().as_json())?);
                    for buffer in buffers.iter() {
                        hash.update(&(buffer.0.len() as u64).to_le_bytes());
                        hash.update(&buffer.0);
                    }
                }
                std::rc::Rc::clone(loaded)
            } else if let Some(loaded) = decoded.get(&key) {
                std::rc::Rc::clone(loaded)
            } else {
                let (loaded, geometry) = if sphere_cloud {
                    ((None,std::sync::Arc::new(vec![]),Default::default()),None)
                } else if is_splat {
                    let (file,..)=asset_source.unwrap();
                    let path = base.join(file);
                    let cloud=crate::splats::read_in(&path, &opened.files,crate::residency::available(&r.device).unwrap_or(u64::MAX))
                        .map_err(|error| crate::source_error(error,
                            || vork_scene::v2::diagnostics::file_reference(&format!("asset node {:?}.file", node.node.name), file, &path),
                            |error| error))?;
                    splat_clouds.insert(key.clone(),std::sync::Arc::new(cloud));
                    ((None,std::sync::Arc::new(vec![]),Default::default()),None)
                } else if path_curves {
                    ((None,std::sync::Arc::new(vec![]),Default::default()),None)
                } else {
                    let (name, _) = native_mesh.unwrap();
                    let source = &input.geometry[name];
                    let geometry = if shared_points && source.point_shape() == vork_scene::v2::PointShape::Disc {
                        crate::points::disc_shape(curve_sides[name])?
                    } else if shared_points {
                        crate::points::shape(curve_sides[name])?
                    } else if compact_displaced_points {
                        buffers::displaced_point_shape(input, name, &buffer_data, &attribute_names, curve_sides[name])?
                    } else if adaptive_points {
                        crate::points::adaptive_point_shape(source, &buffer_data)
                            .with_context(|| format!("node {:?}, adaptive point geometry", node.node.name))?
                    } else {
                        let sides = curve_sides.get(name.as_str()).copied().unwrap_or(8);
                        if let Some(memory) = &point_memory {
                            expanded_point_budget.admit_device(&node.node.name, memory,
                                || crate::residency::available(&r.device), r.device_memory)?;
                            expanded_point_budget.admit_decode(&node.node.name, memory, crate::subdivision::host_headroom())?;
                        }
                        buffers::geometry_v2(input, name, &buffer_data, &attribute_names, sides, Some(&r.disk_cache))?
                    };
                    let geometry = crate::subdivision::prepare(r, &buffer_data, &input.geometry[name.as_str()], geometry)
                        .map_err(|error| anyhow::anyhow!("geometry {name:?}: {error:#}"))?;
                    ((None, std::sync::Arc::new(vec![]), Default::default()), Some(std::sync::Arc::new(geometry)))
                };
                let loaded = std::rc::Rc::new((loaded, geometry));
                decoded.insert(key.clone(), std::rc::Rc::clone(&loaded));
                loaded
            };
            let ((doc, buffers, _), geometry) = &*loaded;
            let imported_bindings = if scene_inputs && doc.is_some() {
                Some(asset_bindings.remove(&node_id)
                    .context("internal error: missing material prepass bindings for a document-backed placement")?)
            } else {
                None
            };
            if path_curves { objects[object as usize].material_index[1] = PRIMITIVE_ID_STRAND; }
            asset_decode_ms += decode_start.elapsed().as_secs_f64() * 1000.;
            let asset_id = (asset_source.is_some() && !is_splat).then_some(assets.len());
            if let (Some(asset), Some((file, _, overrides))) = (asset_id, asset_source) {
                let doc = doc.as_ref().context("asset requires a glTF document")?;
                let selected = selected.context("internal error: missing selected nodes for a document-backed placement")?;
                buffers::validate_subtree_asset(&nodes, node_id, doc, selected)?;
                let prefix = crate::import::identity::scene_prefix(&node.node.name, node_id);
                let names = crate::import::identity::scene_names(doc, crate::import::fbx::is_file(file.as_ref()), &prefix)?;
                lights::import_selected(
                    doc,
                    selected,
                    node_id,
                    asset,
                    node.world,
                    &names, &target_names,
                    overrides,
                    &mut embedded, &mut imported_camera_materials,
                )?;
            }
            let native_binding = if native_deformation {
                Some(buffers::native_binding(
                    input,
                    &nodes,
                    &node_names,
                    node_id,
                    &buffer_data,
                )?)
            } else {
                None
            };
            if let Some((path, ..)) = asset_source.filter(|_|!is_splat) {
                let doc = doc.as_ref().context("asset requires a glTF document")?;
                // Bound USD and ordinary placements can carry different point clips.
                let source_key = if simulated_visuals.is_some() && crate::import::usd::is_file(path.as_ref()) {
                    &key.0
                } else {
                    path
                };
                let clips: Vec<_> = animation.clips_for_asset(&node.node.name).collect();
                let animation_key = format!("{source_key}:{}", serde_json::to_string(&clips)?);
                let template = if let Some(template) = animation_sources.get(&animation_key) {
                    template.clone()
                } else {
                    let template =
                        Asset::cached(doc, buffers, &clips, base, source_key, &mut source_cache)?;
                    animation_sources.insert(animation_key, template.clone());
                    template
                };
                assets.push(template.register_native(
                    &mut animation,
                    doc,
                    &node.node.name,
                    asset_id.expect("glTF asset registered"),
                    asset_source.unwrap().2,
                )?.bind_rig(doc,node_id,&node.node)?);
            }
            // Imported cameras and their animation remain live without mesh
            // consumers; material installation and geometry uploads do not.
            if !scene_inputs {continue;}
            let asset_animated = if native_mesh.is_some() || is_splat {
                native_deformation
            } else {
                assets[asset_id.expect("glTF asset registered")].animated()
            };
            let (material_map, default_material, material_source) = if let Some(range) =
                material_ranges.get(&material_key)
            {
                range.clone()
            } else {
                let bindings = match imported_bindings {
                    Some(bindings) => bindings,
                    None => MaterialBindings::compile(input, &node.node, None, stages)?,
                };
                if let Some(doc) = &doc
                    && bindings.source.slots.iter().flatten().chain(&bindings.source.default)
                        .any(|name| input.materials[name].graph.is_some() || input.materials[name].inputs.values().any(|v| v.attribute_binding().is_some()))
                {
                    for (node, primitive) in selected.unwrap().primitives(doc) {
                        if let Some(name) = bindings.source.on_node(node, primitive.material().index())
                            && let Some(material) = input.materials.get(name)
                        {
                            let source_width = |attribute: &str| {
                                primitive.attributes().find(|(semantic,_)| semantic.to_string() == attribute)
                                    .map(|(_, accessor)| accessor.dimensions().multiplicity() as u32)
                                    .with_context(|| {
                                        let mut available: Vec<_> = primitive.attributes().map(|(semantic, _)| semantic.to_string()).collect();
                                        available.sort();
                                        format!("missing attribute {attribute:?}; available: {}",
                                            if available.is_empty() { "none".to_owned() } else { available.join(", ") })
                                    })
                            };
                            if let Some(graph) = &material.graph {
                                crate::programs::validate_graph_attributes(name, graph, source_width)?;
                            }
                            for (input_name,value) in &material.inputs {
                                if let Some(binding) = value.attribute_binding() {
                                    let source = source_width(&binding.attribute)
                                        .with_context(|| format!("asset material input {input_name}"))?;
                                    let width = attribute_destination_width(input, name, input_name, programs.as_ref())?;
                                    attributes::validate(&binding,width,source)?;
                                }
                            }
                        }
                    }
                }
                if is_splat {
                    if let Some(name)=bindings.source.select(Some(0)) {
                        let material=&input.materials[name];
                        if let Some(graph) = &material.graph {
                            crate::programs::validate_graph_attributes(name, graph, |attribute|
                                Ok(crate::splats::attribute(&splat_clouds[&key].metadata, attribute)? >> 24))?;
                        }
                        for (input_name,value) in &material.inputs {
                            let Some(binding)=value.attribute_binding() else {continue;};
                            let source=crate::splats::attribute(&splat_clouds[&key].metadata,&binding.attribute)?>>24;
                            let width = attribute_destination_width(input, name, input_name, programs.as_ref())?;
                            attributes::validate(&binding,width,source)?;
                        }
                    }
                }
                // Tracks write one material's record, so animated records are never shared.
                let mut retain = |material: materials::PendingMaterial, shared: bool| {
                    if !shared {
                        materials.push(material);
                        return materials.len() - 1;
                    }
                    *material_ids.entry(material.key()).or_insert_with(|| {
                        let index = materials.len();
                        materials.push(material);
                        index
                    })
                };
                let mut make_material = |source: Option<&gltf::Material<'_>>,
                                         slot: Option<usize>|
                 -> Result<usize> {
                    let Some(name) = bindings.source.select(slot) else {
                        let material = if doc.is_some() {
                            let key=(asset_source.unwrap().0.clone(),source.and_then(|m|m.index()));
                            imported_materials[&key].clone()
                        } else {
                            materials::install_openpbr(&mut textures, input, None, base, &Default::default(), &attribute_names, false)?.0
                        };
                        return Ok(retain(material, true));
                    };
                    if let Some(&index) = native_ids.get(name) {
                        return Ok(index);
                    }
                    // Interior records are unique to the binding, including authored programs.
                    let mut retain_surface = |mut material: materials::PendingMaterial, shared| {
                        if effects.path && stages[name].medium {
                            material.record.tag[2] |= vork_slang::registry::FLAG_INTERIOR_MEDIUM;
                        }
                        retain(material, shared && !stages[name].medium)
                    };
                    let index = if !stages[name].surface {
                        retain(materials::PendingMaterial::medium_boundary(), false)
                    } else if let Some(program) = bindings.programs.get(name) {
                        let programs = programs
                            .as_ref()
                            .context("material program was not compiled")?;
                        // Program images pack their table words into the input words.
                        let mut image_words = std::collections::BTreeMap::new();
                        let clay_images = programs.clay_images(program);
                        for image in &program.images {
                            if clay_images.is_some_and(|used| !used.contains(&image.input)) {
                                image_words.insert(image.input.clone(), 0);
                                continue;
                            }
                            let (view, sampler) = textures.program_image(image, base)?;
                            image_words.insert(image.input.clone(), textures.slot(view, sampler));
                        }
                        let (id, words) = programs.pack(program, &image_words, input, base)
                            .with_context(|| format!("materials.{name}.inputs: program {}", program.name))?;
                        let authored = &input.materials[name];
                        // Equal initial cells do not make distinct mutable grids aliases.
                        let editable = options.previous_resources.is_some() && !stages[name].medium
                            && !stages[name].displacement && !animated_inputs.contains_key(name);
                        if editable {
                            signatures.insert(name.to_owned(), programs.binding_signature(program, id)?);
                        }
                        let unique_inputs=editable || animated_inputs.contains_key(name) || authored.inputs.values().any(|value|
                            matches!(value,vork_scene::v2::Input::Grid(binding) if computed_attribute_sources.contains(&binding.grid)));
                        let mut material = materials::PendingMaterial::program(
                            id,
                            authored.double_sided,
                        );
                        material.record.extra[0] = f32::from_bits(authored.priority as u32);
                        // Whole-unit effects survive edits to any material input word.
                        let unit = programs.compiled_surface(id).capabilities;
                        if unit.lit { material.record.tag[2] |= FLAG_LIT_HOOK; }
                        if unit.lit_reads_direction { material.record.tag[2] |= vork_slang::registry::FLAG_LIT_READS_DIRECTION; }
                        if crate::programs::Programs::lit_ignores_rgb(&unit) {
                            material.record.tag[2] |= FLAG_LIT_IGNORES_RGB;
                        }
                        if unit.lit && !unit.lit_reflects && !crate::proofs::Group::Response.disabled() {
                            material.record.tag[2] |= FLAG_TERMINAL_LIT;
                        }
                        if !crate::proofs::Group::Response.disabled() && !unit.opacity && !unit.scattering && !unit.transmission && !unit.lit && !unit.hair && !unit.lobes {
                            material.record.tag[2] |= vork_slang::registry::FLAG_NO_SURFACE_SCATTER;
                        }
                        if unit.dependencies.surface_differentials {
                            material.record.tag[2] |= vork_slang::registry::FLAG_SURFACE_DIFFERENTIALS;
                        }
                        // A bounded blend's effects include every leaf, independent of its weights.
                        // Hair closures have no geometry_opacity and always return zero null transmittance.
                        if !unit.opacity && !unit.transmission && (!unit.lobes || unit.blend_lobes.is_some())
                            && !unit.lit && !unit.dependencies.trace
                        {
                            material.record.tag[2] |= vork_slang::registry::FLAG_OPAQUE_BLOCKER;
                        }
                        let capabilities = programs.capabilities(program)?;
                        // A lit hook can replace the closure after surface evaluation.
                        material.zero_program_absorption_depth = !crate::proofs::Group::Constant.disabled() && capabilities.zero_surface_transmission_depth && !unit.lit;
                        material.zero_program_base_weight = !crate::proofs::Group::Constant.disabled() && capabilities.zero_surface_base_weight && !unit.lit;
                        material.zero_surface_metal = capabilities.zero_surface_metal && !unit.lit;
                        if let Some(rgb) = capabilities.constant_emission.filter(|_| !unit.dependencies.trace) {
                            material.install_program_emission(rgb);
                        } else if capabilities.emission {
                            material.set_emission_guide(programs.emission_guide(program));
                        }
                        material.hair=programs.is_hair(program);
                        material.physical_hair=programs.is_physical_hair(program);
                        material.response_program = if capabilities.scattering {crate::forward_variant::FEATURE_SCATTERING} else {0}
                            | if capabilities.anisotropy {crate::forward_variant::FEATURE_ANISOTROPY} else {0}
                            | if capabilities.coat_anisotropy {crate::forward_variant::FEATURE_COAT_ANISOTROPY} else {0}
                            | if capabilities.film {crate::forward_variant::FEATURE_FILM} else {0}
                            | if capabilities.coat {materials::FEATURE_COAT} else {0}
                            | if capabilities.fuzz {materials::FEATURE_FUZZ} else {0}
                            | if capabilities.tint {materials::FEATURE_TINT} else {0}
                            // The surface stage's lobe is proven. A reflecting lit stage's
                            // closure has no such proof, so it keeps the lobe possible.
                            | if capabilities.subsurface || capabilities.lit_reflects {crate::forward_variant::FEATURE_SUBSURFACE} else {0}
                            | if capabilities.weighted_ior {materials::FEATURE_WEIGHTED_IOR} else {0};
                        if !programs.is_hair(program) && (crate::proofs::Group::Coverage.disabled() || capabilities.opacity || capabilities.transmission) {
                            material.integrate_opacity(authored.opacity, capabilities.transmission, programs.coverage_varies(program));
                        }
                        material.program_coverage = Some(if !capabilities.opacity {
                            materials::ClosestCoverage::Full
                        } else if programs.zero_coverage(program) {
                            material.install_program_zero_coverage();
                            materials::ClosestCoverage::Empty
                        } else {
                            materials::ClosestCoverage::Filtered
                        });
                        if material.surface_coverage() && programs.fractional_coverage(program) {
                            material.record.tag[2] |= vork_slang::registry::FLAG_FRACTIONAL_COVERAGE;
                        }
                        material.lobes = capabilities.lobes;
                        material.lit = capabilities.lit;
                        material.source_emission = capabilities.emission;
                        // Replaying a Blend for hit emission cannot contribute if every leaf is dark.
                        if !crate::proofs::Group::Constant.disabled() && !unit.dependencies.trace {
                            if !capabilities.emission {
                                material.record.tag[2] |= vork_slang::registry::FLAG_NO_PROGRAM_EMISSION;
                            } else {
                                if capabilities.no_front_emission {
                                    material.record.tag[2] |= vork_slang::registry::FLAG_NO_FRONT_EMISSION;
                                }
                                if capabilities.no_back_emission {
                                    material.record.tag[2] |= vork_slang::registry::FLAG_NO_BACK_EMISSION;
                                }
                            }
                        }
                        let cached = if !crate::proofs::Group::Constant.disabled() && effects.path && program.buffers.is_empty() && !animated_inputs.contains_key(name) {
                            if let Some(precomputed) = constant_surfaces.get(name) {
                                precomputed.clone()
                            } else {
                                programs.compiled_surface(id).constant_surface(&crate::programs::abi(), &words)
                            }
                        } else { None };
                        if cached.is_some() {
                            material.record.tag[2] |= vork_slang::registry::FLAG_CONSTANT_SURFACE;
                        }
                        let mut optical = None;
                        if capabilities.transmission && !crate::proofs::Group::Constant.disabled() {
                            let mut proof = *boundary_answers.entry(id).or_insert_with(||
                                programs.compiled_surface(id).constant_boundary(&crate::programs::abi()));
                            if matches!(proof, None | Some(vork_slang::BoundaryFacts::OpaqueSolid) | Some(vork_slang::BoundaryFacts::Optical { matched_surface: None, .. }))
                                && program.buffers.is_empty()
                                && !animated_inputs.contains_key(name)
                                && !words.is_empty()
                                && let Some(bound) = programs.compiled_surface(id)
                                    .constant_boundary_for(&crate::programs::abi(), &words)
                            {
                                proof = Some(bound);
                            }
                            match proof {
                                Some(vork_slang::BoundaryFacts::NoSolid) =>
                                    material.record.tag[2] |= vork_slang::registry::FLAG_NO_SOLID_BOUNDARY,
                                Some(vork_slang::BoundaryFacts::OpaqueSolid) => {
                                    // A solid with fixed non-unit bulk IOR, unit specular weight
                                    // and zero dispersion cannot pass a straight null crossing.
                                    if !crate::proofs::Group::Coverage.disabled() && !unit.dependencies.trace {
                                        material.program_blocks_straight_crossing = true;
                                        if !unit.opacity {
                                            material.record.tag[2] |= vork_slang::registry::FLAG_OPAQUE_BLOCKER;
                                        }
                                    }
                                }
                                Some(vork_slang::BoundaryFacts::Optical { words, matched_surface }) => {
                                    material.record.tag[2] |= vork_slang::registry::FLAG_CONSTANT_BOUNDARY;
                                    match matched_surface {
                                        Some(false) => material.record.tag[2] |= vork_slang::registry::FLAG_BOUNDARY_MATCH_KNOWN,
                                        Some(true) if material.record.tag[2] & constants::FLAG_VERTEX_ALPHA == 0 => {
                                            material.record.tag[2] |= vork_slang::registry::FLAG_BOUNDARY_MATCH_KNOWN
                                                | vork_slang::registry::FLAG_BOUNDARY_MATCH_SURFACE;
                                        }
                                        _ => {}
                                    }
                                    // A fully covered solid with a fixed, non-unit bulk IOR
                                    // cannot supply a straight null crossing. The shadow ray
                                    // can stop before retaining the hit for closure evaluation.
                                    if !crate::proofs::Group::Coverage.disabled() && !unit.dependencies.trace
                                        && vork_slang::registry::optical_blocks_straight_crossing(&words)
                                    {
                                        material.program_blocks_straight_crossing = true;
                                        if !unit.opacity {
                                            material.record.tag[2] |= vork_slang::registry::FLAG_OPAQUE_BLOCKER;
                                        }
                                    }
                                    optical = Some(words);
                                }
                                None => {}
                            }
                        }
                        let record = ProgramMaterialWords {
                            slots: callable_slots[id as usize - 1],
                            lit: unit.lit,
                            cached,
                            optical,
                            inputs: words,
                        };
                        material.record.tag[3] = if unique_inputs {
                            record.append(&mut material_words)
                        } else {
                            *word_offsets.entry((id, record.inputs.clone()))
                                .or_insert_with(|| record.append(&mut material_words))
                        };
                        if animated_inputs.contains_key(name) {
                            animated_program_records.insert(material.record.tag[3], record);
                        }
                        retain_surface(material, !unique_inputs)
                    } else {
                        let animated = animated_inputs.get(name);
                        let editable = options.previous_resources.is_some() && !stages[name].medium && animated.is_none();
                        let (material, signature) = materials::install_openpbr(
                            &mut textures,
                            input,
                            Some(name),
                            base,
                            animated.unwrap_or(&Default::default()), &attribute_names, editable,
                        )?;
                        if let Some(signature) = signature { signatures.insert(name.to_owned(), signature); }
                        retain_surface(material, !editable && animated.is_none())
                    };
                    native_ids.insert(name.to_owned(), index);
                    Ok(index)
                };
                let mut map = Vec::new();
                let mut needs_default = false;
                if is_splat {
                    map.push(make_material(None,Some(0))?);
                } else if let Some((_, slots)) = native_mesh {
                    for slot in 0..slots.len().max(1) {
                        map.push(make_material(None, Some(slot))?);
                    }
                } else {
                    let document=doc.as_ref().context("asset requires a glTF document")?;
                    // The prepass uses reachability to install imported surfaces.
                    // Recompute it only for a new material range.
                    let reachable = imported_material_slots(document, selected.unwrap(), &bindings.source.node_slots);
                    needs_default = reachable.contains(&None);
                    for material in document.materials() {
                        // Keep glTF's document indices for the geometry uploader;
                        // unreachable slots are never read and need no installation.
                        map.push(if reachable.contains(&material.index()) {make_material(Some(&material),material.index())?} else {0});
                    }
                    for slot in map.len()..bindings.source.slots.len() {
                        map.push(if reachable.contains(&Some(slot)) { make_material(None, Some(slot))? } else { 0 });
                    }
                }
                let default = if native_mesh.is_some() || is_splat {
                    map.first().copied().context("native mesh requires material slots")?
                } else if needs_default {
                    make_material(None,None)?
                } else {0};
                let range = (map, default, std::sync::Arc::new(bindings.source));
                material_ranges.insert(material_key, range.clone());
                range
            };
            if readback.path_passes.material_index || !native_program_materials.is_empty()
                || !clay_glass.is_empty() || !imported_glass_names.is_empty()
                || material_map.iter().chain([&default_material]).any(|&id| materials.get(id).is_some_and(materials::PendingMaterial::known_solid_transmission))
            {
                authored_material_sources.insert(node_id, std::sync::Arc::clone(&material_source));
            }
            let node_slots = &material_source.node_slots;
            let bound_material = |slot: Option<usize>| {
                if native_mesh.is_some_and(|(_, slots)| slots.is_empty()) {
                    default_material
                } else {
                    slot.map_or(default_material, |index| material_map[index])
                }
            };
            // Bind geometry is immutable even for animated instances. Only
            // the asset binding, palettes and frame outputs are instance-private.
            let animated = asset_animated;
            let geometry_key = (
                key.clone(),
                animated,
                native_binding.as_ref().map(|binding| binding.joints.len()),
                // Imported UVs are packed according to the effective material.
                // Reuse geometry only when its source-to-packed mapping agrees.
                doc.as_ref().map(|doc| {
                    let layout = |slot: Option<usize>| {
                        let id = slot.map_or(default_material, |index| material_map[index]);
                        materials.get(id).map_or([0, 1], |m| m.uv_sources)
                    };
                    let base: Vec<_> = doc.materials().map(|m| layout(m.index())).chain([layout(None)]).collect();
                    (base, node_slots.uv_overrides(layout))
                }),
            );
            debug_assert!(
                native_mesh.is_none()
                    || (animated == native_deformation
                        && geometry_key.2 == native_joints
                        && geometry_key.3.is_none()),
                "native geometry cache key must match pre-check key"
            );
            if let Some(range) = geometry_ranges.get(&geometry_key) {
                for i in range.clone() {
                    let source = &draws[i];
                    draws.push(Draw {
                        curves: source.curves.clone(),
                        curve_attribute_stride: source.curve_attribute_stride,
                        procedural_points: source.procedural_points.clone(),
                        pulled_points: source.pulled_points,
                        adaptive_point_lod: source.adaptive_point_lod,
                        point_placement: source.point_placement,
                        implicit: source.implicit.clone(),
                        sort_order: 0,
                        vertices: source.vertices.clone(),
                        attributes: source.attributes.clone(),
                        layout: source.layout,
                        uv_sets: source.uv_sets,
                        exit_geometry: source.exit_geometry.clone(),
                        exit_bvh: source.exit_bvh.clone(),
                        indices: source.indices.clone(),
                        refit_indices: source.refit_indices.clone(),
                        geometry_page: source.geometry_page,
                        triangle_source: source.triangle_source,
                        vertex_offset: source.vertex_offset,
                        index_offset: source.index_offset,
                        count: source.count,
                        vertex_count: source.vertex_count,
                        ray_nonopaque: false,
                        ray_corners: None,
                        material: bound_material(node_slots.slot(source.gltf_node.0, source.material_slot)),
                        material_slot: source.material_slot,
                        object,
                        instances: object..object + 1,
                        sort_stride: 1,
                        local: source.local,
                        gltf_node: source.gltf_node.clone(),
                        gltf_path: source.gltf_path.clone(),
                        primitive_start: source.primitive_start,
                        center: source.center,
                        bounds: source.bounds,
                        generated_bounds: source.generated_bounds,
                        computed: source.computed,
                        displacement: None,
                        final_stage: None,
                        displacement_leader: None,
                        deform: source.deform.as_ref().map(|d| {
                            let mut d = d.clone();
                            d.asset = asset_id;
                            if let Some(binding) = &native_binding {
                                d.native = Some(std::sync::Arc::clone(binding));
                            }
                            d
                        }),
                    });
                }
                roots.push(MeshRoot {
                    node: node_id,
                    subtree_placement: None,
                    local: Mat4::IDENTITY,
                    time_offset: 0.,
                    instance_index: None,
                    imported_visibility: constants::RAY_VISIBILITY_ALL,
                    imported_pose: None,
                    closed_solid: false,
                });
                continue;
            }
            let draw_start = draws.len();
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            let mut import = import::GeometryUpload {
                node_name: &node.node.name,
                simulated_visuals,
                attribute_names: &attribute_names,
                evaluated_layout,
                stream_layout,
                asset: asset_id,
                animated: asset_animated,
                usd: asset_source.is_some_and(|(path, ..)| crate::import::usd::is_file(path.as_ref())),
                r,
                rays: geometry_rays,
                retained: options.previous_resources.is_some(),
                buffers: &buffers,
                draws: &mut draws,
                object,
                node_slots,
                material_map: &material_map,
                materials: &materials,
                default: default_material,
                pages: &mut geometry_pages,
                placeholder: &placeholder,
                min: &mut min,
                max: &mut max,
                rigid_primitives: rigid_primitives.entry(key.clone()).or_default(),
                path: import::NodePath::default(),
            };
            if sphere_cloud {
                let (name,materials) = native_mesh.unwrap();
                let displaces=materials.iter().any(|name|stages.get(name).is_some_and(|stage|stage.displaces()));
                crate::procedural_points::upload_points(&mut import,input,name,&buffer_data,displaces)
                    .with_context(|| format!("node {:?}, analytic point upload", node.node.name))?;
            } else if is_splat {
                crate::splats::upload(&mut import,&splat_clouds[&key])?;
            } else if path_curves {
                crate::curves::upload(&mut import,input,native_mesh.unwrap().0,&buffer_data,!effects.path)?;
            } else if let Some(geometry) = geometry {
                let (name, _) = native_mesh.expect("native geometry has a mesh node");
                let source = &input.geometry[name.as_str()];
                let deform = if let Some(binding) = &native_binding {
                    let skin = match &node.node.kind {
                        NodeKind::Mesh { skin, .. } => skin.as_ref(),
                        _ => None,
                    };
                    buffers::deformation(
                        r,
                        &buffer_data,
                        source,
                        skin,
                        geometry,
                        std::sync::Arc::clone(binding),
                    )?
                } else {
                    None
                };
                let groups = buffers::groups(source, geometry.indices.len())?;
                import.upload(
                    geometry,
                    point_memory.as_ref().map(|memory| (memory, &mut expanded_point_budget)),
                    deform,
                    default_material,
                    (0, String::new()),
                    Mat4::IDENTITY,
                )?;
                if import.draws.len() > draw_start {
                    let upload = import.draws.pop().unwrap();
                    for (range, slot) in groups {
                        if range.is_empty() {
                            continue;
                        }
                        let mut draw = upload.clone();
                        draw.point_placement = shared_points.then(|| source.point_shape());
                        draw.index_offset += (range.start * std::mem::size_of::<u32>()) as u64;
                        if !geometry.shared_point_shape { draw.count = range.len() as u32; }
                        draw.primitive_start = (range.start / 3) as u32;
                        draw.bounds = if geometry.shared_point_shape { geometry.bounds } else { geometry.range_bounds(range) };
                        draw.center = (draw.bounds.0 + draw.bounds.1) * 0.5;
                        draw.material = bound_material(Some(slot));
                        draw.material_slot = Some(slot);
                        import.draws.push(draw);
                    }
                }
            } else if let Some(doc) = doc {
                import.upload_selected(doc, selected.unwrap())?;
            }
            // Light- or camera-only glTF assets are valid and draw nothing.
            ensure!(
                draws.len() == draw_start || (min.is_finite() && max.is_finite()),
                "glTF geometry has no finite bounds"
            );
            geometry_ranges.insert(geometry_key, draw_start..draws.len());
            roots.push(MeshRoot {
                node: node_id,
                subtree_placement: None,
                local: Mat4::IDENTITY,
                time_offset: 0.,
                instance_index: None,
                imported_visibility: constants::RAY_VISIBILITY_ALL,
                imported_pose: None,
                closed_solid: false,
            });
        }
        // Check the effective draw material, including asset overrides and reused geometry.
        for draw in &draws {
            let material = &materials[draw.material];
            let missing = material.uv_sets() & !draw.uv_sets;
            if missing == 0 { continue; }
            let uv = material.uv_sources[missing.trailing_zeros() as usize];
            let node_id = roots[draw.object as usize].node;
            let node = &nodes[node_id].node;
            if let NodeKind::Asset { file, materials: overrides, nodes } = &node.kind
                && let Some(key) = &asset_keys[node_id]
            {
                if crate::import::usd::is_file(file.as_ref()) {
                    bail!("USD asset {file:?}, prim {}: the effective material reads UV set {uv}, which the geometry lacks. Author primvars:st for UV set 0 or change the material binding.", draw.gltf_node.1);
                }
                let ((doc, ..), ..) = &*decoded_assets[key].0;
                let doc = doc.as_ref().context("missing glTF document")?;
                let mesh = doc.nodes().nth(draw.gltf_node.0).and_then(|node| node.mesh())
                    .context("missing imported glTF mesh")?;
                let fbx = crate::import::fbx::is_file(file.as_ref());
                let names = |bindings| -> Result<Option<String>> {
                    let (slots, default) = asset_material_slots(bindings, Some(doc), doc.materials().len(), fbx)?;
                    Ok(draw.material_slot.map_or(default, |slot| slots[slot].clone()))
                };
                let local = nodes.get(&format!("#{}", draw.gltf_node.0))
                    .map(|n| names(&n.materials)).transpose()?.flatten();
                let name = local.or(names(overrides)?).unwrap_or_else(|| match draw.material_slot {
                    Some(slot) => doc.materials().nth(slot).and_then(|m| m.name()).map_or_else(
                        || format!("#{slot}"), |name| format!("{name:?} (#{slot})")),
                    None => "default".into(),
                });
                let mesh_name = mesh.name().map_or_else(
                    || format!("#{}", mesh.index()), |name| format!("{name:?} (#{})", mesh.index()),
                );
                bail!("glTF asset {file:?}, mesh {mesh_name}, material {name} reads TEXCOORD_{uv}, which the primitive lacks; add that UV set or change the texture binding");
            }
            bail!("a material texture reads TEXCOORD_{uv} (uv{uv}), which its geometry lacks; add that UV set to the geometry or change the texture binding");
        }
        let object_grey = render.settings.object_grey;
        let resolve_glass = |draw: &Draw, node: usize, kind: &NodeKind, known: bool| {
            let authored = authored_material_sources.get(&node)
                .and_then(|source| source.on_node(draw.gltf_node.0, draw.material_slot));
            if let Some(name) = authored {
                // The clay record can be shared by opaque, thin and solid
                // surfaces. Look up the authored binding in that profile.
                if object_grey && input.materials[name].program == "std/openpbr" {
                    return clay_glass.contains(name).then_some(name);
                }
                return known.then_some(name);
            }
            match kind {
                NodeKind::Asset { file, .. } => imported_glass_names.get(&(file.clone(), draw.material_slot)).map(String::as_str),
                _ => None,
            }
        };
        // Resolve authored positions after all placement material overrides are
        // known. Unrelated opaque imports keep no diagnostic position stream.
        let glass_children: std::collections::HashSet<_> = draws.iter().filter_map(|draw| {
            draw.deform.as_ref()?.diagnostic_primitive?;
            let node = roots[draw.object as usize].node;
            resolve_glass(draw, node, &nodes[node].node.kind, materials[draw.material].known_solid_transmission())
                .map(|_| (node, draw.gltf_node.0))
        }).collect();
        if !glass_children.is_empty() {
            let mut sources = std::collections::HashMap::new();
            for draw in &mut draws {
                let node = roots[draw.object as usize].node;
                if !glass_children.contains(&(node, draw.gltf_node.0)) { continue; }
                let Some(deform) = &mut draw.deform else { continue; };
                let Some(index) = deform.diagnostic_primitive else { continue; };
                let Some(key) = &asset_keys[node] else { continue; };
                let ((doc, buffers, _), _) = &*decoded_assets[key].0;
                let mesh = doc.as_ref().unwrap().nodes().nth(draw.gltf_node.0).and_then(|n| n.mesh())
                    .context("missing glass source mesh")?;
                let positions = match sources.entry((key, mesh.index(), index)) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let primitive = mesh.primitives().nth(index).context("missing glass source primitive")?;
                        let source = import::TrianglePositions::read(&primitive, buffers)?;
                        let positions = if primitive.get(&gltf::Semantic::Normals).is_some() { source.positions }
                            else { source.indices.iter().map(|&i| source.positions[i as usize]).collect() };
                        entry.insert(std::sync::Arc::new(positions))
                    }
                };
                deform.diagnostic_positions = Some(std::sync::Arc::clone(positions));
            }
        }
        drop(decoded_assets);
        drop(decoded);
        drop(splat_clouds);
        if geometry_rays {
            let budget = crate::rt::blas_triangle_budget(&r.device.limits());
            #[cfg(test)]
            let budget = options.test_blas_triangle_limit.map_or(budget, |limit| budget.min(limit.get()));
            let index_budget = budget * 3;
            if draws.iter().any(|draw| draw.count > index_budget) {
                let mut parts = Vec::with_capacity(draws.len());
                for draw in draws {
                    if draw.count <= index_budget || draw.procedural_points.is_some() || draw.curves.is_some()
                        || draw.exit_geometry.as_ref().is_some_and(|g| !g.point_centers.is_empty()) {
                        parts.push(draw);
                        continue;
                    }
                    ensure!(index_budget > 0, "device cannot build one ray triangle");
                    for start in (0..draw.count).step_by(index_budget as usize) {
                        let mut part = draw.clone();
                        part.count = (draw.count - start).min(index_budget);
                        part.index_offset += u64::from(start) * 4;
                        part.primitive_start += start / 3;
                        parts.push(part);
                    }
                }
                draws = parts;
            }
        }
        if programs.as_ref().is_some_and(|p| p.has_displacement()) {
            timing.begin("expand placements for displacement");
        }
        buffers::instances(&nodes, &mut roots, &mut objects, &mut draws, &buffer_data, point_placements)?;
        let mut refused_geometry_effects = std::collections::BTreeSet::new();
        for draw in &mut draws {
            let node = &nodes[roots[draw.object as usize].node].node;
            if let NodeKind::Mesh { geometry, .. } = &node.kind {
                draw.computed = crate::computed_geometry::dynamic(input, &input.geometry[geometry])
                    || options.admitted.simulated_visuals.get(&node.name).is_some_and(|paths| paths.contains_key(""));
            } else if let Some(paths)=options.admitted.simulated_visuals.get(&node.name) {
                draw.computed=paths.contains_key(&draw.gltf_node.1);
            }
        }
        // Segmentation IDs are authored metadata, independent of transform slots.
        let mut segmentation = buffers::SegmentationIds::new(input, &buffer_data)?;
        let mut imported_nodes = buffers::ImportedNodes::default();
        let source_roots = std::mem::take(&mut roots);
        let source_objects = std::mem::take(&mut objects);
        if nodes.iter().any(|node| matches!(node.node.kind, NodeKind::Node { instances: Some(_) })) {
            let limits = r.device.limits();
            let limit = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size)
                / size_of::<GpuObject>() as u64;
            let mut rows = 0_u64;
            for draw in &draws {
                rows += draw.instances.len() as u64;
                ensure!(rows <= limit.min(u32::MAX as u64),
                    "subtree {:?}: {rows} render placements exceed object storage capacity ({} rows); reduce the geometry instance count",
                    nodes[source_roots[draw.object as usize].node].node.name, limit.min(u32::MAX as u64));
            }
            roots.try_reserve_exact(rows as usize)?;
            objects.try_reserve_exact(rows as usize)?;
        }
        for draw in &mut draws {
            let node = source_roots[draw.object as usize].node;
            let imported = imported_nodes.resolve(node, &nodes[node].node, &draw.gltf_path, &mut links)?;
            let imported_visibility = imported.visibility;
            let object_groups = imported.groups;
            let draw_id = segmentation.prepare(node, &draw.gltf_path, &imported, &nodes, &buffer_data)?;
            let first = objects.len() as u32;
            for original in draw.instances.clone() {
                let mut root = source_roots[original as usize].clone();
                let id = draw_id.instance(root.instance_index)?;
                root.imported_visibility = imported_visibility;
                root.imported_pose = draw.deform.as_ref().and_then(|d| d.asset.map(|asset| (asset,d.node)));
                root.local *= draw.local;
                let world = nodes[root.frame()].world * root.local;
                let mut value = source_objects[original as usize];
                value.model = world;
                value.previous_model = world;
                value.next_model = world;
                value.opacity[1] = id as f32;
                value.metadata[3] = root.instance_index.unwrap_or(0);
                value.metadata[0] = object_groups;
                value.metadata[1] =
                    (if buffers::node_collapsed(&nodes, node) {0} else {buffers::node_visibility_mask(&nodes, node)}) & root.imported_visibility | buffers::node_matte_flags(&nodes,node);
                objects.push(value);
                roots.push(root);
            }
            draw.object = first;
            draw.instances = first..objects.len() as u32;
        }

        // A scene edit reinstalls these records. Animated imported visibility and
        // computed placements retain the per-event traversal. A surface samples
        // a transmission event only through a transmissive (or hair) response,
        // so without one an object's transmission visibility reaches no event.
        let event_mask = connection_events(draws.iter().any(|draw|
            materials[draw.material].transmissive || materials[draw.material].hair));
        let fixed_visibility = !animation.targets().any(|target| matches!(target,
            vork_scene::TrackTarget::Node {property:vork_scene::NodeProperty::Visibility(_),..}
            | vork_scene::TrackTarget::Imported {property:vork_scene::NodeProperty::Visibility(_),..}));
        let root_mask = |root: &MeshRoot| buffers::node_visibility_mask(&nodes, root.node) & root.imported_visibility;
        let fixed_roots = fixed_visibility && roots.iter().all(|root| {
            root.imported_pose.is_none() && !nodes[root.node].dynamic
                && !crate::compute::places_instances(input,&nodes[root.node].node)
        });
        let shared_connection_visibility = fixed_roots
            && roots.iter().all(|root| rays_agree(root_mask(root), event_mask));
        // Shadow connections see both faces. A replayed continuation's closest
        // hit gives the same blocker only when its ray mask and sidedness agree
        // for every object either ray can see.
        let shared_lamp_visibility = fixed_roots
            && roots.iter().all(|root| rays_agree(root_mask(root), REPLAY_VISIBILITY))
            && draws.iter().all(|draw| materials[draw.material].record.tag[2] & constants::FLAG_DOUBLE_SIDED != 0
                || draw.instances.clone().all(|object| root_mask(&roots[object as usize]) & REPLAY_VISIBILITY == 0));
        timing.begin("plan transport and draw layouts");
        let object_ids = segmentation.metadata();
        let mut static_resources = StaticResources::default();
        let uploaded_pages = static_resources.upload_geometry_pages(
            geometry_pages, options.previous_resources.as_ref(), &r.device, &r.errors, geometry_rays,
            expanded_point_budget.device_room(r.device_memory),
        )?;
        for draw in &mut draws {
            if let Some(page) = draw.geometry_page {
                let [attributes, vertices, indices] = &uploaded_pages[page];
                draw.vertices = vertices.clone();
                draw.attributes = attributes.clone();
                draw.indices = indices.clone();
            }
        }
        drop(uploaded_pages);
        for (index, node) in embedded.iter().enumerate() {
            ensure!(
                node_names
                    .insert(node.node.name.clone(), nodes.len() + index)
                    .is_none(),
                "imported node name {:?} is ambiguous",
                node.node.name
            );
        }
        // Imported asset cameras remain selectable, but do not make the authored
        // scene camera ambiguous. Authored nodes precede imports for default selection.
        let authored_camera_count = nodes
            .iter()
            .filter(|n| matches!(n.node.kind, NodeKind::Camera { .. }) && !n.node.is_session_view())
            .count();
        for node in &mut embedded {
            if let Some((asset, _, _, _)) = node.embedded { node.dynamic |= assets[asset].animated(); }
        }
        nodes.extend(embedded);
        if !imported_camera_materials.is_empty() {
            let imported: vork_scene::Scene=serde_json::from_value(serde_json::json!({"version":2,"nodes":[],"materials":imported_camera_materials,"render":{"resolution":render.resolution}}))?;
            let camera_views=crate::camera_program::views(input,&nodes,&animation,&options.initial_time,&planned_image_order);
            let mut added=crate::camera_program::install(r,&imported,&mut nodes,base,&camera_views)?;
            for camera in &mut added {camera.offset=material_words.len();material_words.extend_from_slice(&camera.words);}
            camera_programs.extend(added);
            slang.camera=Some(std::sync::Arc::new(crate::camera_program::native(&mut camera_programs)));
        }
        // Resolve only the omitted start camera, after buffers and clips are compiled.
        // Use the same ordered layer sampling as every rendered frame.
        if render.camera.is_none() {
            render.camera = animation.start_camera(&render, &options.initial_time);
        }
        let camera = nodes
            .iter()
            .position(|n| {
                matches!(n.node.kind, NodeKind::Camera { .. })
                    && match render.camera.as_deref() {
                        Some(name) => n.node.name == name,
                        None => !n.node.is_session_view(),
                    }
            })
            .context("install requires a camera matching render.camera")?;
        ensure!(
            render.camera.is_some() || authored_camera_count <= 1,
            "a scene with {authored_camera_count} authored cameras requires render.camera, --set camera=NAME, or a session render with \"set\":{{\"camera\":\"NAME\"}}"
        );
        // Instances with a time offset phase animated materials as they phase motion:
        // each (record, offset) pair gets its own record copy, written at time + offset.
        let material_inputs = animation.material_inputs();
        let animated: std::collections::BTreeSet<usize> = material_inputs
            .iter()
            .filter_map(|(material, _)| native_ids.get(material).copied())
            .collect();
        let mut phased = std::collections::BTreeMap::<(usize, u32), usize>::new();
        for draw in draws.iter().filter(|d| animated.contains(&d.material)) {
            for object in draw.instances.clone() {
                let offset = roots[object as usize].time_offset;
                if offset != 0. {
                    phased
                        .entry((draw.material, offset.to_bits()))
                        .or_insert_with(|| {
                            let mut material = materials[draw.material].clone();
                            if material.record.tag[0] != 0 {
                                let record = &animated_program_records[&material.record.tag[3]];
                                material.record.tag[3] = record.append(&mut material_words);
                            }
                            materials.push(material);
                            materials.len() - 1
                        });
                }
            }
        }
        // Material tracks write the record of their material, wherever it is used.
        {
            let records: Vec<_> = materials.iter().map(|m| m.record).collect();
            let records: &[u8] = bytemuck::cast_slice(&records);
            for target in material_inputs {
                if matches!(input.materials[&target.0].implementation(), vork_scene::v2::MaterialImplementation::Source(_)) { continue; }
                let mut slots = vec![];
                if let Some(&slot) = native_ids.get(&target.0) {
                    slots.push((slot, 0.));
                    slots.extend(
                        phased
                            .iter()
                            .filter(|((s, _), _)| *s == slot)
                            .map(|(&(_, bits), &copy)| (copy, f32::from_bits(bits))),
                    );
                }
                let offsets: std::collections::HashMap<_, _> = slots.iter().copied().collect();
                let slots: Vec<usize> = slots.iter().map(|s| s.0).collect();
                let bindings = materials::track_targets((&target.0, &target.1), &slots, records)?
                    .into_iter()
                    .map(|(slot, parameter, value)| animation::MaterialBinding {
                        slot,
                        parameter,
                        storage: None, enum_tokens: None,
                        default: animation::Sample::numeric(value),
                        offset: offsets[&slot],
                    })
                    .collect();
                animation.bind_material(&target, bindings)?;
            }
        }
        // Non-OpenPBR consumers resolve words after the table's final placement.
        for target in animation.material_inputs() {
            if matches!(input.materials[&target.0].implementation(), vork_scene::v2::MaterialImplementation::Source(_)) {
                animation.bind_material(&target, vec![])?;
            }
        }
        animation.mark_nodes(&mut nodes, camera)?;
        buffers::validate_subtree_placement_tracks(&nodes, &animation)?;
        // A program's `time` input is its node's local time (rule 7), which programs cannot read yet:
        // a program that reads `time` under a node clock is refused with one line.
        for (index, node) in nodes.iter().enumerate().filter(|(index, _)| animation.under_clock(*index)) {
            let refuse = |what: String| anyhow::anyhow!("node {:?}: {what} reads time, and a program's time under a node clock is not in this release; key its inputs instead", node.node.name);
            let materials: Vec<&String> = match &node.node.kind {
                NodeKind::Mesh { materials, .. } => materials.iter().collect(),
                NodeKind::Asset { materials, nodes, .. } => vork_scene::AssetNodeOverrides::material_names(materials, nodes).collect(),
                _ => Vec::new(),
            };
            for material in materials {
                if let (Some(programs), Some(instance)) = (programs.as_ref(), programs::instance(input, material)?) {
                    if programs.reads_time(&instance) { return Err(refuse(format!("material {material:?}"))); }
                }
            }
            if let Some(program) = camera_programs.iter().find(|p| p.node == index && p.uses_time) {
                return Err(refuse(format!("camera material {:?}", program.material)));
            }
            if environment.node == Some(index) && environment.uses_time() { return Err(refuse("the environment program".into())); }
            if environment.node == Some(index) && medium.as_ref().is_some_and(|m| m.native.time_dependent) { return Err(refuse("the medium program".into())); }
        }
        let targets = crate::targets::Plan::compile(&mut nodes)?;
        for asset in &mut assets {asset.bind_rig_inputs(&targets);}
        animation.finish_asset_bindings()?;
        let mut samples = animation.samples();
        let mut values = crate::values::sample_storage(&nodes);
        let mut worlds = nodes.iter().map(|node| node.world).collect::<Vec<_>>();
        // Reference sampling coordinates use the canonical pose, including
        // camera targets, rather than the still call's seek time.
        let (probe_frame,probe_eyes) = if automatic_probes && render.settings.integrator.probe_volume().is_some() {
            let mut canonical_samples=animation.samples();
            let mut canonical_values=crate::values::sample_storage(&nodes);
            let mut canonical_worlds=worlds.clone();
            crate::values::sample_pose(&nodes,&assets,&animation,&targets,&environment,0.,
                &mut canonical_samples,&mut canonical_values,&mut canonical_worlds)?;
            let canonical_objects=objects.iter().zip(&roots).map(|(object,root)| {
                let mut object=*object;object.model=root.world(&canonical_worlds);object
            }).collect::<Vec<_>>();
            let eyes=nodes.iter().enumerate().filter(|(_,n)|matches!(n.node.kind,NodeKind::Camera {..}))
                .map(|(i,_)|canonical_worlds[i].w_axis.truncate()).collect::<Vec<_>>();
            (Some(crate::probes::placement::Frame::for_camera(&nodes[camera],canonical_worlds[camera],&draws,&canonical_objects,&render)),Some(eyes))
        } else {(None,None)};
        crate::values::sample_pose(&nodes, &assets, &animation, &targets, &environment, options.initial_time.clone(),
            &mut samples, &mut values, &mut worlds)?;
        for (node, world) in nodes.iter_mut().zip(&worlds) { node.world = *world; }
        if scene_inputs && !options.simulation_outputs_only && !render.settings.integrator.is_path()
            && !render.settings.center_lighting {
            let active = animation.camera_at_request(&options.initial_time, camera)?;
            let animated = animation.material_inputs();
            for program in &camera_programs {
                let index = program.node;
                let node = values[index].as_ref().unwrap_or(&nodes[index]);
                if animation.absent(&samples, index) || crate::camera_program::calibration_varies(program, node, &animated) {
                    continue;
                }
                if let Some(state) = &node.camera {
                    for [width, height] in crate::camera_program::view_resolutions(
                        input, &render, &planned_image_order, &node.node.name, index == active, index == camera,
                    ) {
                        let calibration = state.calibration(width as f32 / height as f32)?;
                        crate::camera_program::admit_raster_range(&render.settings, state, calibration,
                            worlds[index].w_axis.truncate())?;
                    }
                }
            }
        }
        // Object tables predate animation compilation; downstream bounds and probe
        // fitting must see the same evaluated placement as node/camera initialization.
        for (root, object) in roots.iter().zip(&mut objects) {
            let world = root.world(&worlds);
            object.model = world;
            object.previous_model = world;
            object.next_model = world;
        }
        // Asset contents were unknown during reservation. Opaque imports, and
        // imports without shadowed lights, retain the original shadow
        // representation after material decoding.
        let light_shadow_rays = crate::rt::installed_shadow_rays(&scene, &nodes);
        let connection_changed=transmitting_casters && (!nodes.iter().any(|node| shadowed_light(&node.node.kind)) || !draws.iter().any(|draw| {
            materials[draw.material].transmissive && draw.instances.clone().any(|object| {
                let id=roots[object as usize].node;
                buffers::node_visibility_mask(&nodes,id)&constants::RAY_SHADOW!=0
                    || crate::plan::shadow_visibility_animated(&nodes,id,&animation)
            })
        }));
        if connection_changed {
            promoted_transport=spatial_subsurface;
            if let Some(medium)=&mut medium {
                slang.medium=Some(std::sync::Arc::new(medium.native.clone()));
            }
            for view in std::iter::once(&mut render).chain(views.iter_mut()) {
                if let Some(raster)=view.settings.integrator.raster_mut() {
                    raster.shadow_method=scene.render.settings.integrator.shadow_method();
                }
            }
        }
        if !reflecting_lit_materials.is_empty() && views.iter().any(|view|
            view.settings.approximate_path_looks && view.settings.integrator.reflections()==Some(vork_scene::Reflections::Environment))
        {
            crate::warnings::approximated("lit_environment_reflections",
                serde_json::json!({"materials":reflecting_lit_materials,"stage":"lit","reflections":"environment"}),
                "Environment reflections shade reflecting lit outputs with world light. Use std/final or std/path for reflections of scene geometry.".into());
        }
        let limits = r.device.limits();
        // Captures share this installed light_plan. Media also consumes map transport.
        // The profile resolution is a quality floor. Large authored views and
        // captures need correspondingly sized maps, bounded by the actual GPU.
        let fibre_view_side=std::iter::once(render.resolution).flatten().max().unwrap_or(1);
        let mut light_plan = LightPlan::logical(&nodes, &limits, medium.is_some(), &animation.animated_radii(), render.settings.max_direct_lights)?;
        // Volume-only lights depend on the installed medium. Check their files
        // together with every other retained face before installing the images.
        let face_paths = light_plan.nodes.iter().filter_map(|&id| {
            let NodeKind::Light {face_image: Some(name), ..} = &nodes[id].node.kind else { return None };
            input.images.get(name)?.file.as_ref().map(|file| base.join(file))
        }).collect::<std::collections::BTreeSet<_>>();
        let face_errors = face_paths.into_iter().filter_map(|path|
            opened.files.source(&path).open_regular().err().map(|e| format!("{}: {e}",path.display()))
        ).collect::<Vec<_>>();
        anyhow::ensure!(face_errors.is_empty(), "restore required rectangle face images: {}", face_errors.join(", "));
        light_plan.light_groups = active_light_groups.clone();
        slang.no_local_surface_sources = light_plan.capacity() == 0;
        // Analytic light spheres still use implicit path tracking when controls are requested.
        effects.implicit |= effects.path && allocation_dependencies.controls() && light_plan.camera_spheres;
        if let Some(medium) = &mut medium {
            // Keep animated/imported reservations: an empty installed plan is
            // the proof, not the current frame's zero light count or energy.
            slang.medium=Some(std::sync::Arc::new(medium.native.clone()));
        }
        light_plan.blackbody = crate::light_temperature::table(r, &nodes)?;
        ensure!(r.device.features().contains(wgpu::Features::BUFFER_BINDING_ARRAY),
            crate::gpu_memory::DeviceLimit("shadow depth-bounds tables require buffer binding arrays on this backend".into()));
        // Thin and solid interfaces use the same scene continuation. Refine
        // transport against installed materials, independently of solid occupancy.
        let has_transmission = draws.iter().any(|draw| materials[draw.material].transmissive);
        // Only thin interfaces can reach the opaque receiver at zero depth.
        if let Some(raster) = render.settings.integrator.raster_mut()
            && raster.refraction == vork_scene::Refraction::Screen
            && raster.transmission_bounces == 0
            && !draws.iter().any(|draw| materials[draw.material].thin_receiver(&animated_inputs))
        {
            raster.refraction = vork_scene::Refraction::Environment;
        }
        let ray_refraction = requested_refraction && has_transmission;
        slang.ray_refraction = ray_refraction;
        slang.no_screen_refraction = render.settings.integrator.raster()
            .is_some_and(|r| r.refraction == vork_scene::Refraction::Environment || !has_transmission);
        slang.no_solid_transmission_bounces = !ray_refraction
            && render.settings.integrator.raster().is_some_and(|r| r.transmission_bounces == 0);
        let mut ray_shadows = light_shadow_rays || ray_refraction || effects.probes || promoted_transport || program_trace || compute_trace;
        let mut rays = other_ray_options || ray_refraction || light_shadow_rays || promoted_transport || program_trace || compute_trace;
        // Refine imported reservations against the same decoded material table
        // used by the graph. Keep the preflight conservative only until here.
        // Mesh emission is a medium light source even when no other effect
        // requested scene rays. Reuse the installed source and hit tables.
        let medium_sources=medium.as_ref().is_some_and(|m|!m.native.scattering_free) && draws.iter().any(|draw| crate::emitters::has_sampleable_surface(draw)
            && materials[draw.material].physical_emitter() && draw.instances.clone().any(|object| {
                let root=&roots[object as usize];let node=root.node;
                let visible_track=std::iter::successors(Some(node),|&id|nodes[id].parent).any(|id|animation.targets().any(|target|matches!(target,
                    vork_scene::TrackTarget::Node {node,property:vork_scene::NodeProperty::Visibility(vork_scene::Ray::All)} if *node==nodes[id].node.name)));
                let imported_track=root.imported_pose.is_some() && animation.targets().any(|target|matches!(target,
                    vork_scene::TrackTarget::Imported {asset,property:vork_scene::NodeProperty::Visibility(vork_scene::Ray::All),..} if *asset==nodes[node].node.name));
                (buffers::node_visibility_mask(&nodes,node)&constants::RAY_VOLUME!=0 || visible_track)
                    && (root.imported_visibility&constants::RAY_VOLUME!=0 || imported_track)
                    && (objects[object as usize].metadata[1]&constants::RAY_VOLUME!=0
                        || visible_track || imported_track || nodes[node].dynamic)
            }));
        rays |= medium_sources;
        ray_shadows |= medium_sources;
        let transport_needed=allocation_dependencies.beauty || allocation_dependencies.coverage || allocation_dependencies.aovs
            || allocation_dependencies.catcher || allocation_dependencies.light_groups || allocation_dependencies.noisy_image || allocation_dependencies.crypto || allocation_dependencies.path_passes()
            || ((effects.implicit || (effects.path && allocation_dependencies.controls())) && !options.simulation_outputs_only);
        if !transport_needed {
            effects.path=false; effects.subsurface=false; effects.fibre=false;
            slang.ray_refraction=false; slang.connection_transmission=false;
            slang.medium=None;
        }
        // This is the lowered/compiled proof, including imported and program alpha.
        // Resolve it before choosing the shared opaque pipeline registry.
        slang.unit_ior = !crate::proofs::Group::Response.disabled() && materials.iter().all(|material|!material.weighted_ior());
        slang.unit_boundary_ior = !crate::proofs::Group::Response.disabled() && materials.iter().filter(|material|material.transmissive).all(|material|!material.weighted_ior());
        slang.no_gltf_tint = !crate::proofs::Group::Response.disabled() && materials.iter().all(|material|!material.gltf_tint());
        slang.native_curves = draws.iter().any(|draw|draw.curves.is_some());
        slang.triangle_flight &= !slang.native_curves;
        slang.procedural_hits = slang.native_curves || draws.iter().any(|draw|draw.procedural_points.is_some());
        for draw in &draws {
            let Some(points) = &draw.procedural_points else { continue };
            if !materials[draw.material].solid_transmission() { continue; }
            use crate::procedural_points::Primitive;
            match points.primitive {
                Primitive::Sphere => {}
                Primitive::Disc => anyhow::bail!("point_shape disc has no closed dielectric boundary; set geometry_thin_walled: true or use sphere points or a closed triangle mesh"),
                Primitive::Gaussian => anyhow::bail!("Gaussian splats have no closed dielectric boundary; use a closed triangle mesh or a thin-walled std/openpbr material"),
            }
        }
        slang.no_points = !draws.iter().any(|draw|draw.exit_geometry.as_ref().is_some_and(|g|!g.point_centers.is_empty()));
        let mut installed_materials: Vec<_> = materials.iter().map(materials::PendingMaterial::finish).collect();
        // Pick the stage from the original facts before widening the response keys.
        // Deferred dispersion uses the general spectral response even for otherwise base-only materials.
        use crate::slang_forward::SurfaceResponse;
        let response = materials::installed_features(&installed_materials);
        let has_subsurface = response & materials::FEATURE_SUBSURFACE != 0;
        let scattering_fits = environment::Environment::scattering_volume(r, scene_inputs, &installed_materials);
        let can_use_base = !dispersion_only && !crate::proofs::Group::Response.disabled()
            && slang.triangle_flight && !slang.procedural_hits;
        let layers = materials::FEATURE_COAT | materials::FEATURE_FUZZ
            | materials::FEATURE_SUBSURFACE | materials::FEATURE_TRANSMISSION;
        slang.surface_response = if crate::proofs::Group::Stages.disabled() || response & materials::FEATURE_FILM != 0 {
            SurfaceResponse::Full
        } else if can_use_base && response & layers == 0 {
            SurfaceResponse::Base
        } else {
            SurfaceResponse::NoFilm
        };
        // Retain the same proof per material before response keys widen. Later
        // restrictions on triangle flight apply to traversal, not this proof.
        let base_materials = (cfg!(target_os="macos") && can_use_base
            && slang.surface_response == SurfaceResponse::NoFilm && slang.propagation.is_none())
            .then(|| installed_materials.iter().map(|m|
                materials::installed_features(std::slice::from_ref(m)) & layers == 0
            ).collect::<Vec<_>>());
        if crate::proofs::Group::Response.disabled() {
            use crate::forward_variant::*;
            for material in &mut installed_materials {
                material.features |= FEATURE_COAT | FEATURE_FUZZ | FEATURE_TINT | FEATURE_FILM
                    | FEATURE_ANISOTROPY | FEATURE_COAT_ANISOTROPY | FEATURE_WEIGHTED_IOR;
            }
        }
        // Volume continuations can reach the carrier through its occupancy mask.
        // The general triangle traversal skips medium-only carriers. A volume
        // scatter consumes a bounce, so only actual surfaces can add null rounds.
        let triangle_transport = !crate::proofs::Group::Coverage.disabled() && slang.triangle_flight
            && !slang.procedural_hits && !program_trace && !crate::catcher::has_catchers(input);
        slang.opaque_transport_surfaces = triangle_transport && draws.iter().all(|draw| {
            let material = &installed_materials[draw.material];
            material.medium_boundary || (!material.surface_coverage && !materials[draw.material].transmissive)
        });
        slang.triangle_flight &= !slang.procedural_hits && !draws.iter().any(|draw| installed_materials[draw.material].medium_boundary);
        slang.native_triangle_closest = triangle_transport && slang.triangle_flight && !medium_sources;
        slang.closest_filter_programs = draws.iter().map(|draw| &installed_materials[draw.material])
            .filter(|material| material.closest_coverage == materials::ClosestCoverage::Filtered)
            .map(|material| material.program).collect();
        slang.camera_table_attributes = draws.iter().any(|draw| {
            let material = &installed_materials[draw.material];
            material.program == 0 && material.table_attribute_slots != 0
        });
        slang.surface_coverage = draws.iter().any(|draw|installed_materials[draw.material].surface_coverage);
        slang.evaluated_coverage = rays && draws.iter().any(|draw| {
            crate::rt::uses_evaluated_coverage(draw, &installed_materials[draw.material])
        });
        slang.attribute_coverage = attributes != 0 && draws.iter().any(|draw|installed_materials[draw.material].coverage_inputs == materials::CoverageInputs::Attribute);
        slang.connection_transmission = rays && (draws.iter().any(|draw|materials[draw.material].transmissive) || input.geometry.values().any(|g|matches!(g.topology,vork_scene::v2::Topology::Implicit)));
        // Field carriers are absent from the triangle ray masks. Their exact
        // crossing walk owns absorption; triangle containment cannot find them.
        slang.no_shadow_containment=!crate::proofs::Group::Constant.disabled() && !draws.iter().any(|draw| {
            if !materials[draw.material].solid_absorption() {return false;}
            let node=&nodes[roots[draw.object as usize].node].node;
            !matches!(&node.kind,NodeKind::Mesh {geometry,..} if matches!(input.geometry[geometry].topology,vork_scene::v2::Topology::Implicit))
        });
        // Reuse the proven overlap capacity before launching shader compilation.
        // Compute placement is not installed yet; reserve all domains when it
        // can change placements. Ordinary animation/deformation is already known.
        let shadow_solids=if rays {crate::passes::path::solids_for(&draws,&roots,|m|materials[m].solid_transmission())?} else {Default::default()};
        let pane_geometry = effects.path && slang.connection_transmission && slang.triangle_flight
            && !slang.procedural_hits && slang.medium.is_none() && slang.propagation.is_none()
            && draws.iter().any(|draw| materials[draw.material].pane_candidate()
                && draw.instances.clone().any(|row| shadow_solids.boundaries[row as usize] != u32::MAX)
                // Both pane crossings require constant vertex normals on the hit triangle.
                // Runtime geometry can acquire a flat face after installation.
                && (draw.computed || draw.deform.is_some()
                    || programs.as_ref().is_some_and(|p| p.displaces(materials[draw.material].record.tag[0]))
                    || draw.exit_geometry.as_ref().is_none_or(|geometry| {
                        let first = draw.primitive_start as usize * 3;
                        geometry.indices[first..first + draw.count as usize].chunks_exact(3).any(|face| {
                            let normal = geometry.vertices[face[0] as usize].NORMAL;
                            face[1..].iter().all(|&i| geometry.vertices[i as usize].NORMAL == normal)
                        })
                    })));
        // Retain the suns whose power can affect the installed Surface.
        let pane_suns: Vec<_> = light_plan.nodes.iter().copied().filter(|&id| {
            if !pane_geometry { return false; }
            let NodeKind::Light { shape: vork_scene::LightShape::Sun, .. } = &nodes[id].node.kind else { return false };
            let events = constants::RAY_DIFFUSE | constants::RAY_SPECULAR | constants::RAY_TRANSMISSION;
            let animated = nodes[id].dynamic;
            links.illuminates(id).all && links.shadowed_by(id).all && crate::rt::traces_shadows(&nodes[id].node.kind)
                && (animated || buffers::node_visibility_mask(&nodes, id) & events == events)
        }).collect();
        slang.pane_connection = pane_suns.iter().any(|&id| {
            let NodeKind::Light { energy, color, .. } = &nodes[id].node.kind else { unreachable!() };
            nodes[id].dynamic || lights::sun_powered(*energy, *color)
        });
        slang.thin_sheet_connection = effects.path
            && slang.connection_transmission
            && slang.propagation.is_none()
            && medium.is_none()
            && draws.iter().any(|draw| materials[draw.material].rough_thin_transmission());
        let pane_materials: Vec<bool> = if slang.pane_connection {
            materials.iter().map(|material| material.pane_candidate()).collect()
        } else { Vec::new() };
        // Retain the closure proof before compiling capacity-specialized shadows.
        use crate::passes::path::{SolidClosure, prove_solid_closure};
        let moving_positions = |draw: &Draw, node: usize| {
            if programs.as_ref().is_some_and(|p| p.displaces(materials[draw.material].record.tag[0])) {
                return None;
            }
            if draw.computed {
                let NodeKind::Mesh { geometry, .. } = &nodes[node].node.kind else { return None; };
                let name = options.admitted.simulated_visuals
                    .get(&nodes[node].node.name)
                    .and_then(|paths| paths.get(""))
                    .map_or(geometry.as_str(), |visual| visual.geometry.as_str());
                let g = &input.geometry[name];
                if g.count.is_some() || g.status.is_some() { return None; }
                return Some(draw.deform.is_some() || crate::computed_geometry::spatial(input, g));
            }
            Some(draw.deform.is_some())
        };
        let glass_material = |draw: &Draw| {
            let node = roots[draw.object as usize].node;
            resolve_glass(draw, node, &nodes[node].node.kind, materials[draw.material].known_solid_transmission())
        };
        let known_glass = |draw: &Draw| {
            let m = &materials[draw.material];
            (glass_material(draw).is_some(), m.record.tag[0] != 0 && m.solid_transmission())
        };
        let shadow_closure = prove_solid_closure(&shadow_solids, &draws, &roots, known_glass, moving_positions);
        let validation_solids;
        let validation_closure;
        let (closure_solids, closure) = if rays && !render.settings.object_grey {
            (&shadow_solids, &shadow_closure)
        } else {
            // No ray queries are required to validate a mesh. Clay may also
            // omit the very glass that needs validation.
            validation_solids = crate::passes::path::solids_for_draws(&draws, &roots, |draw| glass_material(draw).is_some())?;
            validation_closure = prove_solid_closure(&validation_solids, &draws, &roots, known_glass, moving_positions);
            (&validation_solids, &validation_closure)
        };
        if closure.iter().any(SolidClosure::has_issues) {
            let mut affected = std::collections::BTreeMap::new();
            for draw in &draws {
                if draw.implicit.is_some() || draw.exit_geometry.as_ref().is_none_or(|g| !g.point_centers.is_empty() && g.point_normals.is_empty()) {
                    continue;
                }
                let Some(material) = glass_material(draw) else { continue; };
                let node_id = roots[draw.object as usize].node;
                if let Some((issues, missing_ranges)) = draw.instances.clone().find_map(|row| {
                    let solid = closure_solids.boundaries[row as usize] as usize;
                    let proof = closure.get(solid)?;
                    Some((proof.issues_on(draw)?, proof.missing_ranges))
                }) {
                    let child = (draw.gltf_path.len() > 0).then_some(&draw.gltf_node);
                    affected.entry((node_id, material, child)).or_insert_with(Vec::new).push((issues, missing_ranges));
                }
            }
            // Repeated objects usually bind the same groups of a shared mesh.
            // Summarize each set of range issues once, including shells spanning groups.
            let mut summaries = std::collections::HashMap::new();
            for ((node_id, material, child), groups) in affected {
                let key: Vec<_> = groups.iter().map(|(g, missing)| (g.as_ptr(), *missing)).collect();
                let (open, inverted, ambiguous, unclassified) = *summaries.entry(key).or_insert_with(|| {
                    let mut seen = std::collections::HashSet::new();
                    let (mut open, mut inverted, mut ambiguous) = (None::<crate::passes::path::OpenEdges>, None, None);
                    let mut unclassified = None;
                    for (issues, missing_ranges) in groups {
                        for issue in issues {
                            if !seen.insert(std::sync::Arc::as_ptr(issue)) { continue; }
                            if !missing_ranges && let Some(edges) = issue.open {
                                if let Some(existing) = &mut open { existing.merge(edges); } else { open = Some(edges); }
                            }
                            if !missing_ranges && ambiguous.is_none() { ambiguous = issue.ambiguous_edge; }
                            if let Some(point) = issue.inverted_at {
                                let category = if issue.cavity_unverified || missing_ranges {
                                    &mut unclassified
                                } else {
                                    &mut inverted
                                };
                                category.get_or_insert((0usize, point)).0 += 1;
                            }
                        }
                    }
                    (open, inverted, ambiguous, unclassified)
                });
                let node = &nodes[node_id].node;
                let object = if node.name.is_empty() {
                    crate::raster_admission::node_label("", node, &input.origins)
                } else {
                    format!("object `{}`", node.name)
                };
                let location = child.map_or_else(String::new, |(index,name)| format!(" Imported child `{name}[{index}]`."));
                let warn = |code, detail| crate::warnings::first_approximation(code,
                    serde_json::json!({"node": node.name, "node_index": node_id, "material": material, "child": child}),
                    format!("{object} uses solid glass material `{material}` {detail}{location}"));
                for (summary, code, uncertainty) in [
                    (inverted, "inverted_solid_transmission", ""),
                    (unclassified, "unverified_glass_cavity", " The containment check could not determine whether these inward-facing surfaces are intentional cavity walls."),
                ] {
                    let Some((count, point)) = summary else { continue; };
                    let shells = if count == 1 { "shell" } else { "shells" };
                    warn(code, format!("on authored geometry with negative signed volume ({count} inward-wound {shells}). One location is {point:?} in mesh-local coordinates. Flip the triangle winding and normals of any inward-wound outer glass wall. An intentional cavity wall should face inward.{uncertainty}"));
                }
                if let Some((count, [a,b])) = ambiguous {
                    warn("ambiguous_solid_transmission", format!("on an authored base mesh whose winding cannot be verified at {a:?} to {b:?} in mesh-local coordinates ({count} incident triangles). Separate touching shells and make sure each edge has two oppositely wound faces."));
                }
                if let Some(edges) = open {
                    let count = edges.count;
                    let examples = edges.samples.iter().take(count).map(|[a,b]| format!("{a:?} to {b:?}")).collect::<Vec<_>>().join(", ");
                    warn("open_solid_transmission", format!("on an open surface in the authored base mesh. The connected base surfaces using this material have {count} open edges, including {examples} in mesh-local coordinates. Close the mesh, or set geometry_thin_walled: true for a single sheet, if the opening persists in the evaluated shape."));
                }
            }
        }
        for draw in &mut draws {
            if let Some(deform) = &mut draw.deform { deform.diagnostic_positions = None; }
        }
        for (root, &owner) in roots.iter_mut().zip(&shadow_solids.owners) {
            root.closed_solid = shadow_closure.get(owner as usize).is_some_and(|proof| proof.closed);
        }

        // Only absorbing domains enter containment. Clear transmitting solids
        // still need the closure proof above for camera occupancy, but must not
        // reserve shadow records (especially with unrelated compute placement).
        timing.begin("bound dielectric shadow occupancy");
        let contained=if shadow_solids.count==0 {Default::default()}
            else {crate::passes::path::solids_for(&draws,&roots,|m|materials[m].solid_absorption())?};
        slang.shadow_capacity=if nodes.iter().any(|n|crate::compute::places_instances(input,&n.node)) {contained.count}
            else {crate::passes::path::occupancy(&contained,&draws,&roots,&nodes,&objects,None,&animation,&targets).overlap};
        // The same installed fact selects both the candidate evaluator and
        // the hit tables it reads, including shadow-only raster views.
        let program_coverage = medium_sources
            || slang.full_candidate_inputs(programs.as_ref().and_then(|p|p.native.as_ref()).is_some_and(|p|p.capabilities.coverage))
            || (effects.fibre && rays);

        if let Some(medium)=&mut medium {
            medium.native.mesh_sources=medium_sources;
            // Imported lights are resolved here. Their shapes stay fixed across poses.
            medium.native.local_lights=nodes.iter().any(|node| matches!(
                node.node.kind, NodeKind::Light { shape: vork_scene::LightShape::Point
                    | vork_scene::LightShape::Spot | vork_scene::LightShape::Rectangle
                    | vork_scene::LightShape::Ellipse, .. }
            ));
            medium.native.punctual_lights=nodes.iter().any(|node| matches!(
                node.node.kind, NodeKind::Light { shape: vork_scene::LightShape::Point | vork_scene::LightShape::Spot, .. }
            ));
        }
        // Imported assets reserve possible light connections before their contents
        // are known. Enforce transport requirements only after that reservation
        // has been refined against the actual lights and material draws.
        ensure!(!light_shadow_rays || r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            crate::gpu_memory::DeviceLimit("effect unavailable: light shadows need hardware ray queries; use a ray-query capable adapter".into()));
        if promoted_transport {
            ensure!(r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY | crate::rt::HIT_BUFFER_FEATURES),
                crate::gpu_memory::DeviceLimit("surface transport needs mesh-thickness or RGB light-connection ray queries and hit buffers; use a GPU supporting ray queries".into()));

        }
        let coverage_hits = program_coverage || slang.evaluated_coverage;
        ensure!(!rays || !coverage_hits || r.device.features().contains(crate::rt::HIT_BUFFER_FEATURES), crate::gpu_memory::DeviceLimit("ray material visibility requires storage buffer binding arrays".into()));
        (slang.textures,slang.samplers)=textures.counts()?;
        let descriptor_elements=u64::from(slang.textures)+u64::from(slang.samplers)
            +u64::from(crate::passes::decoupled::EVALUATION_PAGES)
            +u64::from(constants::VISIBILITY_REFLECTION_WORDS)+u64::from(constants::RAY_HIT_BUFFERS)+crate::camera_native::TABLES.iter().map(|t|t.resources.len() as u64).sum::<u64>();
        ensure!(slang.samplers <= limits.max_binding_array_sampler_elements_per_shader_stage,
            crate::gpu_memory::device_limit("scene material samplers", format_args!("{} samplers",slang.samplers), format_args!("max_binding_array_sampler_elements_per_shader_stage={}",limits.max_binding_array_sampler_elements_per_shader_stage), "reuse material image samplers or reduce material image inputs"));
        ensure!(descriptor_elements <= u64::from(limits.max_binding_array_elements_per_shader_stage),
            crate::gpu_memory::device_limit("scene material/ray tables", format_args!("{descriptor_elements} descriptors"), format_args!("max_binding_array_elements_per_shader_stage={}",limits.max_binding_array_elements_per_shader_stage), "reduce material image inputs or geometry buffer pool sizes"));
        // The shared builtin registry is point-capable. Preserve the no-point
        // proof by using the scene-keyed registry for its lean hit variants.
        let builtin=!slang.procedural_hits && !slang.software_raster && !slang.no_points && propagation.is_none() && !spectral && camera_programs.is_empty() && slang.environment.is_none() && programs.is_none() && medium.is_none()
            && !ray_shadows && !slang.ray_refraction && !slang.connection_transmission && !slang.surface_coverage && !effects.denoise && !effects.probes && render.aovs.is_empty()
            && slang.attributes==0 && slang.textures==vork_slang::registry::MATERIAL_TEXTURE_CAPACITY && slang.samplers==vork_slang::registry::MATERIAL_SAMPLER_CAPACITY;
        // Material bindings can be prepared before kernel planning. The final
        // registry creates the same descriptor layout from these installed facts.
        let mat_layout=r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some("material"),entries:&pipelines::material_entries_for(slang.textures.max(1),slang.samplers.max(1))});
        for d in &draws {
            if let Some(a) = &d.deform {
                if a.native.is_none() {
                    assets[a.asset.expect("glTF deformation has an asset")].active = true;
                }
            }
        }
        timing.begin("pack material and slot tables");
        // One immutable storage array in the scene material table.
        // Keep a sentinel for scenes without geometry (zero-sized bindings are invalid).
        // Texture taps follow the program words; identical tap lists share words.
        let mut tap_offsets = std::collections::HashMap::<Vec<u32>, u32>::new();
        let modes = crate::photon_bounds::CasterModes::new(&render);
        let mut records = Vec::with_capacity(materials.len().max(1));
        let mut bucket_keys = Vec::with_capacity(materials.len());
        let mut any_authored = false;
        for (material, installed) in materials.iter().zip(&installed_materials) {
            use crate::forward_variant::*;
            let record = material.record;
            let features = installed.features;
            let possible = [
                features & FEATURE_COAT != 0, features & FEATURE_FUZZ != 0,
                features & FEATURE_FILM != 0, features & FEATURE_TRANSMISSION != 0,
                installed.subsurface, features & FeatureMask::from(SHADING_METAL) != 0
                    && !material.zero_surface_metal,
            ];
            let mask = possible.into_iter().enumerate().fold(0u8, |mask, (bit, on)| mask | (u8::from(on) << bit));
            any_authored |= record.tag[0] != 0;
            let program = if record.tag[2] & vork_slang::registry::FLAG_CONSTANT_SURFACE != 0 { 0 } else { record.tag[0] };
            // Material identity keeps the inputs to light-family selection together.
            // Adjacent materials share callable and closure features where possible.
            bucket_keys.push((program == 0, program, mask, bucket_keys.len()));
        }
        bucket_keys.sort_unstable();
        let authored = bucket_keys.partition_point(|key| !key.0);
        // Out-of-domain constant hits need authored bucket zero even without a callable.
        let reserved = u32::from(authored == 0 && any_authored);
        let authored_surface_bucket_count = authored as u32 + reserved;
        let surface_bucket_count = (materials.len() as u32 + reserved).max(1);
        // Bucket zero also receives out-of-domain constant hits. Keep it
        // general even when its regular material proves Base eligibility.
        if let Some(mut base) = base_materials && any_authored
            && !slang.pane_connection && !slang.thin_sheet_connection
        {
            if authored != 0 { base[bucket_keys[0].3] = false; }
            if base.iter().any(|&simple| simple) {
                let (calls, constants) = bucket_keys.split_at_mut(authored);
                let partition = |keys: &mut [(bool, u32, u8, usize)]| {
                    keys.sort_by_key(|key| base[key.3]);
                    keys.partition_point(|key| !base[key.3]) as u32
                };
                slang.surface_ranges = Some([
                    reserved + partition(calls),
                    authored_surface_bucket_count + partition(constants),
                ]);
            }
        }
        let mut buckets = vec![0u32; materials.len()];
        for (rank, (_, _, _, index)) in bucket_keys.into_iter().enumerate() {
            buckets[index] = rank as u32 + reserved;
        }
        for ((material, installed), bucket) in materials.iter().zip(&installed_materials).zip(buckets) {
            let mut record = material.record;
            record.extra[3] = vork_slang::registry::pack_surface_bucket(bucket, installed.subsurface);
            // Every fact it reads is final here: programs, tracks and imports are installed.
            if crate::proofs::Group::Coverage.disabled() {
                record.tag[2] &= !vork_slang::registry::FLAG_OPAQUE_BLOCKER;
            } else if installed.closest_coverage == materials::ClosestCoverage::Full
                && !material.transmissive
                && !installed.medium_boundary
            {
                record.tag[2] |= vork_slang::registry::FLAG_RASTER_OPAQUE_BLOCKER;
            }
            record.tag[2] &= !vork_slang::registry::FLAG_CONSTANT_PROGRAM_EMISSION;
            if material.emits() && material.constant_source_emission() {
                record.tag[2] |= vork_slang::registry::FLAG_CONSTANT_PROGRAM_EMISSION;
            } else if !material.emits() && record.tag[2] & vork_slang::registry::FLAG_GLTF_UNLIT == 0 {
                record.tag[2] |= vork_slang::registry::FLAG_DARK_SOURCE;
            }
            if material.null_connection() {record.tag[2] |= vork_slang::registry::FLAG_NULL_CONNECTION;}
            if installed.closest_coverage == materials::ClosestCoverage::Full
                && !installed.hair && !installed.medium_boundary
            {
                record.tag[2] |= vork_slang::registry::FLAG_FULL_COVERAGE;
            }
            record.tag[2] |= material.builtin_constant_boundary_flags(record.tag[2]);
            if modes.includes(installed) {
                record.tag[2] |= vork_slang::registry::FLAG_CAUSTIC_CASTER;
            }
            if installed.photon_receiver {
                record.tag[2] |= vork_slang::registry::FLAG_PHOTON_RECEIVER;
            }
            if !material.taps.is_empty() {
                let words: Vec<u32> = material.taps.iter().flatten().copied().collect();
                record.tag[1] = *tap_offsets.entry(words).or_insert_with_key(|words| {
                    let offset = material_words.len() as u32;
                    material_words.extend_from_slice(words);
                    offset
                });
            }
            records.push(record);
        }
        slang.gltf_dielectric_specular = crate::proofs::Group::Response.disabled() || records.iter().any(|record|
            record.tag[2] & vork_slang::registry::FLAG_GLTF_DIELECTRIC_SPECULAR != 0);
        slang.plan_surface_calls(transport.bound_surface_materials.iter()
            .filter_map(|name| native_ids.get(name)).map(|&index| &records[index]));
        if records.is_empty() {
            records.push(materials::MaterialRecord::zeroed());
        }
        let record_words =
            (records.len() * std::mem::size_of::<materials::MaterialRecord>() / 4) as u32;
        let primary_uv_table = if let Some(slot) = primary_uv_slot {
            let base = record_words.checked_add(u32::try_from(material_words.len())?)
                .context("primary UV table address overflow")?;
            material_words.extend(materials.iter().map(|material| {
                if material.uv_sources[0] != 0 { slot as u32 + 1 } else { 0 }
            }));
            base
        } else { 0 };
        for camera in &mut camera_programs {
            let start=camera.offset;
            programs::bind_inputs(&mut animation,&camera.material,&camera.program.inputs,&mut material_words[start..start+camera.words.len()],record_words as usize+start,0.)?;
            if let Some(state)=&mut nodes[camera.node].camera {state.offset=record_words as usize+start;state.words.clone_from_slice(&material_words[start..start+camera.words.len()]);}
            camera.offset+=record_words as usize;
        }
        if let Some(primary)=&environment.primary {
            ensure!(!primary.spatial || (records.len()==1 && materials.is_empty()),"spatial environments require an empty geometry table");
            programs::bind_inputs(&mut animation,&primary.material,&primary.layout,
                &mut material_words[..primary.words.len()],record_words as usize,0.)?;
        }
        for (record, material) in records.iter_mut().zip(&materials) {
            if record.tag[0] != 0 {
                record.tag[3] += record_words;
            }
            if !material.taps.is_empty() {
                record.tag[1] += record_words;
            }
        }
        if let Some(medium) = &mut medium {
            #[cfg(not(any(test, feature="test-support")))]
            let force_general=false;
            #[cfg(any(test, feature="test-support"))]
            let force_general=options.test_force_general_media;
            let static_models = roots.iter().zip(&objects).map(|(root,object)|
                (!nodes[root.node].dynamic && root.imported_pose.is_none()).then_some(object.model)
            ).collect::<Vec<_>>();
            let volume_motion = !render.settings.pinhole_instant && (animation.has_shutter_animation()
                || crate::plan::effective_shutter(&render).is_some_and(|m| m.shutter > 0.));
            medium.mesh_words(&static_models, input, &draws, &roots, &native_ids, &buffer_data, |object| {
                match &nodes[roots[object as usize].node].node.kind {
                    NodeKind::Mesh { geometry, .. } => Some(&input.geometry[geometry]),
                    _ => None,
                }
            }, stages, qualified_media && !force_general, volume_motion).with_context(|| {
                let names=stages.iter().filter(|(_,stage)|stage.medium).map(|(name,_)|name.as_str())
                    .chain(environment.settings.medium.as_deref()).collect();
                format!("medium domains: {}",medium_use_sites(&scene.nodes,&names).join(", "))
            })?;
            if slang.medium.is_some() {
                slang.medium=Some(std::sync::Arc::new(medium.native.clone()));
            }
        }
        // Only lights explicitly consuming an IES asset retain source-knot data.
        // The material-word table is shared by every radiance consumer.
        let mut faces = std::collections::HashMap::new();
        for &id in &light_plan.nodes {
            let node = &nodes[id];
            let NodeKind::Light { face_image: Some(name), .. } = &node.node.kind else { continue };
            let face = if let Some(face) = faces.get(name) { *face } else {
                let image = &input.images[name];
                let file = image.file.as_ref().context("rectangle face_image requires a still image file")?;
                let path = base.join(file);
                let bytes = opened.files.source(&path).read().with_context(|| format!("read rectangle face image {}",path.display()))?;
                let pixels = crate::texture_source::decode_light(&path,&bytes,r.device.limits().max_texture_dimension_2d,
                    image.color_space,vork_scene::v2::WorkingColorSpace::LinearRec709)
                    .with_context(|| format!("rectangle light {:?} face_image {name:?}: decode {}", node.node.name, path.display()))?.into_rgb32f();
                let mut sum = [0f64;3];
                let mut peak = [0f64;3];
                for pixel in pixels.pixels() {
                    for c in 0..3 {
                        ensure!(pixel[c].is_finite() && pixel[c] >= 0., "rectangle face image {name:?} must contain finite nonnegative RGB");
                        sum[c] += f64::from(pixel[c]);
                        peak[c] = peak[c].max(f64::from(pixel[c]));
                    }
                }
                let count = f64::from(pixels.width()) * f64::from(pixels.height());
                let mean = sum.map(|s| s/count);
                let address = record_words.checked_add(u32::try_from(material_words.len())?).context("rectangle image table overflow")?;
                let tag = if effects.path {
                    let end = u64::from(address) + 3 + pixels.as_raw().len() as u64;
                    crate::gpu_memory::storage_binding(&r.device.limits(), &format!("material table including rectangle face image {name:?}"),
                        end * 4, "reduce the face image resolution or use a device with a larger storage binding")?;
                    ensure!(address < i32::MAX as u32, "rectangle face image {name:?} exceeds the 31-bit face table word address; reduce the preceding material or image data");
                    let sampler = image.sampler();
                    let flags = u32::from(sampler.mag_filter == vork_scene::v2::MagFilter::Linear)
                        | (u32::from(sampler.wrap_s == vork_scene::v2::Wrap::Repeat) << 1)
                        | (u32::from(sampler.wrap_t == vork_scene::v2::Wrap::Repeat) << 2);
                    material_words.extend([pixels.width(),pixels.height(),flags]);
                    for pixel in pixels.pixels() {
                        for c in 0..3 {
                            let relative = if mean[c] > 0. { f64::from(pixel[c])/mean[c] } else { 0. };
                            ensure!(relative == 0. || relative >= f64::from(f32::MIN_POSITIVE),
                                "rectangle face image {name:?} exceeds the GPU contrast range. Reduce the image contrast or set the faintest texels to black");
                            material_words.push((relative as f32).to_bits());
                        }
                    }
                    address + 1
                } else { 0 };
                let face = crate::lights::FaceImage { tag, mean, angular_peak: 1.,
                    peak_ratio: std::array::from_fn(|c| if mean[c]>0. { peak[c]/mean[c] } else { 0. }) };
                faces.insert(name.clone(),face);
                face
            };
            light_plan.face_images.insert(id,face);
        }
        let mut emitter_profiles=std::collections::HashMap::new();
        slang.face_images = effects.path && !light_plan.face_images.is_empty();
        let mut profile_assets=std::collections::HashMap::<String,(u32,f32)>::new();
        for (id,node) in nodes.iter().enumerate() {
            if let NodeKind::Light { shape, image: Some(name), .. } = &node.node.kind {
                if matches!(shape,vork_scene::LightShape::Environment) {continue;}
                let (address,peak)=if let Some(address)=profile_assets.get(name) {*address} else {
                    let image=input.images.get(name).context("missing emitter profile image")?;
                    let file=image.file.as_ref().context("local emission profiles require an IES file")?;
                    let path=base.join(file);
                    let bytes = opened.files.source(&path).read().map_err(|error| crate::source_error(error.into(),
                        || vork_scene::v2::diagnostics::file_reference(&format!("{}.file", vork_scene::v2::diagnostics::member("images", name)), file, &path),
                        |error| error.context(format!("read emission profile {}",path.display()))))?;
                    let profile = crate::ies::parse(&bytes)
                        .map_err(|error| crate::texture_source::decode_context(error, "decode IES emission profile", &path))
                        .with_context(|| format!("images.{name}.file: expected LM-63 Type C photometry"))?;
                    let address=record_words+u32::try_from(material_words.len())?;
                    if effects.path { material_words.extend(profile.words()); }
                    let entry=(address, profile.radiance.iter().copied().fold(0f32,f32::max));
                    profile_assets.insert(name.clone(),entry);entry
                };
                if !approximate_path_looks {
                    ensure!(render.settings.integrator.is_path(), "light {:?}.image ({name:?}): local IES emission requires a path integrator; raster sampled-emitter integration is not installed yet", node.node.name);
                }
                if effects.path {
                    emitter_profiles.insert(id,address);
                    if slang.face_images { light_plan.profile_peaks.insert(id,peak); }
                    if let Some(face)=light_plan.face_images.get_mut(&id) { face.angular_peak=peak; }
                }
            }
        }
        let medium_base = record_words + material_words.len() as u32;
        if let Some(medium) = &mut medium {
            medium.words[14] = programs.as_ref().map_or(0, programs::Programs::callable_count);
            medium.words[17] = medium.words[14] + u32::try_from(medium.native.point_entries.len())?;
            material_words.extend_from_slice(&medium.words);
        }
        // Generated bounds are geometry data, shared across all instances. The
        // existing reserved object word addresses them in the retained table.
        let mut generated_offsets = std::collections::HashMap::new();
        let mut primitive_rows = std::collections::HashMap::new();
        let mut explicit_rows = std::collections::HashMap::new();
        let mut instance_attribute_rows = std::collections::HashMap::new();
        let mut material_attribute_sources = Vec::new();
        let reads_primitive_ids = compute_trace || programs.as_ref().is_some_and(|p| p.native.is_some());
        for draw in &draws {
            let words = draw.bound_words();
            // Local primitive IDs can omit mesh identity, but mutable bounds
            // must distinguish the vertex streams used by displacement_meshes.
            let displaced = programs.as_ref().is_some_and(|p| p.displaces(records[draw.material].tag[0]));
            let point_attributes = point_columns.get(&roots[draw.object as usize].node);
            let provenance = (reads_primitive_ids && point_attributes.is_none() && draw.procedural_points.is_none() && !draw.pulled_points)
                .then_some(draw.exit_geometry.as_ref()).flatten();
            let source_ids = provenance.map(|geometry| {
                let first = draw.primitive_start as usize;
                &geometry.primitive_ids[first..first + draw.count as usize / 3]
            });
            // Pulled points keep the same primitive order as repeated spheres.
            let triangles_per_point = draw.exit_geometry.as_ref().filter(|g| g.shared_point_shape)
                .map(|g| if g.adaptive_point_lod {
                    crate::points::ADAPTIVE_RT_TRIANGLES
                } else {
                    (g.indices.len() / 3) as u32
                });
            let (id_mode, id_words) = if draw.procedural_points.is_some() {
                // Procedural hits already supply the capture-wide ordinal.
                // Private chunk bounds need no copy of the identity map.
                (PRIMITIVE_ID_LOCAL, &[][..])
            } else if let Some(triangles) = triangles_per_point.as_ref() {
                (vork_slang::registry::PRIMITIVE_ID_POINT, std::slice::from_ref(triangles))
            } else if draw.curves.is_none() {
                // Draws retain their geometry for the entire pass.
                source_ids.map_or((PRIMITIVE_ID_EXPLICIT, &[][..]), |ids| {
                    *primitive_rows.entry((ids.as_ptr(), ids.len())).or_insert_with(|| primitive_id_row(ids))
                })
            } else {
                (PRIMITIVE_ID_EXPLICIT, source_ids.unwrap_or_default())
            };
            // Explicit maps belong to geometry. Per-instance headers carry
            // only their address, even when every surface row is distinct.
            let explicit_offset;
            let id_words = if id_mode == PRIMITIVE_ID_EXPLICIT && !id_words.is_empty() {
                explicit_offset = *explicit_rows.entry((id_words.as_ptr(), id_words.len())).or_insert_with(|| {
                    let offset = record_words + material_words.len() as u32;
                    material_words.extend_from_slice(id_words);
                    offset
                });
                std::slice::from_ref(&explicit_offset)
            } else {
                id_words
            };
            let provenance = provenance.filter(|_| id_mode != PRIMITIVE_ID_LOCAL);
            let identity=provenance.or_else(||draw.exit_geometry.as_ref().filter(|g|g.shared_point_shape))
                .map(|geometry|(std::sync::Arc::as_ptr(geometry),draw.primitive_start,draw.count));
            for object in draw.instances.clone() {
                let root = &roots[object as usize];
                let node = &nodes[root.node].node;
                let mut row = vec![0u32; attribute_names.len().div_ceil(32) * 3 + attribute_names.len() * 4];
                let mut published = Vec::new();
                for (slot, name) in attribute_names.iter().enumerate() {
                    let source = match &node.kind {
                        NodeKind::Mesh { geometry, instances: Some(instances), .. } =>
                            instances.attributes.get(crate::attributes::instance_name(input, geometry, name)),
                        _ => None,
                    };
                    let mask = instance_mask_offset(slot);
                    let bit = 1u32 << (slot % 32);
                    let at = instance_word(slot);
                    if let Some(name) = source {
                        let column=&buffer_data.data[name];
                        match crate::attributes::scalar(column.element_type) {
                            vork_slang::AttributeScalar::Int => row[mask+1] |= bit,
                            vork_slang::AttributeScalar::Uint => row[mask+2] |= bit,
                            _ => (),
                        }
                    }
                    if vork_scene::v2::is_color_attribute(name) {
                        row[at + 3] = if (row[mask+1]|row[mask+2]) & bit != 0 {1} else {1f32.to_bits()};
                    }
                    if let Some(source) = source.filter(|source| computed_attribute_sources.contains(source)) {
                        row[mask] |= bit;
                        let NodeKind::Mesh { instances: Some(instances), .. } = &node.kind else { unreachable!() };
                        published.push((source.clone(), instances.count.clone(), root.instance_index.expect("instance row"), slot));
                    } else if let Some(source) = source.filter(|_| (row[mask+1]|row[mask+2]) & bit != 0) {
                        let column=&buffer_data.data[source];
                        let start=root.instance_index.context("missing instance row")? as usize * column.width;
                        row[mask] |= bit;
                        row[at..at+column.width].copy_from_slice(&column.words[start..start+column.width]);
                    } else if let Some(value) = point_attributes.and_then(|columns| columns.get(name))
                        .and_then(|source| buffer_data.data[source].point_value(root.instance_index.unwrap_or(object - draw.instances.start) as usize))
                        .or_else(|| crate::attributes::instance_value(input, node, root.instance_index, name, &buffer_data)) {
                        row[mask] |= bit;
                        row[at..at+4].copy_from_slice(&value.map(f32::to_bits));
                    }
                }
                // Computed rows cannot alias by their initial values: each row
                // retains its source identity and publishes into frame-private words.
                let attribute_row = if !published.is_empty() {
                    let offset = record_words + material_words.len() as u32;
                    material_words.extend_from_slice(&row);
                    material_attribute_sources.extend(published.into_iter().map(|(source, count, index, slot)|
                        (source, count, index, offset + instance_word(slot) as u32)));
                    offset
                } else if row.chunks(INSTANCE_BLOCK_WORDS).all(|block| block[0] == 0) { 0 } else {
                    *instance_attribute_rows.entry(row).or_insert_with_key(|row| {
                        let offset = record_words + material_words.len() as u32;
                        material_words.extend_from_slice(row);
                        offset
                    })
                };
                let offset = *generated_offsets.entry((words, identity, id_mode, attribute_row,
                    (draw.deform.is_some() || draw.computed).then_some(object),
                    displaced.then(|| (draw.vertices.clone(),
                        draw.material, root.time_offset.to_bits())))).or_insert_with(|| {
                    let offset = record_words + material_words.len() as u32;
                    let mut header = [0; OBJECT_HEADER_WORDS];
                    header[..OBJECT_ATTRIBUTE_ROW_WORD].copy_from_slice(&words);
                    header[OBJECT_ATTRIBUTE_ROW_WORD] = attribute_row;
                    material_words.extend_from_slice(&header);
                    material_words.extend_from_slice(id_words);
                    offset
                });
                objects[object as usize].metadata[2] = offset;
                if id_mode != PRIMITIVE_ID_EXPLICIT {
                    objects[object as usize].material_index[1] = id_mode;
                }
            }
        }
        for name in animation.material_inputs().into_iter().map(|(name, _)| name).collect::<std::collections::BTreeSet<_>>() {
            if input.materials[&name].implementation() == vork_scene::v2::MaterialImplementation::OpenPbr { continue; }
            if let Some(&slot) = native_ids.get(&name) {
                for (slot, offset) in std::iter::once((slot, 0.)).chain(phased.iter().filter(|((s, _), _)| *s == slot).map(|(&(_, bits), &copy)| (copy, f32::from_bits(bits)))) {
                    let record = records[slot];
                    if record.tag[0] != 0 {
                        let layout = programs.as_ref().unwrap().input_layout(record.tag[0]);
                        let relative = record.tag[3] as usize - record_words as usize;
                        programs::bind_inputs(&mut animation, &name, layout,
                            &mut material_words[relative..relative + layout.words], record.tag[3] as usize, offset)?;
                    }
                }
            }
        }
        let (mut dense_destinations, dense_certificates, emission_certificates, medium_vacuum) = if let Some(medium) = &mut medium {
            let table = &mut material_words[(medium_base - record_words) as usize..];
            medium.bind_inputs(&mut animation, table, medium_base as usize)?;
            let certificates = medium.certify_inputs(input, &animation, medium_base, table).with_context(|| {
                let names = stages.iter().filter(|(_, stage)| stage.medium).map(|(name, _)| name.as_str())
                    .chain(environment.settings.medium.as_deref()).collect();
                format!("medium domains: {}", medium_use_sites(&scene.nodes, &names).join(", "))
            })?;
            if medium.native.spatial_majorants && slang.medium.is_some() {
                slang.medium=Some(std::sync::Arc::new(medium.native.clone()));
            }
            certificates
        } else {
            vork_slang::progress::medium_majorants([]);
            Default::default()
        };
        let animation = std::sync::Arc::new(animation);
        for asset in &mut assets {
            asset.attach_plan(std::sync::Arc::clone(&animation));
        }
        links.finish(&mut material_words, record_words, &mut objects)?;
        // Naming a medium's carrier includes its medium: mesh carriers read their
        // object's groups; the world medium reads its environment light's here.
        if let (Some(_), Some(world)) = (&medium, environment.node) {
            material_words[(medium_base - record_words) as usize + vork_slang::registry::MEDIUM_WORLD_GROUPS] = links.groups[world];
        }
        let mut dynamic_material_buffers = Vec::new();
        let mut buffer_addresses = std::collections::BTreeMap::new();
        if let Some(programs) = &programs {
            for (name, &slot) in &native_ids {
                let material = &input.materials[name];
                if material.buffer_inputs().next().is_none() { continue; }
                for copy in std::iter::once(slot).chain(phased.iter().filter(|((s,_),_)| *s == slot).map(|(_, &copy)| copy)) {
                    let record = &records[copy];
                    if record.tag[0] == 0 { continue; }
                    let layout = programs.input_layout(record.tag[0]);
                    let descriptors = (record.tag[3] - record_words) as usize + layout.words;
                    for (index, (_, buffer)) in material.buffer_inputs().enumerate() {
                        let data = &buffer_data.data[buffer];
                        let address = match buffer_addresses.entry(buffer) {
                            std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                            std::collections::btree_map::Entry::Vacant(entry) => {
                                let address = record_words.checked_add(u32::try_from(material_words.len())?).context("material buffer address overflow")?;
                                material_words.extend_from_slice(&data.words);
                                if input.writes_buffer(buffer) {
                                    dynamic_material_buffers.push((buffer.clone(), address));
                                }
                                *entry.insert(address)
                            }
                        };
                        let offset = descriptors + index * 2;
                        material_words[offset] = address;
                        material_words[offset + 1] = u32::try_from(data.count())?;
                    }
                }
            }
        }
        // Surface/compute consumers sample the exposure clock. Main final-only
        // compositor images sample the nominal output clock after accumulation.
        let mut sampled_media:std::collections::BTreeSet<_>=textures.footage.keys().cloned().collect();
        for name in &planned_image_order {
            sampled_media.extend(compositor::image_reads(&compositor,input.images[name].compositor()));
        }
        let final_media=if output_dependencies.color {compositor::image_reads(&compositor,input.compositor())} else {Default::default()};
        let mut file_images = std::collections::BTreeMap::new();
        // Compositor image handles reuse the exact scene texture installation.
        let mut post_materials=std::collections::BTreeSet::new();
        let mut add=|names:&[vork_scene::v2::CompositeEntry]| {
            let (_,live)=compositor::dependencies(&compositor,names);
            post_materials.extend(names.iter().zip(live).filter(|(_,reader)|reader.is_some()).map(|(entry,_)|entry.material().clone()));
        };
        if output_dependencies.color {add(input.compositor());}
        for name in &planned_image_order {add(input.images[name].compositor());}
        for name in post_materials {
            let material=&input.materials[&name];
            for (field,value) in &material.inputs {
                if !compositor[&name].reads_input(field) {continue;}
                if let vork_scene::v2::Input::Texture(binding) = value {
                    let image = &input.images[&binding.image];
                    if image.render.is_none() && !file_images.contains_key(&binding.image) {
                        let (slot, _) = textures.scene_image(&binding.image,image,base)?;
                        if let materials::TextureSlot::File(view) = slot {file_images.insert(binding.image.clone(),view);}
                    }
                }
            }
        }
        for (name,image) in &mut textures.footage {
            image.per_sample=sampled_media.contains(name);
            image.final_compositor=final_media.contains(name);
        }
        let view = input.view_material()?.0;
        let editable_bindings = signatures.into_iter().filter(|(name, _)|
            view.as_ref() != Some(name) && !compositor.contains_key(name)
            && !nodes.iter().any(|node| match &node.node.kind {
                NodeKind::Camera { material, .. } => material.as_ref() == Some(name),
                NodeKind::Light { material, medium, .. } => material.as_ref() == Some(name) || medium.as_ref() == Some(name),
                _ => false,
            })
        ).map(|(name, signature)| {
            let slot = native_ids[&name];
            let offset = if matches!(signature, materials::BindingSignature::Program(..)) { records[slot].tag[3] as usize } else {
                (slot * std::mem::size_of::<materials::MaterialRecord>()
                    + std::mem::offset_of!(materials::MaterialRecord, values)) / 4
            };
            (name, (offset, signature, records[slot].tag[2] & vork_slang::registry::FLAG_CONSTANT_SURFACE != 0, slot))
        }).collect();
        let material_bind_ms = timing.begin("plan geometry, compute and transport");
        // A wholly diffuse scene only uses selected-lamp MIS. Keep tracked
        // and programmed responses eligible even if currently diffuse.
        let specular_lamp_receiver = shared_lamp_visibility && draws.iter().any(|draw|
            materials[draw.material].may_sample_specular());
        drop(materials);
        let mut materials = installed_materials;
        if rays {
            crate::rt::prepare_coverage(&mut draws, &materials)?;
        }
        // Decide geometry-effect admission once, from installed draws, bindings and
        // material facts. None of these failures has an approximate evaluator.
        if programs.as_ref().is_some_and(|p| p.has_displacement()) {
            timing.begin("check displacement assignments and seams");
            let mut assignment_groups = std::collections::HashMap::<_, Vec<&Draw>>::new();
            for draw in &draws {
                let root = &roots[draw.object as usize];
                assignment_groups.entry((root.node, root.instance_index, root.subtree_placement, draw.gltf_node.0))
                    .or_default().push(draw);
            }
            // Displacement precedes the compute/material publication. Resolve
            // this unsupported bound dependency per material owner, preserving
            // static uses of the same program on other nodes.
            let computed_instance_displacement: std::collections::HashSet<_> = if computed_attribute_sources.is_empty() {
                std::collections::HashSet::new()
            } else { draws.iter().filter_map(|draw| {
                let program = programs.as_ref().unwrap();
                let record = &records[draw.material];
                if !program.displaces(record.tag[0]) { return None; }
                let node = roots[draw.object as usize].node;
                let NodeKind::Mesh { geometry, instances: Some(instances), .. } = &nodes[node].node.kind else { return None; };
                program.displacement_descriptors(record.tag[0], (record.tag[3] - record_words) as usize, &material_words)
                    .iter().any(|(_, descriptor)| {
                        let name = &attribute_names[(descriptor[0] & 255) as usize];
                        instances.attributes.get(crate::attributes::instance_name(input, geometry, name))
                            .is_some_and(|source| computed_attribute_sources.contains(source))
                    })
                    .then_some((draw.material, node))
            }).collect() };
            let displaces = |draw: &Draw| programs.as_ref().unwrap()
                .displaces(records[draw.material].tag[0])
                && !computed_instance_displacement.contains(&(draw.material, roots[draw.object as usize].node));
            // Instance columns override every corner uniformly. For a fixed
            // node and set of parts they cannot change whether a seam agrees.
            // Keep the whole domain together to detect conflicts across parts.
            let mut prototypes = std::collections::HashSet::new();
            assignment_groups.retain(|&(node, instance, _, imported), group| {
                let parts: Vec<_> = group.iter().map(|draw| (
                    draw.exit_geometry.as_ref().map(std::sync::Arc::as_ptr),
                    draw.material, draw.primitive_start, draw.count, draw.procedural_points.is_some(),
                )).collect();
                prototypes.insert((node, instance.is_some(), imported, parts))
            });
            for group in assignment_groups.values() {
                // Single-material domains and surface-only differences cannot conflict.
                // Avoid per-vertex storage for those common cases.
                if group.iter().all(|draw| draw.material == group[0].material)
                    || !group.iter().any(|draw| displaces(draw)) { continue; }
                let mut assignments = std::collections::HashMap::new();
                // Record displaced assignments first, then check rigid siblings.
                for displaced_pass in [true, false] {
                    for draw in group {
                        if displaces(draw) != displaced_pass || draw.procedural_points.is_some() { continue; }
                        let Some(geometry) = draw.exit_geometry.as_ref() else { continue; };
                        // Source POSITION accessor/index identities survive imported
                        // normal/attribute splits. Only referenced vertices participate.
                        let first = draw.primitive_start as usize * 3;
                        for &vertex in &geometry.indices[first..first + draw.count as usize] {
                            let identity = geometry.vertex_ids.get(vertex as usize)
                                .copied().unwrap_or(u64::from(vertex));
                            if let Some(&material) = assignments.get(&identity) {
                                if material!=draw.material {
                                    refused_geometry_effects.insert(format!("node {:?}: conflicting displacement materials on shared geometry would omit displacement; use one displacement material or split the geometry",nodes[roots[draw.object as usize].node].node.name));
                                }
                            }
                            if displaced_pass { assignments.insert(identity, draw.material); }
                        }
                    }
                }
            }
            for group in assignment_groups.values() {
                let mut displacement_seams = std::collections::HashMap::<_, Vec<u32>>::new();
                for draw in group {
                    let record = &records[draw.material];
                    let Some(programs) = programs.as_ref().filter(|p| p.displaces(record.tag[0])) else {
                        continue;
                    };
                    let node=&nodes[roots[draw.object as usize].node].node;
                    let implicit=matches!(&node.kind,NodeKind::Mesh {geometry,..} if matches!(input.geometry[geometry].topology,vork_scene::v2::Topology::Implicit));
                    if implicit || draw.procedural_points.is_some() || computed_instance_displacement.contains(&(draw.material, roots[draw.object as usize].node)) { continue; }
                    let root = &roots[draw.object as usize];
                    let descriptors = programs.displacement_descriptors(
                        record.tag[0],
                        (record.tag[3] - record_words) as usize,
                        &material_words,
                    );
                    let geometry = draw
                        .exit_geometry
                        .as_ref()
                        .context("displacement requires triangle geometry")?;
                    if geometry.shared_point_shape
                        || (!geometry.point_centers.is_empty() && programs.displacement_uses_normal(record.tag[0])) {
                        continue;
                    }
                    // With no vertex-varying inputs, every seam comparison is the
                    // same empty tuple, independent of instance identity or time.
                    if descriptors.is_empty() && !programs.displacement_uses_normal(record.tag[0]) {continue;}
                    let first = draw.primitive_start as usize * 3;
                    for &index in &geometry.indices[first..first + draw.count as usize] {
                        let vertex = index as usize;
                        let identity = geometry
                            .vertex_ids
                            .get(vertex)
                            .copied()
                            .unwrap_or(vertex as u64);
                        let mut values = Vec::new();
                        if programs.displacement_uses_normal(record.tag[0]) {
                            values.extend(geometry.vertices[vertex].NORMAL.map(f32::to_bits));
                        }
                        for (width, descriptor) in &descriptors {
                            let slot = (descriptor[0] & 255) as usize;
                            let channel = descriptor[0] >> 8;
                            let instance = crate::attributes::instance_value(input, &nodes[root.node].node,
                                root.instance_index, &attribute_names[slot], &buffer_data);
                            let attribute = instance.as_ref().or_else(|| geometry.attributes
                                .get(&attribute_names[slot]).map(|values| &values[vertex]))
                                .context("bound displacement attribute missing")?;
                            for component in 0..*width as usize {
                                let source = if channel < 4 {
                                    channel as usize
                                } else {
                                    component
                                };
                                values.push(
                                    (attribute[source] * f32::from_bits(descriptor[component + 1]))
                                        .to_bits(),
                                );
                            }
                        }
                        if displacement_seams.get(&identity).is_some_and(|before| *before != values) {
                            refused_geometry_effects.insert(format!("node {:?}: inconsistent displacement attributes at shared vertices would omit displacement; use continuous attributes or split the geometry",nodes[root.node].node.name));
                        } else {
                            displacement_seams.entry(identity).or_insert(values);
                        }
                    }
                }
            }
            for draw in &draws {
                let program = programs.as_ref().unwrap();
                let tag = records[draw.material].tag[0];
                if !program.displaces(tag) { continue; }
                let node = &nodes[roots[draw.object as usize].node].node;
                let alternative = if computed_instance_displacement.contains(&(draw.material, roots[draw.object as usize].node)) {
                    Some("displacement sampling computed instance attributes; use static/authored attribute values or pre-baked displaced geometry")
                } else if draw.computed && draw.exit_geometry.as_ref().is_some_and(|g|!g.point_centers.is_empty()) {
                    Some("displacement on computed point geometry; compute offsets in the geometry producer or use triangle geometry")
                } else if matches!(&node.kind, NodeKind::Mesh {geometry,..} if matches!(input.geometry[geometry].topology,vork_scene::v2::Topology::Implicit)) {
                    Some("displacement on implicit geometry; evolve the scalar field or use pre-baked triangle geometry")
                } else if draw.exit_geometry.as_ref().is_some_and(|g| !g.point_centers.is_empty()) && program.displacement_uses_normal(tag) {
                    Some("normal-dependent point displacement; use an authored direction attribute or triangle geometry")
                } else { None };
                if let Some(alternative) = alternative {
                    refused_geometry_effects.insert(format!("node {:?}: entirely omitted {alternative}", node.name));
                }
            }
        }
        let compute_nodes: std::collections::HashSet<usize> = nodes.iter().enumerate()
            .filter_map(|(i, node)| crate::compute::places_instances(input, &node.node).then_some(i))
            .collect();
        if !compute_nodes.is_empty() && views.iter().any(|view| !view.settings.integrator.is_path()) {
            let transparent_nodes: std::collections::BTreeSet<_> = draws.iter()
                .filter(|draw| materials[draw.material].transparent)
                .map(|draw| roots[draw.object as usize].node)
                .filter(|node| compute_nodes.contains(node))
                .collect();
            if !transparent_nodes.is_empty() {
                let view_names = std::iter::once("main render".to_owned())
                    .chain(image_order.iter().map(|name| format!("rendered image {name:?}")));
                for (view, name) in views.iter().zip(view_names) {
                    if view.settings.integrator.is_path() { continue; }
                    let included = crate::render_images::included_nodes(&nodes, view.root.as_deref())?;
                    for &node in transparent_nodes.iter().filter(|&&node| included[node]) {
                        refused_geometry_effects.insert(format!("{name}, node {:?}: raster transparency requires authored placements for depth sorting; use std/path for this view or an opaque material for this node", nodes[node].node.name));
                    }
                }
            }
        }
        ensure!(refused_geometry_effects.is_empty(), "unsupported geometry effects:\n{}", refused_geometry_effects.into_iter().collect::<Vec<_>>().join("\n"));

        let mut displacement_tracks = std::collections::BTreeMap::<String, std::collections::BTreeSet<String>>::new();
        let mut animated_displacement = displacement::AnimatedInputs::new();
        if let Some(shaders) = programs.as_ref().filter(|p| p.has_displacement()) {
            timing.begin("prepare displacement meshes");
            let mut displacement_meshes = std::collections::HashMap::new();
            for (name, input) in animation.material_inputs() {
                let Some(&slot) = native_ids.get(&name) else { continue; };
                let tag = records[slot].tag[0];
                if shaders.displaces(tag) && shaders.displacement_reads_input(tag, &input) {
                    let layout = shaders.input_layout(tag);
                    let field = layout.fields.iter().find(|f| f.name == input).expect("bound animation input");
                    let start = (records[slot].tag[3] as usize + field.offset) * 4;
                    animated_displacement.entry(slot).or_default().push(start..start + field.ty.words() * 4);
                    displacement_tracks.entry(name).or_default().insert(input);
                }
            }
            for (&(slot, _), &copy) in &phased {
                if let Some(fields) = animated_displacement.get(&slot) {
                    let base = records[slot].tag[3] as usize * 4;
                    let dest = records[copy].tag[3] as usize * 4;
                    let ranges = fields.iter().map(|f| dest + (f.start - base)..dest + (f.end - base)).collect();
                    animated_displacement.insert(copy, ranges);
                }
            }
            for draw in &mut draws {
                if programs.as_ref().unwrap().displaces(records[draw.material].tag[0]) {
                    ensure!(
                        draw.layout.deform,
                        "displacement geometry must carry evaluated vertex frames"
                    );
                    let geometry = draw
                        .exit_geometry
                        .as_ref()
                        .context("displacement requires retained triangle geometry")?;
                    let motion = if shaders.displacement_timed(records[draw.material].tag[0]) {
                        displacement::Motion::Clock
                    } else if animated_displacement.contains_key(&draw.material) {
                        displacement::Motion::Material
                    } else {
                        displacement::Motion::Static
                    };
                    let key = (draw.vertices.clone(), motion);
                    let mesh = if let Some(mesh) = displacement_meshes.get(&key) {
                        std::sync::Arc::clone(mesh)
                    } else {
                        let mesh = displacement::Mesh::new(r, geometry, &attribute_names, motion)
                            .with_context(|| format!("node {:?}, material displacement setup",
                                nodes[roots[draw.object as usize].node].node.name))?;
                        displacement_meshes.insert(key, mesh.clone());
                        mesh
                    };
                    draw.displacement = Some(mesh);
                }
            }
        }
        // Only beauty views consume solid exit traversal. Path controls and
        // shadow passes do not. Include every reachable render-image capture.
        let mut needs_raster_solid_exit = vec![false; nodes.len()];
        if !effects.path {
            for settings in views.iter().filter(|settings| settings.settings.integrator.raster().is_some_and(|r| r.refraction != vork_scene::Refraction::Ray)) {
                let included = crate::render_images::included_nodes(&nodes, settings.root.as_deref())?;
                for (needed, included) in needs_raster_solid_exit.iter_mut().zip(included) {
                    *needed |= included;
                }
            }
        }
        let mut exit_trees = std::collections::HashMap::new();
        // Whether a path solid is closed spans all its material groups, opaque
        // ones included: every draw of a mesh that owns a solid records its range's edges.
        // Rows are renumbered by group_draws below, so occupancy's solids are built again after it.
        let shadow_occupancy=rays && draws.iter().any(|d|materials[d.material].solid_absorption);
        let probe_field=render.settings.integrator.probe_volume().map(|(volume,_)| {
            let eyes=probe_eyes.clone().unwrap_or_else(||nodes.iter().filter(|n| matches!(n.node.kind, NodeKind::Camera { .. }))
                .map(|n| n.world.w_axis.truncate()).collect::<Vec<_>>());
            let demand=nodes.iter().any(|n| crate::compute::places_instances(input,&n.node));
            crate::probes::placement::Field::in_frame(&volume,&draws,&objects,&eyes,demand,probe_frame.unwrap_or_default(),&r.device,&r.probe_placement)
        }).transpose()?;
        let included = if fixed_visibility || options.diagnose_camera {
            render.root.as_deref()
                .map(|root| crate::render_images::included_nodes(&nodes, Some(root)))
                .transpose()?
        } else { None };
        timing.begin("check sealed lights");
        let mut sealed_materials = std::collections::BTreeSet::new();
        if fixed_visibility && !options.simulation_outputs_only {
            let final_raster = render.settings.integrator.raster().is_some()
                && !render.settings.center_lighting && allocation_dependencies.beauty;
            let mut sealed = crate::mesh_obstruction::sealed_lights(input,
                &crate::values::SampledNodes::new(&nodes, &values), &worlds, &light_plan, &links,
                &draws, &roots, &objects, &materials, final_raster.then_some(records.as_slice()),
                included.as_deref(), &animation, &samples, &options.initial_time);
            // Direct lights cannot replace the contribution from a missing bounce.
            if final_raster {
                let mut emitters = std::collections::BTreeSet::new();
                let mut has_receiver = false;
                let mut placement = None;
                let mut single_placement = true;
                let mut surfaces = Vec::new();
                for draw in &draws {
                    let material = &materials[draw.material];
                    if material.zero_opacity || (!material.source_emission && !material.receives_lighting) { continue; }
                    for row in draw.instances.clone().map(|row| row as usize) {
                        let id = roots[row].node;
                        if included.as_ref().is_some_and(|mask| !mask[id]) || animation.absent(&samples, id) { continue; }
                        let mask = objects[row].metadata[1];
                        let emits = material.source_emission && mask & (constants::RAY_DIFFUSE | constants::RAY_SPECULAR) != 0;
                        let receives = material.receives_lighting && mask & constants::RAY_CAMERA != 0;
                        if emits { emitters.insert(draw.material); }
                        has_receiver |= receives;
                        if single_placement && (emits || receives) {
                            let key = (id, roots[row].placement_index(), objects[row].model);
                            single_placement = *placement.get_or_insert(key) == key
                                && !crate::compute::places_instances(input, &nodes[id].node);
                            if single_placement { surfaces.push(draw); }
                        }
                    }
                }
                if has_receiver && !emitters.is_empty()
                    && !(single_placement && crate::mesh_obstruction::coplanar_surfaces(&surfaces)) {
                    sealed.materials.extend(emitters);
                    crate::warnings::refreshable(crate::warnings::WarningSource::EmissiveBounce, vec![crate::warnings::RenderWarning {
                        code: "raster_emissive_bounces",
                        requested: serde_json::json!({"lighting":"mesh emission"}),
                        dropped: "std/final omits higher-bounce illumination from emissive meshes in this scene. Use std/path to render it.".into(),
                    }]);
                }
            }
            if !sealed.warnings.is_empty() {
                crate::warnings::refreshable(crate::warnings::WarningSource::SealedLights, sealed.warnings);
            }
            sealed_materials = sealed.materials;
        }
        timing.begin("check sealed glass");
        let sealed_glass = if fixed_visibility && !options.simulation_outputs_only
            && render.settings.integrator.is_path()
            && medium.is_none() && slang.propagation.is_none() && !effects.implicit
        {
            crate::mesh_obstruction::sealed_glass(input,
                &crate::values::SampledNodes::new(&nodes, &values), &worlds,
                &light_plan, &environment, &links, &pane_materials, &draws, &roots,
                &objects, &materials, &records, &animated, included.as_deref(), &animation, &samples)
        } else { Default::default() };
        timing.begin("check camera and prepare exit geometry");
        let camera_obstructions = if options.diagnose_camera {
            let initial = animation.camera_at_request(&options.initial_time, camera).ok();
            let can_switch = options.keep_camera_diagnostics && !animation.plays_camera_cuts()
                && probe_field.is_none() && curve_sides.is_empty() && planned_image_order.is_empty()
                && nodes[camera].camera.as_ref().is_some_and(|state| state.standard_camera);
            let alternatives = nodes.iter().enumerate().filter_map(|(index, node)| {
                (can_switch && Some(index) != initial && node.camera.as_ref().is_some_and(|state| state.standard_camera)
                    && camera_views.contains_key(&node.node.name)).then_some(index)
            });
            crate::mesh_obstruction::detect_views(input, &nodes, initial.into_iter().chain(alternatives),
                &draws, &roots, &objects, &materials, included.as_deref(), &animation,
                &options.initial_time, fixed_visibility)
        } else { Default::default() };
        let mut refit_topology = std::collections::HashMap::new();
        for draw in &mut draws {
            // A program can fold its displacement away. Such points retain the
            // installed vertex streams and must not select compact vertex pulling.
            if draw.curves.is_none() && !draw.computed && draw.displacement.is_none() {draw.layout.points=false;}
            if let Some(geometry) = draw.exit_geometry.take() {
                // CPU deformation evaluates subdivision after the skin/morph pose.
                if rays && draw.deform.as_ref().is_some_and(|d| d.cpu.is_none())
                    && !draw.computed && draw.displacement.is_none() && draw.curves.is_none()
                    && !draw.layout.points && draw.procedural_points.is_none()
                {
                    draw.refit_indices = Some(refit_topology.entry(draw.indices.clone()).or_insert_with(|| {
                        // Chunked uploads add COPY_DST, which disqualifies the index buffer for refit.
                        let indices = bytemuck::cast_slice(&geometry.indices);
                        crate::gpu_memory::buffer_init_with(
                            &r.device, "immutable BLAS topology", indices.len(), wgpu::BufferUsages::BLAS_INPUT,
                            usize::MAX, |start, view| crate::gpu_memory::copy_init_chunk(indices, start, view),
                        )
                    }).clone());
                }
                if materials[draw.material].solid_transmission
                    && !ray_refraction
                    && needs_raster_solid_exit[roots[draw.object as usize].node]
                {
                    let key = (draw.vertices.clone(), draw.vertex_offset);
                    draw.exit_bvh = Some(exit_trees
                        .entry(key)
                        .or_insert_with(|| crate::transmission::mesh(&r.device, draw, &geometry))
                        .clone());
                }
                if draw.computed || !geometry.point_centers.is_empty()
                    || (effects.path && materials[draw.material].solid_transmission)
                {
                    draw.exit_geometry=Some(geometry);
                }
            }
        }
        let mut jobs = std::collections::HashMap::new();
        for draw in &mut draws {
            if let Some(deform) = &mut draw.deform {
                let key = (
                    deform.source.clone(),
                    deform.native.as_ref().map(|binding| binding.mesh),
                    deform.asset,
                    deform.node,
                    deform.skin,
                    roots[draw.object as usize].time_offset.to_bits(),
                );
                let next = jobs.len();
                deform.job = *jobs.entry(key).or_insert(next);
            }
        }
        let medium_materials: std::collections::HashSet<usize> = transport.finite_media.iter()
            .filter(|_| medium.is_some()).filter_map(|name| native_ids.get(name).copied()).collect();
        // CPU-fitted fibre captures cannot bound GPU-written placements.
        // Probe support covers the cameras' complete clip regions and captures
        // through the current computed TLAS after placement publication.
        if rays && !compute_nodes.is_empty() {
            ensure!(!effects.fibre,
                "computed ray placement does not support CPU-fitted fibre captures; render with path transport");
            let moving_medium = draws.iter().any(|draw| medium_materials.contains(&draw.material)
                && compute_nodes.contains(&roots[draw.object as usize].node));
            ensure!(!moving_medium,
                "computed ray placement does not support moving medium boundaries; certified medium domains must follow the same GPU placement snapshot");
        }
        let mut original_to_grouped = if readback.path_passes.material_index || medium.as_ref().is_some_and(|m| m.words[1] != 0) {
            vec![0; objects.len()]
        } else { Vec::new() };
        // Authored bindings may share a GPU material record. Resolve the source
        // name while each logical draw still has its own primitive and node.
        let program_materials: std::collections::BTreeMap<_, _> = native_ids.iter()
            .filter(|(_, slot)| materials[**slot].program != 0)
            .map(|(name, _)| (name.as_str(), std::sync::Arc::new(crate::frame::AuthoredNormalMaterial {
                name: name.clone(),
                program: input.materials[name].program.clone(),
            })))
            .collect();
        let normal_materials = draws.iter().filter(|draw| materials[draw.material].program != 0)
            .filter_map(|draw| {
                let node = roots[draw.object as usize].node;
                let source = authored_material_sources.get(&node)?;
                let name = source.on_node(draw.gltf_node.0, draw.material_slot)?;
                Some((draw.object, program_materials.get(name)?))
            })
            .collect();
        let world_root = render.root.as_deref().and_then(|r| node_names.get(r).copied());
        let mut material_addresses = readback.path_passes.material_index.then(|| vec![None; roots.len()]);
        if let Some(addresses) = material_addresses.as_mut() {
            // Resolve authored slots before grouping draws with identical shading.
            crate::cryptomatte::InstalledCryptomatte::build(
                &[], render.cryptomatte_levels, input, &nodes, &roots, &draws, &[], world_root,
                Some((addresses, &authored_material_sources)),
            )?;
        }
        drop(authored_material_sources);
        // Groups are emitted in first-seen order and never mix poses. The
        // first occurrence of each pose therefore packs in the same order
        // before and after grouping, even when a group sorts its instances.
        if let Some(shaders) = programs.as_ref().filter(|p| p.has_displacement()) {
            timing.begin("group displacement poses and size vertex streams");
            let mut material_slots = std::collections::HashMap::new();
            let mut evaluations = std::collections::HashMap::new();
            for (index, draw) in draws.iter_mut().enumerate() {
                if let Some(mesh) = &draw.displacement {
                    let object = draw.object as usize;
                    // Displacement reads the instance attribute row through the header.
                    // The header itself also owns this draw's mutable bounds.
                    let header = (objects[object].metadata[2] - record_words) as usize;
                    let attribute_row = material_words[header + OBJECT_ATTRIBUTE_ROW_WORD];
                    let slots = material_slots.entry(draw.material).or_insert_with(|| {
                        let record = &records[draw.material];
                        displacement_slots(&shaders.pose_descriptors(
                            record.tag[0], (record.tag[3] - record_words) as usize, &material_words))
                    });
                    let overrides = if attribute_row == 0 { Vec::new() } else {
                        displacement_overrides(&material_words[(attribute_row - record_words) as usize..], slots)
                    };
                    // Publications are appended in row and slot order. A GPU-written
                    // lane has no stable value at install time. Preserve its private
                    // row identity even when the read is conditional.
                    let private_row = (attribute_row != 0 && !material_attribute_sources.is_empty()
                        && slots.iter().any(|&(slot, _)| material_attribute_sources
                            .binary_search_by_key(&(attribute_row + instance_word(slot) as u32), |entry| entry.3)
                            .is_ok())).then_some(attribute_row);
                    let key = (std::sync::Arc::as_ptr(mesh), draw.material, private_row,
                        if mesh.motion != displacement::Motion::Static { roots[object].time_offset.to_bits() } else { 0 }, overrides,
                        draw.deform.as_ref().map(|d| d.job),draw.computed.then_some(draw.object));
                    draw.displacement_leader = Some(*evaluations.entry(key).or_insert(index));
                }
            }
            if !options.simulation_outputs_only && !r.noop() && !evaluations.is_empty() {
                // Use the actual packed pages, including alignment and both shutter
                // endpoints. Scratch and acceleration structures cost extra.
                let (_, pages) = displacement::page_layout(&draws, &r.device.limits())?;
                let bytes = pages.iter().map(|(_, size)| size * 3).sum::<u64>();
                let room = crate::residency::aggregate_buffer_capacity(&r.device);
                vork_slang::progress::line(format!("Displacement requires {bytes} bytes for {} distinct poses before scratch and acceleration structures", evaluations.len()));
                ensure!(bytes <= room, crate::gpu_memory::device_limit(
                    "material displacement", format_args!("{bytes} bytes for {} distinct poses including shutter endpoints", evaluations.len()),
                    format_args!("{room} byte device or worker limit"),
                    "reuse displacement inputs across placements or reduce prototype vertices or instance count"));
            }
        }
        timing.begin("group geometry placements");
        let (draw_groups, normal_rows, opaque_ranks) = group_draws(
            &nodes,
            &compute_nodes,
            &reference_names,
            &materials,
            &mut draws,
            &mut objects,
            &mut roots,
            &mut original_to_grouped,
            &normal_materials,
            r.device
                .features()
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
        );
        let displacement = if programs.as_ref().is_some_and(|p| p.has_displacement()) {
            timing.begin("prepare displacement pipeline");
            draws
                .iter()
                .any(|d| d.displacement.is_some())
                .then(|| {
                    displacement::Pipeline::new(
                        r, animated_displacement,
                        programs.as_ref().and_then(|p| p.native.as_deref()).unwrap(),
                        &mat_layout,
                        attribute_names.len(),
                        draws.iter().any(|draw|draw.computed && draw.displacement.is_some() && draw.layout.custom!=0)
                            && crate::geometry_chain::Kind::before(&geometry_stages,crate::geometry_chain::Kind::Compute,crate::geometry_chain::Kind::Displace),
                    )
                })
                .transpose()?
        } else {
            None
        };
        let mut solids = if effects.path || ray_refraction || shadow_occupancy {
            crate::passes::path::solids(&draws, &roots, &materials)?
        } else { Default::default() };
        if let Some(medium) = &medium {
            // Draw grouping assigns final object rows and dense dielectric IDs.
            // Both independent fog and surface-owned volumes use the final rows.
            let start = (medium_base - record_words + medium.words[0]) as usize;
            let count = medium.words[1] as usize;
            let descriptors = &mut material_words[start..start + count * constants::MEDIUM_BOUND_WORDS];
            for descriptor in descriptors.chunks_exact_mut(constants::MEDIUM_BOUND_WORDS) {
                let object = original_to_grouped[descriptor[0] as usize];
                descriptor[0] = object;
                if descriptor[3] >> 31 != 0 {
                    descriptor[5] = solids.boundaries.get(object as usize).copied().unwrap_or(u32::MAX);
                }
            }
        }
        let (main_light_groups, image_light_groups) = if active_light_groups.is_empty() {
            (
                ViewLightGroups::default(),
                vec![ViewLightGroups::default(); image_light_group_names.len()],
            )
        } else {
            ensure!(
                propagation.is_none() && !camera_programs.iter().any(|p| p.sensor),
                "light groups are not supported with custom propagation or arrival-sensor camera programs in v1"
            );
            ensure!(
                !records.iter().any(|rec| (rec.tag[2] & vork_slang::registry::FLAG_LIT_HOOK) != 0),
                "light groups are not supported with custom lit hooks in v1"
            );
            let group_slot = |name: Option<&str>| -> u32 {
                let target = name.unwrap_or(vork_scene::v2::LIGHTGROUP_UNGROUPED);
                active_light_groups
                    .iter()
                    .position(|g| g == target)
                    .map_or(u32::MAX, |i| i as u32)
            };
            let env_node = nodes.iter().find(|n| {
                matches!(&n.node.kind, NodeKind::Light { shape: vork_scene::LightShape::Environment, .. })
            });
            let (env_group_slot, world_medium_group_slot) = match env_node {
                Some(eval) => {
                    let NodeKind::Light { lightgroup, medium: world_med, .. } = &eval.node.kind else { unreachable!() };
                    let world_med_group = world_med
                        .as_deref()
                        .and_then(|name| input.materials.get(name))
                        .and_then(|m| m.lightgroup.as_deref());
                    (group_slot(lightgroup.as_deref()), group_slot(world_med_group))
                }
                None => (group_slot(None), group_slot(None)),
            };
            let mut mat_slots = vec![group_slot(None); records.len()];
            for (name, &slot) in &native_ids {
                let g = group_slot(input.materials.get(name).and_then(|m| m.lightgroup.as_deref()));
                if slot < mat_slots.len() {
                    mat_slots[slot] = g;
                }
                for (&(src, _), &copy) in &phased {
                    if src == slot && copy < mat_slots.len() {
                        mat_slots[copy] = g;
                    }
                }
            }
            let global_mat_base = record_words
                .checked_add(u32::try_from(material_words.len())?)
                .context("material buffer address overflow")?;
            material_words.extend(mat_slots);
            let mut view_tables = std::collections::BTreeMap::<Vec<String>, u32>::new();
            let mut build_view_table = |names: Vec<String>| -> Result<ViewLightGroups> {
                if names.is_empty() {
                    return Ok(ViewLightGroups::default());
                }
                let table_base = if let Some(&existing) = view_tables.get(&names) {
                    existing
                } else {
                    let remap: Vec<u32> = active_light_groups
                        .iter()
                        .map(|global| {
                            names
                                .iter()
                                .position(|local| local == global)
                                .map_or(u32::MAX, |i| i as u32)
                        })
                        .collect();
                    let remap_slot = |global: u32| -> u32 {
                        remap.get(global as usize).copied().unwrap_or(u32::MAX)
                    };
                    let base = record_words
                        .checked_add(u32::try_from(material_words.len())?)
                        .context("material buffer address overflow")?;
                    material_words.push(remap_slot(env_group_slot));
                    material_words.push(remap_slot(world_medium_group_slot));
                    material_words.push(global_mat_base);
                    material_words.push(active_light_groups.len() as u32);
                    material_words.extend_from_slice(&remap);
                    view_tables.insert(names.clone(), base);
                    base
                };
                Ok(ViewLightGroups { names, table_base })
            };
            let main = build_view_table(main_light_group_names)?;
            let images = image_light_group_names
                .into_iter()
                .map(&mut build_view_table)
                .collect::<Result<Vec<_>>>()?;
            (main, images)
        };
        let cryptomatte = if active_cryptomatte.is_empty() {
            crate::cryptomatte::InstalledCryptomatte::build(
                &[],
                render.cryptomatte_levels,
                input,
                &nodes,
                &roots,
                &draws,
                &[],
                None,
                None,
            )?
        } else {
            ensure!(
                active_cryptomatte.is_empty() || !camera_programs.iter().any(|p| p.sensor || !p.unit_weight),
                "cryptomatte requires a camera with unit-weight shared camera samples; remove custom arrival-sensor or non-unit-weight camera programs"
            );
            if !active_cryptomatte.is_empty() && medium.is_some() {
                crate::warnings::dropped(
                    "cryptomatte_media_limitation",
                    serde_json::json!({"levels": render.cryptomatte_levels}),
                    "warning: cryptomatte measures geometric surface visibility independently of medium scattering in v1; fog does not become a surface ID or attenuate surface mattes".to_owned(),
                );
            }
            let mut material_slot_names = vec![None; records.len()];
            for (name, &slot) in &native_ids {
                if !name.starts_with('~') && slot < material_slot_names.len() {
                    material_slot_names[slot] = Some(name.clone());
                    for (&(src, _), &copy) in &phased {
                        if src == slot && copy < material_slot_names.len() {
                            material_slot_names[copy] = Some(name.clone());
                        }
                    }
                }
            }
            crate::cryptomatte::InstalledCryptomatte::build(
                &active_cryptomatte,
                render.cryptomatte_levels,
                input,
                &nodes,
                &roots,
                &draws,
                &material_slot_names,
                world_root, None,
            )?
        };
        let mut material_ids = std::collections::BTreeMap::<u16, Vec<String>>::new();
        let mut material_indices_base = 0;
        if let Some(addresses) = material_addresses {
            let mut indices: std::collections::BTreeMap<_, _> = addresses.iter().flatten().cloned().collect();
            let used: std::collections::BTreeSet<_> = indices.values().flatten().copied().collect();
            let mut free = (1..=u16::MAX).filter(|id| !used.contains(id));
            for (name, value) in &mut indices {
                let index = match *value {
                    Some(index) => index,
                    None => free.next().context("material_index exceeds 65535 distinct indices; assign shared material pass indices")?,
                };
                *value = Some(index);
                material_ids.entry(index).or_default().push(name.clone());
            }
            material_indices_base = record_words.checked_add(u32::try_from(material_words.len())?)
                .context("material pass index table address overflow")?;
            let start = material_words.len();
            material_words.resize(start + objects.len(), 0);
            for (original, address) in addresses.into_iter().enumerate() {
                if let Some((name, _)) = address {
                    material_words[start + original_to_grouped[original] as usize] = u32::from(indices[&name].unwrap());
                }
            }
        }
        let surface_tables_base = if primary_uv_table != 0 || material_indices_base != 0 {
            let base = record_words.checked_add(u32::try_from(material_words.len())?)
                .context("surface pass table address overflow")?;
            material_words.extend([material_indices_base, primary_uv_table]);
            base
        } else { 0 };
        // Shutter endpoints follow the entire static table, including light groups.
        let table_bytes = std::mem::size_of_val(records.as_slice()) as u64 + material_words.len() as u64 * 4;
        admit_material_table(&r.device.limits(), table_bytes, 0)?;
        let mut record_bytes = bytemuck::cast_slice::<_, u8>(&records).to_vec();
        record_bytes.extend_from_slice(bytemuck::cast_slice(&material_words));
        let mut material_table = textures.table(&mat_layout, record_bytes, shadow_solids.count>0)?;
        let mut leaders = std::collections::HashMap::new();
        for (index, draw) in draws.iter_mut().enumerate() {
            if let Some(deform) = &mut draw.deform {
                deform.leader = *leaders.entry(deform.job).or_insert(index);
            }
        }
        // Surface snapshots (including phased copies) have their own packed
        // descriptors. Publish both cells and range into every retained copy.
        if let Some(programs)=&programs {
            for (name,&slot) in &native_ids {
                for copy in std::iter::once(slot).chain(phased.iter().filter(|((s,_),_)|*s==slot).map(|(_, &copy)|copy)) {
                    let record=records[copy];
                    if record.tag[0]==0 {continue;}
                    let layout=programs.input_layout(record.tag[0]);
                    let base=record.tag[3] as usize;
                    for field in &layout.fields {
                        if !matches!(field.ty,vork_slang::Type::FloatGrid|vork_slang::Type::VectorGrid) {continue;}
                        let Some(vork_scene::v2::Input::Grid(binding))=input.materials[name].inputs.get(&field.name) else {continue;};
                        if input.buffers[&binding.grid].dims.is_none() || !computed_attribute_sources.contains(&binding.grid) {continue;}
                        let descriptor=material_words[base-record_words as usize+field.offset];
                        dense_destinations.push((binding.grid.clone(),record.tag[3]+descriptor+4));
                    }
                }
            }
        }
        dense_destinations.sort();
        dense_destinations.dedup();
        let dense=if scene_inputs {crate::dense::Dense::install(r, input, program_buffers.as_ref(), dense_destinations, dense_certificates, emission_certificates,
            medium.iter().flat_map(|medium| medium.motion_inputs()), medium_base, table_bytes)?} else {None};

        let mut field_objects=std::collections::BTreeMap::<String,u32>::new();
        for draw in &draws {
            if let NodeKind::Mesh {geometry,..}=&nodes[roots[draw.object as usize].node].node.kind {
                let geometry=&input.geometry[geometry];
                if matches!(geometry.topology,vork_scene::v2::Topology::Implicit) {
                    let name=geometry.attributes.values().next().unwrap();
                    field_objects.entry(name.clone()).and_modify(|object|*object=(*object).min(draw.instances.start)).or_insert(draw.instances.start);
                }
            }
        }
        let mut frame_readers: std::collections::BTreeSet<_> = dense.iter()
            .flat_map(crate::dense::Dense::frame_columns).cloned().collect();
        let mut implicit_fields=std::collections::BTreeMap::<String,ImplicitField>::new();
        for draw in &mut draws {
            let node=&nodes[roots[draw.object as usize].node].node;
            if let NodeKind::Mesh {geometry,..}=&node.kind {
                let geometry=&input.geometry[geometry];
                if matches!(geometry.topology,vork_scene::v2::Topology::Implicit) {
                    ensure!(!draw.evaluated(), "implicit geometry cannot use skinning or displacement; evolve the scalar field instead");
                    ensure!(!medium_materials.contains(&draw.material), "implicit geometry does not yet support a material medium stage");
                    // Implicit fields have one surface and no material ranges.
                    if let NodeKind::Mesh {materials:bindings,..}=&node.kind
                        && let Some(name)=bindings.first()
                        && stages.get(name).is_some_and(|s| s.surface)
                    {
                        let subsurface=if let Some(instance)=programs::instance(input,name)? {
                            programs.as_ref().context("implicit material program")?.is_subsurface(&instance)
                        } else {materials::openpbr_values(input,Some(name),animated_inputs.get(name).unwrap_or(&Default::default()),|_|Ok(0))?.capabilities.subsurface};
                        ensure!(!subsurface, "implicit geometry does not yet support subsurface scattering");
                    }
                    let name=geometry.attributes.values().next().unwrap();
                    frame_readers.extend(geometry.buffer_dependencies().cloned());
                    let pages=program_buffers.as_ref().unwrap();
                    let dims=input.buffers[name].dims.unwrap();
                    let spans:Vec<_>=pages.bindings[name].spans.iter().map(|s|(pages.storage[s.page as usize].clone(),s.clone())).collect();
                    if !implicit_fields.contains_key(name) {
                        let acceleration=std::sync::Arc::new(crate::implicit_acceleration::Acceleration::new(r,dims,&spans,field_objects[name])?);
                        implicit_fields.insert(name.clone(),ImplicitField {source:name.clone(),statuses:Vec::new(),dims,spans,acceleration});
                    }
                    if let Some(status)=&geometry.status {
                        let binding=&pages.bindings[&status.buffer];
                        ensure!(binding.count==1 && binding.width==1,"geometry.status requires one u32 element");
                        let span=&binding.spans[0];
                        implicit_fields.get_mut(name).unwrap().statuses.push((
                            format!("node {:?}: {}",node.name,status.message),
                            pages.storage[span.page as usize].clone(),u64::from(span.offset)*4));
                    }
                    for object in draw.instances.clone() {objects[object as usize].metadata[1] |= vork_slang::registry::OBJECT_IMPLICIT;}
                    draw.implicit=Some(implicit_fields[name].clone());
                }
            }
        }
        for draw in &mut draws {
            use crate::geometry_chain::Kind;
            draw.final_stage = geometry_stages.iter().copied().rev().find(|stage| match stage {
                Kind::Deform => draw.deform.is_some(),
                Kind::Compute => draw.computed,
                Kind::Displace => draw.displacement.is_some(),
            });
            let name=&nodes[roots[draw.object as usize].node].node.name;
            for (stage,active) in [(vork_scene::v2::GeometryStage::Deform,draw.deform.is_some()),(vork_scene::v2::GeometryStage::Compute,draw.computed),(vork_scene::v2::GeometryStage::Displace,draw.displacement.is_some())] {
                ensure!(!active || input.geometry_stages.contains(&stage),"geometry_stages omits {} required by node {:?}; add \"{}\" to geometry_stages",stage.name(),name,stage.name());
            }
        }
        let sources: Vec<_> = nodes.iter().enumerate().map(|(i,n)|
            (!crate::compute::places_instances(input,&n.node) || compute_nodes.contains(&i)).then_some(&n.node)).collect();
        // A source row cannot represent several displaced flat corners when
        // deformation can change their normals independently.
        for draw in draws.iter().filter(|draw|draw.deform.is_some() && draw.displacement.is_some()) {
            let root=&roots[draw.object as usize];
            let node=&nodes[root.node].node;
            let NodeKind::Mesh {geometry,..}=&node.kind else {continue;};
            let shape=&input.geometry[geometry];
            let canonical=reference_names.contains(&node.name) || draw.computed && crate::geometry_chain::Kind::before(&geometry_stages,crate::geometry_chain::Kind::Displace,crate::geometry_chain::Kind::Compute);
            if !canonical || shape.attributes.contains_key("NORMAL") || !programs.as_ref().unwrap().displacement_uses_normal(records[draw.material].tag[0]) {continue;}
            if let Some(indices)=&shape.indices {
                let mut used=std::collections::HashSet::new();
                ensure!(buffer_data.data[indices].words.iter().all(|&vertex|used.insert(vertex)),
                    "node {:?}: normal-dependent canonical displacement has shared deforming flat-normal rows; author NORMAL or split triangle vertices before compute",node.name);
            }
        }
        // Canonical geometry dispatches run during compute initialization, so
        // their objects need the same material routing as presentation draws.
        for draw in &draws {
            for object in draw.instances.clone() {
                objects[object as usize].material_index[0] = phased
                    .get(&(draw.material, roots[object as usize].time_offset.to_bits()))
                    .copied()
                    .unwrap_or(draw.material)
                    as u32;
            }
        }
        let geometry_inputs = if !reference_names.is_empty() || draws.iter().any(|draw| draw.computed
            && matches!(&nodes[roots[draw.object as usize].node].node.kind,
                NodeKind::Mesh {geometry,..} if compute::geometry_has_deformation(input,&input.geometry[geometry]) || draw.displacement.is_some())) {
            let required = compute::predecessor_geometries(&prepared_compute)?;
            crate::geometry_sampling::Inputs::new(r, input, &buffer_data,
                program_buffers.as_ref().context("geometry input buffers")?, &required, &reference_names, &rest_positions, &surface_areas,
                &nodes, &assets, &animation, &targets, &roots, &draws,
                &geometry_stages, displacement.as_ref(), displacement_tracks, &material_table, &objects, &attribute_names)?
        } else { None };
        let takes = if scene_inputs && !input.take_destinations().is_empty() {
            crate::take_playback::Takes::install(input, base, opened, &buffer_data, &nodes, &roots, &draws,
                program_buffers.as_ref().context("missing take destination buffers")?, animation.clone())?
        } else { None };
        let mut take_indices = std::collections::BTreeMap::new();
        if options.simulation_outputs_only {
            for (name, geometry) in &input.geometry {
                if matches!(geometry.topology, vork_scene::Topology::Triangles)
                    && crate::computed_geometry::dynamic(input, geometry) {
                    take_indices.insert(name.clone(), crate::take_capture::triangle_indices(geometry, &buffer_data)?);
                }
            }
        }
        // Take indices retain their own shared columns. No later stage needs
        // the decoded scene buffers while building compute and ray resources.
        drop(buffer_data);
        let omit_simulation_replay = approximate_path_looks && !options.simulation_outputs_only
            && crate::raster_admission::omits_simulation_replay(input);
        let only_omitted_compute = omit_simulation_replay && takes.is_none()
            && !draws.iter().any(|draw| draw.computed)
            && input.compute_materials().all(|(_, _, program)| program.schedule == Some(vork_scene::v2::ComputeSchedule::Simulation));
        let mut compute = if scene_inputs && !only_omitted_compute {compute::Compute::install(
            r,
            input,
            base,
            program_buffers.as_ref(),
            &prepared_compute,
            Some(crate::compute_trace::Scene {nodes:&nodes,objects:&objects,materials:&materials,integrator:&render.settings.integrator,words:&material_words,word_base:record_words as usize,identity:query_identity.map(|h|h.finalize())}),
            &sources,
            &roots,
            &draws,
            render.fps,
            render.duration.clone(),
            geometry_inputs,
            takes,
            None,
            &dynamic_material_buffers,
            frame_readers,
            opened,
        )?} else {None};
        if let Some(compute) = &mut compute {
            if reservations.ray_query_candidates != 0 {
                #[cfg(test)]
                let (initial, ceiling) = (r.test_initial_candidate_allowance, r.test_candidate_allowance);
                #[cfg(not(test))]
                let (initial, ceiling) = (None, None);
                compute.set_candidate_allowance(r, crate::rt::candidate_allowance(reservations.ray_query_candidates, initial, ceiling));
            }
            if omit_simulation_replay {
                compute.omit_simulation_replay();
            }
            compute.bind_material_attributes(r, program_buffers.as_ref().unwrap(), material_attribute_sources)?;
        }
        if let Some(compute) = &compute {
            for (i, draw) in draws.iter().enumerate() {
                if compute.computed_draw(i) {
                    for object in draw.instances.clone() {
                        let root = &mut roots[object as usize];
                        nodes[root.node].dynamic = true;
                        root.local = Mat4::IDENTITY;
                        let previous = objects[object as usize];
                        objects[object as usize] = Object {
                            model: nodes[root.node].world,
                            previous_model: nodes[root.node].world,
                            next_model: nodes[root.node].world,
                            ..previous
                        };
                    }
                }
            }
        }
        let computed_geometry = draws.iter().map(|draw| {
            if !draw.computed { return Ok(None); }
            let node = &nodes[roots[draw.object as usize].node].node;
            let visual_key = if matches!(node.kind, NodeKind::Mesh { .. }) { "" } else { draw.gltf_node.1.as_str() };
            let (geometry, buffers) = if let Some(visual) = options.admitted.simulated_visuals
                .get(&node.name)
                .and_then(|paths| paths.get(visual_key))
            {
                (&visual.geometry, program_buffers.as_ref().context("simulated visual particle storage")?)
            } else if let NodeKind::Mesh { geometry, .. } = &node.kind {
                (geometry, compute.as_ref().and_then(|compute| compute.geometry_buffers(draw.object))
                    .context("computed geometry requires object-private solver storage")?)
            } else {
                anyhow::bail!("missing simulated visual geometry");
            };
            let historical_attributes=draw.displacement.is_some() && draw.layout.custom!=0 && crate::geometry_chain::Kind::before(&geometry_stages,
                crate::geometry_chain::Kind::Compute,crate::geometry_chain::Kind::Displace);
            crate::computed_geometry::Mesh::new(r, &input.geometry[geometry], draw, &attribute_names, buffers,historical_attributes, matches!(node.kind, NodeKind::Asset { .. }))
                .map(Some).with_context(|| format!("node {:?}, computed geometry setup", node.name))
        }).collect::<Result<Vec<_>>>()?;
        let path_media=medium.as_ref().map(|m|m.words[1]);
        let plan = crate::plan::ScenePlan::new(
            effects, &render, &draws, &materials, &nodes, &roots, &objects, &light_plan, &animation,
            rays, compute.as_ref(),
        );
        let mut plan = plan;
        plan.visibility_samples=output_dependencies.visibility_samples(&render.settings,plan.visibility_samples);
        plan.crypto = !active_cryptomatte.is_empty();
        let controls_only_path = plan.effects.path && allocation_dependencies.controls();
        if !allocation_dependencies.beauty && !allocation_dependencies.coverage && !allocation_dependencies.aovs && !allocation_dependencies.catcher && !allocation_dependencies.light_groups && !allocation_dependencies.noisy_image && !allocation_dependencies.crypto && !allocation_dependencies.path_passes() && !effects.implicit && !controls_only_path {
            plan.decoupled=false; plan.screen_refraction=false; plan.cluster=false;
            plan.effects.path=false;
        }
        if (ray_refraction || plan.effects.path) && solids.boundaries.is_empty() {
            // Thin-only transport still queries the common per-object/instance
            // identity tables. Every entry explicitly denotes no solid owner.
            solids.boundaries.resize(objects.len(),u32::MAX);
            solids.owners.resize(objects.len(),u32::MAX);
        }
        timing.begin("bound path dielectric occupancy");
        let occupancy=crate::passes::path::occupancy(&solids,&draws,&roots,&nodes,&objects,compute.as_ref(),&animation,&targets);
        // Release retained triangle meshes used only for static solid surface-clearance proofs.
        for draw in &mut draws {
            if !draw.computed && draw.exit_geometry.as_ref().is_some_and(|g| g.point_centers.is_empty()) {
                draw.exit_geometry = None;
            }
        }
        // Camera containment can only find an interior if some sample starts
        // within a solid's bounds. Prove that none does, for every reachable
        // camera at every view size and for the whole install, or keep the query.
        let kept_view = options.previous_resources.is_some() || options.view_picture;
        let film_radius = render.settings.integrator.path().map(|p| p.quality.film_filter.width);
        let camera_exterior = plan.effects.path && occupancy.camera_exterior(|| {
            let resolutions:Vec<[u32;2]>=std::iter::once(render.camera_film())
                .chain(crate::camera_program::views(input,&nodes,&animation,&options.initial_time,&planned_image_order).into_values().flatten()).collect();
            crate::camera_program::origin_balls(&camera_programs,&nodes,&animated_inputs,&resolutions,&render,film_radius,
                |node|crate::passes::path::position_at_rest(node,&nodes,&animation,&targets))
        })?;
        // A thin-only walk retains an empty occupancy state. One unused slot
        // keeps the existing transport specialization distinct from no transport;
        // real solid capacity remains the geometry-derived bound.
        timing.begin("prepare render graph and transport queues");
        let refraction_capacity=occupancy.refraction_capacity(ray_refraction);
        if plan.decoupled {
            crate::passes::decoupled::supported(&plan, !ray_refraction && medium.as_ref().is_some_and(|m|m.words[1]>0) && draws.iter().any(|d|materials[d.material].solid_transmission))?;

        }
        plan.effects.image_feedback = (rays || effects.probes || effects.fibre)
            && input.image_reads(None).iter().any(|name|
                input.images.get(name).is_some_and(|image| image.render.is_some()));
        let graph = crate::graph::Graph::new(&plan, readback.any())?;
        let transients = crate::graph::Transients::new(&graph, &r.residency);
        let random_walk=plan.effects.path && material_spatial_subsurface
            && render.settings.integrator.subsurface_method()==Some(vork_scene::v2::SubsurfaceMethod::RandomWalk);
        let subsurface_ids=if random_walk {crate::passes::path::mesh_identities(&draws,&roots)?} else {Vec::new()};
        let subsurface_bounds=if random_walk {crate::passes::path::subsurface_owner_bounds(&draws,&roots,&subsurface_ids)} else {Vec::new()};
        // All-directional and all-area scenes benefit from folding emitter sampling
        // in the hit kernels. Point, spot and mixed scenes share the record path.
        use crate::forward_variant::{FEATURE_LIGHT_AREA, FEATURE_LIGHT_SUN, FEATURE_LIGHT_TYPES};
        use vork_scene::LightShape;
        let mut kinds = 0;
        for &index in &light_plan.nodes {
            if let NodeKind::Light { shape, .. } = &nodes[index].node.kind {
                kinds |= match shape {
                    LightShape::Sun => FEATURE_LIGHT_SUN,
                    LightShape::Rectangle | LightShape::Ellipse => FEATURE_LIGHT_AREA,
                    LightShape::Point | LightShape::Spot => FEATURE_LIGHT_TYPES,
                    LightShape::Environment => 0,
                };
            }
        }
        let mut light_features = match kinds {
            // Environment lighting has its own path and needs no local-emitter code.
            0 => 0,
            _ => {
                let types = match kinds {
                    FEATURE_LIGHT_SUN | FEATURE_LIGHT_AREA => kinds,
                    _ => FEATURE_LIGHT_TYPES,
                };
                types | materials::FEATURE_PUNCTUAL | materials::FEATURE_FINITE
                    | materials::FEATURE_RECTANGLE | materials::FEATURE_ELLIPSE
            }
        };
        if light_plan.nodes.iter().any(|&i| crate::rt::traces_shadows(&nodes[i].node.kind)) {
            light_features |= materials::FEATURE_SHADOW_RAYS;
        }
        // Ray hits can reach every installed material, including off-camera draws.
        // Capture the union before raster's variant budget can replace individual
        // material keys with its generic fallback.
        let hit_material_features = materials.iter().fold(materials::FEATURE_SPECIALIZED, |union, m| union | m.features);
        if let Some(compute) = &mut compute {
            if reservations.ray_query_candidates != 0 {
                #[cfg(test)]
                let (initial, ceiling) = (r.test_initial_candidate_allowance, r.test_candidate_allowance);
                #[cfg(not(test))]
                let (initial, ceiling) = (None, None);
                compute.set_candidate_allowance(r, crate::rt::candidate_allowance(reservations.ray_query_candidates, initial, ceiling));
            }
            compute.prepare_bridge(r, &draws, &objects)?;
        }
        // Ray shadow candidates read other materials' opacity, not only the
        // receiver's textures. Never prune that lookup using the receiver key.
        let ray_alpha = if ray_shadows {
            materials::texture_feature("geometry_opacity")
        } else {
            0
        };
        for material in &mut materials {
            material.features |= light_features | ray_alpha;
        }
        // Lit-only programs have no surface continuation or boundary walk.
        let lit_camera_programs = materials.iter().filter(|m| m.features & materials::FEATURE_LIT != 0)
            .map(|m| m.program).collect();
        // Independent hit kernels share immutable installed material facts. Compile
        // Slang and create driver pipelines concurrently, joining before drawing.
        // The hit union already contains every candidate’s texture facts;
        // raster’s receiver-only alpha expansion would erase that global proof.
        let features = hit_material_features | light_features;
        let mut visibility = vec![plan.visibility_samples];
        if !render.settings.pinhole_instant && animation.has_shutter_animation() { visibility.push(1); }
        if plan.decoupled {
            if allocation_dependencies.coverage {visibility.push(4);}
            for settings in &views[1..] {
                visibility.push(crate::render_images::camera_sampling(&nodes, settings, camera)?.2);
            }
        }
        materials::bound_features(&mut materials, draws.iter().map(|d| (d.layout, d.material)));
        // Controls and camera evaluations compile the same authored source for
        // independent GPU stages. Install both concurrently before any draw.
        let raw_geometry_keys: Vec<pipelines::GeometryKey> = draws
            .iter()
            .zip(&plan.draws)
            .filter(|(draw, _)| draw.rasterized())
            .flat_map(|(draw, flags)| {
                pipelines::Role::kinds(flags, plan.decoupled)
                    .iter()
                    .copied()
                    .chain(
                        crate::fibre_transport::Stage::ALL
                            .into_iter()
                            .filter(|_| plan.effects.fibre && flags.hair)
                            .map(|stage| crate::bundles::Kind::Fibre(stage, false)),
                    )
                    .filter(|&kind| graph.draws(kind))
                    .map(|kind| {
                        pipelines::Role::geometry_key(
                            kind,
                            flags,
                            &materials[draw.material],
                            draw.layout,
                            slang.field_controls || slang.software_raster,
                        )
                    })
            })
            .collect();
        let control_groups = build_control_groups(
            &raw_geometry_keys,
            programs.as_ref(),
            &mut slang,
        )?;
        let geometry_keys: std::collections::HashSet<pipelines::GeometryKey> = raw_geometry_keys
            .into_iter()
            .map(|(layout, role)| (layout, role.remap_control_program(&control_groups)))
            .collect();
        let camera_kernels = plan.decoupled.then(|| {
            let fixed_draws = !medium_sources && !program_trace && !slang.field_controls
                && !nodes.iter().any(|node| crate::compute::places_instances(input, &node.node));
            let mut camera_features = features | (materials::installed_features(&materials) & (
                crate::forward_variant::FEATURE_INSTALLED
                | crate::forward_variant::FEATURE_SUBSURFACE
                | crate::forward_variant::FEATURE_HAIR
                | crate::forward_variant::FEATURE_SCATTERING
                | crate::forward_variant::FEATURE_NULL_CONNECTION
                | crate::forward_variant::FEATURE_SURFACE_COVERAGE
            ));
            let light_capacity = light_plan.capacity();
            if light_capacity <= vork_slang::renderer_registry::REG_ANALYTIC_LIGHT_SAMPLES as usize {
                camera_features |= crate::forward_variant::FEATURE_SECONDARY_EXACT_LIGHTS;
            }
            if light_capacity <= 1 {
                camera_features |= crate::forward_variant::FEATURE_SECONDARY_SINGLE_LIGHT;
            }
            crate::passes::decoupled::KernelPlan::new(&draws, camera_features, &plan, &render, &visibility, &records,
                &lit_camera_programs, refraction_capacity, !emitter_profiles.is_empty() || slang.face_images, &mut slang,
                programs.as_ref(), &materials, fixed_draws)
        }).transpose()?;
        if let Some(plan) = &camera_kernels {
            material_table.set_program_bins(&r.queue, records.len(), &plan.program_bins);
        }
        let empty = programs::Programs::default();
        let installed_programs=programs.as_ref().unwrap_or(&empty);
        let opaque = vork_slang::registry::FLAG_OPAQUE_BLOCKER;
        let instances: Vec<_> = draws
            .iter()
            .enumerate()
            .flat_map(|(i, d)| d.instances.clone().map(move |object| (i, object)))
            .collect();
        let glossy_world_permitted = installed_programs.has_lit() && environment.node.is_none_or(|i| {
            animation.possible_visibility_masks(&nodes)[i] & constants::RAY_SPECULAR != 0
        });
        slang.path_fields = draws.iter().any(|draw| draw.implicit.is_some());
        slang.shadow_surface_programs = records.iter()
            .filter(|r| r.tag[0] != 0 && r.tag[2] & (opaque | constants::FLAG_VERTEX_ALPHA) != opaque)
            .map(|r| r.tag[0]).collect();
        slang.shadow_surface_programs.sort_unstable();
        slang.shadow_surface_programs.dedup();
        if !medium_sources && !crate::proofs::Group::Coverage.disabled()
            && let Some(programs) = programs.as_ref()
            && let Some(native) = programs.native.as_ref()
        {
            let mut tags: std::collections::BTreeSet<u32> = slang.shadow_surface_programs.iter().copied().collect();
            for tag in 1..=(native.camera.len() as u32) {
                if programs.control_group_facts(tag).2 {
                    tags.insert(tag);
                }
            }
            slang.secondary_shadow_subset = if tags.is_empty() {
                Some(None)
            } else if tags.len() < native.camera.len() {
                let mut subset = programs.camera_subset(&tags, 0)?;
                subset.prefix_modules("shadow_", Some("ShadowPrograms"));
                Some(Some(std::sync::Arc::new(subset)))
            } else {
                None
            };
        }
        slang.solid_surface_programs = draws.iter()
            .filter(|d| records[d.material].tag[0] != 0
                && d.instances.clone().any(|obj| solids.owners.get(obj as usize).is_some_and(|&owner| owner != u32::MAX)))
            .map(|d| records[d.material].tag[0]).collect();
        slang.solid_surface_programs.sort_unstable();
        slang.solid_surface_programs.dedup();
        slang.endpoint_surface_programs = records.iter()
            .filter(|r| r.tag[0] != 0 && r.tag[2] & vork_slang::registry::FLAG_NO_SURFACE_SCATTER != 0)
            .map(|r| r.tag[0]).collect();
        slang.endpoint_surface_programs.sort_unstable();
        slang.endpoint_surface_programs.dedup();
        let shadow_skip_solids = solids.count != 0 && (
            links.has_shadow_filters()
            || nodes.iter().any(|node| matches!(&node.node.kind, NodeKind::Light { shape, .. }
                if !matches!(shape, vork_scene::LightShape::Environment) && !node.node.kind.casts_shadows()))
            || draws.iter().any(|draw| {
                draw.instances.clone().any(|object| {
                    solids.owners.get(object as usize).is_some_and(|&owner| owner != u32::MAX)
                        && roots.get(object as usize).is_some_and(|root| {
                            buffers::node_visibility_mask(&nodes, root.node) & constants::RAY_SHADOW == 0
                                || crate::plan::shadow_visibility_animated(&nodes, root.node, &animation)
                        })
                })
            })
        );
        let has_authored_surfaces = slang.surface_calls.unwrap_or(false);
        let mut queues = crate::passes::path::StageQueues {
            sort_surfaces: has_authored_surfaces,
            authored_surface: has_authored_surfaces,
            photons: false,
            propagation: slang.propagation.is_some(),
            medium: path_media.is_some(),
            skip_first_stage: false,
            deferred_first: None,
            first_outputs: None,
            mesh_sources: crate::emitters::has_sources(&draws, &instances, &materials, false),
            deferred_mesh_sources: instances.iter().any(|&(index, _)| {
                let draw = &draws[index];
                records[draw.material].tag[2] & vork_slang::registry::FLAG_CONSTANT_PROGRAM_EMISSION == 0
                    && crate::emitters::supports(draw, &materials[draw.material], false)
            }),
            fields: slang.path_fields,
            volume_emitters: slang.propagation.is_none() && medium.as_ref().is_some_and(|m| m.native.volume_emitters),
            field_emitters: draws.iter().any(|d| d.implicit.is_some() && crate::emitters::field_source(&materials[d.material])),
            physical_hair: installed_programs.has_physical_hair(),
            authored_queries: installed_programs.dependencies().trace,
            opaque_endpoints: solids.count == 0
                && camera_exterior
                && !spectral
                && !camera_programs.iter().any(|c| c.spectral || c.sensor)
                && !crate::catcher::has_catchers(input)
                && records.iter().any(|r| {
                    r.tag[2] & (vork_slang::registry::FLAG_NO_SURFACE_SCATTER | constants::FLAG_VERTEX_ALPHA)
                        == vork_slang::registry::FLAG_NO_SURFACE_SCATTER
                }),
            lit_receivers: installed_programs.has_lit(),
            lit_visibility: records.iter().any(|r| r.tag[2] & (FLAG_LIT_HOOK | FLAG_LIT_IGNORES_RGB) == FLAG_LIT_HOOK) && (slang.propagation.is_some() || nodes.iter().any(|n|
                matches!(n.node.kind, NodeKind::Asset { .. }) || matches!(&n.node.kind, NodeKind::Light { shape, .. }
                    if !matches!(shape, vork_scene::LightShape::Environment) && (medium.is_some() || solids.count!=0 || n.node.kind.casts_shadows())))),
            // A kept camera may later enter a solid. Retain its boundary
            // pipeline with the installation and use the current proof at dispatch.
            camera_boundary: !camera_exterior || (kept_view && !occupancy.solids.is_empty()),
            solid: solids.count != 0,
            boundary_contact: false,
            walk: random_walk,
            measure_optics: camera_programs.iter().any(|c| c.sensor),
            weight_arrivals: spectral || camera_programs.iter().any(|c| c.spectral || c.sensor),
            thickness: has_subsurface && render.settings.integrator.subsurface_method()==Some(vork_scene::v2::SubsurfaceMethod::Thickness),
            shadow_shade: records.iter().enumerate().any(|(i, r)| {
                r.tag[2] & (opaque | constants::FLAG_VERTEX_ALPHA) != opaque
                    && materials.get(i).is_some_and(|material| {
                        material.closest_coverage != materials::ClosestCoverage::Empty
                            || material.medium_boundary
                            || plan.effects.trace
                            || draws.iter().any(|d| d.material == i && (d.implicit.is_some() || d.procedural_points.is_some()))
                    })
            }),
        };
        slang.path_field_sources = queues.field_emitters || queues.volume_emitters;
        slang.boundary_compute = queues.solid
            && !queues.fields
            && !draws.iter().any(|d| {
                materials[d.material].solid_transmission
                    && (d.implicit.is_some() || d.curves.is_some() || d.procedural_points.is_some())
            })
            && draws.iter().filter(|d| materials[d.material].solid_transmission).all(|d| {
                let m = &materials[d.material];
                let flags = records[d.material].tag[2];
                m.program == 0
                    || (flags & vork_slang::registry::FLAG_CONSTANT_BOUNDARY != 0
                        && (solids.count <= 1 || flags & vork_slang::registry::FLAG_FULL_COVERAGE != 0)
                        && (occupancy.overlap <= 1 || flags & vork_slang::registry::FLAG_BOUNDARY_MATCH_KNOWN != 0))
            });
        slang.boundary_constant_only = slang.boundary_compute
            && draws.iter().filter(|d| materials[d.material].solid_transmission).all(|d| {
                let flags = records[d.material].tag[2];
                flags & vork_slang::registry::FLAG_CONSTANT_BOUNDARY != 0
                    && (solids.count <= 1 || flags & vork_slang::registry::FLAG_FULL_COVERAGE != 0)
                    && (occupancy.overlap <= 1 || flags & vork_slang::registry::FLAG_BOUNDARY_MATCH_KNOWN != 0)
            });
        slang.boundary_no_contacts = slang.boundary_constant_only && solids.count <= 1;
        queues.boundary_contact = slang.boundary_compute && solids.count > 1;
        slang.no_local_surface_sources &= !queues.mesh_sources && !slang.path_field_sources;
        let has_points = draws.iter().any(|d| d.procedural_points.is_some());
        let has_media_boundary = draws.iter().any(|d| materials[d.material].medium_boundary);
        let has_single_sided_solid = !occupancy.solids.is_empty()
            && draws.iter().any(|d| {
                let m = &materials[d.material];
                !m.double_sided && (m.transmissive || m.preserve_solid_backfaces)
            });
        let all_curves_full = draws.iter().all(|d| d.curves.is_none() || materials[d.material].closest_coverage == materials::ClosestCoverage::Full);
        let all_curves_opaque = draws.iter().all(|d| d.curves.is_none() || materials[d.material].opaque_blocker);
        if has_single_sided_solid && slang.closest_filter_programs.is_empty() && r.adapter_info.backend != wgpu::Backend::Metal {
            slang.native_triangle_closest = false;
        }
        if r.adapter_info.backend == wgpu::Backend::Metal
            && slang.native_curves && !has_points && !has_media_boundary
            && !queues.fields && !queues.authored_queries && !crate::catcher::has_catchers(input)
            && !crate::proofs::Group::Coverage.disabled() && medium.is_none()
            && all_curves_full && slang.closest_filter_programs.is_empty()
        {
            slang.native_triangle_closest = true;
            slang.native_curve_closest = true;
        }
        let pure_shadow_base = !crate::proofs::Group::Coverage.disabled()
            && !has_points && !has_media_boundary && !queues.fields && !queues.authored_queries
            && !crate::catcher::has_catchers(input)
            && !links.has_shadow_filters() && !has_single_sided_solid;
        if pure_shadow_base && !queues.shadow_shade && !slang.procedural_hits {
            slang.native_triangle_shadow = true;
        } else if pure_shadow_base && !queues.shadow_shade && r.adapter_info.backend == wgpu::Backend::Metal
            && slang.native_curves && all_curves_opaque
        {
            slang.native_triangle_shadow = true;
            slang.native_curve_shadow = true;
        } else if pure_shadow_base && r.adapter_info.backend != wgpu::Backend::Metal
            && (!slang.procedural_hits || all_curves_opaque)
        {
            slang.split_shadow = true;
        }
        if r.adapter_info.backend != wgpu::Backend::Metal && !crate::proofs::Group::Coverage.disabled()
            && slang.procedural_hits && !has_points
        {
            slang.opaque_procedural_closest = all_curves_full;
            slang.opaque_procedural_shadow = all_curves_opaque;
        }
        let has_absorbing_solids = draws.iter().any(|d| d.implicit.is_none() && materials[d.material].solid_absorption);
        slang.shadow_filter_programs = draws.iter().map(|d| &materials[d.material])
            .filter(|m| m.program != 0 && (!m.opaque_blocker || m.medium_boundary)
                && (m.closest_coverage != materials::ClosestCoverage::Empty || m.medium_boundary || has_absorbing_solids))
            .map(|m| m.program)
            .collect();
        let coverage_slot_for = |program: u32| -> Option<u32> {
            callable_slots.get(program.checked_sub(1)? as usize)
                .and_then(|slots| slots[0].checked_add(1))
        };
        let subset_base = !crate::proofs::Group::Coverage.disabled()
            && !has_points && !queues.fields && !queues.authored_queries;
        if subset_base && (!slang.procedural_hits || all_curves_full) {
            let slots = slang.closest_filter_programs.iter().copied()
                .filter(|&p| p != 0)
                .filter_map(coverage_slot_for)
                .collect();
            slang.closest_active_slots = Some(slots);
        }
        if subset_base && (!slang.procedural_hits || all_curves_opaque) {
            let mut trace_slots = std::collections::BTreeSet::new();
            let mut shade_slots = std::collections::BTreeSet::new();
            for &p in &slang.shadow_filter_programs {
                if p != 0 {
                    if let Some(cov) = coverage_slot_for(p) {
                        trace_slots.insert(cov);
                        shade_slots.insert(cov);
                    }
                    shade_slots.insert(p);
                }
            }
            slang.shadow_active_slots = Some(if slang.split_shadow { Default::default() } else { trace_slots });
            slang.shadow_shade_active_slots = Some(shade_slots);
        }
        // The geometry and visibility proofs are install facts. Compile the
        // lamp tree and MIS replay out of both hot stages on other scenes.
        slang.shared_lamp_hits = specular_lamp_receiver && light_plan.nodes.len()>1
            && slang.propagation.is_none() && !slang.procedural_hits && medium.is_none()
            && !queues.fields && !queues.authored_queries && !queues.shadow_shade
            // Replay keeps its receiver state in the boundary queues' interface record.
            && !queues.solid && !queues.camera_boundary
            && !queues.weight_arrivals && !queues.physical_hair && !crate::catcher::has_catchers(input);
        // Automatic progressive photon caustics: active when the scene has
        // reflective or refractive casters (static, keyframed, rigid-take, or
        // GPU-evaluated) and at least one small light or compact emitter.
        // The caster aperture, sun launch distance, and distance-dependent lamp
        // flags are reduced per sample on the GPU in photon_bounds::Frame.
        let photon_requested = render.settings.integrator.path().is_some_and(|p| {
            p.quality.caustics.photon
                && p.quality.bounces.total > 0
                && (modes.refractive || modes.reflective)
        });
        let mut photon_caustics = false;
        let photon_geometry = photon_requested.then(|| photon_eligible(
            &modes, draws.iter(), &materials, &roots, &nodes, &animation, &targets,
            compute.as_ref(), &light_plan, &links, |row| objects[row].model,
        ));
        if photon_geometry == Some(true) {
            let unsupported_reason = if queues.propagation { Some("the scene uses custom propagation") }
                else if queues.fields { Some("the scene uses implicit fields") }
                else if queues.lit_receivers { Some("the scene uses custom lit receivers") }
                else if spectral && !dispersion_only { Some("the scene uses spectral transport beyond glass dispersion") }
                else if camera_programs.iter().any(|c| !c.standard_camera || c.sensor || c.spectral) { Some("the camera uses custom rays or sensor response") }
                else if crate::catcher::has_mattes(input) { Some("the scene uses matte catchers") }
                else if !active_light_groups.is_empty() { Some("the scene uses light groups") }
                else { None };
            if let Some(reason) = unsupported_reason {
                crate::warnings::dropped_once(
                    "photon_caustics_unavailable",
                    serde_json::json!({"reason": reason}),
                    format!("Photon caustics are unavailable because {reason}. Rendering refractive caustics with ordinary path tracing."),
                );
            } else {
                photon_caustics = true;
                light_plan.photon_caustics = true;
            }
        }
        if let Some(path) = render.settings.integrator.path_mut() {
            path.quality.caustics.photon = photon_caustics;
        }
        let sealed_glass = if !photon_caustics {
            sealed_materials.extend(sealed_glass.materials);
            sealed_glass.receivers
        } else { Vec::new() };
        queues.camera_boundary |= photon_caustics;
        queues.photons = photon_caustics;
        slang.path_photons = photon_caustics;
        // Photon caustics claim the camera_boundary interface record and own
        // caustic light-hit merging, so lamp replay cannot coexist with them.
        slang.shared_lamp_hits &= !photon_caustics;
        let deps = allocation_dependencies;
        let first = crate::passes::path::FirstOutputs {
            authored: deps.aovs && !render.aovs.is_empty() && installed_programs.writes_aovs(),
            crypto: deps.crypto,
            guides: slang.denoise || deps.denoise_guides || crate::catcher::has_mattes(input)
                || crate::passes::path::FirstOutputs::surface_guides(deps),
        };
        let has_catchers = crate::catcher::has_catchers(&scene) && (deps.beauty || deps.catcher);
        queues.skip_first_stage = !first.stage(
            crate::slang_forward::PathTarget::new(r).inline_first_guides(), slang.spectral, has_catchers);
        // A proved opaque authored surface can color a guide, but cannot reject
        // a triangle candidate or contribute a transmitting contact.
        let blocks = |flags: u32| flags & (opaque | constants::FLAG_VERTEX_ALPHA) == opaque;
        let triangle_guides = queues.medium && !plan.effects.implicit && slang.denoise
            && !first.authored && !slang.procedural_hits
            && records.iter().all(|record| record.tag[0] == 0 || blocks(record.tag[2]));
        slang.no_camera_optics = !queues.tracks_optics();
        queues.plan_first_outputs(first.replay(), triangle_guides, || {
            // Include installed records a device-authored placement can select.
            !slang.procedural_hits && records.iter().all(|record|
                record.tag[0] == 0 && blocks(record.tag[2]))
        });
        let _defer_bg = options.provisional_shaders.then(|| r.compiler.defer_background_guard());
        timing.begin("install path trace stages");
        let mut trace = if plan.effects.path && transport_needed {
            crate::passes::path::install_trace(r, &slang, installed_programs, options, queues)?
        } else { None };
        // The view table sizes their arena (passes::path::interior_reservation).
        if let Some(installed) = &mut trace { installed.trace.interiors = occupancy.overlap > 0; }
        // Each live staged path retains one row of this many solid descriptors.
        let (path_interior_row, path_interior_bound) = (occupancy.interior_row(), occupancy.interior_bound());
        timing.begin("plan and compile pipelines");
        let mut kernels:Vec<_>=camera_kernels.iter().flat_map(|plan|plan.kernels.iter().copied()).collect();
        let probe_kernels = crate::probes::kernels(features);
        if plan.effects.probes { kernels.extend(probe_kernels); }
        let instances: Vec<_> = draws
            .iter()
            .enumerate()
            .flat_map(|(i, d)| d.instances.clone().map(move |object| (i, object)))
            .collect();
        // The GI bit can omit fractional triangles only if no geometric trace
        // or compact probe evaluator observes it. Compute snapshots own a separate TLAS.
        let full_coverage_masks = if !crate::proofs::Group::Coverage.disabled() && rays && !plan.effects.trace && !plan.effects.path && !plan.effects.probes
            && draws.iter().any(|d| d.ray_nonopaque && materials[d.material].fractional_coverage) {
            let mut equivalent = if fixed_visibility { constants::RAY_VISIBILITY_ALL } else { 0 };
            for &(draw, object) in &instances {
                if equivalent == 0 { break; }
                let draw = &draws[draw];
                let material = &materials[draw.material];
                if draw.implicit.is_some() || (draw.ray_nonopaque && material.fractional_coverage) { continue; }
                let root = &roots[object as usize];
                if root.imported_pose.is_some() || draw.computed { equivalent = 0; break; }
                // Collapse and absence remove all ray bits together. Compare
                // the authored memberships before either can hide an instance.
                let mask = buffers::node_visibility_mask(&nodes, root.node) & root.imported_visibility;
                equivalent &= if !material.transparent && mask & constants::RAY_DIFFUSE != 0 { mask } else { !mask };
            }
            equivalent | constants::RAY_GI_OCCLUDER
        } else { 0 };
        let mesh_source_lighting = (plan.effects.reflections || plan.effects.ray_indirect || plan.effects.probes)
            && crate::emitters::has_sources(&draws, &instances, &materials, true);
        use crate::forward_variant::{
            FEATURE_SECONDARY_EXACT_LIGHTS, FEATURE_SECONDARY_NO_MESH_EMITTERS, FEATURE_SECONDARY_SINGLE_LIGHT,
        };
        let mut secondary_features = features;
        // Capacity includes animated lights that can appear in later frames.
        let light_capacity = light_plan.capacity();
        if light_capacity <= vork_slang::renderer_registry::REG_ANALYTIC_LIGHT_SAMPLES as usize {
            secondary_features |= FEATURE_SECONDARY_EXACT_LIGHTS;
        }
        if light_capacity <= 1 {
            secondary_features |= FEATURE_SECONDARY_SINGLE_LIGHT;
        }
        // Path can share the ray table, where transparent sources also qualify.
        if !mesh_source_lighting && (!plan.effects.path || !crate::emitters::has_sources(&draws, &instances, &materials, false)) {
            secondary_features |= FEATURE_SECONDARY_NO_MESH_EMITTERS;
        }
        let emitter_profiles_present = !emitter_profiles.is_empty() || slang.face_images;
        let has_null_connection = records
            .iter()
            .any(|rec| (rec.tag[2] & vork_slang::registry::FLAG_NULL_CONNECTION) != 0);
        let use_hit_wavefront = (plan.effects.reflections || plan.effects.ray_indirect)
            && !field_controls
            && !plan.effects.trace
            && medium.is_none()
            && programs.as_ref().is_some_and(|p| p.native.as_ref().is_some_and(|n| !n.camera.is_empty() && !n.capabilities.lit));
        let hit_eval_tag_count = if use_hit_wavefront {
            let progs = programs.as_ref().unwrap();
            let count = progs.native.as_ref().unwrap().camera.len() as u32;
            for tag in 1..=count {
                slang.hit_eval_units.insert(tag, std::sync::Arc::new(progs.hit_eval_unit(tag)?));
            }
            slang.hit_prepared_hair = progs.has_hair();
            slang.hit_prepared_physical_hair = progs.has_physical_hair();
            count
        } else {
            0
        };
        let reflections_kernel = (!use_hit_wavefront && plan.effects.reflections).then_some(
            pipelines::ProgramKernel::Reflections { features: secondary_features, emitter_profiles: emitter_profiles_present },
        );
        let gi_kernel = (!use_hit_wavefront && plan.effects.ray_indirect).then_some(
            pipelines::ProgramKernel::Gi { features: secondary_features, emitter_profiles: emitter_profiles_present },
        );
        let gi_wavefront_kernels = (use_hit_wavefront && plan.effects.ray_indirect).then_some((
            pipelines::ProgramKernel::GiWavefront { stage: pipelines::GiStage::Trace, features: secondary_features, emitter_profiles: emitter_profiles_present },
            pipelines::ProgramKernel::GiWavefront { stage: pipelines::GiStage::Shade, features: secondary_features, emitter_profiles: emitter_profiles_present },
        ));
        let reflections_wavefront_kernels = (use_hit_wavefront && plan.effects.reflections).then_some((
            pipelines::ProgramKernel::ReflectionsWavefront { stage: pipelines::ReflectionsStage::Trace, features: secondary_features, emitter_profiles: emitter_profiles_present },
            pipelines::ProgramKernel::ReflectionsWavefront { stage: pipelines::ReflectionsStage::Shade, features: secondary_features, emitter_profiles: emitter_profiles_present },
            has_null_connection.then_some(pipelines::ProgramKernel::ReflectionsWavefront { stage: pipelines::ReflectionsStage::Continue, features: secondary_features, emitter_profiles: emitter_profiles_present }),
        ));
        let hit_eval_kernels: Vec<_> = (1..=hit_eval_tag_count)
            .map(|tag| pipelines::ProgramKernel::HitProgramEval { tag })
            .collect();
        kernels.extend(reflections_kernel);
        kernels.extend(gi_kernel);
        if let Some((t, s)) = gi_wavefront_kernels {
            kernels.extend([t, s]);
        }
        if let Some((t, s, c)) = reflections_wavefront_kernels {
            kernels.extend([t, s]);
            kernels.extend(c);
        }
        kernels.extend(hit_eval_kernels.iter().copied());
        let emission_only = draws.iter().all(|draw| !materials[draw.material].receives_lighting);
        let spatial_lighting_eligible = !emission_only && !mesh_source_lighting
            && !plan.transparent && !plan.effects.path && !plan.effects.subsurface
            && medium.is_none() && !spectral && !records.iter().any(|record| record.tag[0] != 0)
            && light_plan.capacity() <= vork_slang::renderer_registry::REG_ANALYTIC_LIGHT_SAMPLES as usize;
        let spatial_lighting_installed = spatial_lighting_eligible
            && plan.effects.denoise
            && render.settings.integrator.denoiser().is_some()
            && !render.settings.center_lighting
            && render.settings.filtering == vork_scene::RasterFiltering::SpatialGather;
        slang.no_spatial_lighting = !spatial_lighting_installed;
        // Emission-only views also use the compact centroid kernel. Their view
        // flags skip the gather, and they need no general transparency walks.
        slang.centroid_composition = (!slang.no_spatial_lighting || emission_only) && camera_kernels.as_ref().is_some_and(|camera| camera.implicit_slots)
            && !plan.effects.subsurface && !plan.screen_refraction;
        if let Some(camera) = &camera_kernels {
            use crate::{graph::Pass, passes::decoupled};
            let graph = crate::graph::Graph::for_view(&plan, readback.any(), output_dependencies, &render.settings)?;
            if graph.runs(Pass::Visibility) || (field_controls && graph.runs(Pass::Forward)) {
                let facts = decoupled::LightingFacts {
                    scene: &scene, plan: &plan, cameras: &camera_programs, nodes: &nodes, lights: &light_plan,
                    has_catchers, has_media: medium.is_some(), spectral, probe_lit: camera.probe_lit(),
                    evaluation_words: camera.evaluation_words, materials: camera.material_count, emission_only, mesh_source_lighting,
                };
                let shape = decoupled::ViewShape::new(&plan, camera.table_only(), refraction_capacity,
                    reservations.visibility_pool, decoupled::mesh_corners(&draws));
                let (exposure, _) = crate::plan::sampling_counts(&render, true);
                decoupled::admit_camera(r.planning_memory(r.camera_memory), facts, &render, &graph, exposure, plan.visibility_samples, None, shape,
                    &decoupled::camera_limits(r.device.limits()))?;
            }
        }
        let (pipelines, kernel_inputs) = if builtin {
            (r.cached_pipelines(raster_samples), Default::default())
        } else {
            r.program_pipelines_for(raster_samples, ray_shadows, slang.clone(), &geometry_keys, &kernels, options.provisional_shaders)?
        };
        let geometry_recipes = pipelines.declare_geometry(geometry_keys);
        let camera_recipes = camera_kernels.as_ref()
            .map(|plan| crate::passes::decoupled::CameraRecipes::declare(r, &pipelines, plan, &kernel_inputs, variants, options.provisional_shaders))
            .transpose()?;
        let reflections_recipe = reflections_kernel.map(|kernel| {
            pipelines::KernelRecipe::declare(r, &pipelines, kernel, &kernel_inputs, variants, "hardware reflections")
        });
        let gi_recipe = gi_kernel.map(|kernel| {
            pipelines::KernelRecipe::declare(r, &pipelines, kernel, &kernel_inputs, variants, "ray-traced diffuse indirect")
        });
        let gi_wavefront_recipes = gi_wavefront_kernels.map(|(trace, shade)| (
            pipelines::KernelRecipe::declare(r, &pipelines, trace, &kernel_inputs, variants, "ray-traced diffuse indirect trace"),
            pipelines::KernelRecipe::declare(r, &pipelines, shade, &kernel_inputs, variants, "ray-traced diffuse indirect shade"),
        ));
        let reflections_wavefront_recipes = reflections_wavefront_kernels.map(|(trace, shade, cont)| (
            pipelines::KernelRecipe::declare(r, &pipelines, trace, &kernel_inputs, variants, "hardware reflections trace"),
            pipelines::KernelRecipe::declare(r, &pipelines, shade, &kernel_inputs, variants, "hardware reflections shade"),
            cont.map(|k| pipelines::KernelRecipe::declare(r, &pipelines, k, &kernel_inputs, variants, "hardware reflections continue")),
        ));
        let hit_eval_recipes: Vec<_> = hit_eval_kernels
            .iter()
            .map(|&kernel| pipelines::KernelRecipe::declare(r, &pipelines, kernel, &kernel_inputs, variants, "secondary hit program eval"))
            .collect();
        let probe_recipes = render.settings.integrator.probe_volume().map(|(_, bounces)| {
            let recipes = crate::probes::declare_pipelines(r, &pipelines, probe_kernels, &kernel_inputs, variants);
            (recipes, bounces)
        });
        timing.begin("finish textures and pipelines");
        let cached=&*pipelines;
        let effects_compiler=Some({let pipelines=pipelines.clone();scope.spawn(move ||pipelines.ensure_effects(r,effects))});
        let probe_compiler = probe_recipes.map(|(recipes, bounces)| {
            let pipelines = pipelines.clone();
            (scope.spawn(move || crate::probes::pipelines(r, &pipelines, recipes)), bounces)
        });
        // Independently authored AOVs, light groups and catcher references require fixed sampling.
        let path = trace.map(|trace| {
            let quality = &render.settings.integrator.path().expect("path trace").quality;
            let adaptive = quality.adaptive.enabled && render.aovs.is_empty() && active_light_groups.is_empty() && active_cryptomatte.is_empty() && !allocation_dependencies.requires_fixed_sampling() && !crate::catcher::has_catchers(input) && std::env::var_os("VORK_AUDIT_FIXED_SAMPLES").is_none();
            crate::passes::path::Pipeline::new(r, trace, adaptive, random_walk, path_media, quality.bounces.volume, options)
        });
        let asset_pipeline_start = Instant::now();
        let (decoupled, reflections, gi, reflections_wavefront, gi_wavefront, hit_eval_units, geometry_pipelines) = std::thread::scope(|scope| {
            let assets = scope.spawn(|| cached.ensure_assets(r, &plan));
            let geometry = scope.spawn(|| pipelines.install_geometry_with(r, &geometry_recipes, variants, options.provisional_shaders));
            let reflections = reflections_recipe.map(|recipe| {
                let pipelines = &pipelines;
                scope.spawn(move || pipelines.install_hit_with(r, recipe, variants, options.provisional_shaders))
            });
            let gi = gi_recipe.map(|recipe| {
                let pipelines = &pipelines;
                scope.spawn(move || pipelines.install_hit_with(r, recipe, variants, options.provisional_shaders))
            });
            let gi_wf = gi_wavefront_recipes.map(|(trace, shade)| {
                let pipelines = &pipelines;
                let t = scope.spawn(move || pipelines.install_hit_with(r, trace, variants, options.provisional_shaders));
                let s = scope.spawn(move || pipelines.install_hit_with(r, shade, variants, options.provisional_shaders));
                (t, s)
            });
            let refl_wf = reflections_wavefront_recipes.map(|(trace, shade, cont)| {
                let pipelines = &pipelines;
                let t = scope.spawn(move || pipelines.install_hit_with(r, trace, variants, options.provisional_shaders));
                let s = scope.spawn(move || pipelines.install_hit_with(r, shade, variants, options.provisional_shaders));
                let c = cont.map(|k| scope.spawn(move || pipelines.install_hit_with(r, k, variants, options.provisional_shaders)));
                (t, s, c)
            });
            let hit_eval = (!hit_eval_recipes.is_empty()).then(|| {
                let pipelines = &pipelines;
                let recipes = &hit_eval_recipes;
                scope.spawn(move || -> Result<Vec<pipelines::Drawn<wgpu::ComputePipeline>>> {
                    let cursor = std::sync::atomic::AtomicUsize::new(0);
                    let workers = recipes.len().min(std::thread::available_parallelism().map_or(1, usize::from));
                    let mut built: Vec<(usize, pipelines::Drawn<wgpu::ComputePipeline>)> = std::thread::scope(|inner| {
                        let handles: Vec<_> = (0..workers)
                            .map(|_| inner.spawn(|| -> Result<Vec<(usize, pipelines::Drawn<wgpu::ComputePipeline>)>> {
                                let mut out = Vec::new();
                                loop {
                                    let idx = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    let Some(recipe) = recipes.get(idx) else { break };
                                    out.push((idx, pipelines.install_hit_with(r, recipe.clone(), variants, false)?));
                                }
                                Ok(out)
                            }))
                            .collect();
                        let mut all = Vec::with_capacity(recipes.len());
                        for handle in handles {
                            all.extend(pipelines::join(handle)?);
                        }
                        anyhow::Ok(all)
                    })?;
                    built.sort_by_key(|(idx, _)| *idx);
                    Ok(built.into_iter().map(|(_, p)| p).collect())
                })
            });
            let decoupled = camera_kernels.as_ref().zip(camera_recipes).map(|(kernels, recipes)|
                crate::passes::decoupled::Install::new(r, &pipelines, &draws, &plan, &render,
                    ray_refraction, refraction_capacity, variants, kernels, recipes)).transpose();
            use pipelines::join;
            join(assets)?;
            let gi_wf = gi_wf.map(|(t, s)| anyhow::Ok(GiWavefrontPipelines {
                trace: join(t)?,
                shade: join(s)?,
            })).transpose()?;
            let refl_wf = refl_wf.map(|(t, s, c)| anyhow::Ok(ReflectionsWavefrontPipelines {
                trace: join(t)?,
                shade: join(s)?,
                continue_trace: c.map(join).transpose()?,
            })).transpose()?;
            let hit_eval_units = hit_eval.map(join).transpose()?.unwrap_or_default();
            anyhow::Ok((decoupled?,
             reflections.map(join).transpose()?,
             gi.map(join).transpose()?,
             refl_wf,
             gi_wf,
             hit_eval_units,
             join(geometry)?))
        })?;
        let software_geometry = (pipelines.software_raster && !plan.decoupled && graph.rasterizes()).then(|| crate::passes::decoupled::RasterGeometry::new(r,&draws,&plan)).transpose()?;
        // Stop at a driver failure creating these pipelines instead of building
        // the rest of the scene on a lost device.
        r.errors.check()?;
        let mut default_channels=vec![0f32,0.,0.,0.,1.,1.,1.,1.];
        if let Some(stride)=draws.iter().filter(|d|d.curves.is_some() && d.rasterized()).map(|d|d.layout.attribute_stride()).max() {
            default_channels.resize(default_channels.len().max(stride as usize/4),0.);
        }
        let vertex_defaults = init(
            &r.device,
            "default vertex channels",
            bytemuck::cast_slice(&default_channels),
            wgpu::BufferUsages::VERTEX,
        );
        pipeline_ms +=
            asset_pipeline_start.elapsed().as_secs_f64() * 1000. + textures.pipeline_ms.get();
        // Texture GPU work runs while geometry and its pipelines are installed.
        // Complete readback/alpha correction before any shadow or colour draw.
        // Decoder ownership outlives source metadata; unused images retain the
        // same error behavior and every worker finishes before scene readiness.
        image_decoders.finish()?;
        let texture_finish = Instant::now();
        textures.preparation.finish(r)?;
        textures.upload_ms.set(textures.upload_ms.get() + texture_finish.elapsed().as_secs_f64() * 1000.);
        let object_bytes = (objects.len().max(1) * std::mem::size_of::<GpuObject>()) as u64;
        let object_limit = crate::residency::buffer_room(&r.device, limits.max_buffer_size.min(limits.max_storage_buffer_binding_size), object_bytes);
        ensure!(
            object_bytes <= object_limit,
            crate::gpu_memory::device_limit(format_args!("object storage (backend {:?}, adapter {:?}, driver {:?})",r.adapter_info.backend,r.adapter_info.name,r.adapter_info.driver), format_args!("{object_bytes} bytes"), format_args!("{object_limit} bytes"), "reduce geometry instance count")
        );
        let direct_instances = init(&r.device, "direct camera instances",
            bytemuck::cast_slice(&vec![0u32; objects.len().max(1)]), wgpu::BufferUsages::VERTEX);
        let geometry_vertex_bytes = draws
            .iter()
            .flat_map(|d| [d.vertices.clone(), d.attributes.clone()])
            .collect::<std::collections::HashSet<_>>()
            .iter()
            .map(|buffer| buffer.size())
            .sum();
        // The compute bridge broadcasts one evaluated parent per draw. GPU-written
        // transforms must never enter the per-instance CPU dirty/upload path.
        let mut computed_parent = vec![None::<usize>; roots.len()];
        if let Some(c) = &compute {
            for (id, d) in draws.iter().enumerate() {
                if c.computed_draw(id) {
                    let parent = d.instances.start as usize;
                    for object in d.instances.clone() {
                        computed_parent[object as usize].get_or_insert(parent);
                    }
                }
            }
        }
        let dynamic_objects = roots
            .iter()
            .enumerate()
            .filter_map(|(i, root)| match computed_parent[i] {
                Some(parent) => (i == parent).then_some(i),
                None => (nodes[root.node].dynamic || root.imported_pose.is_some()).then_some(i),
            })
            .collect();
        let empty_blas = Default::default();
        let retained_blas = options.previous_resources.as_ref().map(|previous| {
            let same_device = previous.device.as_ref() == Some(&r.device);
            (if same_device { previous.blas.as_ref() } else { &empty_blas }, &mut static_resources.blas)
        });
        timing.begin("install acceleration structures");
        // Compute queries have their own immutable acceleration snapshot.
        // View acceleration structures are consumed only by rendered frames.
        let motion_history = effects.path
            && (graph.uses("resolved motion") || graph.views.image_renders().next().is_some());
        let rays = (rays && !options.simulation_outputs_only)
            .then(|| crate::rt::Rays::new(r, &draws, &instances, &objects, &plan.casters.instances[0], ray_refraction || effects.ray_indirect || effects.reflections || crate::rt::other_hit_surfaces(&scene) || program_coverage || program_trace, full_coverage_masks != 0, motion_history, &materials, &render.settings.integrator, film_radius, &solids.boundaries, &solids.owners, &subsurface_ids, &subsurface_bounds, &occupancy.solids, medium_sources, retained_blas))
            .transpose()?;
        timing.begin("release installation temporaries");
        // Point shape construction and immutable compute-query snapshots need
        // the retained source topology. Only computed publications keep it after
        // their installation lowerings have acquired the shared shape.
        for draw in &mut draws {
            if !draw.computed && draw.exit_geometry.as_ref().is_some_and(|g|!g.point_centers.is_empty()) {draw.exit_geometry=None;}
        }
        timing.begin("finish scene resources and join install workers");
        let capture_controls = input.materials.values().any(|m| {
            m.implementation() != vork_scene::v2::MaterialImplementation::OpenPbr
                && m.inputs.values().any(|v| {
                    let name = match v {
                        vork_scene::v2::Input::Texture(t) => Some(&t.image),
                        _ => None,
                    };
                    name.is_some_and(|n| input.images.get(n).is_some_and(|i| i.render.is_some()))
                })
        });
        let fibre = if effects.fibre {
            let suns:Vec<_>=light_plan.nodes.iter().map(|&i|matches!(&nodes[i].node.kind,NodeKind::Light {shape:vork_scene::LightShape::Sun,..})).collect();
            let resolution=light_plan.nodes.iter().map(|&i| match &nodes[i].node.kind {
                NodeKind::Light {..}=>crate::constants::FIBRE_CAPTURE_RESOLUTION.max(fibre_view_side),_=>1
            }).max().unwrap_or(1);
            let capture_plan=crate::fibre_transport::Plan::new(&suns,resolution,r.planning_memory(r.max_texture_allocation),&limits)?;
            Some(crate::fibre_transport::Persistent::new(r,capture_plan,suns.len(),&pipelines.fibre_capture_layout,
                programs.as_ref().map_or(Default::default(), |p|p.dependencies()),plan.deform))
        } else {None};
        let probes = probe_compiler.map(|(compiler, bounces)| {
            let dependencies = programs.as_ref().map_or(Default::default(), |p| p.dependencies());
            let timed = dependencies.time || medium.as_ref().is_some_and(|m| crate::proofs::Group::Fog.disabled() || m.native.time_dependent) || compute.is_some() || plan.deform || animation.has_material_bindings();
            {
                let mut field=probe_field.context("retained indirect lighting: missing receiver field")?;
                if let Some(rays)=rays.as_ref().filter(|r|r.probe_emitters) {field.header.visibility_policy[3]=rays.emitters;}
                let pipelines = pipelines::join(compiler)?;
                crate::probes::Volume::new(r, pipelines, field, bounces, timed, plan.exposure_samples, !render.settings.pinhole_instant && animation.has_shutter_animation(), dependencies, dependencies.time || compute.is_some() || plan.deform || animation.has_material_bindings(), !programs.as_ref().is_some_and(|p|p.has_lit()))
            }
        }).transpose()?;
        for draw in &mut draws {
            draw.ray_corners = None;
            if draw.computed {draw.exit_geometry=None;}
        }

        let effect_wait = Instant::now();
        if let Some(compiler) = effects_compiler {
            compiler.join().map_err(|panic| crate::failure::panicked("scene effect pipeline compiler", panic))??;
        }
        pipeline_ms += effect_wait.elapsed().as_secs_f64() * 1000.;
        let sampling = crate::sampling::Parameters::new(&r.device, &scene, &render, allocation_dependencies, plan.exposure_samples);
        if options.previous_resources.is_some() {
            static_resources.device.get_or_insert_with(|| r.device.clone());
            static_resources.views = std::sync::Arc::new(textures.resident.take());
        }
        if let Some(capture) = &compiler_inputs {
            ensure!(capture.lock().unwrap().valid(), "compiler inputs changed during installation; retry the command");
        }
        let take_instances = if options.simulation_outputs_only && options.simulation_state_reads.is_none() {
            program_buffers.as_ref().map(|buffers| {
                crate::take_capture::InstanceTakeCapture::install(r, input, buffers, &nodes, &roots, &draws)
            }).transpose()?.flatten()
        } else {
            None
        };
        let glass_rows: std::collections::HashMap<_, _> = draws.iter()
            .filter(|draw| materials[draw.material].transmissive || materials[draw.material].surface_coverage || materials[draw.material].null_connection)
            .flat_map(|draw| draw.instances.clone()).map(|row| (row, roots[row as usize].node)).collect();
        let labels = std::sync::Arc::new(crate::frame::AuthoredNodeLabels::new(
            glass_rows.values().copied().chain(normal_rows.iter().map(|row| row.node)),
            |i| (nodes[i].parent, nodes[i].node.name.as_str())));
        let crossing_limits = render.settings.integrator.path().map(|p| {
            let transparent = p.quality.bounces.transparent;
            let solid = p.quality.bounces.total.min(p.quality.bounces.transmission);
            #[cfg(any(test, feature = "test-support"))]
            let (transparent, solid) = {
                let (transparent, solid) = r.reference_transport_bounces
                    .map_or((transparent, solid), |limit| (limit, limit));
                (r.reference_transparent_bounces.unwrap_or(transparent), solid)
            };
            (transparent, solid)
        });
        let transmission_nodes = crate::frame::TransmissionNodes {
            owners: glass_rows,
            labels: labels.clone(),
            crossing_limits,
        };
        let native_simulated_visuals: std::collections::BTreeMap<String, String> = options
            .admitted
            .simulated_visuals
            .iter()
            .filter_map(|(node, paths)| paths.get("").map(|visual| (node.clone(), visual.geometry.clone())))
            .collect();
        let simulated_visual_buffers = (!native_simulated_visuals.is_empty())
            .then_some(program_buffers)
            .flatten();
        let installed = Self {
            session_view,
            take_indices,
            take_instances,
            pinned_variants: options.variants.fallback(),
            ray_history: None,
            reusable_slot: None,
            spatial_lighting_eligible,
            spatial_lighting_installed,
            initial_pose_time: options.initial_time.clone(),
            warnings: Default::default(),
            nested_world: options.view_picture,
            compiler_inputs,
            editable_poses: Vec::new(),
            edit_animated_inputs: if kept_view {animated_inputs} else {Default::default()},
            first_program_material: native_ids.iter().find(|(_, slot)| materials[**slot].program != 0)
                .map(|(name, _)| scene.origins.get(&format!("materials.{name}"))
                    .filter(|_| name.starts_with('~')).map(|paths| paths.join(", ")).unwrap_or_else(|| name.clone())),
            authored_normal_warnings: std::sync::Arc::new(crate::frame::AuthoredNormalWarnings { rows: normal_rows, labels }),
            editable_bindings,
            static_resources,
            has_subsurface,
            camera_emission_only: emission_only,
            has_catchers,
            light_groups: active_light_groups,
            main_light_groups,
            surface_tables_base,
            material_ids,
            image_light_groups,
            cryptomatte,
            geometry_stages,
            footage: std::mem::take(&mut textures.footage), file_images,
            reservations,
            sampling,
            displacement,
            compositor,
            image_order: planned_image_order,
            image_settings: views.into_iter().skip(1).map(|view| view.settings).collect(),
            main_outputs: output_dependencies,
            shadows: crate::residency::Cache::new(&r.residency),
            compute,
            dense,
            computed_geometry,
            native_simulated_visuals,
            simulated_visual_buffers,
            rays,
            animation,
            dynamic_objects,
            instance_poses: Default::default(),
            pipelines,
            camera_obstructions,
            camera_solids: if kept_view && plan.effects.path && occupancy.solids.iter().all(|solid| solid.rest_bounds.is_some()) {occupancy.solids} else {Vec::new()},
            plan,
            graph,
            transients,
            path,
            reflections,
            reflections_wavefront,
            decoupled,
            software_geometry,
            gi,
            gi_wavefront,
            hit_eval_units,
            hit_mesh_emitters: mesh_source_lighting,
            gi_budget: Default::default(),
            reflection_budget: Default::default(),
            probes,
            fibre,
            geometry_vertex_bytes,
            geometry_pipelines,
            control_groups,
            vertex_defaults,
            direct_instances,
            environment,
            scattering_fits,
            shared_connection_visibility,
            glossy_world_permitted,
            full_coverage_masks,
            propagation_base: record_words + propagation_offset as u32,
            curve_projection: if kept_view {curve_projection} else {Default::default()},
            curve_sides, camera_views,
            camera_exterior,
            path_interior_row,
            path_interior_bound,
            film_radius,
            camera_programs,
            spectral,
            dispersion_only,
            photon_caustics,
            photon_geometry,
            links,
            medium_edit: if options.previous_resources.is_some() { medium.as_ref().map(|m| m.edit_layout()).transpose()?.flatten() } else { None },
            medium_base,
            medium_vacuum,
            environment_base: record_words,
            has_media: medium.is_some(),
            has_interior_media: medium.is_some() && transport.finite_media.iter().any(|name| stages[name].surface),
            shadow_skip_solids,
            mesh_source_lighting,
            medium_certified_times: medium.as_ref().filter(|m| m.needs_time_certificate(input)).map(|_| medium::certification_times(input)),
            emitter_profiles,
            assets,
            pipeline_ms,
            environment_install_ms,
            checked_shader_capacity: true,
            material_table,
            material_bind_ms,
            asset_decode_ms,
            texture_upload_ms: textures.upload_ms.get(),
            texture_cache_hits: textures.cache_hits.get(),
            render,
            scene,
            nodes,
            targets,
            roots,
            transmission_nodes: std::sync::Arc::new(transmission_nodes),
            object_ids: std::sync::Arc::new(serde_json::Value::Array(object_ids)),
            camera,
            light_plan,
            pane_suns,
            sealed_materials,
            sealed_glass,
            draws,
            implicit_fields:implicit_fields.into_values().collect(),
            draw_groups,
            opaque_ranks,
            materials,
            surface_bucket_count,
            authored_surface_bucket_count,
            objects: std::sync::Arc::new(objects),
            display_program,
            surface_dependencies: programs.as_ref().map_or(Default::default(), |p|p.program_dependencies()),
            main_subset: None,
            capture_controls,
            readback,
            install_time: Duration::ZERO,
            install_stages_ms: Vec::new(),
        };
        Ok(Box::new(installed))
    }
    pub(crate) fn release_reusable_slot(&mut self) {
        if let Some(slot) = self.reusable_slot.take() {
            if crate::frame::RayHistory::supports(self) && self.ray_history.is_none() {
                self.ray_history = slot.into_ray_history().map(Box::new);
            }
        }
    }

    pub(crate) fn set_request_denoise(&mut self, renderer: &Renderer, settings: &vork_scene::Settings) -> Result<bool> {
        let active = &self.render.settings;
        let denoiser = settings.integrator.denoiser();
        if active.integrator.denoiser() == denoiser && active.reconstruct == settings.reconstruct
            && active.explicit_denoise == settings.explicit_denoise { return Ok(true); }
        let wants_spatial = denoiser.is_some()
            && !settings.center_lighting
            && settings.filtering == vork_scene::RasterFiltering::SpatialGather
            && self.spatial_lighting_eligible;
        if !self.image_order.is_empty() || self.scene.has_composition_parts()
            || self.warnings.contains_code("denoiser_unavailable")
            || active.integrator.is_path() != settings.integrator.is_path()
            || active.integrator.denoiser().is_some_and(|d| d.sequence) != denoiser.is_some_and(|d| d.sequence)
            || (settings.reconstruct || denoiser.is_some()) && !self.plan.effects.denoise
            || wants_spatial && !self.spatial_lighting_installed
            || denoiser.is_some() && crate::denoise::ensure_runtime(renderer).is_err()
        {
            return Ok(false);
        }
        self.release_reusable_slot();
        for current in [&mut self.render.settings, &mut self.scene.render.settings] {
            let slot = match &mut current.integrator {
                vork_scene::Integrator::Path(path) => &mut path.denoiser,
                vork_scene::Integrator::Raster(raster) => &mut raster.denoiser,
            };
            *slot = denoiser.cloned();
            current.reconstruct = settings.reconstruct;
            current.explicit_denoise = settings.explicit_denoise;
        }
        Ok(true)
    }

    /// Frame slots own the output attachments. Reuse the world when the new
    /// camera extent preserves its install-time geometry and camera proofs.
    pub(crate) fn resize_view(&mut self, renderer: &Renderer, scene: &Scene, dynamic_resize: bool) -> Result<bool> {
        let size = scene.render.resolution;
        let old = self.render.resolution;
        if old == size && self.render.preview_film == scene.render.preview_film { return Ok(true); }
        let fibre_side = |[w, h]: [u32; 2]| crate::constants::FIBRE_CAPTURE_RESOLUTION.max(w.max(h));
        if !dynamic_resize && self.fibre.is_some() && fibre_side(old) != fibre_side(size) { return Ok(false); }
        // Custom or animated optics can lose their calibration at a new aspect.
        // Re-evaluate a static standard lens at the requested extent.
        let [ow, oh] = self.render.camera_film();
        let [w, h] = scene.render.camera_film();
        if u64::from(ow) * u64::from(h) != u64::from(w) * u64::from(oh) {
            for camera in &self.camera_programs {
                if !camera.standard_camera || self.edit_animated_inputs.contains_key(&camera.material) {
                    return Ok(false);
                }
                let state = self.nodes[camera.node].camera.as_ref().expect("installed camera");
                state.calibration(scene.render.camera_aspect())?;
            }
        }
        let camera = if self.view_active() { Some(Node::SESSION_VIEW_NAME) } else { scene.render.camera.as_deref() };
        let mut views = crate::camera_program::views_for_camera(scene, &self.nodes, &self.animation,
            &self.initial_pose_time, &self.image_order, camera);
        for name in self.camera_views.keys() {
            views.entry(name.clone()).or_insert_with(|| vec![scene.render.camera_film()]);
        }
        if !dynamic_resize && !self.curve_sides.is_empty() {
            let projected = crate::curves::installed_sides(scene, &self.nodes, &self.curve_projection, &self.animation, &views)?;
            if projected != self.curve_sides {
                return Ok(false);
            }
        }
        let mut render = self.render.clone();
        render.resolution = size;
        render.preview_film = scene.render.preview_film;
        let studio_workspace = self.graph.views.entries[self.graph.views.camera].studio_workspace
            .map(|_| crate::passes::resolve::studio_workspace(&renderer.device.limits(), size, self.pipelines.raster_samples)).transpose()?;
        self.check_visibility_budget(renderer, &render, self.plan.visibility_samples)?;
        if !self.camera_solids.is_empty() {
            let resolutions: Vec<_> = std::iter::once(render.camera_film()).chain(views.values().flatten().copied()).collect();
            let balls = crate::camera_program::origin_balls(&self.camera_programs, &self.nodes, &self.edit_animated_inputs,
                &resolutions, &render, self.film_radius, |id| crate::passes::path::position_at_rest(id, &self.nodes, &self.animation, &self.targets))?;
            self.camera_exterior = crate::passes::path::camera_exterior(&self.camera_solids, balls.as_deref());
        }
        self.render = render;
        self.scene.render.resolution = size;
        self.scene.render.preview_film = scene.render.preview_film;
        self.camera_views = views;
        let camera = &mut self.graph.views.entries[self.graph.views.camera];
        camera.extent = size;
        camera.studio_workspace = studio_workspace;
        self.gi_budget = Default::default();
        self.reflection_budget = Default::default();
        if let Some(camera) = &mut self.decoupled { camera.reset_budgets(); }
        self.release_reusable_slot();
        self.transients.retire_layout();
        Ok(true)
    }

    /// Retained shots have released their frame slots before changing budgets.
    pub(crate) fn set_sampling(&mut self, r: &Renderer, samples: u32, seed: u32) -> Result<()> {
        let previous_samples = self.render.settings.samples;
        if samples == previous_samples && seed == self.render.settings.seed {
            return Ok(());
        }
        use vork_limits::{MAX_RENDER_SAMPLES, MIN_RENDER_SAMPLES};
        ensure!((MIN_RENDER_SAMPLES..=MAX_RENDER_SAMPLES).contains(&samples),
            "render samples must be in {MIN_RENDER_SAMPLES}..={MAX_RENDER_SAMPLES}");
        let mut render = self.render.clone();
        render.settings.samples = samples;
        render.settings.seed = seed;
        let (exposure, visibility, passes) =
            crate::plan::ScenePlan::sample_reservations(&render, self.plan.effects.path, self.animation.has_shutter_animation());
        let passes = passes + 2 * u64::from(self.readback.path_passes.vector);
        let visibility=self.main_outputs.visibility_samples(&render.settings,visibility);
        self.check_visibility_budget(r, &render, visibility)?;
        if let Some(decoupled) = &mut self.decoupled {
            let image_visibility = if self.image_settings.iter().any(|s| !s.integrator.is_path()) { samples } else { 1 };
            decoupled.set_visibility_budget(r, &self.pipelines, visibility.max(image_visibility))?;
        }

        let sampling = crate::sampling::Parameters::new(&r.device, &self.scene, &render, self.plan.effects.outputs.unwrap_or_default(), exposure);
        if let Some(probes) = &mut self.probes
            && probes.set_exposure_budget(r, exposure)?
            && let Some(shadows) = self.shadows.get() {
            self.shadows.insert(shadows.rebind_probes(probes.storage()), 0);
        }

        for settings in &mut self.image_settings {
            settings.samples = samples;
        }
        for view in &mut self.graph.views.entries[self.graph.views.images.clone()] {
            let crate::views::ViewKind::Image { render: image, .. } = &mut view.kind else { unreachable!("installed image view") };
            image.settings.settings.samples = samples;
            (image.exposure_samples, image.visibility_samples) = crate::plan::sampling_counts(&image.settings, false);
        }
        for image in self.footage.values_mut().filter_map(|image| image.canvas.as_mut()) {
            image.set_sample_budget(samples);
        }
        if !self.image_order.is_empty() {
            self.transients.submit.lock().unwrap().invalidate_captures();
        }
        self.scene.render.settings.samples = samples;
        self.scene.render.settings.seed = seed;
        self.render = render;
        self.sampling = sampling;
        self.gi_budget = Default::default();
        self.reflection_budget = Default::default();
        if let Some(camera) = &mut self.decoupled { camera.reset_budgets(); }
        (self.plan.exposure_samples, self.plan.visibility_samples, self.plan.samples) = (exposure, visibility, passes);
        self.release_reusable_slot();
        if samples != previous_samples { self.transients.retire_layout(); }
        r.errors.check()
    }

    pub fn render(&self) -> &vork_scene::Render {
        &self.render
    }

    pub(crate) fn pending_geometry_shaders(&self) -> usize {
        self.geometry_pipelines.values().filter(|pipeline| pipeline.pending()).count()
    }

    pub(crate) fn gi_ready(&self) -> bool {
        self.gi.as_ref().is_none_or(|p| p.try_current(true).is_some())
            && self.gi_wavefront.as_ref().is_none_or(|wf| {
                wf.trace.try_current(true).is_some()
                    && wf.shade.try_current(true).is_some()
                    && self.hit_eval_units.iter().all(|u| u.try_current(true).is_some())
            })
    }

    pub(crate) fn reflections_ready(&self) -> bool {
        self.reflections.as_ref().is_none_or(|p| p.try_current(true).is_some())
            && self.reflections_wavefront.as_ref().is_none_or(|wf| {
                wf.trace.try_current(true).is_some()
                    && wf.shade.try_current(true).is_some()
                    && wf.continue_trace.as_ref().is_none_or(|c| c.try_current(true).is_some())
                    && self.hit_eval_units.iter().all(|u| u.try_current(true).is_some())
            })
    }

    /// Number of background-compiling provisional pipelines still pending on
    /// this installed scene (custom materials, compose, geometry, GI, reflections, path).
    pub(crate) fn pending_shaders(&self) -> usize {
        let mut count = self.pending_geometry_shaders();
        if let Some(decoupled) = &self.decoupled {
            count += decoupled.pending_shaders();
        }
        if self.gi.as_ref().is_some_and(|d| d.pending()) {
            count += 1;
        }
        if let Some(wf) = &self.gi_wavefront {
            count += usize::from(wf.trace.pending()) + usize::from(wf.shade.pending());
        }
        if self.reflections.as_ref().is_some_and(|d| d.pending()) {
            count += 1;
        }
        if let Some(wf) = &self.reflections_wavefront {
            count += usize::from(wf.trace.pending())
                + usize::from(wf.shade.pending())
                + usize::from(wf.continue_trace.as_ref().is_some_and(|c| c.pending()));
        }
        count += self.hit_eval_units.iter().filter(|u| u.pending()).count();
        if let Some(path) = &self.path {
            count += path.pending_shaders();
        }
        count
    }

    /// Surface any terminal background shader compilation error recorded on
    /// this installed scene without waiting on unrelated background workers.
    pub(crate) fn check_deferred_shaders(&self) -> Result<()> {
        if let Some(decoupled) = &self.decoupled {
            decoupled.check_deferred_shaders()?;
        }
        if let Some(gi) = &self.gi {
            gi.check()?;
        }
        if let Some(wf) = &self.gi_wavefront {
            wf.trace.check()?;
            wf.shade.check()?;
        }
        if let Some(reflections) = &self.reflections {
            reflections.check()?;
        }
        if let Some(wf) = &self.reflections_wavefront {
            wf.trace.check()?;
            wf.shade.check()?;
            if let Some(cont) = &wf.continue_trace {
                cont.check()?;
            }
        }
        for unit in &self.hit_eval_units {
            unit.check()?;
        }
        for pipeline in self.geometry_pipelines.values() {
            pipeline.check()?;
        }
        if let Some(path) = &self.path {
            path.check_deferred_shaders()?;
        }
        Ok(())
    }

    /// Promote a completed background `std/path` compilation into the active
    /// pipeline. Returns `true` when the active trace swapped.
    pub(crate) fn promote_provisional_path(&mut self) -> bool {
        self.path.as_mut().is_some_and(|path| path.promote_provisional())
    }
    /// Change the fallback used by the frame and the authored camera cut track.
    /// A different camera is reusable only where the installation already proved
    /// its optics and origins, and no installed view or geometry depends on the choice.
    pub(crate) fn select_camera(&mut self, name: Option<&str>, diagnostic: Option<&vork_time::Request>) -> bool {
        if self.scene.render.camera.as_deref() == name { return true; }
        let switching_session_view = name == Some(Node::SESSION_VIEW_NAME) || self.view_active();
        if self.animation.plays_camera_cuts()
            || (!switching_session_view && self.probes.is_some())
            || !self.curve_sides.is_empty()
            || !self.image_order.is_empty()
            || !self.nodes[self.camera].camera.as_ref().is_some_and(|state| state.standard_camera)
        {
            return false;
        }
        let Some(camera) = self.nodes.iter().position(|node| matches!(node.node.kind, NodeKind::Camera { .. })
            && match name {
                Some(name) => node.node.name == name,
                None => !node.node.is_session_view(),
            }) else { return false };
        let node = &self.nodes[camera];
        let skip_obstruction_check = Some(camera) == self.session_view;
        if !node.camera.as_ref().is_some_and(|state| state.standard_camera)
            || !self.camera_views.get(&node.node.name).is_some_and(|sizes| sizes.contains(&self.render.camera_film()))
            || (!skip_obstruction_check && diagnostic.is_some_and(|request| !self.camera_obstructions.covers(camera, request)))
        {
            return false;
        }
        self.camera = camera;
        self.render.camera = name.map(str::to_owned);
        self.scene.render.camera.clone_from(&self.render.camera);
        true
    }

    pub(crate) fn obstruction_at(&self, request: &vork_time::Request) -> Option<crate::mesh_obstruction::Obstruction> {
        let camera = self.animation.camera_at_request(request, self.camera).ok()?;
        self.camera_obstructions.get(camera, request)
    }

    /// The name of the camera that renders at `time` (camera cuts included).
    pub fn camera_name_at_request(&self, time:&vork_time::Request) -> Result<&str> {
        Ok(&self.nodes[self.animation.camera_at_request(time,self.camera)?].node.name)
    }
    pub fn scene(&self) -> &Scene {
        &self.scene
    }
    /// Transient bytes all frame slots and views requested, and bytes the
    /// frame graph allocated for them.
    pub fn transient_bytes(&self) -> (u64, u64) {
        self.transients.bytes()
    }
    /// Unsampled depth scale of the installed camera, in metres per count.
    /// Decode a rendered frame with its own `FrameOutput::depth_unit_m` or
    /// `FrameReadback::camera.depth_unit_m`, which follows animated clipping.
    pub fn depth_unit_m(&self) -> f32 {
        self.nodes[self.camera].camera.as_ref().and_then(|c|c.calibration(self.render.camera_aspect()).ok().flatten()).map_or(1.,|c|c[1][1]/65535.)
    }
    /// Spill arena bytes for a new frame slot: the interiors the current view
    /// table can keep live, or the larger demand a replay has already learned.
    /// Views and samples change on retained installs, so this is evaluated per
    /// slot rather than once at install.
    pub(crate) fn spill_reservation(&self, r: &Renderer) -> u64 {
        self.reservations.dielectric_spill.max(crate::passes::path::interior_reservation(self, r).unwrap_or(0))
    }
    /// Simulation generations one exposure can read. A sample reads the
    /// generation of its time, and with volume endpoints the next one as well:
    /// at most one or two per sample. Without a shutter every sample has the
    /// nominal time. With one, a key that changes only with the tick takes at
    /// most ceil(span/dt) + 1 values over the shutter span, plus the upper
    /// endpoint after the last.
    pub(crate) fn exposure_generations(&self, volume_endpoints: bool) -> Result<u64> {
        let per_sample = 1 + u64::from(volume_endpoints);
        let samples = self.image_settings.iter().map(|s| s.samples)
            .fold(self.render.settings.samples, u32::max).max(1);
        let animated = !self.render.settings.pinhole_instant && self.animation.has_shutter_animation();
        let shutter = crate::plan::effective_shutter(&self.render).map_or(0., |m| m.shutter);
        if !animated && shutter == 0. { return Ok(1); }
        let by_samples = per_sample * u64::from(samples);
        let (Some(sim), Some(compute)) = (&self.scene.simulation, &self.compute) else { return Ok(by_samples) };
        if animated || !compute.keys_follow_ticks() { return Ok(by_samples); }
        let span = vork_time::exact::ieee(shutter)? / self.render.fps.exact();
        let ticks = (span / sim.dt.exact()).ceil().to_integer();
        let ticks = u64::try_from(ticks).unwrap_or(u64::MAX).saturating_add(per_sample);
        Ok(ticks.min(by_samples))
    }
    /// Upper bound for geometric sparse-region growth: the storage binding room
    /// after fixed material records, tightened to the full-grid exposure bound
    /// when every read sparse carrier has a live tile grid.
    fn sparse_growth_cap(&self, r: &Renderer, volume_endpoints: bool) -> Result<u64> {
        let mut cap = self.material_table.sparse_room(r, self.dense.as_ref().filter(|_| volume_endpoints));
        #[cfg(test)]
        if let Some(available) = self.dense.as_ref().and_then(|dense| dense.sparse_available) {
            cap = cap.min(available);
        }
        if let Some(dense) = &self.dense
            && let Some(generation) = dense.sparse_full_generation_bytes(&self.scene, volume_endpoints)?
        {
            let full = generation.saturating_mul(self.exposure_generations(volume_endpoints)?);
            cap = cap.min(full);
        }
        Ok(cap)
    }
    pub(crate) fn refresh_frame_slot(&self, r: &Renderer, slot: &mut FrameSlot) -> Result<()> {
        self.refresh_volume_slot(r, slot, slot.volume_endpoints)
    }

    pub(crate) fn refresh_volume_slot(&self, r: &Renderer, slot: &mut FrameSlot, volume_endpoints: bool) -> Result<()> {
        ensure!(!slot.pending, "cannot replace a submitted frame slot");
        let precision = if slot.view.float_output { crate::ReadbackPrecision::Float } else { crate::ReadbackPrecision::Packed };
        let mut replacement = FrameSlot::new_recording(self, r, precision, None, volume_endpoints)?;
        std::mem::swap(&mut replacement.ring, &mut slot.ring);
        std::mem::swap(&mut replacement.spare_ring, &mut slot.spare_ring);
        replacement.ring.rebind_pixels(&replacement.view.post.pixels);
        for ring in &mut replacement.spare_ring { ring.rebind_pixels(&replacement.view.post.pixels); }
        if let Some((output, bind)) = &replacement.ring.output {
            replacement.view.output = output.clone();
            replacement.view.output_bind = bind.clone();
        } else {
            // Library attachments set through set_output are not ring-owned.
            replacement.view.output = slot.view.output.clone();
            replacement.view.output_bind = slot.view.output_bind.clone();
        }
        replacement.nominal_frame = slot.nominal_frame;
        replacement.nominal_request = slot.nominal_request.clone();
        // The new accumulation buffers contain none of the accepted prefix.
        // Replay it with the same shutter sequence and requested endpoint.
        replacement.sample_window = slot.sample_window.map(|window| crate::shot::SampleWindow { first: 0, ..window });
        replacement.stream_samples = slot.stream_samples;
        replacement.stop_still = slot.stop_still.clone();
        replacement.profile = slot.profile;
        replacement.write_color = slot.write_color;
        replacement.sequence_capture = slot.sequence_capture;
        replacement.retain_simulation_checkpoint = slot.retain_simulation_checkpoint;
        // A capacity or volume refresh can also pick up geometry promotion
        // before the next submission checks for stale bundles.
        if replacement.geometry == slot.geometry {
            replacement.completed = slot.completed.take();
        }
        if slot.volume_generations.needs_sparse_redo() {
            replacement.redo_sparse_cache = Some((slot.nominal_request.clone(), slot.volume_generations.take_redo_sparse()));
        }
        *slot = replacement;
        Ok(())
    }

    /// Render one frame, growing frame storage on the same installation if needed.
    pub fn render_frame(&mut self, r: &Renderer, slot: &mut FrameSlot, time: f32) -> Result<crate::FrameOutput> {
        self.render_frame_readback(r, slot, time, slot.all_outputs())?.unpack()
    }

    pub(crate) fn render_frame_readback(&mut self, r: &Renderer, slot: &mut FrameSlot, time: f32, outputs: ReadbackOutputs) -> Result<FrameReadback> {
        let request = vork_time::Request::Numeric(time);
        let index = request.nearest_frame(self.render.fps)?;
        crate::shot::expose_until_accepted(r, self, std::slice::from_mut(slot), 0, index, &request, outputs, |_, _| {})
    }

    /// Drain rejected work and rebuild only frame storage, preserving encoder surfaces
    /// and outstanding output leases. The scene and its shared caches stay installed.
    /// Callers must include every frame slot of this install: all are replaced
    /// (Transients::begin_generation); on error they are unusable.
    pub fn redo_frame(
        &mut self, r: &Renderer, slots: &mut [FrameSlot],
        mut demand: crate::Reservations, frame: usize,
    ) -> Result<u32> {
        ensure!(!slots.is_empty(), "redo needs a frame slot");
        let mut growths = 0;

        loop {
            let mut pending = slots.iter_mut().filter(|slot| slot.pending).collect::<Vec<_>>();
            pending.sort_unstable_by_key(|slot| slot.publication_sequence());
            for slot in pending {
                let independent = self.graph.views.images.is_empty();
                match slot.collect_for_redo(r, independent) {
                    Ok(()) => {},
                    Err(error) if crate::frame::is_loop_exhaustion(&error)
                        && self.transients.check_recording().is_err() => {
                        return Err(error.context(crate::frame::RefusedDuringRedo { frame: slot.nominal_frame, demand }));
                    }
                    // A refused successor keeps no completed frame: it is resubmitted
                    // after the redo, and the frame loop handles its refusal then.
                    Err(error) if crate::failure::cause::<crate::FrameRefused>(&error).is_some() => {},
                    Err(error) => match error.downcast_ref::<crate::FrameRedo>() {
                        Some(redo) => {
                            demand=demand.max(redo.0);

                        },
                        None => return Err(error),
                    },
                }
            }
            let mut grown = self.reservations.max(demand);
            if demand.sparse_volume_bytes > self.reservations.sparse_volume_bytes
                && self.reservations.sparse_volume_bytes > 0
            {
                let endpoints = slots.iter().any(|slot| slot.volume_endpoints);
                let cap = self.sparse_growth_cap(r, endpoints)?;
                // A simulation grows its sparse directory with its content, so
                // later frames need more than this one. Grow geometrically,
                // capped at the storage binding room and full-grid exposure
                // bound: O(log N) redos across a film, at most 2x actual
                // demand, and no worst-case install pre-allocation.
                let doubled = demand.sparse_volume_bytes.saturating_mul(2).min(cap);
                grown.sparse_volume_bytes = grown.sparse_volume_bytes.max(doubled);
            }
            ensure!(grown != self.reservations,
                crate::gpu_memory::DeviceLimit(format!("frame storage cannot grow beyond {:?}: a shading band of camera evaluations, or a merge batch of transparent fragments, needs more records than the device can address",
                    self.reservations)));

            // Slot order need not be submission order. Another drained slot can
            // reveal probe demand after we have already collected a successor.
            if grown.probe_pages > self.reservations.probe_pages {
                for slot in slots.iter_mut() {
                    slot.completed = None;
                }
                self.probes.as_mut().context("probe demand without installed probes")?.rebuild(r)?;
                // Every shadow reader pins the old probe bindings. Rebuild the
                // shared dependency and invalidate all provisional captures.
                let replacement=self.shadows().rebind_probes(self.probes.as_ref().unwrap().storage());
                self.shadows.insert(replacement, 0);
            }
            self.transients.probe_collection = Default::default();
            if grown.visibility_pool > self.reservations.visibility_pool
                || grown.fragment_regions != self.reservations.fragment_regions
                || grown.transparent_fragments > self.reservations.transparent_fragments
                || grown.shading_evaluations > self.reservations.shading_evaluations
            {
                // Provisional camera passes skip expensive shading on overflow.
                // Start the larger recording with its cold budget.
                if let Some(camera) = &mut self.decoupled { camera.reset_budgets(); }
            }
            let grew_ray_query_candidates = grown.ray_query_candidates > self.reservations.ray_query_candidates;
            self.reservations = grown;
            if grew_ray_query_candidates && let Some(compute) = &self.compute {
                compute.set_candidate_allowance(r, crate::values::candidate_allowance(r, self));
            }
            growths += 1;
            self.transients.publication_checks = Default::default();
            self.transients.begin_generation();
            for slot in slots.iter_mut() {
                self.refresh_frame_slot(r, slot)?;
            }
            self.transients.release_previous_generations();
            self.transients.submit.lock().unwrap().invalidate_captures();
            if !self.requires_previous_images() { return Ok(growths); }
            if frame == 0 {
                let mut encoder = r.device.create_command_encoder(&Default::default());
                for image in self.graph.views.image_renders() { image.clear(&mut encoder); }
                crate::command_finish::Segments::submit(&r.queue, encoder);
                self.transients.submit.lock().unwrap().image_revision += 1;
                return Ok(growths);
            }
            let mut warm_slot = self.create_frame_slot(r, Default::default())?;
            let slot = &mut warm_slot;
            slot.write_color = true;
            // Restore the previous published generation before pre-capture readers.
            // Seek replay also restores temporal history and frame simulations.
            let warm = slot.submit_indexed_outputs(self, r, u32::try_from(frame - 1)?, vork_time::Request::Frame(u32::try_from(frame-1)?,self.render.fps), crate::ReadbackOutputs::default())
                .and_then(|()| slot.collect_readback(r).map(drop));
            match warm {
                Ok(()) => return Ok(growths),
                // The previous frame was refused and skipped; its replay is too.
                Err(error) if crate::failure::cause::<crate::FrameRefused>(&error).is_some() => return Ok(growths),
                Err(error) => match error.downcast_ref::<crate::FrameRedo>() {
                    Some(redo) => {demand=redo.0;},
                    None => return Err(error),
                },
            }
        }
    }

    pub(crate) fn requires_previous_images(&self) -> bool {
        !self.graph.views.images.is_empty() && (
            self.probes.as_ref().is_some_and(|p| p.dependencies.images)
            || self.fibre.as_ref().is_some_and(|p| p.dependencies.images)
        )
    }

    pub fn create_frame_slot(
        &self,
        r: &Renderer,
        precision: crate::ReadbackPrecision,
    ) -> Result<FrameSlot> {
        r.errors.check()?;
        let slot = FrameSlot::new(self, r, precision);
        r.errors.check()?;
        slot
    }
}

/// Primitive-major slots let the persistent recorder issue one instanced draw per
/// geometry/material group, even when an instance has several primitives.
fn group_draws(
    nodes: &[EvalNode],
    compute_nodes: &std::collections::HashSet<usize>,
    reference_nodes: &std::collections::BTreeSet<String>,
    materials: &[Material],
    draws: &mut Vec<Draw>,
    objects: &mut Vec<Object>,
    roots: &mut Vec<MeshRoot>,
    carrier_rows: &mut [u32],
    normal_materials: &std::collections::HashMap<u32, &std::sync::Arc<crate::frame::AuthoredNormalMaterial>>,
    transparent_instancing: bool,
) -> (Vec<std::ops::Range<usize>>, Vec<crate::frame::AuthoredNormalRow>, Vec<u32>) {
    // A pose is initially identified by its first ungrouped draw. Map it
    // to the first emitted draw, including when a private group fans out.
    let mut pose_leaders = if draws.iter().any(|d| d.displacement_leader.is_some()) {
        vec![None; draws.len()]
    } else {
        Vec::new()
    };
    let mut group_ids = std::collections::HashMap::new();
    let mut groups: Vec<Vec<Draw>> = Vec::new();
    for draw in draws.drain(..) {
        let node_index = roots[draw.object as usize].node;
        let node = &nodes[node_index];
        // A canonical geometry reference samples one node's pose and uses its
        // draw's object slot. Keep that node at the head of its own batch.
        let private_node = (compute_nodes.contains(&node_index)
            || reference_nodes.contains(&node.node.name)).then_some(node_index);
        let group = if transparent_instancing || (!materials[draw.material].transparent) {
            let key = (
                (
                    draw.vertices.clone(),
                    draw.attributes.clone(),
                    draw.indices.clone(),
                    draw.vertex_offset,
                    draw.index_offset,
                    draw.count,
                    draw.material,
                    draw.primitive_start,
                ),
                (
                    node.dynamic,
                    private_node,
                    materials[draw.material].transparent,
                    // Sorted transparency remaps instances into any draw slot in the
                    // group. Every slot must bind the same exit geometry.
                    draw.exit_bvh.clone(),
                    draw.deform.as_ref().map(|deform| deform.job),
                    draw.displacement_leader.map(|pose| (pose, objects[draw.object as usize].metadata[2])),
                ),
            );
            *group_ids.entry(key).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            })
        } else {
            // Preserve transparent tie order and keep per-instance deform outputs private.
            groups.push(Vec::new());
            groups.len() - 1
        };
        groups[group].push(draw);
    }
    let mut ranks = Vec::with_capacity(objects.len());
    let mut previous = 0;
    let mut inverted = false;
    let old_objects = std::mem::take(objects);
    let old_roots = std::mem::take(roots);
    let mut draw_groups = Vec::new();
    let mut normal_rows = Vec::new();
    for group in groups {
        let first_draw = draws.len();
        let first_object = objects.len() as u32;
        let transparent = materials[group[0].material].transparent;
        let computed_placement = compute_nodes.contains(&old_roots[group[0].object as usize].node);
        let mut shared = group[0].clone();
        if let Some(pose) = shared.displacement_leader {
            shared.displacement_leader = Some(*pose_leaders[pose].get_or_insert(first_draw));
        }
        // Computed streams own object-private solver state. A draw cannot bind
        // one object's evaluated output across another object's instance slot.
        // Compute-placed instances have GPU-written transforms and live counts
        // (and are refused in raster views), so keep them as one instanced draw.
        let private = (transparent && !computed_placement) || shared.computed;
        // Preserve authored primitive/instance order even when two primitives
        // share geometry. Keep cross-group order for camera depth ties.
        let mut instances: Vec<_> = group
            .iter()
            .flat_map(|draw| {
                draw.instances
                    .clone()
                    .enumerate()
                    .map(move |(i, object)| (draw.sort_order + i * draw.sort_stride, draw, object))
            })
            .collect();
        instances.sort_by_key(|&(order, _, _)| order);
        for (order, draw, original) in instances {
            let object = objects.len() as u32;
            if !carrier_rows.is_empty() { carrier_rows[original as usize] = object; }
            if !transparent {
                inverted |= order < previous;
                previous = order;
            }
            ranks.push(order as u32);
            objects.push(old_objects[original as usize]);
            let root = &old_roots[original as usize];
            roots.push(root.clone());
            if materials[draw.material].program != 0
                && let Some(&material) = normal_materials.get(&draw.object)
            {
                normal_rows.push(crate::frame::AuthoredNormalRow {
                    row: object,
                    node: root.node,
                    material: std::sync::Arc::clone(material),
                });
            }
            if private {
                let mut instance = draw.clone();
                instance.displacement_leader = shared.displacement_leader;
                instance.object = object;
                instance.instances = object..object + 1;
                instance.sort_order = order;
                draws.push(instance);
            }
        }
        if !private {
            shared.object = first_object;
            shared.instances = first_object..objects.len() as u32;
            draws.push(shared);
        }
        let range = first_draw..draws.len();
        draw_groups.extend(std::iter::repeat_n(range.clone(), range.len()));
    }
    (draw_groups, normal_rows, if inverted { ranks } else { Vec::new() })
}

/// Immutable geometry buffers and sampled textures from one session generation.
#[derive(Clone, Default)]
pub(crate) struct StaticResources {
    blas: std::sync::Arc<crate::rt::StaticBlas>,
    views: std::sync::Arc<materials::ResidentViews>,
    device: Option<wgpu::Device>,
    buffers: std::sync::Arc<std::collections::HashMap<(blake3::Hash, u32), wgpu::Buffer>>,
}

impl StaticResources {
    pub(crate) fn upload_geometry_pages(
        &mut self,
        pages: import::GeometryPages,
        previous: Option<&Self>,
        device: &wgpu::Device,
        errors: &crate::gpu_memory::Errors,
        rays: bool,
        capacity: u64,
    ) -> Result<Vec<[wgpu::Buffer; 3]>> {
        let resident = previous.filter(|resources| resources.device.as_ref() == Some(device));
        // An empty slot owns one new allocation. Other streams with the same
        // key share that slot, including when the previous generation used a
        // different device. A fresh install keeps its existing unkeyed path.
        let mut reservations = std::collections::HashMap::new();
        let mut needed = 0u64;
        let page_keys: Vec<_> = pages.pages.iter().map(|page| {
            page.streams(rays).map(|(_, bytes, usage)| {
                let size = crate::gpu_memory::buffer_init_size(bytes.len()) as u64;
                if previous.is_none() {
                    needed += size;
                    return None;
                }
                let key = (blake3::hash(bytes), usage.bits());
                reservations.entry(key).or_insert_with(|| {
                    let buffer = resident.and_then(|resources| resources.buffers.get(&key)).cloned();
                    if buffer.is_none() {
                        needed += size;
                    }
                    buffer
                });
                Some(key)
            })
        }).collect();
        if needed != 0 {
            let resident_bytes = resident.map_or(0, |resources| {
                resources.buffers.values().map(wgpu::Buffer::size).sum()
            });
            let available = crate::residency::buffer_room(device, capacity.saturating_sub(resident_bytes), needed);
            ensure!(needed <= available, crate::gpu_memory::device_limit(
                "static geometry pages", format_args!("{needed} bytes"),
                format_args!("{available} bytes of device memory available"),
                "reduce mesh detail, the point count or rendered resolution"));
        }

        // New streams can fit in reserved blocks. Buffer initialization
        // attempts native allocation before reclaiming a cache on OOM.
        let mut uploaded = Vec::with_capacity(page_keys.len());
        for (page, keys) in pages.pages.into_iter().zip(page_keys) {
            let mut upload = |(label, bytes, usage), key: Option<(blake3::Hash, u32)>| {
                let slot = key.map(|key| reservations.get_mut(&key).unwrap());
                if let Some(Some(buffer)) = &slot {
                    return Ok::<_, anyhow::Error>(buffer.clone());
                }
                let buffer = init(device, label, bytes, usage);
                errors.check()?;
                if let Some(slot) = slot {
                    *slot = Some(buffer.clone());
                }
                Ok(buffer)
            };
            let [attributes, vertices, indices] = page.streams(rays);
            let [attribute_key, vertex_key, index_key] = keys;
            uploaded.push([
                upload(attributes, attribute_key)?,
                upload(vertices, vertex_key)?,
                upload(indices, index_key)?,
            ]);
        }
        if !reservations.is_empty() {
            self.device = Some(device.clone());
            self.buffers = std::sync::Arc::new(reservations.into_iter().map(|(key, buffer)| (key, buffer.unwrap())).collect());
        }
        Ok(uploaded)
    }
}

#[cfg(test)]
impl StaticResources {
    /// Measure GPU buffers retained by this generation without prolonging their lifetime.
    pub(crate) fn retained_buffer_bytes(&self) -> impl Fn() -> u64 + Send + Sync + use<> {
        let buffers = std::sync::Arc::downgrade(&self.buffers);
        move || buffers.upgrade().map_or(0, |map| map.values().map(wgpu::Buffer::size).sum())
    }
}

/// The rays whose blockers lamp-hit replay compares: the specular continuation
/// that replays (Surface's `forward_mask`) and the NEE shadow connection.
const REPLAY_VISIBILITY: u32 = crate::constants::RAY_SPECULAR | crate::constants::RAY_SHADOW;

/// The surface events a grouped connection may merge. Transmission is an
/// event only where some response transmits.
fn connection_events(transmits: bool) -> u32 {
    use crate::constants::{RAY_DIFFUSE, RAY_SPECULAR, RAY_TRANSMISSION};
    RAY_DIFFUSE | RAY_SPECULAR | if transmits {RAY_TRANSMISSION} else {0}
}

/// Two rays that one estimator stands in for find the same blockers in an
/// object only if the object is visible to all of them or to none. Ray types
/// outside `rays` never reach the comparison, so an object seen only by them
/// (an invisible ghost keeps its default transmission bit) leaves it on.
fn rays_agree(object_mask: u32, rays: u32) -> bool {
    let mask = object_mask & rays;
    mask == 0 || mask == rays
}

#[cfg(test)]
mod shared_visibility_tests {
    use super::*;
    use crate::constants::{RAY_CAMERA, RAY_DIFFUSE, RAY_SHADOW, RAY_SPECULAR, RAY_TRANSMISSION, RAY_VOLUME};

    #[test]
    fn objects_seen_only_by_other_rays_keep_shared_visibility() {
        // A node with every visible_* flag off but transmission: the default for
        // render-invariants' invisible ghost.
        let ghost = RAY_TRANSMISSION;
        assert!(rays_agree(ghost, REPLAY_VISIBILITY));
        assert!(rays_agree(ghost, connection_events(false)));
        // Once a response transmits, the ghost blocks transmission connections
        // that a grouped diffuse connection would not see.
        assert!(!rays_agree(ghost, connection_events(true)));
        let all = RAY_CAMERA | RAY_SHADOW | RAY_DIFFUSE | RAY_SPECULAR | RAY_TRANSMISSION | RAY_VOLUME;
        assert!(rays_agree(all, REPLAY_VISIBILITY) && rays_agree(all, connection_events(true)));
        // A shadow-only caster blocks NEE but not the replayed continuation.
        assert!(!rays_agree(RAY_SHADOW, REPLAY_VISIBILITY));
        assert!(!rays_agree(RAY_SPECULAR, REPLAY_VISIBILITY));
        assert!(!rays_agree(RAY_DIFFUSE, connection_events(false)));
    }
}

pub(crate) fn admit_material_table(limits: &wgpu::Limits, bytes: u64, hair: u64) -> Result<()> {
    crate::gpu_memory::storage_binding(limits,
        &format!("material table including {hair} bytes of hair exit geometry and {} other bytes", bytes - hair),
        bytes, "reduce material data or hair exit geometry, or use a GPU with a larger storage binding limit")
}

#[cfg(test)]
mod static_geometry_tests {
    use super::*;

    #[test]
    fn mixed_material_table_checks_total_binding_size() -> Result<()> {
        let limits = wgpu::Limits {max_storage_buffer_binding_size: 200, ..Default::default()};
        admit_material_table(&limits, 200, 100)?;
        let error = admit_material_table(&limits, 210, 100).unwrap_err().to_string();
        assert!(error.contains("100 bytes of hair exit geometry and 110 other bytes"), "{error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn point_sphere_key_is_independent_of_triangle_name_and_order() -> Result<()> {
        use serde_json::json;
        let r = crate::test_renderer()?;
        let mut value = json!({"version":2,"render":{"resolution":[8,8]},
            "buffers":{"p":{"type":"vec3","data":[[0,0,-2]]},"w":{"type":"f32","data":[0.2]},
                       "t":{"type":"vec3","data":[[-1,-1,-3],[1,-1,-3],[0,1,-3]]}},
            "geometry":{"dust":{"topology":"points","attributes":{"POSITION":"p"},"widths":"w"},
                        "dust:unit-sphere":{"attributes":{"POSITION":"t"}}},
            "materials":{"m":{"program":"std/openpbr"}},
            "nodes":[{"type":"mesh","geometry":"dust","materials":["m"]},
                     {"type":"mesh","geometry":"dust:unit-sphere","materials":["m"]},{"type":"camera"}]});
        for point in [0,1] {
            let installed = r.install(vork_scene::v2::from_test_value(value.clone())?, Path::new("."))?;
            assert!(installed.draws[point].count > 3);
            assert_eq!(installed.draws[1-point].count, 3);
            value["nodes"].as_array_mut().unwrap().swap(0,1);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn large_static_geometry_uses_bounded_upload_with_contiguous_offsets() -> Result<()> {
        let r = crate::test_renderer()?;
        // Force two full chunks and a short final chunk without a large GPU allocation.
        let data: Vec<u8> = (0..36).collect();
        let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC;
        let before = crate::command_finish::submission_count();
        let geometry = crate::gpu_memory::buffer_init_with(&r.device, "test static geometry", data.len(), usage, 16, |start, view| {
            crate::gpu_memory::copy_init_chunk(&data, start, view);
        });
        r.errors.check()?;
        assert!(crate::command_finish::submission_count() - before >= 3);

        let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("static geometry readback"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = r.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&geometry, 0, &readback, 0, readback.size());
        let submission = r.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        r.wait(Some(submission))?;
        receive.recv()??;
        {
            let contents = readback.get_mapped_range(..);
            assert_eq!(&*contents, &data);
        }
        readback.unmap();
        Ok(())
    }
}

#[cfg(test)]
#[path = "install_subsurface_tests.rs"]
mod subsurface_tests;

#[cfg(all(test, vork_private_tests))]
include!("install_material_binding_tests_private.rs");

fn primitive_id_row(ids: &[u32]) -> (u32, &[u32]) {
    let Some(base) = ids.first() else {
        return (PRIMITIVE_ID_LOCAL, &[]);
    };
    if ids.iter().enumerate().all(|(local, &id)| id.checked_sub(*base) == Some(local as u32)) {
        if *base == 0 {
            (PRIMITIVE_ID_LOCAL, &[])
        } else {
            (PRIMITIVE_ID_AFFINE, std::slice::from_ref(base))
        }
    } else {
        (PRIMITIVE_ID_EXPLICIT, ids)
    }
}

#[cfg(test)]
mod primitive_provenance_tests {
    use super::*;

    #[test]
    fn split_draws_reconstruct_authored_rows() {
        let source = [0, 1, 2, 3, 4, 5, 4, 3, 3];
        assert_eq!(primitive_id_row(&source[..3]), (PRIMITIVE_ID_LOCAL, &[][..]));
        assert_eq!(primitive_id_row(&source[3..6]), (PRIMITIVE_ID_AFFINE, &[3][..]));
        assert_eq!(primitive_id_row(&source[6..]), (PRIMITIVE_ID_EXPLICIT, &[4, 3, 3][..]));
        assert_eq!(primitive_id_row(&[u32::MAX, 0]), (PRIMITIVE_ID_EXPLICIT, &[u32::MAX, 0][..]));
    }
}

#[cfg(test)]
mod simulation_outputs_tests {
    use super::*;
    use serde_json::json;

    /// A counter simulation beside a drawn box, a frame program reading the
    /// state, and a view selecting the box.
    fn scene() -> serde_json::Value {
        json!({"version": 2, "render": {"camera": "eye", "root": "box"},
            "nodes": [{"type": "camera", "name": "eye"}, {"type": "mesh", "name": "box", "geometry": "tri", "materials": ["look"]}],
            "geometry": {"tri": {"attributes": {"POSITION": "tri_p", "NORMAL": "tri_n"}}},
            "buffers": {"count": {"type": "u32", "dims": [1, 1, 1]}, "painted": {"type": "u32", "dims": [1, 1, 1]},
                "tri_p": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]},
                "tri_n": {"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1]]}},
            "materials": {"look": {"inputs": {"base_color": [1, 0, 0]}},
                "bump": {"program": "bump", "inputs": {"count": {"buffer": "count"}}},
                "paint": {"program": "paint", "inputs": {"count": {"buffer": "count"}, "painted": {"buffer": "painted"}}}},
            "simulation": {"t0": 0, "dt": 0.125, "seed": 1, "state": ["count"], "init": ["bump"], "steps": ["bump"]},
            "programs": {
                "bump": {"dispatch": 1, "schedule": "simulation", "source":
                    "struct Inputs {}; void compute(ComputeContext c, Inputs i) { count_store(0, count_load(0) + 1); }"},
                "paint": {"dispatch": 1, "schedule": "frame", "source":
                    "struct Inputs {}; void compute(ComputeContext c, Inputs i) { painted_store(0, count_load(0)); }"}}})
    }
    fn reduced(value: serde_json::Value) -> Result<bool> {
        let scene: Scene = vork_scene::v2::from_test_value(value)?;
        let kept = simulation_outputs(scene, Path::new("."), Some(&Default::default()))?;
        kept.validate()?;
        Ok(kept.nodes.len() == 1 && !kept.programs.contains_key("paint") && kept.materials.contains_key("bump"))
    }

    #[test]
    fn simulation_outputs_drop_what_the_simulation_cannot_read() -> Result<()> {
        assert!(reduced(scene())?, "drawn nodes, their materials, the view and frame programs go");
        // A program that may trace keeps its ray targets.
        let mut traced = scene();
        traced["programs"]["bump"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i) { \
            count_store(0, trace(float3(0.), float3(0., -1., 0.), 0., 1.).hit ? 1u : 0u); }");
        assert!(!reduced(traced)?);
        // So does a program reaching code this rule does not read.
        let mut included = scene();
        included["programs"]["bump"]["source"] = json!("#include \"step.slang\"\nstruct Inputs {}; void compute(ComputeContext c, Inputs i) { step(c); }");
        let scene_value: Scene = vork_scene::v2::from_test_value(included)?;
        assert_eq!(simulation_outputs(scene_value, Path::new("."), Some(&Default::default()))?.nodes.len(), 2);
        // A program file is judged by its text: this one cannot trace.
        let directory = tempfile::tempdir()?;
        std::fs::write(directory.path().join("bump.slang"),
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) { count_store(0, count_load(0) + 1); }")?;
        let mut filed = scene();
        filed["programs"]["bump"] = json!({"dispatch": 1, "schedule": "simulation", "file": "bump.slang"});
        let scene_value: Scene = vork_scene::v2::from_test_value(filed)?;
        assert_eq!(simulation_outputs(scene_value, directory.path(), Some(&Default::default()))?.nodes.len(), 1);
        // A named collider is read through the drawn scene.
        let mut collider = scene();
        collider["materials"]["bump"]["inputs"]["wall"] = json!({"geometry": "box"});
        let scene_value: Scene = vork_scene::v2::from_test_value(collider)?;
        assert_eq!(simulation_outputs(scene_value, Path::new("."), Some(&Default::default()))?.nodes.len(), 2);
        // A frame program publishing drawn geometry is what take publication records.
        let mut published = scene();
        published["buffers"]["p"] = json!({"type": "vec3", "data": [[0, 0, 0], [0, 0, 0], [0, 0, 0]]});
        published["geometry"]["dots"] = json!({"attributes": {"POSITION": "p", "NORMAL": "tri_n"}});
        published["nodes"].as_array_mut().unwrap().push(json!({"type": "mesh", "name": "dots", "geometry": "dots", "materials": ["look"]}));
        published["materials"]["paint"]["inputs"]["p"] = json!({"buffer": "p"});
        published["programs"]["paint"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c, Inputs i) { p_store(c.id.x, float3(count_load(0))); }");
        assert!(reduced(published.clone())?);
        let scene_value: Scene = vork_scene::v2::from_test_value(published)?;
        assert_eq!(simulation_outputs(scene_value, Path::new("."), None)?.nodes.len(), 3);
        // Instance placement the simulation writes is a drawn output only take
        // publication reads; a state read drops it.
        let mut placed = scene();
        placed["buffers"]["at"] = json!({"type": "vec3", "data": [[0, 0, 0]]});
        placed["simulation"]["state"] = json!(["count", "at"]);
        placed["materials"]["bump"]["inputs"]["at"] = json!({"buffer": "at"});
        placed["nodes"][1]["instances"] = json!({"attributes": {"TRANSLATION": "at"}});
        assert!(reduced(placed.clone())?);
        let scene_value: Scene = vork_scene::v2::from_test_value(placed)?;
        assert_eq!(simulation_outputs(scene_value, Path::new("."), None)?.nodes.len(), 2, "take publication records the placement");
        Ok(())
    }
}

const CONTROL_GROUP_MAX_PROGRAMS: usize = 16;
const CONTROL_GROUP_MAX_BYTES: usize = 32 * 1024;
const CONTROL_BLEND_GROUP_MAX_PROGRAMS: usize = 4;
const CONTROL_BLEND_GROUP_MAX_BYTES: usize = 16 * 1024;

fn partition_control_bucket(entries: &[(u32, usize)], lobes: bool) -> Vec<Vec<u32>> {
    let max_programs = if lobes { CONTROL_BLEND_GROUP_MAX_PROGRAMS } else { CONTROL_GROUP_MAX_PROGRAMS };
    let max_bytes = if lobes { CONTROL_BLEND_GROUP_MAX_BYTES } else { CONTROL_GROUP_MAX_BYTES };
    let mut chunks = Vec::new();
    let mut current = Vec::new();
    let mut bytes = 0usize;
    for &(tag, size) in entries {
        if !current.is_empty() && (current.len() >= max_programs || bytes + size > max_bytes) {
            chunks.push(std::mem::take(&mut current));
            bytes = 0;
        }
        current.push(tag);
        bytes += size;
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn build_control_groups(
    geometry_keys: &[pipelines::GeometryKey],
    programs: Option<&programs::Programs>,
    slang: &mut crate::slang_forward::SlangScene,
) -> Result<std::collections::HashMap<(bool, crate::forward_variant::FeatureMask, u32), u32>> {
    let mut groups = std::collections::HashMap::new();
    let Some(programs) = programs else { return Ok(groups); };
    let Some(native) = programs.native.as_ref() else { return Ok(groups); };
    type LayoutKey = (bool, bool, bool, [u8; 2], bool, u8, u8);
    type BucketKey = (bool, crate::forward_variant::FeatureMask, bool, bool, bool);
    let mut buckets: std::collections::BTreeMap<
        BucketKey,
        std::collections::BTreeMap<u32, (std::collections::BTreeSet<LayoutKey>, usize)>,
    > = std::collections::BTreeMap::new();
    for &(layout, role) in geometry_keys {
        let pipelines::Role::ProgramControls { program, features, transparent } = role else { continue; };
        let Some(camera) = native.camera.get(program as usize - 1) else { continue; };
        if !slang.needs_surface_program(camera) { continue; }
        let (lobes, lit, hair, bytes) = programs.control_group_facts(program);
        let layout_key = (layout.points, layout.deform, layout.tangent, layout.uv, layout.color, layout.custom, layout.stored_custom);
        let entry = buckets
            .entry((transparent, features, lobes, lit, hair))
            .or_default()
            .entry(program)
            .or_insert_with(|| (std::collections::BTreeSet::new(), bytes));
        entry.0.insert(layout_key);
    }
    let mut next_group_id = native.camera.len() as u32 + 1;
    for ((transparent, features, lobes, _, _), members) in buckets {
        if members.len() <= 1 { continue; }
        let mut ordered: Vec<(Vec<LayoutKey>, u32, usize)> = members
            .into_iter()
            .map(|(tag, (layouts, bytes))| (layouts.into_iter().collect(), tag, bytes))
            .collect();
        ordered.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let items: Vec<(u32, usize)> = ordered.into_iter().map(|(_, tag, bytes)| (tag, bytes)).collect();
        for chunk in partition_control_bucket(&items, lobes) {
            if chunk.len() <= 1 { continue; }
            let tags: std::collections::BTreeSet<u32> = chunk.iter().copied().collect();
            let mut grouped = programs.camera_subset(&tags, 0)?;
            grouped.primary_modules();
            let group_id = next_group_id;
            next_group_id += 1;
            slang.control_programs.insert(group_id, std::sync::Arc::new(grouped));
            for tag in chunk {
                groups.insert((transparent, features, tag), group_id);
            }
        }
    }
    Ok(groups)
}

#[cfg(test)]
#[test]
fn single_frame_install_skips_background_path_calls() {
    let options = InstallOptions::single_frame_for_test();
    assert!(!options.variants.specialize_path_calls(false));
    assert!(matches!(options.variants, pipelines::VariantCompile::Fallback));
}

#[cfg(test)]
#[test]
fn control_bucket_partition_respects_count_and_byte_limits() {
    let small: Vec<(u32, usize)> = (1..=64).map(|tag| (tag, 232)).collect();
    let chunks = partition_control_bucket(&small, false);
    assert_eq!(chunks.len(), 4);
    assert!(chunks.iter().all(|c| c.len() == 16));

    let large_plain: Vec<(u32, usize)> = (1..=10).map(|tag| (tag, 12 * 1024)).collect();
    let chunks = partition_control_bucket(&large_plain, false);
    assert_eq!(chunks.len(), 5);
    assert!(chunks.iter().all(|c| c.len() == 2));

    let blends: Vec<(u32, usize)> = (1..=10).map(|tag| (tag, 3 * 1024)).collect();
    let chunks = partition_control_bucket(&blends, true);
    assert_eq!(chunks, vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8], vec![9, 10]]);

    let oversized_blend = vec![(1, 2 * 1024), (2, 18 * 1024), (3, 2 * 1024)];
    assert_eq!(partition_control_bucket(&oversized_blend, true), vec![vec![1], vec![2], vec![3]]);
}

#[cfg(test)]
#[test]
fn shared_expanded_points_reuse_decoded_geometry_under_tight_headroom() -> Result<()> {
    let renderer = match Renderer::providing(None, crate::DeviceNeeds::default()) {
        Ok(r) => r,
        Err(e) if matches!(e.downcast_ref::<wgpu::RequestAdapterError>(), Some(wgpu::RequestAdapterError::NotFound { .. })) => return Ok(()),
        Err(e) => return Err(e),
    };
    let doc = serde_json::json!({
        "version": 2,
        "render": {
            "resolution": [16, 16],
            "settings": {
                "integrator": "raster",
                "samples": 1,
                "reflections": "environment",
                "fast_gi": null,
                "denoiser": null,
                "approximate_path_looks": true
            }
        },
        "buffers": {
            "p": {"type": "vec3", "data": [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.0, 0.2, 0.0]]},
            "w": {"type": "f32", "data": [0.25, 0.25, 0.25, 0.25]},
            "ids": {"type": "u32", "data": [0, 1, 2, 3]}
        },
        "geometry": {
            "cloud": {
                "topology": "points",
                "attributes": {"POSITION": "p"},
                "widths": "w",
                "ids": "ids"
            },
            "cloud_other": {
                "topology": "points",
                "attributes": {"POSITION": "p"},
                "widths": "w",
                "ids": "ids"
            }
        },
        "materials": {
            "red": {"inputs": {"base_color": [1.0, 0.0, 0.0]}},
            "blue": {"inputs": {"base_color": [0.0, 0.0, 1.0]}}
        },
        "nodes": [
            {"type": "camera", "translation": [0.0, 0.0, 4.0]},
            {"type": "mesh", "name": "cloud_a", "geometry": "cloud", "materials": ["red"], "translation": [-0.8, 0.0, 0.0]},
            {"type": "mesh", "name": "cloud_b", "geometry": "cloud", "materials": ["blue"], "translation": [0.8, 0.0, 0.0]},
            {"type": "mesh", "name": "cloud_miss", "geometry": "cloud_other", "materials": ["red"], "translation": [0.0, 0.8, 0.0]}
        ]
    });
    let scene: Scene = vork_scene::v2::from_test_value(doc)?;
    let mut eval_nodes: Vec<EvalNode> = scene.nodes.iter().map(|n| EvalNode {
        camera: None,
        node: n.without_children(),
        parent: None,
        world: n.transform.matrix(),
        dynamic: false,
        embedded: None,
    }).collect();
    let buffer_data = buffers::SceneBuffers::decode(&scene, Path::new("."))?;
    let animation = animation::Plan::compile_in(&scene, Path::new("."), Some(&buffer_data.data), &Default::default())?;
    let projection = crate::curves::projection_geometry(&scene, &eval_nodes, &buffer_data)?;
    let views = crate::camera_program::views(&scene, &eval_nodes, &animation, &vork_time::Request::Numeric(0.), &[]);
    crate::camera_program::install(&renderer, &scene, &mut eval_nodes, Path::new("."), &views)?;
    let projected_sides = crate::curves::installed_sides(&scene, &eval_nodes, &projection, &animation, &views)?;
    let sides = projected_sides["cloud"];
    let memory = crate::points::ExpandedUpload::new(
        4, sides, vork_scene::v2::PointShape::Sphere, false, &[], std::iter::empty(),
    ).memory("cloud_a", &renderer.device.limits())?;
    // Tight headroom: enough for one decode + upload, NOT enough for a second decode.
    let cap = memory.decode_peak.max(memory.decoded + memory.upload_peak);
    assert!(cap.saturating_sub(memory.decoded + memory.upload_resident) < memory.decode_peak);

    let collector = crate::warnings::Collector::quiet();
    let _guard = collector.enter();
    let mut options = InstallOptions::default();
    options.test_expanded_point_host_cap = Some(cap);
    let installed = renderer.install_with_options(scene, Path::new("."), options)?;
    assert_eq!(installed.curve_sides["cloud"], sides);
    assert_eq!(installed.curve_sides["cloud_other"], sides);
    let warnings = collector.snapshot();

    // Both placements of "cloud" must survive and share the uploaded geometry;
    // only the distinct decode miss "cloud_miss" is omitted.
    let drawn_nodes: Vec<&str> = installed.draws.iter()
        .map(|draw| installed.nodes[installed.roots[draw.object as usize].node].node.name.as_str())
        .collect();
    assert_eq!(drawn_nodes, vec!["cloud_a", "cloud_b"], "cached placement must survive and miss must be omitted: warnings={warnings:?}");
    assert_eq!(installed.draws[0].geometry_page, installed.draws[1].geometry_page);
    assert_eq!(installed.draws[0].vertex_offset, installed.draws[1].vertex_offset);
    assert_eq!(installed.draws[0].index_offset, installed.draws[1].index_offset);

    let omitted: Vec<&str> = warnings.iter()
        .filter(|w| w.code == "point_geometry_omitted")
        .filter_map(|w| w.requested.get("node").and_then(|v| v.as_str()))
        .collect();
    assert_eq!(omitted, vec!["cloud_miss"], "only actual miss should warn: {warnings:?}");
    Ok(())
}

#[cfg(test)]
mod light_groups_meta_tests {
    use super::*;
    use serde_json::json;

    fn eval_light_groups(
        doc: serde_json::Value,
        light_groups: &[&str],
        roots: &[MeshRoot],
        blackbody: Option<&[[f32; 3]]>,
        times: &[f32],
    ) -> Result<Vec<serde_json::Value>> {
        let mut scene = vork_scene::v2::Scene::from_json(&serde_json::to_vec(&doc)?)?;
        animation::fold_material_inputs(&mut scene, Path::new("."), &Default::default())?;
        let mut nodes = Vec::new();
        fn flatten(input: &[Node], parent: Option<usize>, nodes: &mut Vec<EvalNode>) {
            for n in input {
                let id = nodes.len();
                let world = parent.map_or(Mat4::IDENTITY, |p| nodes[p].world) * n.transform.matrix();
                let mut node = n.without_children();
                if let NodeKind::Light { shape, energy, .. } = &mut node.kind {
                    energy.get_or_insert(shape.default_energy());
                }
                nodes.push(EvalNode {
                    camera: None,
                    node,
                    parent,
                    world,
                    dynamic: false,
                    embedded: None,
                });
                flatten(&n.children, Some(id), nodes);
            }
        }
        flatten(&scene.nodes, None, &mut nodes);
        let mut animation = animation::Plan::compile_in(&scene, Path::new("."), None, &Default::default())?;
        for target in animation.material_inputs() {
            animation.bind_material(&target, vec![])?;
        }
        animation.mark_nodes(&mut nodes, 0)?;
        let targets = crate::targets::Plan::compile(&mut nodes)?;
        let group_names: Vec<String> = light_groups.iter().map(|s| (*s).to_owned()).collect();
        times
            .iter()
            .map(|&t| {
                light_groups_meta_for_request(
                    &group_names,
                    &nodes,
                    &[],
                    &animation,
                    &targets,
                    &scene.render,
                    &scene.materials,
                    roots,
                    blackbody,
                    &vork_time::Request::Numeric(t),
                )
            })
            .collect()
    }

    fn assert_rgb_close(actual: &serde_json::Value, expected: [f32; 3], label: &str) {
        let arr = actual.as_array().unwrap_or_else(|| panic!("{label}: expected array, got {actual}"));
        assert_eq!(arr.len(), 3, "{label}: expected 3 components, got {actual}");
        for (i, exp) in expected.iter().enumerate() {
            let got = arr[i].as_f64().unwrap() as f32;
            assert!((got - exp).abs() < 1e-4, "{label}[{i}]: expected {exp}, got {got} (full={actual})");
        }
    }

    #[test]
    fn light_groups_meta_evaluates_animated_sources_at_still_times_and_summarizes_sequences() -> Result<()> {
        // Synthetic blackbody table covering LIGHT_TEMPERATURE_MIN..=LIGHT_TEMPERATURE_MAX.
        let count = (vork_scene::v2::LIGHT_TEMPERATURE_MAX - vork_scene::v2::LIGHT_TEMPERATURE_MIN) as usize + 1;
        let table: Vec<[f32; 3]> = (0..count)
            .map(|i| {
                let frac = i as f32 / (count - 1) as f32;
                [1.0 - 0.5 * frac, 0.5, 0.5 * frac]
            })
            .collect();

        let doc = json!({
            "version": 2,
            "render": {"resolution": [32, 32], "fps": 4, "duration": 1, "background": "environment"},
            "buffers": {
                "p": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]},
                "i": {"type": "u32", "data": [0, 1, 2]}
            },
            "geometry": {"tri": {"attributes": {"POSITION": "p"}, "indices": "i"}},
            "programs": {
                "neon_prog": {"source": "struct Inputs { float3 emission; };"}
            },
            "materials": {
                "panel_mat": {
                    "program": "std/openpbr",
                    "lightgroup": "panel",
                    "inputs": {
                        "base_color": [0.1, 0.1, 0.1],
                        "emission_color": [1.0, 1.0, 0.0],
                        "emission_luminance": 2.0
                    }
                },
                "pulse_ungrouped": {
                    "program": "std/openpbr",
                    "inputs": {
                        "base_color": [0.2, 0.2, 0.2],
                        "emission_color": [0.5, 1.0, 0.5],
                        "emission_luminance": 0.0
                    }
                },
                "custom_mat": {
                    "program": "neon_prog",
                    "lightgroup": "neon",
                    "inputs": {
                        "emission": [1.0, 0.0, 0.0]
                    }
                }
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 1, 4]},
                {"type": "light", "name": "key", "shape": "point", "color": [1.0, 0.5, 0.25], "energy": 10.0, "lightgroup": "key"},
                {"type": "light", "name": "fill", "shape": "point", "color": [1.0, 1.0, 1.0], "energy": 5.0, "lightgroup": "fill"},
                {"type": "light", "name": "warm", "shape": "point", "color": [1.0, 1.0, 1.0], "temperature": 2000.0, "energy": 10.0, "lightgroup": "warm"},
                {"type": "light", "name": "blink", "shape": "point", "color": [1.0, 1.0, 1.0], "energy": 8.0, "visible": false, "lightgroup": "blink"},
                {"type": "light", "name": "sky", "shape": "environment", "color": [0.4, 0.6, 0.8], "energy": 0.5, "lightgroup": "sky"},
                {"type": "mesh", "name": "panel_mesh", "geometry": "tri", "materials": ["panel_mat"]},
                {"type": "mesh", "name": "pulse_mesh", "geometry": "tri", "materials": ["pulse_ungrouped"]},
                {"type": "mesh", "name": "neon_mesh", "geometry": "tri", "materials": ["custom_mat"]}
            ],
            "animation": [{
                "name": "lights",
                "tracks": [
                    {"path": ["nodes", "key", "energy"], "keys": [[0.0, 10.0], [1.0, 40.0]]},
                    {"path": ["nodes", "key", "color"], "keys": [[0.0, [1.0, 0.5, 0.25]], [1.0, [0.25, 0.5, 1.0]]]},
                    {"path": ["nodes", "warm", "temperature"], "keys": [[0.0, 2000.0], [1.0, 8000.0]]},
                    {"path": ["nodes", "blink", "visible"], "interpolation": "STEP", "keys": [[0.0, false], [0.5, true]]},
                    {"path": ["nodes", "sky", "energy"], "keys": [[0.0, 0.5], [1.0, 2.0]]},
                    {"path": ["materials", "panel_mat", "inputs", "emission_luminance"], "keys": [[0.0, 2.0], [1.0, 8.0]]},
                    {"path": ["materials", "panel_mat", "inputs", "emission_color"], "keys": [[0.0, [1.0, 1.0, 0.0]], [1.0, [0.0, 1.0, 1.0]]]},
                    {"path": ["materials", "pulse_ungrouped", "inputs", "emission_luminance"], "keys": [[0.0, 0.0], [1.0, 6.0]]},
                    {"path": ["materials", "custom_mat", "inputs", "emission"], "keys": [[0.0, [1.0, 0.0, 0.0]], [1.0, [0.0, 0.0, 4.0]]]}
                ]
            }]
        });

        let groups = ["blink", "fill", "key", "neon", "panel", "sky", "ungrouped", "warm"];
        let frames = eval_light_groups(doc, &groups, &[], Some(&table), &[0.0, 0.5, 1.0])?;

        // Check two still times (t=0.0 vs t=1.0) and midpoint (t=0.5).
        assert_eq!(frames[0]["key"][0]["energy"], 10.0);
        assert_rgb_close(&frames[0]["key"][0]["emission"], [10.0, 5.0, 2.5], "key@0");
        assert_eq!(frames[1]["key"][0]["energy"], 25.0);
        assert_rgb_close(&frames[1]["key"][0]["color"], [0.625, 0.5, 0.625], "key.color@0.5");
        assert_rgb_close(&frames[1]["key"][0]["emission"], [15.625, 12.5, 15.625], "key@0.5");
        assert_eq!(frames[2]["key"][0]["energy"], 40.0);
        assert_rgb_close(&frames[2]["key"][0]["color"], [0.25, 0.5, 1.0], "key.color@1");
        assert_rgb_close(&frames[2]["key"][0]["emission"], [10.0, 20.0, 40.0], "key@1");

        // Environment light
        assert_eq!(frames[0]["sky"][0]["energy"], 0.5);
        assert_rgb_close(&frames[0]["sky"][0]["emission"], [0.2, 0.3, 0.4], "sky@0");
        assert_eq!(frames[2]["sky"][0]["energy"], 2.0);
        assert_rgb_close(&frames[2]["sky"][0]["emission"], [0.8, 1.2, 1.6], "sky@1");

        // OpenPBR emissive material
        assert_eq!(frames[0]["panel"][0]["emission_luminance"], 2.0);
        assert_rgb_close(&frames[0]["panel"][0]["emission"], [2.0, 2.0, 0.0], "panel@0");
        assert_eq!(frames[2]["panel"][0]["emission_luminance"], 8.0);
        assert_rgb_close(&frames[2]["panel"][0]["emission_color"], [0.0, 1.0, 1.0], "panel.color@1");
        assert_rgb_close(&frames[2]["panel"][0]["emission"], [0.0, 8.0, 8.0], "panel@1");

        // Ungrouped OpenPBR material starting at 0.0 keeps constant membership across all frames
        assert_eq!(frames[0]["ungrouped"][0]["material"], "pulse_ungrouped");
        assert_eq!(frames[0]["ungrouped"][0]["emission_luminance"], 0.0);
        assert_rgb_close(&frames[0]["ungrouped"][0]["emission"], [0.0, 0.0, 0.0], "pulse@0");
        assert_eq!(frames[2]["ungrouped"][0]["material"], "pulse_ungrouped");
        assert_eq!(frames[2]["ungrouped"][0]["emission_luminance"], 6.0);
        assert_rgb_close(&frames[2]["ungrouped"][0]["emission"], [3.0, 6.0, 3.0], "pulse@1");

        // Custom material animated emission vector
        assert_rgb_close(&frames[0]["neon"][0]["emission"], [1.0, 0.0, 0.0], "neon@0");
        assert_rgb_close(&frames[2]["neon"][0]["emission"], [0.0, 0.0, 4.0], "neon@1");

        // Animated temperature changes blackbody-tinted color and emission
        let warm_0 = crate::light_temperature::blackbody(&table, 2000.0)?;
        let warm_1 = crate::light_temperature::blackbody(&table, 8000.0)?;
        assert_rgb_close(&frames[0]["warm"][0]["emission"], warm_0.map(|c| c * 10.0), "warm@0");
        assert_rgb_close(&frames[2]["warm"][0]["emission"], warm_1.map(|c| c * 10.0), "warm@1");
        assert_ne!(frames[0]["warm"][0]["emission"], frames[2]["warm"][0]["emission"]);

        // Animated visibility zeroes render-time emission when hidden and restores it when visible
        assert_eq!(frames[0]["blink"][0]["visible"], false);
        assert_rgb_close(&frames[0]["blink"][0]["emission"], [0.0, 0.0, 0.0], "blink@0");
        assert!(frames[2]["blink"][0].get("visible").is_none());
        assert_rgb_close(&frames[2]["blink"][0]["emission"], [8.0, 8.0, 8.0], "blink@1");

        // Single-frame still summary: no variation, exact evaluated values at t=1.0
        let (still_summary, still_varies) = summarize_light_groups_meta(&frames[2..3]);
        assert!(!still_varies);
        assert_eq!(still_summary, frames[2]);

        // Multi-frame sequence summary: static `fill` stays concrete, animated members report "animated"
        let (seq_summary, seq_varies) = summarize_light_groups_meta(&frames);
        assert!(seq_varies);
        assert_eq!(seq_summary["fill"][0]["energy"], 5.0);
        assert_rgb_close(&seq_summary["fill"][0]["emission"], [5.0, 5.0, 5.0], "fill summary");
        for group in ["key", "sky", "warm", "blink", "panel", "neon", "ungrouped"] {
            let member = &seq_summary[group][0];
            assert_eq!(member["emission"], "animated", "group {group} should be animated: {member}");
            for removed in ["color", "energy", "emission_color", "emission_luminance", "visible"] {
                assert!(member.get(removed).is_none(), "group {group} must omit {removed} when animated: {member}");
            }
        }
        Ok(())
    }

    #[test]
    fn light_groups_meta_tracks_animated_background_and_static_sequence_summary() -> Result<()> {
        let doc = json!({
            "version": 2,
            "render": {"resolution": [32, 32], "fps": 4, "duration": 1, "background": [0.1, 0.2, 0.3]},
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 1, 4]},
                {"type": "light", "name": "key", "shape": "point", "color": [1.0, 1.0, 1.0], "energy": 10.0, "lightgroup": "key"}
            ],
            "animation": [{
                "name": "bg",
                "tracks": [
                    {"path": ["render", "background"], "keys": [[0.0, [0.1, 0.2, 0.3]], [1.0, [0.5, 0.6, 0.7]]]}
                ]
            }]
        });

        let frames = eval_light_groups(doc, &["key", "ungrouped"], &[], None, &[0.0, 1.0])?;
        assert_rgb_close(&frames[0]["ungrouped"][0]["emission"], [0.1, 0.2, 0.3], "bg@0");
        assert_rgb_close(&frames[1]["ungrouped"][0]["emission"], [0.5, 0.6, 0.7], "bg@1");

        let (summary, varies) = summarize_light_groups_meta(&frames);
        assert!(varies);
        assert_eq!(summary["ungrouped"][0]["kind"], "background");
        assert_eq!(summary["ungrouped"][0]["emission"], "animated");
        assert_eq!(summary["key"][0]["energy"], 10.0);

        // Two identical frames report constant (varies = false)
        let (constant_summary, constant_varies) = summarize_light_groups_meta(&[frames[0].clone(), frames[0].clone()]);
        assert!(!constant_varies);
        assert_eq!(constant_summary, frames[0]);
        Ok(())
    }

    #[test]
    fn light_groups_meta_marks_phased_instance_emission_per_instance() -> Result<()> {
        let doc = json!({
            "version": 2,
            "render": {"resolution": [32, 32], "fps": 4, "duration": 1, "background": [0.0, 0.0, 0.0]},
            "buffers": {
                "p": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]},
                "i": {"type": "u32", "data": [0, 1, 2]}
            },
            "geometry": {"tri": {"attributes": {"POSITION": "p"}, "indices": "i"}},
            "materials": {
                "panel_mat": {
                    "program": "std/openpbr",
                    "lightgroup": "panel",
                    "inputs": {"emission_color": [1.0, 1.0, 1.0], "emission_luminance": 1.0}
                }
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 1, 4]},
                {"type": "mesh", "name": "panel_mesh", "geometry": "tri", "materials": ["panel_mat"]}
            ],
            "animation": [{
                "name": "phase",
                "tracks": [
                    {"path": ["materials", "panel_mat", "inputs", "emission_luminance"], "keys": [[0.0, 1.0], [1.0, 5.0]]}
                ]
            }]
        });
        let roots = [
            MeshRoot {
                node: 1,
                subtree_placement: None,
                local: Mat4::IDENTITY,
                time_offset: 0.0,
                instance_index: Some(0),
                imported_visibility: 0,
                imported_pose: None,
                closed_solid: false,
            },
            MeshRoot {
                node: 1,
                subtree_placement: None,
                local: Mat4::IDENTITY,
                time_offset: 0.5,
                instance_index: Some(1),
                imported_visibility: 0,
                imported_pose: None,
                closed_solid: false,
            },
        ];
        let frames = eval_light_groups(doc, &["panel", "ungrouped"], &roots, None, &[0.0])?;
        assert_eq!(frames[0]["panel"][0]["emission"], "per_instance");
        assert!(frames[0]["panel"][0].get("emission_luminance").is_none());
        Ok(())
    }
}

// Union the lanes actually selected by all displacement bindings to each slot.
fn displacement_slots(descriptors: &[(u32, Vec<u32>)]) -> Vec<(usize, u32)> {
    let mut slots = std::collections::BTreeMap::new();
    for (width, descriptor) in descriptors {
        let slot = (descriptor[0] & 255) as usize;
        let channel = descriptor[0] >> 8;
        let mask = if channel < 4 { 1 << channel } else { (1 << width) - 1 };
        *slots.entry(slot).or_insert(0) |= mask;
    }
    slots.into_iter().collect()
}

// Each block starts with presence, signed and unsigned masks followed by
// up to 32 four-word values. Mirror material_instance_block in Slang.
const INSTANCE_BLOCK_WORDS: usize = 3 + 32 * 4;

fn instance_mask_offset(slot: usize) -> usize {
    slot / 32 * INSTANCE_BLOCK_WORDS
}

fn instance_word(slot: usize) -> usize {
    instance_mask_offset(slot) + 3 + (slot % 32) * 4
}

// The GPU reads four raw words and a scalar kind for each instance override.
// Keep integer bits intact, including values above the float mantissa range.
fn displacement_overrides(row: &[u32], slots: &[(usize, u32)]) -> Vec<(usize, bool, bool, [u32; 4])> {
    slots.iter().copied().filter_map(|(slot, lanes)| {
        let bit = 1u32 << (slot % 32);
        let start = instance_word(slot);
        let masks = &row[instance_mask_offset(slot)..];
        (masks[0] & bit != 0).then(|| (slot, masks[1] & bit != 0, masks[2] & bit != 0,
            std::array::from_fn(|i| if lanes & (1 << i) != 0 { row[start + i] } else { 0 })))
    }).collect()
}

#[test]
fn displacement_identity_uses_only_bound_lanes_and_preserves_integer_bits() {
    let slots = displacement_slots(&[(1, vec![0]), (1, vec![3 << 8])]);
    let mut row = [3, 0, 1, 1 << 31, 12, 34, 56, 78, 90, 12, 34];
    let key = displacement_overrides(&row, &slots);
    row[4] += 1;
    row[7] += 1;
    assert_eq!(displacement_overrides(&row, &slots), key);
    for word in [0, 2, 3, 6] {
        row[word] ^= 1;
        assert_ne!(displacement_overrides(&row, &slots), key);
        row[word] ^= 1;
    }
}

#[test]
fn displacement_overrides_distinguish_slots_across_mask_blocks() {
    let mut row = vec![0; 131 + 7];
    row[131] = 1;
    row[132] = 1;
    row[134] = u32::MAX;
    assert_eq!(
        displacement_overrides(&row, &[(0, 1), (32, 1)]),
        [(32, true, false, [u32::MAX, 0, 0, 0])]
    );
}
