//! Slang material programs (docs/PROGRAMS.md). Each distinct program compiles
//! once through the shared disk cache, retaining native modules for raster stages.
pub(crate) mod session_inputs;
pub(crate) mod solvers;
use crate::{Renderer, disk_cache};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fmt::Write as _,
    path::{Path, PathBuf},
};
use vork_scene::v2;
use vork_slang::{Abi, Compiler, Program};

pub(crate) fn program_source(
    base: &Path,
    name: &str,
    program: &v2::Program,
) -> Result<(String, PathBuf)> {
    // Authored origins must mean the same thing after the compiler enters its
    // workspace, and under relative/absolute spellings of the scene path.
    let base: PathBuf = vork_inputs::current_dir()?.join(base).components().collect();
    match (&program.file, &program.source) {
        (Some(file), None) => {
            let path = base.join(file);
            let bytes = vork_slang::RevisionFiles::read(&path)
                .map_err(|error| crate::source_error(error.into(),
                    || vork_scene::v2::diagnostics::file_reference(
                        &format!("{}.file", vork_scene::v2::diagnostics::member("programs", name)), file, &path),
                    |error| error.context(format!("program {name}: read {}", path.display()))))?;
            let source = String::from_utf8(bytes)
                .with_context(|| format!("program {name}: read {}", path.display()))?;
            if let Some(capture) = session_inputs::current() {
                capture.lock().unwrap().record_source(&path, source.as_bytes())?;
            }
            Ok((source, path))
        }
        (None, Some(source)) => Ok((source.clone(), base.join(program.source_origin.as_deref().map(PathBuf::from).unwrap_or_else(||PathBuf::from(format!("programs.{name}")))))),
        _ => anyhow::bail!("program {name}: exactly one of file/source required"),
    }
}
/// Look up a program by name, checking bundled library modules before scene programs.
/// Returns `(source, origin, is_bundled)`.
pub(crate) fn resolve_program_source(
    scene: &v2::Scene,
    base: &Path,
    name: &str,
    missing: &str,
) -> Result<(String, PathBuf, bool)> {
    if let Some(source) = vork_slang::module_source(name) {
        // Bundled modules own their imports. A scene's directory must not
        // multiply their reflection/native tags or invalidate setup's artifacts.
        Ok((source.to_owned(), PathBuf::from(format!("{name}.slang")), true))
    } else {
        let program = scene
            .programs
            .get(name)
            .with_context(|| format!("{missing}: unknown program {name}"))?;
        let (source, origin) = program_source(base, name, program)?;
        Ok((source, origin, false))
    }
}

/// Consistent length-framed cache key for any compiled Slang stage program.
pub(crate) fn stage_key(
    tag: &[u8],
    extra: &[u8],
    abi: &Abi,
    source: &str,
    origin: &Path,
) -> Result<blake3::Hash> {
    let mut hash = blake3::Hasher::new();
    for part in [
        tag,
        extra,
        abi.cache_identity()?.as_bytes(),
        source.as_bytes(),
        origin.to_string_lossy().as_bytes(),
    ] {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    Ok(hash.finalize())
}

// Bundled and custom materials keep the same closure semantics across integrators.
pub(crate) fn material_source(scene: &v2::Scene, base: &Path, name: &str) -> Result<(String, PathBuf)> {
    material_source_for(scene, base, name, &[])
}

fn material_source_for(scene: &v2::Scene, base: &Path, name: &str, selected: &[(&str, &str)]) -> Result<(String, PathBuf)> {
    // Graph bindings have no authored program. The parser excludes empty program names.
    if name.is_empty() {
        return Ok((vork_slang::material_graph::source(), PathBuf::from("material_graph.slang")));
    }
    let (source, origin, bundled) = resolve_program_source(scene, base, name, "material")?;
    if bundled {
        return Ok((source, origin));
    }
    let program = &scene.programs[name];
    // Slang checks unused entry bodies too. A matching compute declaration of
    // this authored module supplies its API, but no implementation that a
    // surface could accidentally execute.
    let compute = if program.is_compute() {
        Some(name)
    } else {
        scene
            .programs
            .iter()
            .find(|(_, candidate)| {
                candidate.is_compute()
                    && ((program.file.is_some() && candidate.file == program.file)
                        || (program.source.is_some() && candidate.source == program.source))
            })
            .map(|(name, _)| name.as_str())
    };
    if let Some(material) = compute.and_then(|compute| {
        let instances = || scene.compute_materials().filter_map(|(_, m, _)| (m.program == compute).then_some(m));
        instances()
            .find(|m| m.buffer_inputs().map(|(k, v)| (k.as_str(), v.as_str())).eq(selected.iter().copied()))
            .or_else(|| instances().next())
    }) {
        let declarations = crate::compute::stage_declarations(scene, material)?;
        Ok((format!("{declarations}\n#line 1\n{source}"), origin))
    } else {
        Ok((source, origin))
    }
}

pub(crate) type SurfaceSourceKey = (String, Vec<String>, Vec<(String, String)>);

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct SurfaceSource<'a> {
    program: &'a str,
    attribute_switches: Vec<String>,
    buffers: Vec<(&'a str, &'a str)>,
}

impl<'a> SurfaceSource<'a> {
    pub(crate) fn key(&self) -> SurfaceSourceKey {
        (
            self.program.to_owned(),
            self.attribute_switches.clone(),
            self.buffers
                .iter()
                .map(|&(alias, buffer)| (alias.to_owned(), buffer.to_owned()))
                .collect(),
        )
    }

    pub(crate) fn new(program: &'a str, attributes: impl Iterator<Item = &'a str>) -> Self {
        let attribute_switches = vork_slang::module_source(program).map_or_else(Vec::new, |source| {
            attributes.filter_map(|input| vork_scene::libraries::attribute_input_switch(source, input)).collect()
        });
        Self { program, attribute_switches, buffers: Vec::new() }
    }

    pub(crate) fn material(material: &'a v2::Material) -> Self {
        let mut result = Self::new(&material.program, material.inputs.iter().filter_map(|(input, value)| {
            value.attribute_binding().is_some().then_some(input.as_str())
        }));
        result.buffers = material.buffer_inputs().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        result
    }

    pub(crate) fn buffer_header(&self, scene: &v2::Scene) -> Result<String> {
        if self.program.is_empty() { return Ok(vork_slang::material_graph::BINDINGS.into()); }
        if self.buffers.is_empty() { return Ok(String::new()); }
        let mut header = String::from("static uint vork_surface_descriptors;\n");
        for (index, &(alias, buffer)) in self.buffers.iter().enumerate() {
            let definition = &scene.buffers[buffer];
            let slot = 2 * index;
            writeln!(header, "#define {alias}_count (vork_input_word(vork_surface_descriptors + {}u))", slot + 1)?;
            writeln!(header, "uint _vork_{alias}_load(uint word) {{ if (word / {}u >= {alias}_count) return 0u; return vork_input_word(vork_input_word(vork_surface_descriptors + {slot}u) + word); }}", definition.element_type.width())?;
            if let Some([x,y,z]) = definition.dims {
                writeln!(header, "static const uint3 {alias}_dims = uint3({x}u,{y}u,{z}u);")?;
            }
            crate::compute::typed_element_accessors(&mut header, alias, definition.element_type, false)?;
        }
        Ok(header)
    }

    pub(crate) fn compiler(&self, scene: &v2::Scene, compiler: &Compiler) -> Result<Compiler> {
        Ok(compiler.with_surface_bindings(&self.buffer_header(scene)?))
    }

    pub(crate) fn source(&self, scene: &v2::Scene, base: &Path) -> Result<(String, PathBuf)> {
        let (source, origin) = material_source_for(scene, base, self.program, &self.buffers)?;
        Ok((self.specialize(source), origin))
    }

    pub(crate) fn specialize(&self, source: String) -> String {
        if self.attribute_switches.is_empty() {
            return source;
        }
        let mut bound = String::new();
        for symbol in &self.attribute_switches {
            writeln!(bound, "#define {symbol}").unwrap();
        }
        bound.push_str("#line 1\n");
        bound.push_str(&source);
        bound
    }
}

/// ShadingContext as far as shading provides it, and every OpenPBR Closure
/// field (the table holds only fields this renderer shades). Programs also set
/// the coat's shading normal: every surface stage shades `geometry_coat_normal`
/// (unset, it stays the unperturbed normal); std/openpbr has no input for it.
pub(crate) fn abi() -> Abi {
    Abi::openpbr(0)
}

/// A material's program instance: module source (inline or a file relative to
/// the scene) and its supplied inputs, checked against reflection at compile.
#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Instance {
    #[serde(skip)]
    key: std::sync::OnceLock<String>,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph: Option<v2::material_graph::Program>,
    pub file: Option<PathBuf>,
    pub source: Option<String>,
    pub inputs: std::collections::BTreeMap<String, serde_json::Value>,
    /// Image inputs, resolved from the scene's image table.
    pub images: Vec<Image>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub buffers: std::collections::BTreeMap<String, String>,
}
#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Image {
    /// The scene image's name, for diagnostics only: two names for one file are one resource.
    #[serde(skip)]
    pub image: String,
    pub input: String,
    pub source: crate::texture_source::TextureSource,
    pub srgb: bool,
    pub color_space: Option<v2::ColorSpace>,
    pub sampler: v2::Sampler,
}
pub(crate) fn hair_color_channel(texture: &v2::TextureBinding) -> v2::Channel {
    texture.channel.clone().unwrap_or(v2::Channel::Rgb)
}

/// Translate the single authored hair color input to the reflected shader fields.
pub(crate) fn input_values(material: &v2::Material) -> Result<std::collections::BTreeMap<String, serde_json::Value>> {
    let mut values = material.inputs.iter().filter(|(_, v)| !matches!(v, v2::Input::Buffer(_))).map(|(key, value)|
        Ok((key.clone(), serde_json::to_value(value)?))).collect::<Result<std::collections::BTreeMap<_, _>>>()?;
    if material.program == "std/hair" && let Some(v2::Input::Texture(texture)) = material.inputs.get("color") {
        let channel = match hair_color_channel(texture) {
            v2::Channel::R => 0, v2::Channel::G => 1, v2::Channel::B => 2,
            v2::Channel::A => 3, v2::Channel::Rgb => 4,
        };
        values.insert("bound_color_channel".into(), channel.into());
        let color = if let Some(attribute) = material.inputs["color"].attribute_binding() {
            serde_json::to_value(attribute)?
        } else {
            texture.factor.as_ref().map(serde_json::to_value).transpose()?.unwrap_or(serde_json::json!([1,1,1]))
        };
        values.insert("color".into(), color);
        values.insert("bound_color_image".into(), serde_json::json!({"image":texture.image}));
    }
    Ok(values)
}
/// The program instance of a non-OpenPBR material; None for std/openpbr, whose
/// records are installed natively (materials::install_openpbr).
pub(crate) fn instance(scene: &v2::Scene, name: &str) -> Result<Option<Instance>> {
    let material = scene
        .materials
        .get(name)
        .with_context(|| format!("unknown material {name}"))?;
    if material.implementation() == v2::MaterialImplementation::OpenPbr {
        return Ok(None);
    }
    let program = scene.programs.get(&material.program);
    ensure!(
        material.graph.is_some() || program.is_some() || vork_slang::module_source(&material.program).is_some(),
        "material {name}: unknown program {}",
        material.program
    );
    let mut images = Vec::new();
    for (input_name, value) in &material.inputs {
        let image_name = match value {
            v2::Input::Texture(binding) => &binding.image,
            _ => continue,
        };
        let image = scene
            .images
            .get(image_name)
            .with_context(|| {
                format!(
                    "material {name}: input {input_name}: {}",
                    v2::diagnostics::unknown("image", image_name, scene.images.keys().map(String::as_str))
                )
            })?;
        images.push(Image {
            image: image_name.to_string(),
            input: if material.program == "std/hair" && input_name == "color" { "bound_color_image".into() } else { input_name.clone() },
            source: crate::texture_source::TextureSource::scene(image_name, image),
            srgb: image.is_srgb(),
            color_space: image.color_space,
            sampler: image.sampler(),
        });
    }
    let graph = material.graph.as_ref().map(|graph| graph.lower(&format!("materials.{name}.graph"), &scene.images))
        .transpose().map_err(anyhow::Error::msg)?;
    if let Some(graph) = &graph {
        for (slot, resource) in graph.resources.iter().enumerate() {
            if let v2::material_graph::Resource::Image(image_name) = resource {
                let image = &scene.images[image_name];
                images.push(Image {
                    image: image_name.clone(), input: slot.to_string(),
                    source: crate::texture_source::TextureSource::scene(image_name, image),
                    srgb: image.is_srgb(), color_space: image.color_space, sampler: image.sampler(),
                });
            }
        }
    }
    Ok(Some(Instance {
        graph,
        key: Default::default(),
        name: material.program.clone(),
        file: program.and_then(|p| p.file.as_ref()).map(Into::into),
        source: program.and_then(|p| p.source.clone()),
        inputs: input_values(material)?,
        buffers: material.buffer_inputs().map(|(k,v)| (k.clone(),v.clone())).collect(),
        images,
    }))
}

impl Instance {
    fn unit_alpha_words(&self, layout: &vork_slang::InputLayout) -> Vec<usize> {
        layout.fields.iter()
            .filter(|field| field.ty == vork_slang::Type::Image
                && self.images.iter().any(|binding| binding.input == field.name && binding.source.has_unit_alpha()))
            .map(|field| field.offset)
            .collect()
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct ProgramFacts {
    emission_guide: f32,
    transport: ProgramTransport,
}

#[derive(Clone, Copy, PartialEq)]
struct ProgramTransport {
    capabilities: vork_slang::ProgramCapabilities,
    coverage: [bool; 2],
    fractional_coverage: bool,
    zero_coverage: bool,
    spectral: vork_slang::SpectralRequirement,
}

impl ProgramFacts {
    pub(crate) fn same_transport(self, next: Self) -> bool {
        self.transport == next.transport
    }

    pub(crate) fn emission_guide(self) -> f32 {
        self.emission_guide
    }

    // The fixed evaluator sees an opaque stream. Its unbound capabilities
    // cover every graph, while lowering knows which terminals can emit or
    // disperse. Interpreting the shader loop cannot recover those facts.
    pub(crate) fn from_graph(graph: &v2::material_graph::Program, mut capabilities: vork_slang::ProgramCapabilities) -> Self {
        capabilities.subsurface &= graph.subsurface;
        capabilities.coat &= graph.coat;
        capabilities.film &= graph.film;
        capabilities.fuzz &= graph.fuzz;
        capabilities.anisotropy &= graph.anisotropy;
        capabilities.coat_anisotropy &= graph.coat_anisotropy;
        capabilities.spatial_subsurface &= graph.subsurface;
        capabilities.opacity &= graph.opacity;
        capabilities.transmission &= graph.transmission;
        capabilities.emission = graph.emission_guide > 0.;
        capabilities.constant_emission = None;
        Self {
            emission_guide: graph.emission_guide,
            transport: ProgramTransport {
                capabilities,
                coverage: [capabilities.opacity; 2],
                fractional_coverage: false,
                zero_coverage: false,
                spectral: if graph.dispersive {
                    vork_slang::SpectralRequirement::DispersiveInterface
                } else {
                    vork_slang::SpectralRequirement::Rgb
                },
            },
        }
    }

    pub(crate) fn from_probe(probe: &vork_slang::EffectProbe, words: &[Option<u32>], unit_alpha_words: &[usize]) -> Self {
        let capabilities = probe.capabilities(words);
        let upper = if capabilities.opacity && !capabilities.lobes { probe.coverage_upper_bound(words, unit_alpha_words) } else { 1. };
        Self {
            emission_guide: if capabilities.emission && capabilities.constant_emission.is_none() {
                probe.emission_guide(words)
            } else { 1. },
            transport: ProgramTransport {
                capabilities,
                fractional_coverage: upper < 1.,
                zero_coverage: upper == 0.,
                // When capabilities proves opacity == false across all unknown inputs,
                // time, camera, and texels, geometry_opacity is identically 1.0 and
                // coverage cannot vary between frames.
                coverage: if capabilities.opacity {
                    [false, true].map(|live| probe.coverage_varies(words, live))
                } else {
                    [false, false]
                },
                spectral: probe.spectral_requirement(words),
            },
        }
    }
}

#[derive(Clone)]
struct BoundProgram {
    facts: ProgramFacts,
    animated: bool,
    live_texels: bool,
    clay_images: Option<std::collections::BTreeSet<String>>,
}

#[derive(Clone, Default)]
pub(crate) struct Programs {
    /// The same programs as Slang modules for the native colour passes; None
    /// when the scene has only named attributes.
    pub(crate) native: Option<std::sync::Arc<Native>>,
    compiled: Vec<std::sync::Arc<Program>>,
    /// Capabilities proved from each instance’s material words.
    bound: HashMap<String, BoundProgram>,
    physical_hair: bool,
    aovs: std::collections::BTreeMap<String,u32>,
    /// Compiled program index per instance.
    instances: HashMap<String, usize>,
}
#[derive(Default)]
pub(crate) struct LitReceiverLobes {
    pub lobes: u32,
    pub constant_world: u32,
    pub textured_world: u32,
}

impl Programs {
    /// Keep just the compiled units and callable ABI needed to replace a slot.
    pub(crate) fn callable_bank(&self) -> Self {
        Self { compiled: self.compiled.clone(), physical_hair: self.physical_hair,
            aovs: self.aovs.clone(), bound:self.bound.clone(), instances:self.instances.clone(), ..Default::default() }
    }

    pub(crate) fn replace_surface(&mut self, old: &std::sync::Arc<Program>, new: std::sync::Arc<Program>) -> Option<Vec<usize>> {
        let index = self.compiled.iter().position(|p| std::sync::Arc::ptr_eq(p, old))?;
        let slots = self.callable_slots()[index];
        self.compiled[index] = new;
        Some(std::iter::once(index + 1).chain(slots.into_iter().filter(|&slot| slot != u32::MAX)
            .map(|slot| slot as usize + 1)).collect())
    }

    /// Per-stage callable reachability mask (0-based into callable units `0..callable_count()`).
    /// Unreachable slots are left empty in the stage's SBT / visible function table so
    /// stages do not link or re-link unrelated material programs.
    pub(crate) fn stage_callable_mask(
        &self,
        shader_mode: u32,
        queues: crate::passes::path::StageQueues,
        procedural_hits: bool,
        has_aovs: bool,
        inline_first_guides: bool,
        shadow_programs: &[u32],
        solid_programs: &[u32],
        endpoint_programs: &[u32],
    ) -> Vec<bool> {
        use crate::passes::path::MediumFirstOutputs;
        use crate::passes::path::stages::FIRST_OUTPUTS_STAGE;
        use crate::slang_forward::{AUTHORED_SURFACE_STAGE, CLOSEST_STAGE, SHADOW_SHADING_STAGE};
        let count = self.callable_count() as usize;
        if count == 0 {
            return Vec::new();
        }
        let slots = self.callable_slots();
        let mut keep = vec![false; count];
        let coverage_disabled = crate::proofs::Group::Coverage.disabled();
        if let Some(variant) = MediumFirstOutputs::from_stage(shader_mode) {
            match variant {
                MediumFirstOutputs::Coverage => {
                    // MediumFirstOutputs::Coverage can run an independent camera walk for pending hits.
                    for i in 0..self.compiled.len() {
                        keep[i] = true;
                        if slots[i][0] != u32::MAX {
                            keep[slots[i][0] as usize] = true;
                        }
                    }
                }
                MediumFirstOutputs::TriangleGuides => {
                    // MediumFirstOutputs::TriangleGuides evaluates pending hits with Coverage = NoPrograms.
                    for i in 0..self.compiled.len() {
                        keep[i] = true;
                    }
                }
                MediumFirstOutputs::Opaque => {}
            }
            return keep;
        }
        match shader_mode {
            AUTHORED_SURFACE_STAGE => {
                for (i, program) in self.compiled.iter().enumerate() {
                    keep[i] = true;
                    if (program.capabilities.lobes || queues.fields) && slots[i][1] != u32::MAX {
                        keep[slots[i][1] as usize] = true;
                    }
                }
            }
            CLOSEST_STAGE => {
                for i in 0..self.compiled.len() {
                    if slots[i][0] != u32::MAX {
                        keep[slots[i][0] as usize] = true;
                    }
                    if procedural_hits || queues.fields {
                        keep[i] = true;
                    }
                }
            }
            3 => {
                for i in 0..self.compiled.len() {
                    if slots[i][0] != u32::MAX {
                        keep[slots[i][0] as usize] = true;
                    }
                    if procedural_hits {
                        keep[i] = true;
                    }
                }
            }
            SHADOW_SHADING_STAGE => {
                for i in 0..self.compiled.len() {
                    if slots[i][0] != u32::MAX {
                        keep[slots[i][0] as usize] = true;
                    }
                    if coverage_disabled || queues.fields || shadow_programs.contains(&(i as u32 + 1)) {
                        keep[i] = true;
                    }
                }
            }
            13 | 14 => {
                for i in 0..self.compiled.len() {
                    if coverage_disabled || queues.fields || solid_programs.contains(&(i as u32 + 1)) {
                        keep[i] = true;
                    }
                }
            }
            22 => {
                for i in 0..self.compiled.len() {
                    if slots[i][1] != u32::MAX {
                        keep[slots[i][1] as usize] = true;
                    }
                }
            }
            27 => {
                for i in 0..self.compiled.len() {
                    if endpoint_programs.contains(&(i as u32 + 1)) {
                        keep[i] = true;
                    }
                }
            }
            FIRST_OUTPUTS_STAGE => {
                if !inline_first_guides || has_aovs {
                    // publish_first_outputs only marks FilmBit::InlineFirstOutputs when
                    // VORK_INLINE_FIRST_GUIDES is enabled and path_settings.environment.z == 0.
                    // Otherwise any authored hit falls through to path_closure -> CallShader(tag - 1).
                    for i in 0..self.compiled.len() {
                        keep[i] = true;
                    }
                }
            }
            8 => {
                for (i, program) in self.compiled.iter().enumerate() {
                    if program.capabilities.lit {
                        keep[i] = true;
                    }
                }
            }
            26 => {
                for i in 0..self.compiled.len() {
                    if slots[i][2] != u32::MAX {
                        keep[slots[i][2] as usize] = true;
                    }
                }
            }
            _ => {
                keep.fill(true);
            }
        }
        keep
    }
    pub(crate) fn binding_signature(&self, instance: &Instance, id: u32) -> Result<crate::materials::BindingSignature> {
        let program = self.compiled_surface(id);
        let unit_alpha_words = instance.unit_alpha_words(&program.inputs);
        let facts = match self.bound.get(instance_key(instance)).filter(|b| !b.animated) {
            Some(bound) => bound.facts,
            None if let Some(graph) = &instance.graph => ProgramFacts::from_graph(graph, program.capabilities),
            None => ProgramFacts::from_probe(program.effect_probe_shared()?.as_ref(), &program.inputs.effect_words(&instance.inputs, &Default::default())?, &unit_alpha_words),
        };
        Ok(crate::materials::BindingSignature::Program(program, facts, unit_alpha_words))
    }

    pub(crate) fn zero_coverage(&self, p: &Instance) -> bool {
        self.bound.get(instance_key(p)).is_some_and(|b| b.facts.transport.zero_coverage)
    }

    pub(crate) fn fractional_coverage(&self, p: &Instance) -> bool {
        self.bound.get(instance_key(p)).is_some_and(|b| b.facts.transport.fractional_coverage)
    }

    pub(crate) fn input_layout(&self, id: u32) -> &vork_slang::InputLayout {
        &self.compiled[id as usize - 1].inputs
    }
    pub(crate) fn compiled_surface(&self, id: u32) -> std::sync::Arc<Program> {
        self.compiled[id as usize - 1].clone()
    }
    pub(crate) fn compiled_surface_count(&self) -> usize {
        self.compiled.len()
    }
    pub(crate) fn dependencies(&self) -> vork_slang::ProgramDependencies {
        self.compiled.iter().fold(vork_slang::ProgramDependencies::default(), |mut d, p| {
            d.include(p.capabilities.dependencies);
            d
        })
    }

    pub(crate) fn program_dependencies(&self) -> Vec<vork_slang::ProgramDependencies> {
        self.compiled.iter().map(|p| p.capabilities.dependencies).collect()
    }

    pub(crate) fn lit_reflects(capabilities: &vork_slang::ProgramCapabilities) -> bool {
        if crate::proofs::Group::Response.disabled() {
            capabilities.lit
        } else {
            capabilities.lit_reflects
        }
    }
    pub(crate) fn has_reflecting_lit(&self) -> bool {
        self.compiled.iter().any(|p| Self::lit_reflects(&p.capabilities))
    }
    pub(crate) fn lit_ignores_rgb(c: &vork_slang::ProgramCapabilities) -> bool {
        c.lit_ignores_rgb && !crate::proofs::Group::Response.disabled()
    }

    pub(crate) fn lit_receiver_lobes(&self) -> Vec<LitReceiverLobes> {
        if !self.has_lit() { return Vec::new(); }
        // Program zero is the table material.
        std::iter::once(LitReceiverLobes::default()).chain(self.compiled.iter().map(|p| {
            let c = &p.capabilities;
            if !c.lit || Self::lit_ignores_rgb(c) { return LitReceiverLobes::default(); }
            let lobes = if c.lobes { c.blend_lobes.unwrap_or(vork_slang::BLEND_LOBES) } else { 1 };
            let base = !c.zero_surface_specular_weight || !c.zero_surface_metal || c.film || c.transmission || c.coat;
            let world = |textured: bool| {
                let samples = |complex| if textured || complex {
                    vork_slang::renderer_registry::REG_SURFACE_QUADRATURE_SAMPLES
                } else {
                    vork_slang::renderer_registry::REG_CONSTANT_WORLD_QUADRATURE_SAMPLES
                };
                lobes * (u32::from(base) * samples(c.anisotropy || c.film)
                    + u32::from(c.coat) * samples(c.coat_anisotropy || c.film))
            };
            LitReceiverLobes { lobes, constant_world: world(false), textured_world: world(true) }
        })).collect()
    }
    pub(crate) fn writes_aovs(&self) -> bool { self.compiled.iter().any(|p| p.aov.is_some()) }
    pub(crate) fn has_lit_direction(&self) -> bool {
        self.compiled.iter().any(|p| p.capabilities.lit_reads_direction)
    }
    pub(crate) fn has_lit(&self)->bool {self.compiled.iter().any(|p|p.capabilities.lit)}
    pub(crate) fn has_displacement(&self)->bool {self.compiled.iter().any(|p|p.capabilities.displacement)}
    pub(crate) fn displacement_reads_input(&self, id: u32, input: &str) -> bool {
        self.compiled[id as usize-1].displacement_inputs.iter().any(|field| field == input)
    }
    pub(crate) fn displacement_timed(&self,id:u32)->bool {self.compiled[id as usize-1].displacement_uses_time}
    pub(crate) fn displacement_uses_normal(&self,id:u32)->bool {self.compiled[id as usize-1].displacement_uses_normal}
    pub(crate) fn displacement_descriptors(&self, id:u32, base:usize, words:&[u32])->Vec<(u32,Vec<u32>)> {
        let program=&self.compiled[id as usize-1];
        Self::attribute_descriptors(program, &program.displacement_attributes, base, words)
    }
    pub(crate) fn pose_descriptors(&self, id:u32, base:usize, words:&[u32])->Vec<(u32,Vec<u32>)> {
        let program=&self.compiled[id as usize-1];
        Self::attribute_descriptors(program, &program.displacement_inputs, base, words)
    }
    fn attribute_descriptors(program:&Program, names:&[String], base:usize, words:&[u32])->Vec<(u32,Vec<u32>)> {
        program.inputs.fields.iter().filter(|field| matches!(field.ty, vork_slang::Type::Attribute(..)) && names.contains(&field.name)).map(|field| {
            let vork_slang::Type::Attribute(width,_)=field.ty else {unreachable!()};
            let descriptor=base+words[base+field.offset] as usize;
            (width,words[descriptor..descriptor+5].to_vec())
        }).collect()
    }
    pub(crate) fn displaces(&self, id: u32) -> bool { id.checked_sub(1).and_then(|i| self.compiled.get(i as usize)).is_some_and(|p| p.capabilities.displacement) }
    pub(crate) fn attribute_type(&self,p:&Instance,input:&str)->Option<(u32, vork_slang::AttributeScalar)> {
        let &index = self.instances.get(instance_key(p))?;
        let field = self.compiled[index].inputs.fields.iter().find(|f| f.name == input)?;
        match field.ty {
            vork_slang::Type::Attribute(width, scalar) => Some((width, scalar)),
            _ => None,
        }
    }
    /// Whether the instance's program reads `time` (surface, lit or displacement).
    pub(crate) fn reads_time(&self, p: &Instance) -> bool {
        self.instances.get(instance_key(p)).is_some_and(|&index| self.compiled[index].capabilities.dependencies.time)
    }
    pub(crate) fn is_hair(&self, p: &Instance) -> bool {
        self.instances.get(instance_key(p)).is_some_and(|&index| self.compiled[index].capabilities.hair)
    }
    pub(crate) fn has_physical_hair(&self) -> bool { self.physical_hair }
    pub(crate) fn is_physical_hair(&self, p: &Instance) -> bool { self.bound.get(instance_key(p)).is_some_and(|c| c.facts.transport.capabilities.physical_hair) }
    /// Admission uses the same bound proof as launch normalization. Keep the
    /// program-wide capability unchanged for shader generation.
    pub(crate) fn is_subsurface(&self, p: &Instance) -> bool {
        let key = instance_key(p);
        self.bound.get(key).map_or_else(
            || self.instances.get(key).is_some_and(|&index| self.compiled[index].capabilities.subsurface),
            |c| c.facts.transport.capabilities.subsurface,
        )
    }
    pub(crate) fn clay_images(&self, p: &Instance) -> Option<&std::collections::BTreeSet<String>> {
        self.bound.get(instance_key(p))?.clay_images.as_ref()
    }
    /// The instance's coverage can change between frames on an object that
    /// does not move: never without program opacity; unproven is true.
    pub(crate) fn coverage_varies(&self, p: &Instance) -> bool {
        let key = instance_key(p);
        self.instances.get(key).is_some_and(|&index| self.compiled[index].capabilities.opacity)
            && self.bound.get(key).is_none_or(|b| b.animated || b.facts.transport.coverage[usize::from(b.live_texels)])
    }
    pub(crate) fn emission_guide(&self, p: &Instance) -> f32 {
        self.bound.get(instance_key(p)).map_or(1., |bound| bound.facts.emission_guide)
    }
    /// The program's capabilities, with opacity and transmission narrowed to
    /// what this instance's material words can produce. Solid scattering also
    /// narrows to the instance's thin-walled state; coverage picks the
    /// material's route. Other effects keep the program's value.
    pub(crate) fn capabilities(&self, p: &Instance) -> Result<vork_slang::ProgramCapabilities> {
        let key = instance_key(p);
        let &index = self.instances.get(key).context("surface program instance was not compiled")?;
        let mut capabilities = self.compiled[index].capabilities;
        if let Some(bound) = self.bound.get(key) {
            let bound = bound.facts.transport.capabilities;
            capabilities.scattering &= bound.scattering;
            capabilities.opacity &= bound.opacity;
            capabilities.transmission &= bound.transmission;
            if p.graph.is_some() { capabilities.subsurface &= bound.subsurface; }
            capabilities.spatial_subsurface &= bound.spatial_subsurface;
            capabilities.emission &= bound.emission;
            capabilities.constant_emission = bound.constant_emission;
            capabilities.no_front_emission |= bound.no_front_emission;
            capabilities.no_back_emission |= bound.no_back_emission;
            capabilities.anisotropy &= bound.anisotropy;
            capabilities.coat_anisotropy &= bound.coat_anisotropy;
            capabilities.film &= bound.film;
            capabilities.coat &= bound.coat;
            capabilities.fuzz &= bound.fuzz;
            capabilities.tint &= bound.tint;
        }
        Ok(capabilities)
    }
    /// Program id (1-based dispatch index) and an instance's input words; image
    /// inputs pack the scene material table word of their image.
    pub(crate) fn pack(
        &self,
        p: &Instance,
        image_words: &std::collections::BTreeMap<String, u64>,
        scene: &v2::Scene,
        base: &Path,
    ) -> Result<(u32, Vec<u32>)> {
        let &index = self.instances.get(instance_key(p)).context("surface program instance was not compiled")?;
        if let Some(graph) = &p.graph {
            return Ok((index as u32 + 1, graph_binding::pack(graph, image_words, scene)?));
        }
        let mut words = pack_inputs_with_buffers(&self.compiled[index].inputs, &p.inputs, scene, base, &p.buffers, |name, value| {
                if self.compiled[index].inputs.fields.iter().any(|f| f.name == name && f.ty == vork_slang::Type::Aov) {
                    anyhow::ensure!(value.get("resolve").is_none(), "input {name}: coverage resolve requires a compositor Image input");
                    let name=value.get("aov").and_then(serde_json::Value::as_str).with_context(|| format!("input {name}: Aov inputs take {{\"aov\": name}} naming a render.aovs entry, not {value}"))?;
                    return self.aovs.get(name).copied().with_context(|| format!("input {name}: {}", v2::diagnostics::unknown("render.aovs entry", name, self.aovs.keys().map(String::as_str))));
                }
                image_words
                    .get(name)
                    .map(|&word|word as u32)
                    .with_context(|| format!("input {name}: Image inputs take {{\"image\": name}}, not {value}"))
            })
            .with_context(|| format!("program {}", p.name))?;
        for field in &self.compiled[index].inputs.fields {
            if field.ty == vork_slang::Type::Image {
                let Some(&descriptor)=image_words.get(&field.name) else {continue;};
                words[field.offset]=u32::try_from(words.len())?;
                words.extend([descriptor as u32,(descriptor>>32) as u32]);
            }
        }
        Ok((index as u32 + 1, words))
    }
}
/// All stages of a material use the same numeric/grid input layout and relocation.
/// Each stage supplies the resource kinds it supports beyond named grids.
pub(crate) fn pack_inputs(
    layout: &vork_slang::InputLayout,
    values: &std::collections::BTreeMap<String, serde_json::Value>,
    scene: &v2::Scene,
    base: &Path,
    resource: impl FnMut(&str, &serde_json::Value) -> Result<u32>,
) -> Result<Vec<u32>> {
    pack_inputs_with_buffers(layout, values, scene, base, &Default::default(), resource)
}

fn pack_inputs_with_buffers(
    layout: &vork_slang::InputLayout, values: &std::collections::BTreeMap<String, serde_json::Value>,
    scene: &v2::Scene, base: &Path, buffers: &std::collections::BTreeMap<String, String>,
    mut resource: impl FnMut(&str, &serde_json::Value) -> Result<u32>,
) -> Result<Vec<u32>> {
    let mut grids = Vec::with_capacity(buffers.len() * 2);
    for name in buffers.values() {
        // Initial identity keeps otherwise identical shader records for different buffers distinct.
        let slot = scene.buffers.keys().position(|n| n == name).context("unknown material buffer")?;
        grids.extend([u32::try_from(slot)?, 0]);
    }
    let mut words = layout.pack(values, |name, value| {
        let field = layout.fields.iter().find(|f| f.name == name).context("program resource field")?;
        let expected = match field.ty {
            vork_slang::Type::FloatGrid => v2::BufferType::F32,
            vork_slang::Type::VectorGrid => v2::BufferType::Vec3,
            vork_slang::Type::Geometry => {
                let binding:v2::GeometryBinding=serde_json::from_value(value.clone())?;
                return crate::geometry_reference::handle(scene,&binding.geometry);
            }
            vork_slang::Type::Attribute(width,_) => {
                let binding: v2::AttributeBinding=serde_json::from_value(value.clone()).with_context(||format!("input {name}: Attribute inputs require {{attribute, channel?, factor?}}"))?;
                let names=crate::attributes::names(scene)?;
                let slot=names.iter().position(|n|n==&binding.attribute).context("attribute binding not installed")?;
                let channel=crate::attributes::channel(&binding,width)?;
                let factors=crate::attributes::factor(&binding,width)?;
                let offset=u32::try_from(layout.words+grids.len())?;
                grids.push(slot as u32 | channel<<8);
                grids.extend(factors.map(f32::to_bits));
                return Ok(offset);
            }
            _ => return resource(name, value),
        };
        let buffer_name = value.get("grid").and_then(serde_json::Value::as_str)
            .with_context(|| format!("input {name}: grid inputs take {{\"grid\": buffer-name}}, not {value}"))?;
        let buffer = scene.buffers.get(buffer_name).with_context(|| format!("unknown grid buffer {buffer_name}"))?;
        ensure!(buffer.element_type == expected, "grid input {name}: voxel type mismatch");
        if let Some(dims) = buffer.dims {
            let offset = u32::try_from(layout.words + grids.len())?;
            let published = crate::sparse_volume::published(scene, buffer_name);
            if published && buffer.data.is_none() && buffer.file.is_none()
                && !scene.generated_buffer_words.contains_key(buffer_name)
            {
                // The implicit zero cells give an empty sparse payload and a known zero range.
                grids.extend([0, 0f32.to_bits(), 0f32.to_bits()]);
                return Ok(offset);
            }
            let data = crate::buffers::AttributeData::decode_for_scene(scene, buffer_name, base)?;
            let (lo,hi) = data.words.iter().map(|&w| f32::from_bits(w)).fold((0f32,0f32), |(lo,hi),v| (lo.min(v),hi.max(v)));
            if published {
                // A sparse-published grid is read through the frame table's
                // sparse region; cells here would be dead bytes, once per
                // reading material. Until a sample points the descriptor at
                // its generation, it is a sparse descriptor with an empty
                // payload, which samples zero, followed by its range.
                grids.extend([0, lo.to_bits(), hi.to_bits()]);
            } else {
                // Dense descriptor: sentinel, dimensions, then cell-centred words.
                grids.extend([u32::MAX, dims[0], dims[1], dims[2], lo.to_bits(), hi.to_bits()]);
                grids.extend_from_slice(&data.words);
            }
            return Ok(offset);
        }
        let grid = crate::vdb::Grid::load_for_scene(scene, buffer_name, base)?;
        let offset = u32::try_from(layout.words + grids.len())?;
        // Sparse descriptor: payload length, the NanoVDB words, then the stored
        // range. Readers address the payload by its length; the range is for
        // the extinction certificate.
        grids.push(u32::try_from(grid.words.len())?);
        grids.extend_from_slice(&grid.words);
        grids.extend([grid.range.0.to_bits(),grid.range.1.to_bits()]);
        Ok(offset)
    })?;
    for field in &layout.fields {
        if matches!(field.ty, vork_slang::Type::FloatGrid | vork_slang::Type::VectorGrid) {
            ensure!(values.contains_key(&field.name), "grid input {} must name a buffer", field.name);
        }
    }
    words.extend(grids);
    Ok(words)
}

fn instance_key(p: &Instance) -> &str {
    p.key.get_or_init(|| serde_json::to_string(p).expect("program instance serializes"))
}

#[derive(Default)]
struct LaunchReplacements<'a> {
    materials: HashMap<String, v2::Material>,
    implicit: HashMap<String, String>,
    animated_subsurface: Option<HashSet<&'a str>>,
    next_name: usize,
}

impl<'a> LaunchReplacements<'a> {
    fn has_subsurface_track(&mut self, scene: &'a v2::Scene, material: &str) -> bool {
        self.animated_subsurface.get_or_insert_with(|| {
            scene.animation.iter().flat_map(|layer| layer.tracks.iter().flatten())
                .filter_map(|track| match track.path.as_slice() {
                    [root, material, inputs, field]
                        if root == "materials" && inputs == "inputs" && field == "subsurface_weight" => Some(material.as_str()),
                    _ => None,
                }).collect()
        }).contains(material)
    }

    fn add(&mut self, scene: &v2::Scene, material: v2::Material) -> String {
        loop {
            let name = format!("__vork_launch_{}", self.next_name);
            self.next_name += 1;
            if !scene.materials.contains_key(&name) {
                self.materials.insert(name.clone(), material);
                return name;
            }
        }
    }
}

/// Resolve surface/geometry combinations before compiling their GPU consumers.
/// Implicit bindings of one OpenPBR material share one subsurface-free material.
pub(crate) fn normalize_launch_bindings(r:&Renderer, scene:&mut v2::Scene, base:&Path, stages:&std::collections::BTreeMap<String,Stages>, clay_aovs: bool)->Result<()> {
    let mut replacements = LaunchReplacements::default();
    let mut nodes=scene.nodes.clone();
    let mut clay_materials = std::collections::BTreeSet::new();
    fn computed_placements(scene:&v2::Scene,nodes:&[v2::Node])->bool {
        nodes.iter().any(|node|crate::compute::places_instances(scene,node) || computed_placements(scene,&node.children))
    }
    // Fibre captures fit the whole scene, including ordinary computed blockers
    // on other nodes. A same-node test misses those cross-node dependencies.
    let computed=computed_placements(scene,&scene.nodes);
    let compiler=Compiler::discover();
    let abi=abi();
    // Keep complete proofs, including failures, until their original traversal
    // position. Compilation is parallel; policy, warnings and error precedence
    // remain serial. Slang admission bounds concurrent compiler memory.
    struct LaunchProof {
        inputs: vork_slang::InputLayout,
        capabilities: vork_slang::ProgramCapabilities,
        probe: std::sync::Arc<vork_slang::EffectProbe>,
        dropped_stages: Vec<String>,
        origin: PathBuf,
    }
    const SLANG_FRONTEND_WORKERS: usize = 16;
    struct LaunchShared {
        inputs: vork_slang::InputLayout,
        capabilities: vork_slang::ProgramCapabilities,
        probe: std::sync::Arc<vork_slang::EffectProbe>,
        dropped_stages: Vec<String>,
    }
    let names = launch_analysis_programs(scene, stages, computed);
    let resolved: Vec<Result<(String, PathBuf, String, vork_slang::InputIdentity)>> =
        parallel_map_with_limit(&names, SLANG_FRONTEND_WORKERS, |name| {
            Ok(name.source(scene, base).and_then(|(source, origin)| {
                let header = name.buffer_header(scene)?;
                let inputs = MaterialProgram::resolve(
                    &r.disk_cache,
                    &compiler.with_surface_bindings(&header),
                    &abi,
                    &source,
                    &origin,
                )?
                .inputs;
                session_inputs::record(&inputs)?;
                Ok((source, origin, header, inputs))
            }))
        })?;
    let mut unique_groups: Vec<(String, PathBuf, String, vork_slang::InputIdentity)> = Vec::new();
    let mut group_index: std::collections::HashMap<(Vec<u8>, String), usize> = HashMap::new();
    let mut mapping: Vec<Result<(usize, PathBuf)>> = Vec::with_capacity(resolved.len());
    for entry in resolved {
        match entry {
            Ok((source, origin, header, identity)) => {
                let key = (identity.identity.clone(), header.clone());
                let idx = if let Some(&existing) = group_index.get(&key) {
                    existing
                } else {
                    let idx = unique_groups.len();
                    unique_groups.push((source, origin.clone(), header, identity));
                    group_index.insert(key, idx);
                    idx
                };
                mapping.push(Ok((idx, origin)));
            }
            Err(error) => mapping.push(Err(error)),
        }
    }
    let shared: Vec<Result<LaunchShared>> =
        parallel_map_with_limit(&unique_groups, SLANG_FRONTEND_WORKERS, |(source, origin, header, identity)| {
            Ok((|| -> Result<LaunchShared> {
                let compiler = compiler.with_surface_bindings(header);
                let unit = MaterialProgram {
                    abi: &abi,
                    source,
                    origin,
                    inputs: identity.clone(),
                    reflection: None,
                };
                if scene.render.settings.object_grey {
                    // Opaque clay only needs a proof. Do not build an evaluator to obtain it.
                    let (inputs, _) = unit.reflection(&r.disk_cache, &compiler, None)?;
                    let effects = unit.cached(&r.disk_cache, &compiler, b"clay-surface-effects-v2",
                        |compiler, abi, source, origin, _| {
                            let abi = abi.with_aov_count(inputs.aov_count());
                            compiler.surface_effects(&abi, source, origin, false, &inputs).map(|(_, effects)| effects)
                        })?;
                    let probe = std::sync::Arc::new(vork_slang::EffectProbe::parse(&effects, false)?);
                    let capabilities = probe.capabilities(&[]);
                    return Ok(LaunchShared {
                        inputs,
                        capabilities,
                        probe,
                        dropped_stages: Vec::new(),
                    });
                }
                let program = unit.compile_shared(r, &compiler)?;
                let probe = program.effect_probe_shared()?;
                Ok(LaunchShared {
                    inputs: program.inputs.clone(),
                    capabilities: program.capabilities,
                    probe,
                    dropped_stages: program.dropped_stages.clone(),
                })
            })())
        })?;
    let mut analyses = std::collections::BTreeMap::new();
    for (name, entry) in names.into_iter().zip(mapping) {
        let proof = match entry {
            Ok((idx, origin)) => match &shared[idx] {
                Ok(group) => Ok(LaunchProof {
                    inputs: group.inputs.clone(),
                    capabilities: group.capabilities,
                    probe: std::sync::Arc::clone(&group.probe),
                    dropped_stages: group.dropped_stages.clone(),
                    origin,
                }),
                Err(error) => Err(anyhow::anyhow!("{error:#}")),
            },
            Err(error) => Err(error),
        };
        analyses.insert(name, proof);
    }
    let mut proof=std::collections::BTreeMap::new();
    fn visit<'a>(scene:&'a v2::Scene,nodes:&mut [v2::Node],parent:&str,parent_address:&str,
        analyses:&mut std::collections::BTreeMap<SurfaceSource<'a>,Result<LaunchProof>>,
        stages:&std::collections::BTreeMap<String,Stages>,proof:&mut std::collections::BTreeMap<String,vork_slang::ProgramCapabilities>,replacements: &mut LaunchReplacements<'a>,
        clay_materials: &mut std::collections::BTreeSet<String>, computed:bool,clay_aovs:bool)->Result<()> {
        for (index,node) in nodes.iter_mut().enumerate() {
            let mut approximated_hair = false;
            if let v2::NodeKind::Light {shape:v2::LightShape::Environment,material:Some(name),..}=&node.kind {
                if scene.materials[name].inputs.values().any(|v|matches!(v,v2::Input::Texture(binding) if scene.images[&binding.image].render.is_some())) {
                    crate::warnings::dropped("environment_render_image", serde_json::json!({"node":node,"material":scene.materials[name]}), format!("warning: node {:?}: ignored environment material {name} sampling a render image; using the light's colour",node.name));
                    if let v2::NodeKind::Light {material,..}=&mut node.kind {*material=None;}
                }
            }
            let (bindings,curves,implicit):(Vec<&mut String>,bool,bool)=match &mut node.kind {
                v2::NodeKind::Mesh {materials,geometry,..}=>(materials.iter_mut().collect(),matches!(scene.geometry[geometry].topology,v2::Topology::Curves),matches!(scene.geometry[geometry].topology,v2::Topology::Implicit)),
                v2::NodeKind::Asset {materials,nodes,..}=>(materials.values_mut().chain(nodes.values_mut().flat_map(|node| node.materials.values_mut())).collect(),false,false),
                _=>(Vec::new(),false,false),
            };
            for binding in bindings {
                // Bound media were refused by admission. Unused medium remaps
                // have no surface to approximate and keep their authored data.
                if stages.get(binding.as_str()).is_some_and(|stage|stage.medium) {continue;}
                let material=&scene.materials[binding.as_str()];
                let mut replacement=None;
                if material.implementation() == v2::MaterialImplementation::OpenPbr {
                    if implicit && (material.inputs.get("subsurface_weight").is_some_and(|value| {
                        !matches!(value, v2::Input::Number(weight) if *weight == 0.)
                    }) || replacements.has_subsurface_track(scene, binding)) {
                        crate::warnings::dropped(
                            "implicit_subsurface",
                            serde_json::json!({"node": node.name, "material": binding, "field": "subsurface_weight"}),
                            format!("warning: node {:?}, material {}: ignored subsurface scattering on implicit geometry", node.name, binding),
                        );
                        if let Some(name) = replacements.implicit.get(binding.as_str()) {
                            binding.clone_from(name);
                        } else {
                            let mut fallback = material.clone();
                            fallback.inputs.insert("subsurface_weight".into(), v2::Input::Number(0.));
                            let name = replacements.add(scene, fallback);
                            replacements.implicit.insert(std::mem::replace(binding, name.clone()), name);
                        }
                    }
                } else if scene.render.settings.object_grey || !curves || implicit || computed {
                    if scene.render.settings.object_grey {
                        clay_materials.insert(binding.clone());
                    }
                    let capability=if let Some(c)=proof.get(binding.as_str()) {*c} else {
                        let source = SurfaceSource::material(material);
                        let program = analyses.remove(&source)
                            .expect("launch analysis collected every requested surface")?;
                        emit_dropped_stage_names(&program.dropped_stages, &program.origin);
                        let dynamic=scene.animation.iter().flat_map(|l|l.tracks.iter().flatten()).filter_map(|t|match t.path.as_slice(){[root,name,inputs,field] if root=="materials" && name.as_str()==binding.as_str() && inputs=="inputs"=>Some(field.clone()),_=>None}).collect();
                        let values=input_values(material)?;
                        let words=program.inputs.effect_words(&values,&dynamic)?;
                        // Unbound `program.capabilities` is a sound upper bound over all
                        // bindings; only run per-material abstract interpretation when
                        // a capability that affects launch normalization could be active.
                        let needs_bound_probe = (scene.render.settings.object_grey
                            && (program.capabilities.opacity || program.capabilities.hair))
                            || (!curves && program.capabilities.hair)
                            || (implicit && program.capabilities.subsurface);
                        let c = if needs_bound_probe {
                            // Graph operands live in the record stream, outside
                            // the shared evaluator's reflected input layout.
                            let c = if let Some(graph) = &material.graph {
                                let graph = graph.lower(&format!("materials.{binding}.graph"), &scene.images)
                                    .map_err(anyhow::Error::msg)?;
                                ProgramFacts::from_graph(&graph, program.capabilities).transport.capabilities
                            } else {
                                program.probe.capabilities(&words)
                            };
                            proof.insert(binding.clone(), c);
                            c
                        } else {
                            program.capabilities
                        };
                        analyses.insert(source, Ok(program));
                        c
                    };
                    if scene.render.settings.object_grey && !capability.opacity
                        && (!stages[binding.as_str()].displacement || capability.hair) {
                        if capability.physical_hair {
                            approximated_hair = true;
                        }
                        // Keep a reachable AOV evaluator on geometry that supports
                        // its surface. The clay shader still selects only closure opacity.
                        let keep_aov = clay_aovs && stages[binding.as_str()].aov
                            && (!capability.hair || curves);
                        if !keep_aov {
                            let mut clay = material.clone();
                            clay.program = "std/openpbr".into();
                            clay.inputs.clear();
                            clay.graph = None;
                            replacement = Some(clay);
                        }
                    } else if (capability.hair && !curves) || (implicit && capability.subsurface) {
                        let effect = if capability.hair { "Hair" } else { "custom subsurface" };
                        let requested = if implicit {
                            serde_json::json!({"node": node.name, "material": binding, "program": material.program,
                                "field": if capability.hair { "surface" } else { "subsurface_weight" }})
                        } else {
                            serde_json::json!({"node": node.name, "material": binding, "inputs": material.inputs,
                                "program": material.program, "tracks": scene.animation.iter().flat_map(|layer| layer.tracks.iter().flatten())
                                    .filter(|track| matches!(track.path.as_slice(), [root, target, ..]
                                        if root == "materials" && target.as_str() == binding.as_str())).collect::<Vec<_>>()})
                        };
                        crate::warnings::dropped("surface_geometry", requested,
                            format!("warning: node {:?}, material {}: ignored unsupported {effect} surface on this geometry; using default OpenPBR surface", node.name, binding));
                        replacement=Some(serde_json::from_value(serde_json::json!({}))?);
                    }
                }
                if let Some(m)=replacement {
                    *binding = replacements.add(scene, m);
                }
            }
            if approximated_hair || !node.children.is_empty() {
                let address = crate::raster_admission::node_address(parent_address, index);
                if approximated_hair {
                    let placement = crate::raster_admission::Placement::new(parent, address.clone(), node, &scene.origins);
                    crate::raster_admission::warn_node("physical hair", &placement, "drawn as lit curves");
                }
                if !node.children.is_empty() {
                    let path = crate::raster_admission::node_path(parent, node);
                    visit(scene,&mut node.children,&path,&address,analyses,stages,proof,replacements,clay_materials,computed,clay_aovs)?;
                }
            }
        }
        Ok(())
    }
    visit(scene,&mut nodes,"","",&mut analyses,stages,&mut proof,&mut replacements,&mut clay_materials,computed,clay_aovs)?;
    if !clay_materials.is_empty() {
        let names = clay_materials.iter().map(|name| format!("{name:?}")).collect::<Vec<_>>().join(", ");
        crate::warnings::dropped_once(
            "clay_custom_materials",
            serde_json::json!({"shading": "clay", "materials": clay_materials}),
            format!("Clay shading replaced the appearance of custom materials {names}. Set `shading: material` in the profile to keep them."),
        );
    }
    let LaunchReplacements { materials, implicit, .. } = replacements;
    let scene = scene.fields_mut();
    scene.nodes = nodes;
    if !implicit.is_empty() {
        for tracks in scene.animation.iter_mut().filter_map(|layer| layer.tracks.as_mut()) {
            let copies: Vec<_> = tracks.iter().filter_map(|track| {
                let [root, original, inputs, field] = track.path.as_slice() else { return None };
                if root != "materials" || inputs != "inputs" || field == "subsurface_weight" {
                    return None;
                }
                let name = implicit.get(original)?;
                let mut copy = track.clone();
                copy.path[1].clone_from(name);
                Some(copy)
            }).collect();
            tracks.extend(copies);
        }
    }
    scene.materials.extend(materials);
    Ok(())
}

/// Only request proofs that launch normalization will consume. In particular,
/// unused programs, media and supported static curve surfaces stay untouched.
fn launch_analysis_programs<'a>(scene: &'a v2::Scene, stages: &std::collections::BTreeMap<String, Stages>, computed: bool) -> Vec<SurfaceSource<'a>> {
    fn visit<'a>(scene: &'a v2::Scene, nodes: &[v2::Node], stages: &std::collections::BTreeMap<String, Stages>, computed: bool,
        names: &mut std::collections::BTreeSet<SurfaceSource<'a>>) {
        for node in nodes {
            let bindings: Vec<&String> = match &node.kind {
                v2::NodeKind::Mesh { materials, geometry, .. }
                    if scene.render.settings.object_grey || !matches!(scene.geometry[geometry].topology, v2::Topology::Curves) || computed => materials.iter().collect(),
                v2::NodeKind::Asset { materials, nodes, .. } => v2::AssetNodeOverrides::material_names(materials, nodes).collect(),
                _ => Vec::new(),
            };
            for binding in bindings {
                let material = &scene.materials[binding];
                if material.implementation() != v2::MaterialImplementation::OpenPbr && !stages.get(binding).is_some_and(|s| s.medium) {
                    names.insert(SurfaceSource::material(material));
                }
            }
            visit(scene, &node.children, stages, computed, names);
        }
    }
    let mut names = std::collections::BTreeSet::new();
    visit(scene, &scene.nodes, stages, computed, &mut names);
    names.into_iter().collect()
}

/// Independently routed stages of materials actually bound to meshes/assets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Stages {
    pub surface: bool,
    pub medium: bool,
    pub displacement: bool,
    pub aov: bool,
}
impl Stages {
    fn from_declarations(names: &BTreeSet<String>) -> Self {
        Self {
            surface: names.contains("surface"),
            medium: names.contains("medium"),
            displacement: names.contains("displace"),
            aov: names.contains("aov"),
        }
    }
    /// Displacement only runs when attached to an installed surface stage.
    pub(crate) fn displaces(self) -> bool {
        self.surface && self.displacement
    }
}

pub(crate) fn mesh_stages(r: &Renderer, scene: &v2::Scene, base: &Path) -> Result<std::collections::BTreeMap<String, Stages>> {
    discover_mesh_stages(&r.disk_cache, scene, base, Some(&r.device))
}

/// Materials that may shade a mesh surface before program stage discovery.
/// Materials bound solely to non-surface roles (compute/simulation, camera,
/// environment/world medium, compositor/view, or 2D canvas paint) are excluded
/// unless also referenced on a mesh or asset. Unreferenced materials stay
/// included so minimal scenes without mesh nodes remain conservative.
pub(crate) fn candidate_surface_materials(scene: &v2::Scene) -> impl Iterator<Item = (&String, &v2::Material)> {
    let non_surface = non_surface_material_names(scene);
    let mut mesh_materials = None;
    scene.materials.iter().filter(move |(name, material)| {
        let excluded = scene.programs.get(&material.program).is_some_and(v2::Program::is_compute)
            || non_surface.contains(name.as_str());
        !excluded || mesh_materials.get_or_insert_with(|| mesh_material_names(scene)).contains(name.as_str())
    })
}

fn non_surface_material_names(scene: &v2::Scene) -> std::collections::BTreeSet<&str> {
    fn collect_paint<'a>(paint: &'a v2::Paint, names: &mut std::collections::BTreeSet<&'a str>) {
        if let v2::Paint::Material(material) = paint {
            names.insert(material.material.as_str());
        }
    }
    fn collect_composition<'a>(comp: &'a v2::Composition, names: &mut std::collections::BTreeSet<&'a str>) {
        if let Some(v2::NameOr::Name(name)) = &comp.view {
            names.insert(name.as_str());
        }
        names.extend(comp.compositor.iter().map(|entry| entry.material().as_str()));
    }
    fn visit<'a>(nodes: &'a [v2::Node], names: &mut std::collections::BTreeSet<&'a str>) {
        for node in nodes {
            if let Some(comp) = &node.composition {
                collect_composition(comp, names);
            }
            match &node.kind {
                v2::NodeKind::Camera { material, .. } => {
                    names.extend(material.as_deref());
                }
                v2::NodeKind::Light { material, medium, .. } => {
                    names.extend(material.as_deref());
                    names.extend(medium.as_deref());
                }
                v2::NodeKind::Path { fill, stroke, .. } => {
                    collect_paint(fill, names);
                    collect_paint(stroke, names);
                }
                v2::NodeKind::Text { fill, stroke, content, .. } => {
                    collect_paint(fill, names);
                    collect_paint(stroke, names);
                    if let v2::Content::Runs(runs) = content {
                        for run in runs {
                            if let Some(paint) = &run.fill { collect_paint(paint, names); }
                            if let Some(paint) = &run.stroke { collect_paint(paint, names); }
                        }
                    }
                }
                _ => {}
            }
            visit(&node.children, names);
        }
    }
    let mut names = std::collections::BTreeSet::new();
    if let Some(comp) = &scene.composition {
        collect_composition(comp, &mut names);
    }
    names.extend(scene.render.compositor.iter().map(|entry| entry.material().as_str()));
    for image in scene.images.values() {
        if let Some(comp) = &image.composition {
            names.extend(comp.compositor.iter().map(|entry| entry.material().as_str()));
        }
    }
    visit(&scene.nodes, &mut names);
    names
}

pub(crate) fn mesh_material_names(scene: &v2::Scene) -> std::collections::BTreeSet<String> {
    fn visit(nodes: &[v2::Node], names: &mut std::collections::BTreeSet<String>) {
        for node in nodes {
            match &node.kind {
                v2::NodeKind::Mesh { materials, .. } => names.extend(materials.iter().cloned()),
                v2::NodeKind::Asset { materials, nodes, .. } => names.extend(v2::AssetNodeOverrides::material_names(materials, nodes).cloned()),
                _ => {}
            }
            visit(&node.children, names);
        }
    }
    let mut names = std::collections::BTreeSet::new();
    visit(&scene.nodes, &mut names);
    names
}

/// A negative source test, not stage discovery: only the compiler supplies stage
/// facts. Without the name, preprocessing or external modules, a medium entry
/// cannot exist. Keep comments/strings intact: false positives cost a probe but
/// can never admit fog. The generated ABI and registered library-only modules
/// are written into every compiler workspace and export no material stages.
fn may_declare_medium(source: &str) -> bool {
    if ["medium", "#", "\\", "include", "implementing", "__"].iter().any(|text| source.contains(text)) {
        return true;
    }
    source.match_indices("import").any(|(offset, word)| {
        let Some((module, _)) = source[offset + word.len()..].split_once(';') else { return true; };
        let module = module.trim();
        module != "vork" && !vork_slang::library_modules()
            .any(|known| !known.material && module == known.name.replace('/', "."))
    })
}

#[cfg(test)]
mod fog_admission_tests {
    use super::*;

    #[test]
    fn graph_surface_needs_no_fog_probe() -> Result<()> {
        let scene = crate::test_scene(serde_json::json!({
            "version": 2,
            "materials": {"paint": {"graph": {
                "nodes": {"grain":{"op":"noise3d"}},
                "surface":{"op":"open_pbr_surface","specular_roughness":{"node":"grain"}}
            }}},
            "nodes": [{"type":"camera"}, {"type":"mesh","geometry":{"std":"sphere"},"materials":["paint"]}]
        }), Path::new("."))?;
        assert!(mesh_material_names(&scene).contains("paint"));
        assert!(!needs_fog_admission(&scene, Path::new("."))?);
        let stages = source_mesh_stages(&disk_cache::Store::host(), &scene, Path::new("."))?;
        assert!(stages["paint"].surface);
        assert!(!stages["paint"].medium);
        Ok(())
    }

    #[test]
    fn negative_source_test_keeps_module_loading_and_preprocessing_uncertain() {
        for source in ["", "import vork;", "import \n vork ; import std.texture;",
            "Closure surface() {} // colour edit"] {
            assert!(!may_declare_medium(source), "{source}");
        }
        for source in ["MediumCoefficients medium() {}", "// medium", "#define entry surface",
            "import fog;", "import std.hair;", "import vork_extra;", "import vork.extra;",
            "import /* comment */ vork;", "import \"fog.slang\";", "__include \"fog.slang\";",
            "implementing fog;", "im\\\nport fog;", "#include \"fog.slang\""] {
            assert!(may_declare_medium(source), "{source}");
        }
    }

    #[test]
    fn surface_library_imports_cannot_supply_medium() -> Result<()> {
        // Exercise surface helpers and their transitive exports with Slang.
        // Compute-library include fragments require their generator's constants
        // and are not standalone imports for this mesh-program ABI.
        let compiler = Compiler::discover();
        let root = std::env::temp_dir().join(format!("vork-library-admission-{}", std::process::id()));
        std::fs::create_dir_all(root.join("std"))?;
        // Authored files must not shadow the compiler-owned imports trusted by
        // the negative test, even when they declare a medium entry.
        let shadow = "import vork; struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) { return MediumCoefficients(); }";
        std::fs::write(root.join("vork.slang"), shadow)?;
        std::fs::write(root.join("std/texture.slang"), shadow)?;
        for module in ["vork", "std.texture", "blender.nodes", "blender.volume"] {
            let (stages, _) = compiler.stages(&abi(), &format!("import {module};"), &root.join("surface.slang"))?;
            assert!(!stages.contains("medium"), "library-only module {module} exports medium");
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}

// Graph nodes supply data to a fixed surface entry. They cannot declare
// medium, displacement or AOV stages, even when the evaluator uses macros.
fn mesh_stage_source(material: &v2::Material) -> Option<&str> {
    match material.implementation() {
        v2::MaterialImplementation::Source(program) if material.graph.is_none() => Some(program),
        _ => None,
    }
}

/// Fog's pre-device refusal needs AST facts only when a bound source can supply
/// a medium, or an environment explicitly binds one. Ordinary surface editing
/// must not prepare compiler inputs or open/trim the disk store during parsing.
pub(crate) fn needs_fog_admission(scene: &v2::Scene, base: &Path) -> Result<bool> {
    let names = mesh_material_names(scene);
    let programs: std::collections::BTreeSet<_> = names.iter()
        .filter_map(|name| mesh_stage_source(&scene.materials[name])).collect();
    if programs.is_empty() { return Ok(false); }
    fn world_medium(nodes: &[v2::Node]) -> bool {
        nodes.iter().any(|node| matches!(&node.kind,
            v2::NodeKind::Light { shape: v2::LightShape::Environment, medium: Some(_), .. })
            || world_medium(&node.children))
    }
    if world_medium(&scene.nodes) { return Ok(true); }
    for program in programs {
        let (source, _) = material_source(scene, base, program)?;
        if may_declare_medium(&source) { return Ok(true); }
    }
    Ok(false)
}

/// AST stage facts are host work and share installation's portable cache.
pub(crate) fn source_mesh_stages(store: &disk_cache::Store, scene: &v2::Scene, base: &Path) -> Result<std::collections::BTreeMap<String, Stages>> {
    discover_mesh_stages(store, scene, base, None)
}

fn discover_mesh_stages(store: &disk_cache::Store, scene: &v2::Scene, base: &Path, device: Option<&wgpu::Device>) -> Result<std::collections::BTreeMap<String, Stages>> {
    let names = mesh_material_names(scene);
    let builtin=Stages {surface:true,..Default::default()};
    let programs: Vec<_> = names.iter().filter(|name| mesh_stage_source(&scene.materials[*name]).is_some()).collect();
    let stages=if programs.is_empty() {std::collections::BTreeMap::new()} else {
        let compiler=Compiler::discover();
        let abi=abi();
        // Stage discovery shares the same source/import identity as reflection.
        // Deduplicate before launching workers so aliases cannot race cache misses.
        let mut groups=std::collections::BTreeMap::<(String,PathBuf,String),Vec<String>>::new();
        for name in programs {
            let binding = SurfaceSource::material(&scene.materials[name]);
            let (source,origin) = binding.source(scene,base)?;
            let header = binding.buffer_header(scene)?;
            groups.entry((source,origin.to_path_buf(),header)).or_default().push(name.to_owned());
        }
        let programs:Vec<_>=groups.into_iter().collect();
        // Inline aliases have distinct diagnostic filenames. Resolve each origin,
        // then compile once for origins with the same executable and import closure.
        let units = parallel_map_with_limit(&programs.iter().collect::<Vec<_>>(), 16, |&((source, origin, header), names)| {
            let timing = device.map(|device| (device, scene.materials[&names[0]].program.as_str()));
            MaterialProgram::resolve_timed(store, &compiler.with_surface_bindings(header), &abi, source, origin, timing).map_err(|error| {
                if error.is::<vork_slang::MissingDependency>() {
                    error.context(format!("program {} on materials {}", scene.materials[&names[0]].program, names.join(", ")))
                } else { error }
            })
        })?;
        let indices = semantic_indices(units.iter().map(|unit| unit.inputs.identity.as_slice()));
        let mut unique: Vec<(MaterialProgram<'_>, Vec<String>, String)> = Vec::new();
        for ((((_,_,header), names), unit), index) in programs.iter().zip(units).zip(indices) {
            if index == unique.len() {
                unique.push((unit, names.clone(), header.clone()));
            } else {
                unique[index].1.extend(names.iter().cloned());
                unique[index].0.inputs.merge_alias(unit.inputs)?;
                if unique[index].0.reflection.is_none() {
                    unique[index].0.reflection = unit.reflection;
                }
            }
        }
        let probe = |(unit, names, header): &(MaterialProgram<'_>, Vec<String>, String)| -> Result<Vec<(String, Stages)>> {
            let compiler = compiler.with_surface_bindings(header);
            let timing = device.map(|device| (device, scene.materials[&names[0]].program.as_str()));
            let (stages, _) = unit.mesh_declarations(store, &compiler, timing)?;
            ensure!(stages.surface || stages.medium, "program {}: mesh program must export surface or medium; lit() and displace() supplement surface(), they do not replace it; see vork help programs --all",scene.materials[&names[0]].program);
            Ok(names.iter().map(|name|(name.clone(),stages)).collect())
        };
        parallel_map_with_limit(&unique, 16, probe)?.into_iter().flatten().collect::<std::collections::BTreeMap<_,_>>()
    };
    let animated = crate::materials::animated_inputs(scene)?;
    Ok(names.into_iter().map(|name| {
        let material = &scene.materials[&name];
        let stage = match scene.materials[&name].implementation() {
            v2::MaterialImplementation::OpenPbr => Stages {
                medium: scene.render.settings.integrator.is_path()
                    && openpbr_interior(material, animated.get(&name)),
                ..builtin
            },
            v2::MaterialImplementation::Source(_) if material.graph.is_some() => builtin,
            v2::MaterialImplementation::Source(_) => stages[&name],
        };
        (name,stage)
    }).collect())
}

pub(crate) fn openpbr_interior(material: &v2::Material, varying: Option<&std::collections::BTreeSet<String>>) -> bool {
    let active = |input: &str| {
        varying.is_some_and(|fields| fields.contains(input))
            || material.inputs.get(input).is_some_and(|value| match value {
                v2::Input::Number(x) => *x > 0.,
                v2::Input::Vector(v) => v.iter().any(|x| *x > 0.),
                _ => true,
            })
    };
    active("transmission_scatter") && active("transmission_depth")
        && active("transmission_weight")
        && !matches!(material.inputs.get("geometry_thin_walled"), Some(v2::Input::Bool(true)))
}

/// Report compiler work only when the cache calls its build closure.
fn mesh_stage_compile<T>(timing: Option<(&wgpu::Device, &str)>, compile: impl FnOnce() -> T) -> T {
    let start = std::time::Instant::now();
    let result = compile();
    if let Some((device, name)) = timing {
        crate::timing::creation(device, &format!("mesh stages {name}"), "Slang", start.elapsed().as_secs_f64() * 1000., 0.);
    }
    result
}

/// Whether any authored material is a program instance. Used only to avoid
/// speculatively compiling the built-in registry before install filters roots.
pub(crate) fn has_programs(scene: &crate::Scene) -> bool {
    scene.materials.values().any(|m| {
        matches!(m.implementation(), v2::MaterialImplementation::Source(_))
            || m.inputs
                .values()
                .any(|v| v.attribute_binding().is_some())
    })
}

fn fixed_triangle_materials<'a>(
    nodes: &'a [v2::Node],
    colliders: &HashSet<String>,
) -> Vec<(&'a str, &'a str)> {
    let mut bindings = Vec::new();
    if colliders.is_empty() { return bindings; }
    let mut nodes: Vec<_> = nodes.iter().collect();
    while let Some(node) = nodes.pop() {
        nodes.extend(&node.children);
        if colliders.contains(node.name.as_str()) {
            if let v2::NodeKind::Mesh { materials, .. } = &node.kind {
                bindings.extend(materials.iter().map(|name| (node.name.as_str(), name.as_str())));
            }
        }
    }
    bindings
}

fn collider_displacement_error(node: &str, name: &str) -> anyhow::Error {
    anyhow::anyhow!("triangle_mesh collider {node} must be fixed; material {name:?} can displace geometry; bind a static triangle proxy")
}

/// Host-side scene admission, using the same compiled capability as install.
pub(crate) fn validate_fixed_triangle_materials(scene: &v2::Scene, base: &Path) -> Result<()> {
    let colliders = solvers::fixed_nodes(scene);
    if colliders.is_empty() { return Ok(()); }
    let bindings = fixed_triangle_materials(&scene.nodes, &colliders);
    let sources = bindings.into_iter().filter(|&(_, name)| scene.materials.get(name)
        .and_then(mesh_stage_source).is_some());
    let mut sources = sources.peekable();
    if sources.peek().is_none() { return Ok(()); }
    scene.validate_content(false)?;
    let store = disk_cache::Store::host();
    let abi = abi();
    let compiler = Compiler::discover();
    let mut checked = HashSet::new();
    for (node, name) in sources {
        if !checked.insert(name) { continue; }
        let material = &scene.materials[name];
        let binding = SurfaceSource::material(material);
        let (source, origin) = binding.source(scene, base)?;
        let compiler = binding.compiler(scene, &compiler)?;
        let displaces = (|| -> Result<bool> {
            let unit = MaterialProgram::resolve(&store, &compiler, &abi, &source, &origin)?;
            let (stages, reflection) = unit.mesh_declarations(&store, &compiler, None)?;
            if !stages.displaces() { return Ok(false); }
            Ok(unit.compile_reflected(&store, None, &compiler, reflection?)?.capabilities.displacement)
        })().with_context(|| format!("material {name}: program {}", material.program))?;
        if displaces {
            return Err(collider_displacement_error(node, name));
        }
    }
    Ok(())
}

/// Compile every distinct program among `materials` (material name and its
/// program instance); None when there are none.
pub(crate) fn install<'a>(
    r: &Renderer,
    scene: &v2::Scene,
    materials: impl Iterator<Item = (&'a str, &'a Instance)>,
    base: &Path,
    needs_aovs: bool,
) -> Result<Option<Programs>> {
    let abi = abi();
    let named: Vec<_> = materials.collect();
    let mut materials: Vec<_> = named.iter().map(|(_, p)| *p).collect();
    materials.sort_by(|a, b| a.name.cmp(&b.name));
    let mut sources = Vec::<(String, PathBuf, String)>::new();
    let mut ids = HashMap::new();
    for p in &materials {
        let key = instance_key(p);
        if ids.contains_key(key) {
            continue;
        }
        let mut binding = SurfaceSource::new(&p.name, p.inputs.iter().filter_map(|(name, value)|
            value.get("attribute").is_some().then_some(name.as_str())));
        binding.buffers = p.buffers.iter().map(|(k,v)| (k.as_str(),v.as_str())).collect();
        let (source, origin) = if p.graph.is_none() && !scene.programs.contains_key(&p.name) && vork_slang::module_source(&p.name).is_none() {
            (p.source.clone().context("imported program source")?, base.join("imported.slang"))
        } else {
            binding.source(scene, base)?
        };
        let header = binding.buffer_header(scene)?;
        let index = match sources
            .iter()
            .position(|(s, o, h)| *s == source && o.parent() == origin.parent() && *h == header)
        {
            Some(i) => i,
            None => {
                sources.push((source, origin, header));
                sources.len() - 1
            }
        };
        ids.insert(key.to_owned(), index);
    }
    let colliders = solvers::fixed_nodes(scene);
    if sources.is_empty() && crate::attributes::names(scene)?.is_empty() {
        return Ok(None);
    }
    let compiler = Compiler::discover();
    let compiled: Vec<std::sync::Arc<Program>> = parallel_map_with_limit(&sources, 16, |(source, origin, header)| {
        compile_shared(r, &compiler.with_surface_bindings(header), &abi, source, origin).map_err(|error| {
            if error.downcast_ref::<vork_slang::CompilerUnavailable>().is_some() { return error; }
            let users = named.iter().filter(|(_, p)| p.source.as_ref() == Some(source) || p.file.as_ref().is_some_and(|file| base.join(file) == *origin))
                .map(|(name, p)| format!("material {name}, program {}", p.name)).collect::<Vec<_>>();
            scene.authored_error(error.context(users.join("; ")))
        })
    })?;
    // Raw grouping above only avoids duplicate work. Program routing must use
    // compiler identity too: commenting one of two identical aliases must not
    // create another program bin or grow the scene dispatcher.
    let receipts = compiled.iter().map(|program| program.install_identity.as_ref().context("material input identity"))
        .collect::<Result<Vec<_>>>()?;
    // Aliases can reach the same executable through different resolver paths.
    // Check their observations while both receipts are still available.
    vork_slang::InputIdentity::verify_all(receipts.iter().copied())?;
    let remap = semantic_indices(receipts.into_iter().map(|receipt| receipt.identity.as_slice()));
    let mut unique=Vec::<std::sync::Arc<Program>>::new();
    let mut unique_sources=Vec::new();
    for (index,(program,source)) in compiled.into_iter().zip(sources).enumerate() {
        if remap[index] == unique.len() {
            unique.push(program);
            unique_sources.push(source);
        } else {
            let alias_identity = program.install_identity.as_ref().context("alias input identity")?.clone();
            let representative = std::sync::Arc::make_mut(&mut unique[remap[index]])
                .install_identity.as_mut().context("material input identity")?;
            representative.merge_alias(alias_identity)?;
        }
    }
    for index in ids.values_mut() {*index=remap[*index];}
    // Secondary-hit dispatch emits each dense slot as a literal. Assign the
    // slots from compiler identities so a fresh process emits the same shader.
    let mut ordered: Vec<_> = unique.into_iter().zip(unique_sources).enumerate().collect();
    ordered.sort_unstable_by(|(_, (a, _)), (_, (b, _))| {
        a.install_identity.as_ref().unwrap().identity.cmp(&b.install_identity.as_ref().unwrap().identity)
    });
    let mut slots = vec![0; ordered.len()];
    for (slot, (old, _)) in ordered.iter().enumerate() {
        slots[*old] = slot;
    }
    for index in ids.values_mut() { *index = slots[*index]; }
    let (mut compiled, sources): (Vec<_>, Vec<_>) = ordered.into_iter().map(|(_, pair)| pair).unzip();
    for (program,(_,origin,_)) in compiled.iter().zip(&sources) {
        if !program.warnings.trim().is_empty() {crate::warnings::diagnostic(&format!("{}: {}",origin.display(),program.warnings.trim()));}
    }
    let mut dynamic_inputs = HashMap::<String, std::collections::BTreeSet<String>>::new();
    for track in scene.animation.iter().flat_map(|layer| layer.tracks.iter().flatten()) {
        if let [root, name, inputs, field] = track.path.as_slice() {
            if root == "materials" && inputs == "inputs" {
                if let Some(p) = instance(scene, name)? {
                    dynamic_inputs.entry(instance_key(&p).to_owned()).or_default().insert(field.clone());
                }
            }
        }
    }
    // Prove effects and temporal coverage from each instance, independently of
    // opacity semantics. Fully opaque results need no coverage integration.
    let mut probed = std::collections::BTreeMap::<String, (&str, &Instance)>::new();
    for &(name, p) in &named {
        let c = compiled[ids[instance_key(p)]].capabilities;
        let response=c.anisotropy || c.film || c.coat || c.fuzz || c.tint;
        if scene.render.settings.object_grey || response || c.emission || c.hair || c.transmission || c.subsurface || c.spatial_subsurface || c.opacity {
            probed.entry(instance_key(p).to_owned()).or_insert((name,p));
        }
    }
    // Parse once per used program. Each distinct binding can prove its facts
    // independently, including when all the bindings share the same probe.
    let bindings: Vec<_> = probed.into_iter().collect();
    let program_ids: std::collections::BTreeSet<_> = bindings.iter().map(|(key, _)| ids[key]).collect();
    let program_ids: Vec<_> = program_ids.into_iter().collect();
    let probes: HashMap<_, _> = parallel_map(&program_ids, |&index| {
        Ok((index, compiled[index].effect_probe_shared()?))
    })?.into_iter().collect();
    let mut bound: HashMap<_, _> = parallel_map(&bindings, |(instance, (name, p))| {
        let index = ids[instance];
        let program = &compiled[index];
        let dynamic = dynamic_inputs.get(instance).cloned().unwrap_or_default();
        let words = program.inputs.effect_words(&p.inputs, &dynamic)
            .with_context(|| format!("materials.{name}.inputs: program {}: closure effects", p.name))?;
        let live_texels = p.images.iter().any(|i| i.source.changes_between_frames());
        let facts = match &p.graph {
            Some(graph) => ProgramFacts::from_graph(graph, program.capabilities),
            None => ProgramFacts::from_probe(&probes[&index], &words, &p.unit_alpha_words(&program.inputs)),
        };
        let capabilities = facts.transport.capabilities;
        // AOV-specific image dependencies are not proven by the surface probe.
        let prune_clay_images = p.graph.is_none() && scene.render.settings.object_grey && !capabilities.hair
            && !(needs_aovs && program.aov.is_some());
        let clay_images = prune_clay_images.then(|| {
            program.inputs.fields.iter().filter(|field| field.ty == vork_slang::Type::Image
                && (program.displacement_images.contains(&field.name)
                    || (capabilities.opacity && probes[&index].coverage_reads_word(field.offset as u32))))
                .map(|field| field.name.clone()).collect()
        });
        Ok((instance.clone(), BoundProgram { facts, animated: !dynamic.is_empty(), live_texels, clay_images }))
    })?.into_iter().collect();
    if scene.render.settings.approximate_path_looks && !scene.render.settings.integrator.is_path() {
        for program in bound.values_mut() {
            program.facts.transport.capabilities.physical_hair = false;
        }
    }
    let physical_hair = bound.values().any(|c| c.facts.transport.capabilities.physical_hair);
    // Check the actual installed columns and compiled facts before binding
    // validation can drop displacement.
    if !colliders.is_empty() && compiled.iter().any(|p| p.capabilities.displacement) {
        let displacing: BTreeSet<_> = named.iter()
            .filter(|(_, p)| compiled[ids[instance_key(p)]].capabilities.displacement)
            .map(|(name, _)| *name)
            .collect();
        for (node, name) in fixed_triangle_materials(&scene.nodes, &colliders) {
            if displacing.contains(name) {
                return Err(collider_displacement_error(node, name));
            }
        }
    }
    validate_bound_geometry(scene, &ids, &mut compiled)?;
    let abi = abi.with_aov_count(scene.render.aovs.len());
    let programs = Programs {
        native: if compiled.is_empty() {
            None
        } else {
            Some(std::sync::Arc::new({
                let base_modules = abi.native_modules();
                let mut all = native_subset_with_base(&abi, Some(&base_modules), compiled.iter().map(std::sync::Arc::as_ref), physical_hair, |_, _| true)?;
                all.receivers = Some(Box::new(native_subset_with_base(&abi, Some(&base_modules), compiled.iter().map(std::sync::Arc::as_ref), physical_hair, |_, p| p.capabilities.opacity || p.capabilities.hair)?));
                let pairs: Vec<_> = compiled.iter().zip(&sources).collect();
                all.camera = parallel_map(&pairs, |&(p, (_, origin, _))| {
                    let mut one = native_subset_with_base(&abi, Some(&base_modules), std::iter::once(p.as_ref()), physical_hair, |_, _| true)?;
                    one.name = origin.display().to_string();
                    // Primary evaluation is dispatched by bin, so program ids never
                    // enter its source or cache key. Secondary hits use the full table.
                    one.code = one.code.replace("record.tag.x", "1u")
                        .replace("material_records[material_record(v.object)].tag.x", "1u");
                    one.primary_modules();
                    Ok(one)
                })?;
                all
            }))
        },
        compiled,
        bound,
        physical_hair,
        aovs: scene.render.aovs.iter().enumerate().map(|(i,a)|(a.name.clone(),i as u32)).collect(),
        instances: ids,
    };
    if std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some() {
        let variants = programs.callable_slots();
        for instance in materials {
            let index = programs.instances[instance_key(instance)];
            vork_slang::progress::line(format!("path material slots {:?} surface={} variants={:?}",
                instance.name, index + 1, variants[index].map(|slot| slot.checked_add(1))));
        }
    }
    Ok(Some(programs))
}

/// One cached compile. The key includes compiler tokens and resolved imports;
/// proof subprocesses verify their captured imports before publication.
#[cfg(test)]
pub(crate) fn compile(
    r: &Renderer,
    compiler: &Compiler,
    abi: &Abi,
    source: &str,
    origin: &Path,
) -> Result<Program> {
    let program = MaterialProgram::resolve(&r.disk_cache, compiler, abi, source, origin)?.compile(r, compiler)?;
    emit_dropped_stages(&program, origin);
    Ok(program)
}

/// Shared cached compile, reusing in-memory programs within an installation.
pub(crate) fn compile_shared(
    r: &Renderer,
    compiler: &Compiler,
    abi: &Abi,
    source: &str,
    origin: &Path,
) -> Result<std::sync::Arc<Program>> {
    let program = MaterialProgram::resolve(&r.disk_cache, compiler, abi, source, origin)?.compile_shared(r, compiler)?;
    emit_dropped_stages(&program, origin);
    Ok(program)
}

/// Per-install in-memory reuse for program identities, reflections, and
/// compiled proofs across the multiple phases of a single `Renderer::install`.
pub(crate) mod install_cache {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use vork_slang::{InputIdentity, Program};

    type MaterialReflection = (vork_slang::InputLayout, std::collections::BTreeSet<String>);

    #[derive(Default)]
    pub(crate) struct Cache {
        identities: Mutex<HashMap<blake3::Hash, InputIdentity>>,
        reflections: Mutex<HashMap<blake3::Hash, MaterialReflection>>,
        programs: Mutex<HashMap<blake3::Hash, Arc<Program>>>,
    }

    thread_local! {
        static CURRENT: std::cell::RefCell<Option<Arc<Cache>>> = const { std::cell::RefCell::new(None) };
    }

    pub(crate) struct Scope(Option<Arc<Cache>>);
    impl Drop for Scope {
        fn drop(&mut self) {
            CURRENT.with(|slot| slot.replace(self.0.take()));
        }
    }

    pub(crate) fn current() -> Option<Arc<Cache>> {
        CURRENT.with(|slot| slot.borrow().clone())
    }

    pub(crate) fn enter(cache: Option<Arc<Cache>>) -> Scope {
        Scope(CURRENT.with(|slot| slot.replace(cache)))
    }

    pub(crate) fn begin_if_none() -> Option<Scope> {
        current().is_none().then(|| enter(Some(Arc::new(Cache::default()))))
    }

    pub(super) fn get_identity(key: blake3::Hash) -> Option<InputIdentity> {
        CURRENT.with(|slot| {
            slot.borrow().as_ref().and_then(|c| c.identities.lock().unwrap().get(&key).cloned())
        })
    }

    pub(super) fn insert_identity(key: blake3::Hash, identity: &InputIdentity) {
        CURRENT.with(|slot| {
            if let Some(c) = slot.borrow().as_ref() {
                c.identities.lock().unwrap().insert(key, identity.clone());
            }
        });
    }

    pub(super) fn get_reflection(key: blake3::Hash) -> Option<MaterialReflection> {
        CURRENT.with(|slot| {
            slot.borrow().as_ref().and_then(|c| c.reflections.lock().unwrap().get(&key).cloned())
        })
    }

    pub(super) fn insert_reflection(key: blake3::Hash, reflection: &MaterialReflection) {
        CURRENT.with(|slot| {
            if let Some(c) = slot.borrow().as_ref() {
                c.reflections.lock().unwrap().insert(key, reflection.clone());
            }
        });
    }

    pub(super) fn get_program(key: blake3::Hash) -> Option<Arc<Program>> {
        CURRENT.with(|slot| {
            slot.borrow().as_ref().and_then(|c| c.programs.lock().unwrap().get(&key).cloned())
        })
    }

    pub(super) fn insert_program(key: blake3::Hash, program: &Arc<Program>) {
        CURRENT.with(|slot| {
            if let Some(c) = slot.borrow().as_ref() {
                c.programs.lock().unwrap().insert(key, Arc::clone(program));
            }
        });
    }
}

/// The authored unit and interface against which its imports were resolved.
/// Consumers share the validated receipt even when producing different artifacts.
pub(crate) struct MaterialProgram<'a> {
    abi: &'a Abi,
    source: &'a str,
    origin: &'a Path,
    inputs: vork_slang::InputIdentity,
    reflection: Option<MaterialReflection>,
}

const PROGRAM_FAMILY: &[u8] = b"program-v18-displacement-dependencies";

type MaterialReflection = (vork_slang::InputLayout, BTreeSet<String>);

impl<'a> MaterialProgram<'a> {
    pub(crate) fn resolve(store: &disk_cache::Store, compiler: &Compiler, abi: &'a Abi, source: &'a str, origin: &'a Path) -> Result<Self> {
        Self::resolve_timed(store, compiler, abi, source, origin, None)
    }

    fn resolve_timed(
        store: &disk_cache::Store,
        compiler: &Compiler,
        abi: &'a Abi,
        source: &'a str,
        origin: &'a Path,
        timing: Option<(&wgpu::Device, &str)>,
    ) -> Result<Self> {
        let (inputs, reflection) =
            bound_program_identity_timed(store, compiler, abi, source, origin, compiler.surface_bindings(), timing)?;
        Ok(Self { abi, source, origin, inputs, reflection })
    }

    pub(crate) fn artifact_key(&self, family: &[u8]) -> Result<blake3::Hash> {
        Ok(input_key(family, self.abi, &self.inputs.identity)?.finalize())
    }

    pub(crate) fn cached<T: serde::Serialize + serde::de::DeserializeOwned>(
        &self, store: &disk_cache::Store, compiler: &Compiler, family: &[u8],
        build: impl FnOnce(&Compiler, &Abi, &str, &Path, blake3::Hash) -> Result<T>,
    ) -> Result<T> {
        let key = self.artifact_key(family)?;
        cached_proof(store, key, &compiler.with_identity(&self.inputs), self.abi, self.source, self.origin,
            |compiler| build(compiler, self.abi, self.source, self.origin, key))
    }

    pub(crate) fn reflection(&self, store: &disk_cache::Store, compiler: &Compiler, timing: Option<(&wgpu::Device, &str)>)
        -> Result<MaterialReflection>
    {
        if let Some(reflection) = &self.reflection {
            session_inputs::record(&self.inputs)?;
            return Ok(reflection.clone());
        }
        let key = self.artifact_key(b"reflected-program-v1")?;
        let proof_key = input_key(key.as_bytes(), self.abi, &self.inputs.identity)?.finalize();
        let mem_key = blake3::hash(store.path("slang-program", 2, proof_key).as_os_str().as_encoded_bytes());
        if let Some(cached) = install_cache::get_reflection(mem_key) {
            session_inputs::record(&self.inputs)?;
            return Ok(cached);
        }
        let reflection = self.cached(store, compiler, b"reflected-program-v1", |compiler, abi, source, origin, _| {
            mesh_stage_compile(timing, || compiler.reflect_program(abi, source, origin))
        })?;
        install_cache::insert_reflection(mem_key, &reflection);
        Ok(reflection)
    }

    pub(crate) fn mesh_declarations(
        &self,
        store: &disk_cache::Store,
        compiler: &Compiler,
        timing: Option<(&wgpu::Device, &str)>,
    ) -> Result<(Stages, Result<MaterialReflection>)> {
        let reflection = self.reflection(store, compiler, timing);
        let fallback;
        let names = match &reflection {
            Ok((_, names)) => names,
            Err(_) => {
                // Modules without Inputs can still export a mesh stage.
                fallback = self.cached(store, compiler, b"mesh-declarations-v1", |compiler, abi, source, origin, _| {
                    mesh_stage_compile(timing, || compiler.stages(abi, source, origin).map(|(names, _)| names))
                })?;
                &fallback
            }
        };
        Ok((Stages::from_declarations(names), reflection))
    }

    pub(crate) fn compile_with_reflection(
        self,
        r: &Renderer,
        compiler: &Compiler,
        reflection: MaterialReflection,
    ) -> Result<Program> {
        let origin = self.origin;
        let program = self.compile_reflected(&r.disk_cache, Some(&r.device), compiler, reflection)?;
        emit_dropped_stages(&program, origin);
        Ok(program)
    }

    #[cfg(test)]
    fn compile(self, r: &Renderer, compiler: &Compiler) -> Result<Program> {
        let reflection = self.reflection(&r.disk_cache, compiler, None)?;
        self.compile_reflected(&r.disk_cache, Some(&r.device), compiler, reflection)
    }

    fn compile_shared(self, r: &Renderer, compiler: &Compiler) -> Result<std::sync::Arc<Program>> {
        let family = PROGRAM_FAMILY;
        let key = self.artifact_key(family)?;
        let proof_key = input_key(key.as_bytes(), self.abi, &self.inputs.identity)?.finalize();
        let path = r.disk_cache.path("slang-program", 2, proof_key);
        let mut cache_key = blake3::Hasher::new();
        for part in [
            path.as_os_str().as_encoded_bytes(),
            compiler.surface_bindings().as_bytes(),
            self.origin.as_os_str().as_encoded_bytes(),
            self.source.as_bytes(),
        ] {
            cache_key.update(&(part.len() as u64).to_le_bytes());
            cache_key.update(part);
        }
        let cache_key = cache_key.finalize();
        if let Some(program) = install_cache::get_program(cache_key) {
            session_inputs::record(&self.inputs)?;
            return Ok(program);
        }
        let reflection = self.reflection(&r.disk_cache, compiler, None)?;
        let program = std::sync::Arc::new(self.compile_reflected(&r.disk_cache, Some(&r.device), compiler, reflection)?);
        install_cache::insert_program(cache_key, &program);
        Ok(program)
    }

    fn compile_reflected(
        self,
        store: &disk_cache::Store,
        device: Option<&wgpu::Device>,
        compiler: &Compiler,
        reflection: MaterialReflection,
    ) -> Result<Program> {
        // This proof artifact includes raw coverage, hit-reconstruction, zero-footprint and blend-emission proofs.
        let family = PROGRAM_FAMILY;
        let mut program = self.cached(store, compiler, family,
            |compiler, abi, source, origin, key| {
                let start = std::time::Instant::now();
                let tag = &key.to_hex()[..12];
                let result = compiler.compile_reflected_surface(abi, source, origin, tag, Some(reflection))
                    .with_context(|| format!("compile {}", origin.display()));
                if let Some(device) = device {
                    crate::timing::creation(device, &format!("program {key}"), "Slang", start.elapsed().as_secs_f64()*1000., 0.);
                }
                result
            })?;
        program.set_native_source(self.source, self.origin)?;
        if !compiler.surface_bindings().is_empty() {
            program.slang = format!("import vork;\n{}\n{}", compiler.surface_bindings(), program.slang);
        }
        program.install_identity = Some(self.inputs);
        Ok(program)
    }
}

fn emit_dropped_stages(program: &Program, origin: &Path) {
    emit_dropped_stage_names(&program.dropped_stages, origin);
}

fn emit_dropped_stage_names(stages: &[String], origin: &Path) {
    for stage in stages {
        crate::warnings::dropped("hair_stage", serde_json::json!({"program":origin,"stage":stage}),
            format!("{stage} stage on Hair; retaining the physical hair surface"));
    }
}

fn validate_bound_geometry(
    scene: &v2::Scene,
    ids: &HashMap<String, usize>,
    compiled: &mut [std::sync::Arc<Program>],
) -> Result<()> {
    // Instance identity and displacement-image eligibility belong to the material.
    // Attribute columns and curve topology are checked at every placement below.
    fn resolve_program(
        scene: &v2::Scene,
        name: &str,
        ids: &HashMap<String, usize>,
        compiled: &mut [std::sync::Arc<Program>],
    ) -> Result<Option<usize>> {
        let Some(instance) = instance(scene, name)? else { return Ok(None); };
        let Some(&index) = ids.get(instance_key(&instance)) else { return Ok(None); };
        for image in &instance.images {
            if compiled[index].capabilities.displacement && compiled[index].displacement_images.contains(&image.input) && image.source.changes_between_frames() {
                crate::warnings::dropped("displacement_image", serde_json::json!({"material":name,"program":scene.materials[name].program,"image":image.input,"inputs":scene.materials[name].inputs}), format!("warning: material {name}: ignored displacement sampling a changing/render image before geometry evaluation"));
                std::sync::Arc::make_mut(&mut compiled[index]).capabilities.displacement = false;
            }
        }
        Ok(Some(index))
    }
    fn visit<'a>(
        scene: &v2::Scene,
        nodes: &'a [v2::Node],
        ids: &HashMap<String, usize>,
        compiled: &mut [std::sync::Arc<Program>],
        resolved: &mut HashMap<&'a str, Option<usize>>,
    ) -> Result<()> {
        for node in nodes {
            let (materials, curves): (Vec<&String>, bool) = match &node.kind {
                v2::NodeKind::Mesh {
                    geometry,
                    materials,
                    ..
                } => (
                    materials.iter().collect(),
                    matches!(scene.geometry[geometry].topology, v2::Topology::Curves),
                ),
                v2::NodeKind::Asset { materials, nodes, .. } => (v2::AssetNodeOverrides::material_names(materials, nodes).collect(), false),
                _ => (Vec::new(), false),
            };
            for name in materials {
                if let Some(graph) = &scene.materials[name].graph
                    && matches!(node.kind, v2::NodeKind::Mesh { .. })
                {
                    validate_graph_attributes(name, graph, |attribute| {
                        let buffer = crate::attributes::resolve(scene, node, attribute)?;
                        crate::attributes::arity(scene.buffers[buffer].element_type)
                    })?;
                }
                if scene.materials[name].implementation() == v2::MaterialImplementation::OpenPbr {
                    for (input,value) in &scene.materials[name].inputs {
                        if let Some(binding)=value.attribute_binding() {
                            if let v2::NodeKind::Mesh {geometry,..}=&node.kind {
                                let buffer=crate::attributes::resolve(scene,node,&binding.attribute).with_context(||format!("material {name}"))?;
                                let width=match vork_scene::OpenPbrParam::find(input).context("OpenPBR input")?.kind {vork_scene::OpenPbrKind::Float=>1,vork_scene::OpenPbrKind::Color3=>3,_=>anyhow::bail!("attribute requires float or colour destination")};
                                crate::attributes::validate(&binding,width,scene.buffers[buffer].element_type.width() as u32).with_context(||format!("material {name}: input {input}: geometry {geometry}"))?;
                            }
                        }
                    }
                }
                let program = match resolved.entry(name.as_str()) {
                    std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        *entry.insert(resolve_program(scene, name, ids, compiled)?)
                    }
                };
                if let Some(i) = program {
                    for field in &compiled[i].inputs.fields {
                        if let vork_slang::Type::Attribute(width,scalar)=field.ty {
                            let material=&scene.materials[name];
                            let Some(binding)=material.inputs.get(&field.name).and_then(v2::Input::attribute_binding) else {anyhow::bail!("material {name}: Attribute input {} requires an attribute binding",field.name)};
                            if let v2::NodeKind::Mesh {geometry,instances,..}=&node.kind {
                                let buffer=crate::attributes::resolve(scene,node,&binding.attribute).with_context(||format!("material {name}"))?;
                                let ty=scene.buffers[buffer].element_type;
                                let column = crate::attributes::instance_name(scene, geometry, &binding.attribute);
                                ensure!(scalar == vork_slang::AttributeScalar::Float
                                    || scalar == crate::attributes::scalar(ty) && instances.as_ref().is_some_and(|i| i.attributes.contains_key(column)),
                                    "material {name}: input {} requires a matching integer column",field.name);
                                let arity=ty.width() as u32;
                                crate::attributes::validate(&binding,width,arity).with_context(||format!("material {name}: input {}: geometry {geometry}",field.name))?;
                            }
                        }
                    }
                    ensure!(
                        !compiled[i].capabilities.hair || curves,
                        "material {name}: Hair surface requires curves topology"
                    );
                }
            }
            visit(scene, &node.children, ids, compiled, resolved)?;
        }
        Ok(())
    }
    visit(scene, &scene.nodes, ids, compiled, &mut HashMap::new())
}

/// Map `f` over `items` on up to one thread per core, keeping their order.
pub(crate) fn parallel_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> Result<R> + Sync) -> Result<Vec<R>> {
    parallel_map_with_limit(items, usize::MAX, f)
}

pub(crate) fn parallel_map_with_limit<T: Sync, R: Send>(items: &[T], limit: usize, f: impl Fn(&T) -> Result<R> + Sync) -> Result<Vec<R>> {
    let revision = vork_slang::RevisionFiles::current();
    let capture = session_inputs::current();
    let batch = vork_slang::CompilerBatch::current();
    let cache = install_cache::current();
    let warning_collector = crate::warnings::Collector::current();
    let cursor = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let workers = items.len().min(limit).min(std::thread::available_parallelism().map_or(1, usize::from));
        let jobs: Vec<_> = (0..workers).map(|_| scope.spawn(|| {
            let _revision = revision.enter();
            let _inputs = session_inputs::enter(capture.clone());
            let _compiler = batch.clone().enter();
            let _cache = install_cache::enter(cache.clone());
            let _warning_scope = warning_collector.as_ref().map(|c| c.enter());
            let mut results = Vec::new();
            loop {
                let index = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(item) = items.get(index) else { break };
                let (result, notices) = crate::warnings::Notices::defer(|| f(item));
                results.push((index, result, notices));
            }
            Ok::<_, anyhow::Error>(results)
        })).collect();
        let mut results = Vec::new();
        for job in jobs { results.extend(job.join().expect("program worker panicked")?); }
        results.sort_by_key(|(index, _, _)| *index);
        let mut values = Vec::new();
        let mut errors = Vec::new();
        for (_, result, notices) in results {
            notices.replay();
            match result {
                Ok(value) => values.push(value),
                Err(error) => errors.push(error),
            }
        }
        vork_scene::v2::diagnostics::joined(errors)?;
        Ok(values)
    })
}

fn semantic_indices<'a>(identities:impl Iterator<Item=&'a [u8]>)->Vec<usize> {
    let mut unique=std::collections::BTreeMap::new();
    identities.map(|identity| {
        let next=unique.len();
        *unique.entry(identity).or_insert(next)
    }).collect()
}

/// The cache key prefix of a proof about one compiler-input snapshot.
fn input_key(tag: &[u8], abi: &Abi, identity: &[u8]) -> Result<blake3::Hasher> {
    let mut key = blake3::Hasher::new();
    let abi_identity=abi.cache_identity()?;
    for part in [tag,abi_identity.as_bytes(),identity] {
        key.update(&(part.len() as u64).to_le_bytes());key.update(part);
    }
    Ok(key)
}

/// The store's record of the toolchains that passed the version check
/// (`vork_slang::Compiler::toolchain`). One entry per toolchain in the store that `cache`
/// names entries in, named by the toolchain itself, so every kind of lookup in that store
/// reads and writes the same record. It names this host's files: like the exact receipts it
/// sits beside them and is not among the kinds read from shipped shaders.
struct Admissions<'a>(&'a dyn Fn(blake3::Hash)->PathBuf);
impl Admissions<'_> {
    fn installation_entry(&self, stamp: blake3::Hash) -> Option<PathBuf> {
        Some((self.0)(stamp).parent()?.join(format!("{stamp}.slang-installation-v1.entry")))
    }
}
impl vork_slang::AdmissionLedger for Admissions<'_> {
    fn entry(&self, toolchain: blake3::Hash) -> Option<PathBuf> {
        Some((self.0)(toolchain).parent()?.join(format!("{}.slang-admission-v1.entry",toolchain.to_hex())))
    }
    fn admitted(&self, entry: &Path, toolchain: blake3::Hash) -> bool {
        disk_cache::read(entry).is_some_and(|held| held==toolchain.as_bytes())
    }
    fn record(&self, entry: &Path, toolchain: blake3::Hash) {
        let _=disk_cache::write(entry,toolchain.as_bytes());
    }
    fn installed(&self, stamp: blake3::Hash) -> Option<blake3::Hash> {
        let bytes = disk_cache::read(&self.installation_entry(stamp)?)?;
        Some(blake3::Hash::from_bytes(bytes.try_into().ok()?))
    }
    fn record_installation(&self, stamp: blake3::Hash, toolchain: blake3::Hash) {
        if let Some(entry) = self.installation_entry(stamp) {
            let _ = disk_cache::write(&entry, toolchain.as_bytes());
        }
    }
}

/// Admit the selected compiler against the store that `cache` names entries in. Every
/// receipt, proof and compiler-named key starts here.
pub(crate) fn admit<'c>(cache: &dyn Fn(blake3::Hash)->PathBuf, compiler: &'c Compiler) -> Result<vork_slang::Admitted<'c>> {
    compiler.admit(&Admissions(cache))
}

// Only overlapping requests share a lock. Drop inactive keys between builds.
fn preparation_lock(key: blake3::Hash) -> std::sync::Arc<std::sync::Mutex<()>> {
    use std::sync::{Arc, Mutex, OnceLock, Weak};
    static LOCKS: OnceLock<Mutex<std::collections::HashMap<blake3::Hash, Weak<Mutex<()>>>>> = OnceLock::new();
    let mut locks = LOCKS.get_or_init(Default::default).lock().unwrap();
    if let Some(lock) = locks.get(&key).and_then(Weak::upgrade) { return lock; }
    locks.retain(|_, lock| lock.strong_count() != 0);
    let lock = Arc::new(Mutex::new(()));
    locks.insert(key, Arc::downgrade(&lock));
    lock
}

pub(crate) fn program_identity(store: &disk_cache::Store, compiler: &Compiler, abi: &Abi, source: &str, origin: &Path) -> Result<vork_slang::InputIdentity> {
    bound_program_identity(store,compiler,abi,source,origin,compiler.surface_bindings())
}

pub(crate) fn bound_program_identity(
    store: &disk_cache::Store, compiler: &Compiler, abi: &Abi,
    source: &str, origin: &Path, bindings: &str,
) -> Result<vork_slang::InputIdentity> {
    bound_program_identity_timed(store, compiler, abi, source, origin, bindings, None).map(|(identity, _)| identity)
}

fn bound_program_identity_timed(
    store: &disk_cache::Store, compiler: &Compiler, abi: &Abi,
    source: &str, origin: &Path, bindings: &str,
    timing: Option<(&wgpu::Device, &str)>,
) -> Result<(vork_slang::InputIdentity, Option<MaterialReflection>)> {
    let admitted=admit(&|key|store.path("slang-input",1,key),compiler)?;
    let mut raw=input_key(if bindings.is_empty() { b"program-input-receipt-v2" } else { b"program-input-receipt-v3" },abi,source.as_bytes())?;
    raw.update(&(bindings.len() as u64).to_le_bytes());raw.update(bindings.as_bytes());
    for part in [admitted.input_policy(),vork_inputs::current_dir()?.join(origin).to_string_lossy().into_owned()] {
        raw.update(&(part.len() as u64).to_le_bytes());raw.update(part.as_bytes());
    }
    let path=store.path("slang-input",1,raw.finalize());
    let mem_key = blake3::hash(path.as_os_str().as_encoded_bytes());
    if let Some(identity) = install_cache::get_identity(mem_key) { return Ok((identity, None)); }
    if let Some(identity) = read_native_input_receipt(&path) {
        install_cache::insert_identity(mem_key, &identity);
        return Ok((identity, None));
    }
    let roots=compiler.program_input_roots(origin)?;
    let mut portable=input_key(if bindings.is_empty() { b"closed-program-input-v1" } else { b"closed-program-input-v2" },abi,source.as_bytes())?;
    let policy=admitted.portable_input_policy();
    // Cache lookup must not add a UTF-8 restriction to compiler origins.
    for part in [bindings.as_bytes(),origin.as_os_str().as_encoded_bytes(),policy.as_bytes()] {
        portable.update(&(part.len() as u64).to_le_bytes());portable.update(part);
    }
    let closed=closed_receipt_path(&store.path("slang-program",2,portable.finalize()))?;
    if let Some(identity)=read_closed_input_receipt(&closed,&roots) {
        write_input_receipt(&path,&identity)?;
        install_cache::insert_identity(mem_key, &identity);
        return Ok((identity, None));
    }
    // A closed receipt rechecks absence in every receiving search root.
    // Keep origin-specific receipts for directives, diagnostics and open graphs.
    let safe_spelling = origin.to_str().is_some_and(|name| {
        name.bytes().all(|c| c.is_ascii_alphanumeric() || b"/._- :".contains(&c))
    });
    let mut alias_key = input_key(if bindings.is_empty() { b"closed-program-source-v1" } else { b"closed-program-source-v2" }, abi, source.as_bytes())?;
    for part in [bindings.as_bytes(), policy.as_bytes()] {
        alias_key.update(&(part.len() as u64).to_le_bytes());
        alias_key.update(part);
    }
    let alias_key = alias_key.finalize();
    let alias_path = closed_receipt_path(&store.path("slang-program", 2, alias_key))?;
    let lock = preparation_lock(alias_key);
    let _guard = lock.lock().unwrap_or_else(|error| error.into_inner());
    if safe_spelling && let Some(identity) = read_closed_input_receipt(&alias_path, &roots) {
        write_input_receipt(&path, &identity)?;
        install_cache::insert_identity(mem_key, &identity);
        return Ok((identity, None));
    }
    let start = std::time::Instant::now();
    let prepared=compiler.prepare_bound_program(abi,source,origin,bindings).map_err(|error| {
        if error.is::<vork_slang::MissingDependency>() { error }
        else { error.context(format!("program source {}", origin.display())) }
    })?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
    let identity=prepared.receipt();
    let mut reflected = None;
    if bindings == compiler.surface_bindings()
        && let Some(reflection) = prepared.reflection()
        && let Ok(refl_key) = input_key(b"reflected-program-v1", abi, &identity.identity)
    {
        let refl_key = refl_key.finalize();
        if let Ok(proof_key) = input_key(refl_key.as_bytes(), abi, &identity.identity) {
            let refl_path = store.path("slang-program", 2, proof_key.finalize());
            let refl_mem_key = blake3::hash(refl_path.as_os_str().as_encoded_bytes());
            install_cache::insert_reflection(refl_mem_key, reflection);
            if identity.valid()
                && let Ok(bytes) = serde_json::to_vec(reflection)
            {
                let _ = disk_cache::write(&refl_path, &bytes);
            }
            if let Some((device, name)) = timing {
                crate::timing::creation(device, &format!("mesh stages {name}"), "Slang", elapsed_ms, 0.);
            }
            reflected = Some(reflection.clone());
        }
    }
    write_input_receipt(&path, &identity)?;
    if safe_spelling && prepared.can_relocate_origin() {
        write_closed_input_receipt(&alias_path, &identity, &roots)?;
    }
    write_closed_input_receipt(&closed,&identity,&roots)?;
    install_cache::insert_identity(mem_key, &identity);
    Ok((identity, reflected))
}

/// Exact-input receipts and normalized identities use the same native artifact
/// store. A miss retains the captured filesystem for subsequent code generation.
pub(crate) fn native_input_identity(
    cache: &dyn Fn(blake3::Hash)->PathBuf, compiler: &Compiler,
    modules: &[(&str,&str)], main: &str, entries: &[(&str,&str)], args: &[&str],
    identities: &std::collections::BTreeMap<String,Vec<u8>>,
    inputs: &[vork_slang::InputIdentity],
) -> Result<(vork_slang::InputIdentity,Option<vork_slang::PreparedModules>)> {
    native_input_identity_with_work(
        cache,
        compiler,
        modules,
        main,
        entries,
        args,
        identities,
        inputs,
        vork_slang::compile_memory::SlangStage::Default,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn native_input_identity_with_work(
    cache: &dyn Fn(blake3::Hash)->PathBuf, compiler: &Compiler,
    modules: &[(&str,&str)], main: &str, entries: &[(&str,&str)], args: &[&str],
    identities: &std::collections::BTreeMap<String,Vec<u8>>,
    inputs: &[vork_slang::InputIdentity],
    stage: vork_slang::compile_memory::SlangStage,
) -> Result<(vork_slang::InputIdentity,Option<vork_slang::PreparedModules>)> {
    let path=native_input_receipt_path(cache,compiler,modules,main,entries,args,identities,inputs)?;
    if let Some(identity)=read_native_input_receipt(&path)
        && inputs.iter().all(|input| identity.verify(input).is_ok()) {return Ok((identity,None));}
    let (closed,roots)=native_closed_input_receipt(cache,compiler,modules,main,entries,args,identities,inputs)?;
    if let Some(identity)=read_closed_input_receipt(&closed,&roots)
        && inputs.iter().all(|input| identity.verify(input).is_ok()) {
        write_input_receipt(&path,&identity)?;
        return Ok((identity,None));
    }
    let prepared=compiler.prepare_identified_modules_with_work(modules,main,entries,args,identities,stage)?;
    let identity=prepared.receipt();
    for input in inputs { identity.verify(input)?; }
    write_input_receipt(&path, &identity)?;
    write_closed_input_receipt(&closed,&identity,&roots)?;
    Ok((identity,Some(prepared)))
}

/// A receipt is a lookup hint, never a reason to reject freshly captured inputs.
/// Return code only under the identity of the snapshot that produced it.
pub(crate) fn native_code(
    identity: vork_slang::InputIdentity,
    prepared: Option<vork_slang::PreparedModules>,
    inputs: &[vork_slang::InputIdentity],
    receipt_path: &Path,
    artifact: impl Fn(&[u8]) -> PathBuf,
    prepare: impl FnOnce() -> Result<vork_slang::PreparedModules>,
    compile: impl FnOnce(&vork_slang::PreparedModules) -> Result<Vec<u8>>,
) -> Result<(Vec<u8>, vork_slang::InputIdentity)> {
    if let Some(code) = disk_cache::read_artifact(&artifact(&identity.identity), Some) {
        return Ok((code, identity));
    }
    let prepared = match prepared { Some(prepared) => prepared, None => prepare()? };
    let fresh = prepared.receipt();
    for input in inputs { fresh.verify(input)?; }
    if fresh.identity != identity.identity { write_input_receipt(receipt_path, &fresh)?; }
    let path = artifact(prepared.identity());
    if let Some(code) = disk_cache::read_artifact(&path, Some) {
        return Ok((code, fresh));
    }
    let code = compile(&prepared)?;
    let _ = disk_cache::write(&path, &code);
    Ok((code, fresh))
}

/// Scheduling probes never compile: an unknown receipt is a miss. Like every receipt
/// path they admit the compiler first, which runs it only when the store has not seen
/// this toolchain pass.
/// Only the build owns preparation, retaining its snapshot through codegen.
pub(crate) fn cached_native_input_identity(
    cache: &dyn Fn(blake3::Hash)->PathBuf, compiler: &Compiler,
    modules: &[(&str,&str)], main: &str, entries: &[(&str,&str)], args: &[&str],
    identities: &std::collections::BTreeMap<String,Vec<u8>>,
    inputs: &[vork_slang::InputIdentity],
) -> Result<Option<vork_slang::InputIdentity>> {
    let local=read_native_input_receipt(&native_input_receipt_path(cache,compiler,modules,main,entries,args,identities,inputs)?);
    let identity=if local.is_some() {local} else {
        let (closed,roots)=native_closed_input_receipt(cache,compiler,modules,main,entries,args,identities,inputs)?;
        read_closed_input_receipt(&closed,&roots)
    };
    Ok(identity.filter(|identity| inputs.iter().all(|input| identity.verify(input).is_ok())))
}

fn closed_receipt_path(artifact: &Path) -> Result<PathBuf> {
    let name=artifact.file_name().and_then(|n|n.to_str()).and_then(|n|n.split_once('.')).context("native cache file name")?.0;
    Ok(artifact.with_file_name(format!("{name}.slang-closed-input-v1.entry")))
}

fn read_closed_input_receipt(path: &Path, roots: &[PathBuf]) -> Option<vork_slang::InputIdentity> {
    let identity:vork_slang::ClosedInputIdentity=serde_json::from_slice(&disk_cache::read(path)?).ok()?;
    identity.relocate(roots)
}

fn write_closed_input_receipt(path: &Path, identity: &vork_slang::InputIdentity, roots: &[PathBuf]) -> Result<()> {
    if let Some(closed)=identity.closed(roots) {
        let _=disk_cache::write(path,&serde_json::to_vec(&closed)?);
    }
    Ok(())
}

fn native_closed_input_receipt(
    cache: &dyn Fn(blake3::Hash)->PathBuf, compiler: &Compiler,
    modules: &[(&str,&str)], main: &str, entries: &[(&str,&str)], args: &[&str],
    identities: &std::collections::BTreeMap<String,Vec<u8>>, inputs: &[vork_slang::InputIdentity],
) -> Result<(PathBuf,Vec<PathBuf>)> {
    let mut include=false;
    let mut includes=Vec::new();
    let portable_args:Vec<_>=args.iter().map(|arg| {
        if include {include=false;includes.push(PathBuf::from(arg)); "<search-root>"}
        else {include=*arg=="-I";*arg}
    }).collect();
    let mut raw=blake3::Hasher::new();
    // This key binds the entire request, including unused supplied modules.
    // Only path strings are relocated; each observed absence is checked again.
    fn part(hash:&mut blake3::Hasher,bytes:&[u8]) {hash.update(&(bytes.len() as u64).to_le_bytes());hash.update(bytes);}
    part(&mut raw,b"closed-native-input-v1");part(&mut raw,main.as_bytes());
    raw.update(&(entries.len() as u64).to_le_bytes());
    for (entry,stage) in entries {part(&mut raw,entry.as_bytes());part(&mut raw,stage.as_bytes());}
    raw.update(&(portable_args.len() as u64).to_le_bytes());
    for arg in portable_args {part(&mut raw,arg.as_bytes());}
    raw.update(&(modules.len() as u64).to_le_bytes());
    for (name, source) in modules {
        part(&mut raw, name.as_bytes());
        // Only the leading, generated diagnostic path can move. Keep the
        // complete authored body, generated wrapper and proven module identity.
        let relocatable = identities.contains_key(*name) && !source.contains("__FILE")
            && !source.contains("__BASE_FILE") && !source.contains("##");
        let normalized = relocatable.then(|| source.strip_prefix("import vork;\n#line 1 \""))
            .flatten().and_then(|tail| tail.split_once("\"\n"))
            .filter(|(path, _)| path.bytes().all(|c| c.is_ascii_alphanumeric() || b"/._- :".contains(&c)));
        if let Some((_, body)) = normalized {
            part(&mut raw, b"relocated-authored-module-v1");
            part(&mut raw, body.as_bytes());
        } else {
            part(&mut raw, source.as_bytes());
        }
    }
    part(&mut raw,admit(cache,compiler)?.portable_input_policy().as_bytes());
    raw.update(&(inputs.len() as u64).to_le_bytes());
    for input in inputs {part(&mut raw,&input.identity);}
    raw.update(&(identities.len() as u64).to_le_bytes());
    for (name,identity) in identities {part(&mut raw,name.as_bytes());part(&mut raw,identity);}
    Ok((closed_receipt_path(&cache(raw.finalize()))?,compiler.input_roots(&includes)?))
}

fn read_native_input_receipt(path: &Path) -> Option<vork_slang::InputIdentity> {
    let identity: vork_slang::InputIdentity = serde_json::from_slice(&disk_cache::read(path)?).ok()?;
    identity.valid().then_some(identity)
}

pub(crate) fn write_input_receipt(path: &Path, identity: &vork_slang::InputIdentity) -> Result<()> {
    let bytes = serde_json::to_vec(identity)?;
    let _ = disk_cache::write(path, &bytes);
    Ok(())
}

pub(crate) fn native_input_receipt_path(
    cache: &dyn Fn(blake3::Hash)->PathBuf, compiler: &Compiler,
    modules: &[(&str,&str)], main: &str, entries: &[(&str,&str)], args: &[&str],
    identities: &std::collections::BTreeMap<String,Vec<u8>>,
    inputs: &[vork_slang::InputIdentity],
) -> Result<PathBuf> {
    let cwd = vork_inputs::current_dir()?;
    let mut include = false;
    let absolute_args: Vec<String> = args.iter().map(|arg| {
        let value = if include {
            let path = cwd.join(arg);
            path.canonicalize().unwrap_or(path).to_string_lossy().into_owned()
        } else { (*arg).to_owned() };
        include = *arg == "-I";
        value
    }).collect();
    let args: Vec<&str> = absolute_args.iter().map(String::as_str).collect();
    let mut raw=blake3::Hasher::new();
    for part in std::iter::once("native-input-receipt-v2").chain(std::iter::once(main))
        .chain(entries.iter().flat_map(|(entry,stage)|[*entry,*stage])).chain(args.iter().copied())
        .chain(modules.iter().flat_map(|(name,source)|[*name,*source])) {
        raw.update(&(part.len() as u64).to_le_bytes());raw.update(part.as_bytes());
    }
    raw.update(admit(cache,compiler)?.input_policy().as_bytes());
    // Every installed program is a dependency of this native composition, even
    // if its import paths are disjoint from a previously cached composition.
    for input in inputs {
        raw.update(&(input.identity.len() as u64).to_le_bytes());
        raw.update(&input.identity);
    }
    for (name,identity) in identities {raw.update(&(name.len() as u64).to_le_bytes());raw.update(name.as_bytes());raw.update(&(identity.len() as u64).to_le_bytes());raw.update(identity);}
    // Exact resolver receipts contain host paths. Keep them in the same store
    // but outside the four portable shader entry kinds shipped with releases.
    let artifact_path=cache(raw.finalize());
    let name=artifact_path.file_name().and_then(|n|n.to_str()).and_then(|n|n.split_once('.')).context("native cache file name")?.0;
    let path=artifact_path.with_file_name(format!("{name}.slang-input-v1.entry"));
    Ok(path)
}

#[cfg(test)]
fn program_key(tag: &[u8], abi: &Abi, source: &str, origin: &Path) -> Result<blake3::Hasher> {
    let prepared=Compiler::discover().prepare_program(abi,source,&origin.to_path_buf())?;
    input_key(tag,abi,prepared.identity())
}

pub(crate) fn cached<T: serde::Serialize + serde::de::DeserializeOwned>(
    r: &Renderer,
    key: blake3::Hash,
    compiler: &Compiler,
    abi: &Abi, source: &str, origin: &Path,
    build: impl FnOnce(&Compiler) -> Result<T>,
) -> Result<T> {
    cached_proof(&r.disk_cache,key,compiler,abi,source,origin,|compiler| {
        let start=std::time::Instant::now();
        let result=build(compiler);
        crate::timing::creation(&r.device,&format!("program {key}"),"Slang",start.elapsed().as_secs_f64()*1000.,0.);
        result
    })
}

/// All proof stages share exact compiler receipts. Stage ABI, generated bindings
/// and options belong in the caller key; the compiler policy belongs here.
pub(crate) fn cached_proof<T: serde::Serialize + serde::de::DeserializeOwned>(
    store: &disk_cache::Store, key: blake3::Hash, compiler: &Compiler,
    abi: &Abi, source: &str, origin: &Path,
    build: impl FnOnce(&Compiler) -> Result<T>,
) -> Result<T> {
    // A stored proof is this compiler's answer: admit it before reading one, also when
    // the caller supplies the receipt.
    admit(&|key|store.path("slang-input",1,key),compiler)?;
    let identity=match compiler.input_identity() {
        Some(identity)=>identity.clone(),
        None=>program_identity(store,compiler,abi,source,origin)?,
    };
    session_inputs::record(&identity)?;
    let key=input_key(key.as_bytes(),abi,&identity.identity)?.finalize();
    let lock = preparation_lock(key);
    let _guard = lock.lock().unwrap_or_else(|error| error.into_inner());
    let path=store.path("slang-program",2,key);
    if identity.valid()
        && let Some(program)=disk_cache::read_artifact(&path, |bytes| serde_json::from_slice(&bytes).ok()) {
        return Ok(program);
    }
    let (program,receipt)=compiler.with_identity(&identity).capture_inputs(build)
        .with_context(|| format!("program source {}", origin.display()))?;
    receipt.verify_proof(&identity)?;
    if identity.valid() && receipt.valid() {
        let _=disk_cache::write(&path,&serde_json::to_vec(&program)?);
    }
    Ok(program)
}

/// Complete generated shaders have no authored resolver inputs. Their caller
/// keys include the whole validated source, binding map and compiler options.
pub(crate) fn cached_generated<T: serde::Serialize + serde::de::DeserializeOwned>(
    r: &Renderer, key: blake3::Hash, build: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let path=r.disk_cache.path("slang-program",2,key);
    if let Some(program)=disk_cache::read_artifact(&path, |bytes| serde_json::from_slice(&bytes).ok()) {
        return Ok(program);
    }
    let start=std::time::Instant::now();
    let program=build();
    crate::timing::creation(&r.device,&format!("program {key}"),"Slang",start.elapsed().as_secs_f64()*1000.,0.);
    let program=program?;
    let _=disk_cache::write(&path,&serde_json::to_vec(&program)?);
    Ok(program)
}

/// Constants the primary evaluator exposes to IProgram consumers.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct CameraCapabilities {
    pub(crate) coverage: bool,
    pub(crate) lobes: bool,
    pub(crate) lit: bool,
    pub(crate) lit_reads_direction: bool,
    lit_reflects: bool,
}

/// A scene's programs linked into the Slang colour passes (docs/design/shader-rules.md). Each program is its own module, so its identifiers need no tags;
/// `program_dispatch` is the only module that imports them, and the variant module
/// applies its result through `struct Programs : IProgram`. Context and closure
/// cross as packed vec4s: one module cannot see both `vork` and the renderer's
/// Closure, and the packing inlines away.
#[derive(Clone, Default)]
pub(crate) struct Native {
    pub(crate) requires_trace: bool,
    pub(crate) aov_count: usize,
    /// Independent primary evaluators, indexed by installed program id minus one.
    pub(crate) camera: Vec<Native>,
    /// Volume receiver depth needs opacity, including fibre extinction, not
    /// unrelated opaque material bodies. Tags and the shared Blend ABI stay global.
    pub(crate) receivers: Option<Box<Native>>,
    pub(crate) capabilities: CameraCapabilities,
    /// Modules a variant compile adds: native `vork` and its std modules, each
    /// program, and the dispatch.
    pub(crate) modules: Vec<(String, String)>,
    /// Directories program imports resolve from.
    pub(crate) include: Vec<PathBuf>,
    pub(crate) inputs: Vec<vork_slang::InputIdentity>,
    pub(crate) identities: std::collections::BTreeMap<String,Vec<u8>>,
    /// The variant module's imports and `struct Programs`.
    pub(crate) code: String,
    /// A primary evaluator's program source, for diagnostics.
    pub(crate) name: String,
}
impl Native {
    pub(crate) fn prefix_modules(&mut self, prefix: &str, struct_name: Option<&str>) {
        const DISPATCHES: [&str; 6] = [
            "program_dispatch",
            "hair_dispatch",
            "lobe_dispatch",
            "lit_dispatch",
            "displacement_dispatch",
            "aov_dispatch",
        ];
        if let Some(name) = struct_name {
            self.code = self.code.replace("struct Programs :", &format!("struct {name} :"));
        }
        for name in DISPATCHES {
            if self.code.contains(name) {
                self.code = self.code.replace(name, &format!("{prefix}{name}"));
            }
        }
        for (module, text) in &mut self.modules {
            if DISPATCHES.contains(&module.as_str()) {
                *module = format!("{prefix}{module}");
            }
            if text.contains("_dispatch") {
                for name in DISPATCHES {
                    if text.contains(name) {
                        *text = text.replace(name, &format!("{prefix}{name}"));
                    }
                }
            }
        }
    }
    pub(crate) fn primary_modules(&mut self) {
        self.prefix_modules("primary_", None);
    }
    pub(crate) fn retained_program_count(&self) -> usize {
        self.modules
            .iter()
            .filter(|(name, _)| name.starts_with("program_") && name != "program_dispatch")
            .count()
    }
    pub(crate) fn for_coverage(&self)->&Self {self.receivers.as_deref().unwrap_or(self)}
}

fn pack_surface_context(abi: &Abi) -> String {
    abi.pack_context_slang(|name, element| {
        let value = match (name, element) {
            ("POSITION", _) => "v.world",
            ("NORMAL", _) => "s.closure.geometry_normal",
            ("true_normal", _) => "true_normal",
            ("incoming", _) => "k.incoming",
            ("TANGENT", _) => "v.TANGENT.xyz*select(s.front_facing,1.,-1.)",
            ("position_dx", _) => "k.position_dx",
            ("position_dy", _) => "k.position_dy",
            ("COLOR_0", _) => "v.COLOR_0",
            ("TEXCOORD_0", _) => "v.TEXCOORD_0",
            ("TEXCOORD_1", _) => "v.TEXCOORD_1",
            ("duv_dx", 0) => "k.uv_dx",
            ("duv_dy", 0) => "k.uv_dy",
            ("duv_dx", 1) => "k.uv1_dx",
            ("duv_dy", 1) => "k.uv1_dy",
            ("time", _) => "frame.scene.x",
            ("wavelength", _) => "vork_path_wavelength",
            // The ID channel's object id, not the internal object index.
            ("object_id", _) => "uint(objects[v.object].opacity.y)",
            ("object_index", _) => "v.object",
            ("instance_index", _) => "objects[v.object].padding.y",
            ("primitive_id", _) => "authored_primitive_id(objects[v.object], v.primitive, uint(v.tangent_metadata.y), material_words)",
            ("front_facing", _) => "s.front_facing",
            ("tangent_sign", _) => "select(v.tangent_metadata.x<0.,-1.,1.)",
            ("sample_spread", _) => "k.material_filter",
            ("has_tangent", _) => "abs(v.tangent_metadata.x)<2. && dot(v.TANGENT.xyz,v.TANGENT.xyz)>=1e-12",
            ("rest_position", _) => "v.rest",
            ("rest_position_dx", _) => "k.rest_dx",
            ("rest_position_dy", _) => "k.rest_dy",
            ("unperturbed_normal", _) => "s.geometric",
            ("unperturbed_normal_dx", _) => "k.normal_dx",
            ("unperturbed_normal_dy", _) => "k.normal_dy",
            ("incoming_dx", _) => "k.incoming_dx",
            ("incoming_dy", _) => "k.incoming_dy",
            _ => return None,
        };
        Some(value.to_owned())
    })
}

fn pack_direct_bank_context(abi: &Abi) -> String {
    abi.pack_context_slang(|name, _| {
        let value = match name {
            "POSITION" => "data.bank[8].xyz",
            "NORMAL" => "data.bank[6].xyz",
            "incoming" => "-data.bank[2].xyz",
            "time" => "frame.scene.x",
            "wavelength" => "vork_path_wavelength",
            "object_id" => "uint(objects[id.z].opacity.y)",
            "object_index" => "id.z",
            "instance_index" => "objects[id.z].padding.y",
            "front_facing" => "data.bank[8].w!=0.",
            "sample_spread" => "data.bank[7].xyz",
            "rest_position" => "float3(data.bank[3].w,data.bank[4].w,data.bank[5].w)",
            _ => return None,
        };
        Some(value.to_owned())
    })
}

pub(crate) mod callable;
pub(crate) mod memoize;
/// Path kernels keep each material dispatch out of line in Slang (docs/design/implementation.md).
const PATH_NOINLINE: &str = "#ifdef VORK_PATH_SLANG_OUTLINE\n[noinline]\n#endif\n";
const CLAMPS: &str = "o.closure.geometry_opacity=clamp(o.closure.geometry_opacity,0.,1.);o.closure.transmission_weight=clamp(o.closure.transmission_weight,0.,1.);\n";
pub(crate) fn native(abi: &Abi, programs: &[Program], physical_hair: bool, coverage_only: bool) -> Result<Native> {
    native_subset(abi, programs.iter(), physical_hair, |_, p| !coverage_only || p.capabilities.opacity || p.capabilities.hair)
}

impl Programs {
    pub(crate) fn camera_group_facts(&self, tag: u32) -> (bool, bool) {
        let compiled = &self.compiled[tag as usize - 1];
        (compiled.capabilities.hair, compiled.aov.is_some())
    }

    pub(crate) fn control_group_facts(&self, tag: u32) -> (bool, bool, bool, usize) {
        let compiled = &self.compiled[tag as usize - 1];
        (compiled.capabilities.lobes, compiled.capabilities.lit, compiled.capabilities.hair, compiled.slang.len())
    }

    pub(crate) fn program_requires_trace(&self, tag: u32) -> bool {
        self.compiled[tag as usize - 1].capabilities.dependencies.trace
    }

    pub(crate) fn program_blend_lobes(&self, tag: u32) -> Option<u32> {
        let caps = self.compiled[tag as usize - 1].capabilities;
        if caps.lobes {
            caps.blend_lobes.map(|n| n.max(1))
        } else {
            Some(1)
        }
    }

    pub(crate) fn program_has_aov(&self, tag: u32) -> bool {
        self.compiled[tag as usize - 1].aov.is_some()
    }

    pub(crate) fn program_uses_attributes(&self, tag: u32) -> bool {
        self.compiled[tag as usize - 1]
            .inputs
            .fields
            .iter()
            .any(|f| matches!(f.ty, vork_slang::Type::Attribute(..)))
    }

    fn prepare_eval_unit(&self, tag: u32, aov_count: usize) -> Result<PreparedEvalUnit<'_>> {
        let program = &self.compiled[tag as usize - 1];
        let aov_count = if program.aov.is_some() { aov_count } else { 0 };
        let abi = vork_slang::Abi::openpbr(aov_count);
        let (c, k) = (abi.context_vec4s(), abi.closure_vec4s());
        let mut modules = abi.native_modules();
        let constants = crate::native::SOURCES
            .iter()
            .find(|(name, _)| *name == "vork_constants")
            .unwrap()
            .1;
        modules.push((
            "vork_constants".into(),
            format!("#ifndef VORK_AOV_COUNT\n#define VORK_AOV_COUNT {aov_count}\n#endif\n{constants}"),
        ));
        if program.capabilities.hair {
            modules.push((
                "hair_lighting".into(),
                include_str!("../shaders/programs/hair_lighting.slang").into(),
            ));
        }
        let prog_tag = program
            .surface
            .strip_prefix("vork_surface_")
            .and_then(|s| s.split("_0_").next())
            .context("program surface name")?;
        modules.push((format!("program_{prog_tag}"), program.slang.clone()));
        let mut inputs = Vec::new();
        let mut identities = std::collections::BTreeMap::new();
        if let Some(identity) = &program.install_identity {
            inputs.push(identity.clone());
            identities.insert(format!("program_{prog_tag}"), identity.identity.clone());
        }
        let mut include = program.include.clone();
        include.sort();
        include.dedup();
        let pack = pack_surface_context(&abi);
        let canon = vork_slang::openpbr_canonicalize_dead_lobes_slang("r");
        Ok(PreparedEvalUnit {
            program,
            abi,
            aov_count,
            c,
            k,
            prog_tag,
            pack,
            canon,
            modules,
            include,
            inputs,
            identities,
        })
    }

    pub(crate) fn camera_eval_unit(&self, tag: u32, aovs: usize) -> Result<Native> {
        let unit = self.prepare_eval_unit(tag, aovs)?;
        let (p, prog_tag, c, k, pack, canon) =
            (unit.program, unit.prog_tag, unit.c, unit.k, &unit.pack, &unit.canon);
        let aov_slots = unit.aov_count.max(1);
        let aov_body = if p.aov.is_some() && unit.aov_count > 0 {
            format!(
                "    float4 aovs[{aov_slots}] = {{}};\n\
                     vork_aov_{prog_tag}(a, site.input_base, aovs);\n\
                     let aov_plane = max_lobes * record_vec4s;\n\
                     let aov_slots = camera_config.transfer_layout.z & 0xffffu;\n\
                     for (uint ai = 0u; ai < aov_slots; ai++) {{\n\
                         camera_transfer_store(aov_plane + ai, site.local_eval, aovs[ai]);\n\
                     }}\n"
            )
        } else {
            String::new()
        };
        let eval_body = if p.capabilities.hair {
            format!(
                "    float4 h[{hair_k}] = {{}};\n\
                     vork_surface_{prog_tag}(a, site.input_base, h);\n\
                     camera_transfer_store(0u, site.local_eval, float4(1., 1., asfloat(2u), 1.));\n\
                     camera_transfer_store(1u, site.local_eval, h[0]);\n\
                     camera_transfer_store(2u, site.local_eval, h[1]);\n\
                     camera_transfer_store(3u, site.local_eval, h[2]);\n",
                hair_k = vork_slang::HAIR_VEC4S
            )
        } else if p.capabilities.lobes {
            format!(
                "    uint lobe_count = 1u;\n\
                     for (uint li = 0u; li < lobe_count; li++) {{\n\
                         float4 r[{k}];\n\
                         [ForceUnroll] for (uint ri = 0u; ri < {k}u; ri++) {{ r[ri] = float4(0.); }}\n\
                         float4 lobes = float4(1., 1., -1., 1.);\n\
                         vork_surface_{prog_tag}(a, site.input_base, li, 0., r, lobes);\n\
                         if (li == 0u) {{ lobe_count = min(max(uint(lobes.y), 1u), max_lobes); }}\n\
                         {canon}\n\
                         let lobe_plane = li * record_vec4s;\n\
                         uint mask = 0u;\n\
                         [ForceUnroll] for (uint ri = 0u; ri < {k}u; ri++) {{\n\
                             if (any(asuint(r[ri]) != CAMERA_CLOSURE_DEFAULT_U4[ri])) {{\n\
                                 mask |= 1u << ri;\n\
                                 camera_transfer_store(lobe_plane + 1u + ri, site.local_eval, r[ri]);\n\
                             }}\n\
                         }}\n\
                         camera_transfer_store(lobe_plane, site.local_eval, float4(lobes.x, float(lobe_count), asfloat(1u | (mask << 2u)), lobes.w));\n\
                     }}\n"
            )
        } else {
            format!(
                "    float4 r[{k}];\n\
                     [ForceUnroll] for (uint ri = 0u; ri < {k}u; ri++) {{ r[ri] = float4(0.); }}\n\
                     vork_surface_{prog_tag}(a, site.input_base, r);\n\
                     {canon}\n\
                     uint mask = 0u;\n\
                     [ForceUnroll] for (uint ri = 0u; ri < {k}u; ri++) {{\n\
                         if (any(asuint(r[ri]) != CAMERA_CLOSURE_DEFAULT_U4[ri])) {{\n\
                             mask |= 1u << ri;\n\
                             camera_transfer_store(1u + ri, site.local_eval, r[ri]);\n\
                         }}\n\
                     }}\n\
                     camera_transfer_store(0u, site.local_eval, float4(1., 1., asfloat(mask << 2u), 1.));\n"
            )
        };
        let code = format!(
            "// Generated by programs.rs: standalone per-material camera evaluation unit.\n\
             import vork_constants;\n\
             import camera_config;\n\
             import frame;\n\
             import stream;\n\
             import material;\n\
             import closure;\n\
             import surface;\n\
             import camera_program_eval;\n\
             import program_{prog_tag};\n\
             [shader(\"compute\")]\n\
             [numthreads(REG_CAMERA_BIN_GROUP_WIDTH, 1, 1)]\n\
             void camera_program_eval(uint3 gid : SV_DispatchThreadID) {{\n\
                 PreparedEvalSite site;\n\
                 if (!camera_eval_prepare(gid, site)) {{ return; }}\n\
                 let v = site.v;\n\
                 let s = site.s;\n\
                 let k = site.k;\n\
                 let true_normal = coordinates_true_normal(k, s.geometric) * select(s.front_facing, 1., -1.);\n\
                 float4 a[{c}] = {{}};\n\
             {pack}\
                 let max_lobes = max(camera_config.transfer_layout.x, 1u);\n\
                 let record_vec4s = camera_config.transfer_layout.y;\n\
             {aov_body}\
             {eval_body}\
             }}\n"
        );
        Ok(unit.finish(code))
    }

    pub(crate) fn camera_subset(&self, tags: &std::collections::BTreeSet<u32>, aovs: usize) -> Result<Native> {
        let abi = vork_slang::Abi::openpbr(aovs);
        native_subset(&abi, self.compiled.iter().map(std::sync::Arc::as_ref), self.physical_hair, |i, _| tags.contains(&(i as u32 + 1)))
    }

    /// Opacity-only subset for Metal's native closest-hit coverage callback.
    /// Bypasses `surface_at`, `material_closure`, and full `Closure` unpacking.
    pub(crate) fn coverage_subset(&self, tags: &std::collections::BTreeSet<u32>, aovs: usize) -> Result<Native> {
        let abi = vork_slang::Abi::openpbr(aovs);
        let mut subset = native_subset(&abi, self.compiled.iter().map(std::sync::Arc::as_ref), self.physical_hair, |i, _| tags.contains(&(i as u32 + 1)))?;
        if subset.capabilities.lobes {
            if let Some((_, src)) = subset.modules.iter_mut().find(|(name, _)| name == "vork") {
                *src = abi.emission_native_module();
            }
        }
        let (c, k) = (abi.context_vec4s(), abi.closure_vec4s());
        let opacity = callable::closure_field_expr(&abi, "geometry_opacity")?;
        let pack = pack_surface_context(&abi)
            .replace("s.closure.geometry_normal", "geometric")
            .replace("s.geometric", "geometric")
            .replace("s.front_facing", "entering");
        let lobe_import = if subset.capabilities.lobes { "import lobe_dispatch;\n" } else { "" };
        let lobe_branch = if subset.capabilities.lobes {
            format!(
                "        float4 lobes;\n        \
                 if (lobe_dispatch(record.tag.x,a,record.tag.w,0u,0.,r,lobes)) {{ return clamp({opacity},0.,1.); }}\n"
            )
        } else {
            String::new()
        };
        let coverage = subset.capabilities.coverage;
        subset.code = format!(
            "import vork_constants;\nimport material;\nimport frame;\nimport stream;\nimport surface;\nimport program_dispatch;\n{lobe_import}\
             struct ClosestCoverage {{\n\
                 static const bool coverage = {coverage};\n\
                 static bool gradient_material(uint object) {{ return (material_records[material_record(object)].tag.z & REG_FLAG_SURFACE_DIFFERENTIALS) != 0u; }}\n\
                 static float coverage_opacity(Varying v, bool entering, Coordinates k) {{\n\
                     surface_material_context(v,k);\n\
                     let geometric=surface_geometric(v,entering);\n\
                     let true_normal=coordinates_true_normal(k,geometric)*select(entering,1.,-1.);\n\
                     let record=material_records[material_record(v.object)];\n\
                     if (record.tag.x==0u) {{ return authored_base_opacity(material_record(v.object),v.COLOR_0.a); }}\n\
                     float4 a[{c}]={{}};\n{pack}\
                     float4 r[{k}];\n{lobe_branch}\
                     if (program_dispatch(record.tag.x,a,record.tag.w,r)) {{ return clamp({opacity},0.,1.); }}\n\
                     return authored_base_opacity(material_record(v.object),v.COLOR_0.a);\n\
                 }}\n\
             }};\n"
        );
        Ok(subset)
    }

    pub(crate) fn has_hair(&self) -> bool {
        self.compiled.iter().any(|p| p.capabilities.hair)
    }

    /// Standalone per-material secondary-hit evaluation compute unit for GI and
    /// reflections wavefronts. Links only `hit_program_eval` and `program_<tag>`
    /// (plus `bsdf` only for emissive multi-lobe Blends) and writes one sparse
    /// SoA closure into `hit_eval_transfer`.
    pub(crate) fn hit_eval_unit(&self, tag: u32) -> Result<Native> {
        let unit = self.prepare_eval_unit(tag, 0)?;
        let (p, prog_tag, c, k, pack, canon) =
            (unit.program, unit.prog_tag, unit.c, unit.k, &unit.pack, &unit.canon);
        let emissive_blend = p.capabilities.lobes && p.capabilities.emission;
        let extra_imports = if emissive_blend { "import bsdf;\nimport variant;\n" } else { "" };
        let eval_body = if p.capabilities.hair {
            format!(
                "    float4 h[{hair_k}] = {{}};\n\
                     vork_surface_{prog_tag}(a, site.input_base, h);\n\
                     let flags = (s.discarded ? HIT_TRANSFER_DISCARDED : 0u) | HIT_TRANSFER_IS_HAIR;\n\
                     hit_transfer_store(0u, site.pos, asfloat(uint4(0u, flags, asuint(1.), asuint(s.closure.geometry_opacity))));\n\
                     hit_transfer_store(1u, site.pos, h[0]);\n\
                     hit_transfer_store(2u, site.pos, h[1]);\n\
                     hit_transfer_store(3u, site.pos, h[2]);\n",
                hair_k = vork_slang::HAIR_VEC4S
            )
        } else if p.capabilities.lobes {
            let emission_code = if emissive_blend {
                let unpack_lc = unit.abi.unpack_closure_slang("lc", "v.object");
                format!(
                    "    var emitted_sum = float3(0.);\n\
                         if (!s.discarded) {{\n\
                             let lobe_count = max(uint(lobes.y), 1u);\n\
                             for (uint li = 0u; li < lobe_count; li++) {{\n\
                                 float4 er[{k}];\n\
                                 [ForceUnroll] for (uint ri = 0u; ri < {k}u; ri++) {{ er[ri] = float4(0.); }}\n\
                                 float4 elobes = float4(1., 1., -1., 1.);\n\
                                 vork_surface_{prog_tag}(a, site.input_base, li, 0., er, elobes);\n\
                                 var lc = s.closure;\n\
                                 {{ let r = er;\n{unpack_lc}\n }}\n\
                                 lc.geometry_opacity = clamp(lc.geometry_opacity, 0., 1.);\n\
                                 lc.transmission_weight = clamp(lc.transmission_weight, 0., 1.);\n\
                                 if ((site.record_flags & REG_FLAG_VERTEX_COLOR) != 0u) {{ lc.base_color *= v.COLOR_0.rgb; }}\n\
                                 if ((site.record_flags & REG_FLAG_GLTF_UNLIT) != 0u) {{ lc.emission_color = lc.base_color; lc.emission_luminance = 1.; }}\n\
                                 emitted_sum += surface_emission(lc, layers<Unspecialized, false>(lc, s.view)) * elobes.x;\n\
                             }}\n\
                         }}\n\
                         hit_transfer_store(1u, site.pos, float4(emitted_sum, 0.));\n\
                         let em_flag = HIT_TRANSFER_HAS_EMISSION;\n"
                )
            } else {
                "    var em_flag = 0u;\n\
                     if ((site.record_flags & REG_FLAG_GLTF_UNLIT) == 0u) {\n\
                         hit_transfer_store(1u, site.pos, float4(0.));\n\
                         em_flag = HIT_TRANSFER_HAS_EMISSION;\n\
                     }\n"
                .to_owned()
            };
            format!(
                "    float4 r[{k}];\n\
                     [ForceUnroll] for (uint ri = 0u; ri < {k}u; ri++) {{ r[ri] = float4(0.); }}\n\
                     float4 lobes = float4(1., 1., -1., 1.);\n\
                     vork_surface_{prog_tag}(a, site.input_base, site.lobe.index, site.lobe.u, r, lobes);\n\
                     {canon}\n\
                     uint mask = 0u;\n\
                     [ForceUnroll] for (uint ri = 0u; ri < {k}u; ri++) {{\n\
                         if (any(asuint(r[ri]) != CAMERA_CLOSURE_DEFAULT_U4[ri])) {{\n\
                             mask |= 1u << ri;\n\
                             hit_transfer_store(HIT_TRANSFER_CLOSURE_BASE + ri, site.pos, r[ri]);\n\
                         }}\n\
                     }}\n\
                     {emission_code}\
                     let flags = (s.discarded ? HIT_TRANSFER_DISCARDED : 0u) | em_flag;\n\
                     hit_transfer_store(0u, site.pos, asfloat(uint4(mask, flags, asuint(lobes.x), 0u)));\n"
            )
        } else {
            format!(
                "    float4 r[{k}];\n\
                     [ForceUnroll] for (uint ri = 0u; ri < {k}u; ri++) {{ r[ri] = float4(0.); }}\n\
                     vork_surface_{prog_tag}(a, site.input_base, r);\n\
                     {canon}\n\
                     uint mask = 0u;\n\
                     [ForceUnroll] for (uint ri = 0u; ri < {k}u; ri++) {{\n\
                         if (any(asuint(r[ri]) != CAMERA_CLOSURE_DEFAULT_U4[ri])) {{\n\
                             mask |= 1u << ri;\n\
                             hit_transfer_store(HIT_TRANSFER_CLOSURE_BASE + ri, site.pos, r[ri]);\n\
                         }}\n\
                     }}\n\
                     let flags = s.discarded ? HIT_TRANSFER_DISCARDED : 0u;\n\
                     hit_transfer_store(0u, site.pos, asfloat(uint4(mask, flags, asuint(1.), 0u)));\n"
            )
        };
        let code = format!(
            "// Generated by programs.rs: standalone per-material secondary-hit evaluation unit.\n\
             import vork_constants;\n\
             import frame;\n\
             import stream;\n\
             import material;\n\
             import closure;\n\
             import surface;\n\
             import hit_eval_wavefront;\n\
             import hit_program_eval;\n\
             {extra_imports}\
             import program_{prog_tag};\n\
             [shader(\"compute\")]\n\
             [numthreads(64, 1, 1)]\n\
             void hit_program_eval(uint3 gid : SV_DispatchThreadID) {{\n\
                 PreparedHitEvalSite site;\n\
                 if (!hit_eval_prepare(gid, site)) {{ return; }}\n\
                 let v = site.v;\n\
                 let s = site.s;\n\
                 let k = site.k;\n\
                 let true_normal = coordinates_true_normal(k, s.geometric) * select(s.front_facing, 1., -1.);\n\
                 float4 a[{c}] = {{}};\n\
             {pack}\
             {eval_body}\
             }}\n"
        );
        Ok(unit.finish(code))
    }
}

struct PreparedEvalUnit<'a> {
    program: &'a Program,
    abi: Abi,
    aov_count: usize,
    c: usize,
    k: usize,
    prog_tag: &'a str,
    pack: String,
    canon: String,
    modules: Vec<(String, String)>,
    include: Vec<PathBuf>,
    inputs: Vec<vork_slang::InputIdentity>,
    identities: std::collections::BTreeMap<String, Vec<u8>>,
}

impl<'a> PreparedEvalUnit<'a> {
    fn finish(self, code: String) -> Native {
        let p = self.program;
        Native {
            requires_trace: p.capabilities.dependencies.trace,
            aov_count: self.aov_count,
            camera: Vec::new(),
            receivers: None,
            capabilities: CameraCapabilities {
                coverage: p.capabilities.opacity,
                lobes: p.capabilities.lobes,
                lit: p.capabilities.lit,
                lit_reflects: p.capabilities.lit_reflects,
                lit_reads_direction: p.capabilities.lit_reads_direction,
            },
            modules: self.modules,
            include: self.include,
            inputs: self.inputs,
            identities: self.identities,
            code,
            name: p.surface.clone(),
        }
    }
}

pub(crate) fn hit_transfer_planes() -> u32 {
    (2 + abi().closure_vec4s()).max(4) as u32
}

/// Generated `PreparedHitPrograms : IProgram` for wavefront GI and reflections
/// shade kernels, unpacking the sparse SoA closure from `hit_eval_transfer`.
pub(crate) fn hit_prepared_programs_source(has_hair: bool, physical_hair: bool) -> String {
    let unpack = abi().unpack_sparse_closure_slang(
        "o.closure",
        "v.object",
        "mask",
        |row| format!("hit_eval_transfer[(HIT_TRANSFER_CLOSURE_BASE + {}u) * plane_stride + hit_eval_sorted_pos]", row),
    );
    let hair_branch = if has_hair {
        let scattering = if physical_hair { "h2.w != 0." } else { "false" };
        format!(
            "        if ((flags & HIT_TRANSFER_IS_HAIR) != 0u) {{\n\
                         let h0 = hit_eval_transfer[1u * plane_stride + hit_eval_sorted_pos];\n\
                         let h1 = hit_eval_transfer[2u * plane_stride + hit_eval_sorted_pos];\n\
                         let h2 = hit_eval_transfer[3u * plane_stride + hit_eval_sorted_pos];\n\
                         o.hair0 = h0; o.hair1 = h1; o.is_hair = {scattering}; o.strand = v.TANGENT.xyz;\n\
                         o.closure.specular_weight = 0.; o.closure.coat_weight = 0.; o.closure.fuzz_weight = 0.;\n\
                         o.closure.base_color = h2.xyz; o.closure.base_weight = select(o.is_hair, 0., 1.);\n\
                         o.closure.base_metalness = 0.; o.closure.transmission_weight = 0.;\n\
                         o.closure.geometry_opacity = clamp(asfloat(header.w), 0., 1.);\n\
                         return o;\n\
                     }}\n"
        )
    } else {
        String::new()
    };
    format!(
        r#"
struct PreparedHitPrograms : IProgram {{
    static const bool surface = true;
    static const bool coverage = false;
    static bool mesh_request(uint program,uint instance,uint primitive,uint object,float3 location,float3 direction,float2 pixel,float3x3 inverse,bool emission,out float4 result) {{result=float4(0.);return false;}}
    static const bool lobes = true;
    static const bool lit = false;
    static const bool lit_reflects = false;
#ifdef VORK_LIT_DIRECTION
    static const bool lit_reads_direction = false;
#endif
    static bool gradient_material(uint object) {{return (material_records[material_record(object)].tag.z & REG_FLAG_SURFACE_DIFFERENTIALS) != 0u;}}
    static bool lit_material(Varying v) {{return false;}}
    static Surface apply_lit(Varying v, Surface s, Coordinates k, SurfaceLighting lighting) {{return s;}}
    static Surface apply(Varying v, Surface s, Coordinates k, Lobe lobe) {{
        let record = material_records[material_record(v.object)];
        if (record.tag.x == 0u) {{ return s; }}
        let plane_stride = hit_eval_config.y;
        let header = asuint(hit_eval_transfer[hit_eval_sorted_pos]);
        let mask = header.x;
        let flags = header.y;
        var o = s;
        o.discarded = o.discarded || ((flags & HIT_TRANSFER_DISCARDED) != 0u);
        o.weight = asfloat(header.z);
{hair_branch}        o.closure.geometry_opacity = 1.;
{unpack}
        o.closure.geometry_opacity = clamp(o.closure.geometry_opacity, 0., 1.);
        o.closure.transmission_weight = clamp(o.closure.transmission_weight, 0., 1.);
        return o;
    }}
}};
"#
    )
}

fn native_subset<'a>(
    abi: &Abi,
    programs: impl Iterator<Item = &'a Program> + Clone,
    physical_hair: bool,
    retained: impl Fn(usize, &Program) -> bool,
) -> Result<Native> {
    native_subset_with_base(abi, None, programs, physical_hair, retained)
}

fn native_subset_with_base<'a>(
    abi: &Abi,
    base_modules: Option<&[(String, String)]>,
    programs: impl Iterator<Item = &'a Program> + Clone,
    physical_hair: bool,
    retained: impl Fn(usize, &Program) -> bool,
) -> Result<Native> {
    let scattering = if physical_hair { "h[2].w!=0." } else { "false" };
    let (c, k) = (abi.context_vec4s(), abi.closure_vec4s());
    let aovs = abi.aov_count.max(1);
    let aov_count = abi.aov_count;
    let hair_k = vork_slang::HAIR_VEC4S;
    let requires_trace = programs.clone().any(|p| p.capabilities.dependencies.trace);
    let mut modules = match base_modules {
        Some(base) => base.to_vec(),
        None => abi.native_modules(),
    };
    // Standalone displacement and medium coverage compiles share this exact
    // Surface layout too, including compiles outside SlangForward.
    let constants = crate::native::SOURCES.iter().find(|(name,_)| *name=="vork_constants").unwrap().1;
    modules.push(("vork_constants".into(), format!("#ifndef VORK_AOV_COUNT\n#define VORK_AOV_COUNT {aov_count}\n#endif\n{constants}")));
    if programs.clone().any(|p| p.capabilities.hair) { modules.push(("hair_lighting".into(), include_str!("../shaders/programs/hair_lighting.slang").into())); }
    let mut include = Vec::new();
    let mut inputs:Vec<vork_slang::InputIdentity>=Vec::new();
    let mut identities=std::collections::BTreeMap::new();
    let mut imports = String::new();
    let mut cases = String::new();
    let mut aov_cases=String::new();
    let mut hair_cases = String::new();
    let mut lobe_cases = String::new();
    let mut lit_cases = String::new();
    let mut lit_reads_direction = false;
    let mut displacement_cases = String::new();
    for (i, p) in programs.clone().enumerate() {
        if !retained(i,p) {continue;}
        if let Some(identity)=&p.install_identity {
            inputs.push(identity.clone());
        }
        let tag = p
            .surface
            .strip_prefix("vork_surface_")
            .and_then(|s| s.split("_0_").next())
            .context("program surface name")?;
        // The native entry's compiler snapshot owns resolved import identity.
        modules.push((format!("program_{tag}"), p.slang.clone()));
        if let Some(input)=&p.install_identity {
            if let Some(previous)=identities.insert(format!("program_{tag}"),input.identity.clone()) {
                ensure!(previous==input.identity,"material module identifier collision");
            }
        }
        include.extend(p.include.iter().cloned());
        writeln!(imports, "import program_{tag};")?;
        if p.capabilities.hair { writeln!(hair_cases, "    case {}u: vork_surface_{tag}(a,base,r); return true;", i+1)?; } else if p.capabilities.lobes {
        writeln!(lobe_cases, "    case {}u: vork_surface_{tag}(a,base,lobe,u,r,lobes); return true;", i + 1)?;
        } else {
        writeln!(cases, "    case {}u: vork_surface_{tag}(a,base,r); return true;", i + 1)?;
        }
        if p.aov.is_some() {writeln!(aov_cases,"case {}u: vork_aov_{tag}(a,base,r); return;",i+1)?;}
        if p.capabilities.displacement {writeln!(displacement_cases, "case {}u: return asuint(vork_displace_{tag}(position,normal,time,base));",i+1)?;}
        if p.capabilities.lit_reads_direction {
            lit_reads_direction = true;
            writeln!(lit_cases, "    case {}u: {{float4 lit_input[3]={{light[0],light[1],float4(direction,0.)}}; vork_lit_{tag}(a,base,lit_input,r); return true;}}", i + 1)?;
        } else if p.capabilities.lit {
            writeln!(lit_cases, "    case {}u: vork_lit_{tag}(a,base,light,r); return true;", i + 1)?;
        }
    }
    modules.push((
        "program_dispatch".into(),
        format!(
            "// Generated by programs.rs: the scene's material programs by record tag.\n\
             {imports}\
             {PATH_NOINLINE}public bool program_dispatch(uint program, float4 a[{c}], uint base, out float4 r[{k}]) {{\n    \
             for (uint i=0u;i<{k}u;i++) {{r[i]=float4(0.);}}\n    \
             switch (program) {{\n{cases}    default: return false;\n    }}\n}}\n\
             {PATH_NOINLINE}public void aov_dispatch(uint program,float4 a[{c}],uint base,out float4 r[{aovs}]) {{r={{}};switch(program){{{aov_cases} default:return;}}}}\n"
        ),
    ));
    if !displacement_cases.is_empty() {
        modules.push(("displacement_dispatch".into(), format!("{imports}\npublic uint3 displacement_dispatch(uint program,float3 position,float3 normal,float time,uint base) {{switch(program) {{{displacement_cases} default:return uint3(0u);}}}}")));
    }
    let lobes = !lobe_cases.is_empty();
    if lobes {
        modules.push(("lobe_dispatch".into(), format!("{imports}\n// Blend programs: one lobe's closure, (weight, lobe count).\n{PATH_NOINLINE}public bool lobe_dispatch(uint program,float4 a[{c}],uint base,uint lobe,float u,out float4 r[{k}],out float4 lobes) {{for(uint i=0u;i<{k}u;i++) {{r[i]=float4(0.);}}lobes=float4(1.,1.,-1.,1.);switch(program) {{\n{lobe_cases}default:return false;}}}}")));
    }
    let lit = !lit_cases.is_empty();
    let (direction_param, direction_arg) = if lit_reads_direction {
        (",float3 direction", ",lighting.direct_direction")
    } else {
        ("", "")
    };
    if lit {
        // Inline the lighting consumer so unused Lighting inputs can prune the
        // shadow and lobe evaluation that produced them at each ray hit.
        modules.push(("lit_dispatch".into(), format!("{imports}\n// Lit stages (Shader to RGB): the closure shaded in place of the surface's.\npublic bool lit_dispatch(uint program,float4 a[{c}],uint base,float4 light[2]{direction_param},out float4 r[{k}]) {{for(uint i=0u;i<{k}u;i++) {{r[i]=float4(0.);}}switch(program) {{\n{lit_cases}default:return false;}}}}")));
    }
    let lit_reflects = programs.clone().enumerate().any(|(i,p)| retained(i,p) && p.capabilities.lit && (crate::proofs::Group::Response.disabled() || p.capabilities.lit_reflects));
    modules.push(("hair_dispatch".into(), format!("{imports}\n{PATH_NOINLINE}public bool hair_dispatch(uint program,float4 a[{c}],uint base,out float4 r[{hair_k}]) {{for(uint i=0u;i<{hair_k}u;i++) r[i]=float4(0.);switch(program) {{{hair_cases}default:return false;}}}}")));
    for (name, source) in &mut modules {
        if matches!(name.as_str(), "program_dispatch" | "lobe_dispatch" | "hair_dispatch") {
            *source = vork_slang::outline_native_material_functions(source);
        }
    }
    include.sort();
    include.dedup();
    let pack = pack_surface_context(abi);
    let coverage = programs.clone().enumerate().any(|(i,p)| retained(i,p) && (crate::proofs::Group::Coverage.disabled() || p.capabilities.opacity));
    // Blend programs unpack the requested lobe over the same defaults.
    let lobe_branch = if lobes {
        format!("    float4 lobes;\n    \
                 if (lobe_dispatch(record.tag.x,a,record.tag.w,lobe.index,lobe.u,r,lobes)) {{\n    \
                 o.closure=closure_defaults(s.closure.geometry_normal,v.TANGENT.xyz);\n{}    \
                 o.weight=lobes.x;o.lobes=uint(lobes.y);o.picked_leaf=int(lobes.z);o.picked_weight=lobes.w;\n    \
                 return o;\n    }}\n", abi.unpack_closure_slang("o.closure", "v.object") + CLAMPS)
    } else {
        String::new()
    };
    // The lit stage sees the surface stage's context: its shading normal, not the program's.
    // Clay can keep the program for coverage while omitting the lit input fields.
    let lit_stage = if lit {
        format!("    #ifdef VORK_SKIP_LIT\n    return s;\n    #else\n    \
                 surface_material_context(v,k);\n    \
                 let true_normal=coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);\n    \
                 let record=material_records[material_record(v.object)];\n    \
                 var base=s;base.closure.geometry_normal=s.normal;\n    \
                 float4 a[{c}]={{}};\n{}    \
                 float4 light[2]={{float4(lighting.color,lighting.alpha),float4(lighting.direct,0.)}};\n    \
                 float4 r[{k}];\n    \
                 if (!lit_dispatch(record.tag.x,a,record.tag.w,light{direction_arg},r)) {{return s;}}\n    \
                 var o=s;o.weight=1.;o.lobes=1u;\n    \
                 o.closure=closure_defaults(s.normal,v.TANGENT.xyz);\n{}    \
                 // Coverage stays the surface stage's; the result does not refract.\n    \
                 o.closure.geometry_opacity=s.closure.geometry_opacity;o.closure.transmission_weight=0.;\n    \
                 return o;\n    #endif\n",
            pack.replace("s.closure.geometry_normal", "base.closure.geometry_normal"),
            abi.unpack_closure_slang("o.closure", "v.object"))
    } else {
        "    return s;\n".into()
    };
    let lit_programs = programs
        .enumerate()
        .filter(|(i, p)| retained(*i,p) && p.capabilities.lit)
        .map(|(i, _)| format!("case {}u: return true;", i + 1))
        .collect::<String>();
    let code = format!(
        "import vork_constants;\nimport material;\nimport frame;\nimport stream;\nimport closure;\nimport surface;\nimport program_dispatch;\nimport hair_dispatch;\n{}{}\
         struct Programs : IProgram {{\n\
         static const bool surface = true;\n\
         static const bool coverage = {coverage};\n\
         static bool mesh_request(uint program,uint instance,uint primitive,uint object,float3 location,float3 direction,float2 pixel,float3x3 inverse,bool emission,out float4 result) {{result=float4(0.);return false;}}\n\
         static const bool lobes = {lobes};\n\
         #ifdef VORK_SKIP_LIT\n\
         static const bool lit = false;\n\
         #ifdef VORK_LIT_DIRECTION\n\
         static const bool lit_reads_direction = false;\n\
         #endif\n\
         #else\n\
         static const bool lit = {lit};\n\
         #ifdef VORK_LIT_DIRECTION\n\
         static const bool lit_reads_direction = {lit_reads_direction};\n\
         #endif\n\
         #endif\n\
         static const bool lit_reflects = {lit_reflects};\n\
         static bool gradient_material(uint object) {{return (material_records[material_record(object)].tag.z & REG_FLAG_SURFACE_DIFFERENTIALS) != 0u;}}\n\
         static bool lit_material(Varying v) {{switch (material_records[material_record(v.object)].tag.x) {{{lit_programs} default: return false;}}}}\n\
         static Surface apply_lit(Varying v, Surface s, Coordinates k, SurfaceLighting lighting) {{\n{lit_stage}}}\n\
         static Surface apply(Varying v, Surface s, Coordinates k, Lobe lobe) {{\n    \
         let true_normal=coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);\n    \
         let record=material_records[material_record(v.object)];\n    \
         if (record.tag.x==0u) {{return s;}}\n    \
         float4 a[{c}]={{}};\n{pack}    \
         var o=s;\n    \
         float4 aovs[{aovs}];if ({aov_count}u!=0u) aov_dispatch(record.tag.x,a,record.tag.w,aovs);\n    \
         o.aovs=aovs;\n    \
         float4 h[{hair_k}];\n    \
         if (hair_dispatch(record.tag.x,a,record.tag.w,h)) {{o.hair0=h[0];o.hair1=h[1];o.is_hair={scattering};o.strand=v.TANGENT.xyz;o.closure.specular_weight=0.;o.closure.coat_weight=0.;o.closure.fuzz_weight=0.;o.closure.base_color=h[2].xyz;o.closure.base_weight=select(o.is_hair,0.,1.);o.closure.base_metalness=0.;o.closure.transmission_weight=0.;return o;}}\n    \
         float4 r[{k}];\n{lobe_branch}    \
         if (!program_dispatch(record.tag.x,a,record.tag.w,r)) {{return o;}}\n    \
         // OpenPBR defaults in the unperturbed frame, then the program's fields.\n    \
         o.closure=closure_defaults(s.closure.geometry_normal,v.TANGENT.xyz);\n{}    \
         return o;\n}}\n}};\n",
        if lobes { "import lobe_dispatch;\n" } else { "" },
        if lit { "import lit_dispatch;\n" } else { "" },
        abi.unpack_closure_slang("o.closure", "v.object") + CLAMPS
    );
    Ok(Native { requires_trace, aov_count, camera:Vec::new(), receivers:None, capabilities: CameraCapabilities { coverage, lobes, lit, lit_reflects, lit_reads_direction }, modules, include, inputs, identities, code, name:String::new() })
}

#[cfg(test)]
mod help_tests {
    use super::*;

    #[test]
    fn export_buffer_replacement_keeps_dense_material_grid() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let path = base.join("density.bin");
        std::fs::write(&path, 0.25f32.to_le_bytes())?;
        let ordinary = v2::Scene::from_json(br#"{
            "version": 2, "nodes": [{"type": "camera", "name": "camera"}],
            "buffers": {"density": {"type": "f32", "file": "density.bin", "dims": [1, 1, 1]}}
        }"#)?;
        let mut admitted = std::sync::Arc::new(ordinary.clone());
        crate::capture_export_inputs(&mut admitted, base, &Default::default(), &Default::default())?;

        let layout = vork_slang::InputLayout {
            fields: vec![vork_slang::InputField {
                name: "volume".into(),
                ty: vork_slang::Type::FloatGrid,
                offset: 1,
                enumeration: None,
                range: None,
            }],
            words: 2,
        };
        let inputs = [("volume".into(), serde_json::json!({"grid": "density"}))].into();
        let density = |scene| -> anyhow::Result<f32> {
            let words = pack_inputs(&layout, &inputs, scene, base, |_, _| {
                anyhow::bail!("unexpected resource")
            })?;
            Ok(f32::from_bits(words[words[1] as usize + 6]))
        };
        let replacement = base.join("next.bin");
        std::fs::write(&replacement, 1.0f32.to_le_bytes())?;
        std::fs::rename(replacement, path)?;
        assert_eq!(density(&ordinary)?, 1.0);
        assert_eq!(density(&admitted)?, 0.25);
        Ok(())
    }

    /// A grid a sparse carrier publishes is read through the frame table's
    /// sparse region, so a material packs only an empty sparse descriptor
    /// and its range; an ordinary dense grid keeps its cells after the header.
    #[test]
    fn sparse_published_grids_pack_no_cells() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut value = vork_std::sim::evaluate("smoke", &serde_json::json!({
            "scene": {"version": 2, "nodes": [{"type": "camera", "name": "camera"}]},
            "options": {"name": "gas", "dt": 1.0 / 96.0,
                "sources": [
                    {"shape": "sphere", "center": [0, 0, 0], "radius": 0.2, "field": "density", "operation": "add", "value": 4},
                    {"shape": "sphere", "center": [0, 0, 0], "radius": 0.2, "field": "temperature", "operation": "add", "value": 2880},
                    {"shape": "sphere", "center": [0, 0, 0], "radius": 0.2, "field": "fuel", "operation": "add", "value": 1}
                ],
                "domain": {"center": [0, 0, 0], "size": [1, 1, 1], "voxel_size": 0.125}},
        }).to_string())?["scene"].clone();
        value["buffers"]["plain"] = serde_json::json!({"type": "f32", "dims": [8, 8, 8]});
        let scene: v2::Scene = vork_scene::v2::from_test_value(value)?;
        let published = scene.geometry.values().find_map(|g| g.tile_grid.as_ref().and(g.attributes.get("density"))).context("smoke density")?;
        let layout = vork_slang::InputLayout {
            fields: vec![vork_slang::InputField { name: "volume".into(), ty: vork_slang::Type::FloatGrid, offset: 1,
                enumeration: None, range: None }],
            words: 2,
        };
        let words = |scene: &v2::Scene, grid: &str| pack_inputs(&layout, &[("volume".into(), serde_json::json!({"grid": grid}))].into(),
            scene, dir.path(), |_, _| anyhow::bail!("unexpected resource"));
        assert_eq!(words(&scene, "plain")?.len(), 2 + 6 + 512, "header and cells");

        let published = published.clone();
        let mut scene = scene;
        let buffer = scene.buffers.get_mut(&published).unwrap();
        buffer.data = None;
        buffer.dims = Some([64, 64, 64]);
        let (packed, peak) = crate::test_heap::peak(|| words(&scene, &published));
        assert_eq!(packed?[2..], [0, 0, 0]);
        assert!(peak < 16 * 1024, "packing allocated {peak} bytes for an implicit zero grid");

        let buffer = scene.buffers.get_mut(&published).unwrap();
        buffer.dims = Some([2, 1, 1]);
        buffer.data = Some(vec![(-4).into(), 1.into()]);
        assert_eq!(words(&scene, &published)?[2..], [0, (-4f32).to_bits(), 1f32.to_bits()]);

        std::fs::write(dir.path().join("density.bin"), [2f32.to_le_bytes(), 5f32.to_le_bytes()].concat())?;
        let buffer = scene.buffers.get_mut(&published).unwrap();
        buffer.data = None;
        buffer.file = Some("density.bin".into());
        assert_eq!(words(&scene, &published)?[2..], [0, 0, 5f32.to_bits()]);

        scene.buffers.get_mut(&published).unwrap().file = None;
        scene.generated_buffer_words.insert(published.clone(), vec![(-2f32).to_bits(), 3f32.to_bits()].into());
        assert_eq!(words(&scene, &published)?[2..], [0, (-2f32).to_bits(), 3f32.to_bits()]);
        Ok(())
    }

    #[test]
    fn parallel_diagnostics_follow_input_order() {
        if std::thread::available_parallelism().map_or(1, usize::from) < 2 { return; }
        let second_started = std::sync::atomic::AtomicBool::new(false);
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let error = parallel_map_with_limit(&[0, 1, 2], 2, |i| -> Result<()> {
            if *i == 0 {
                while !second_started.load(std::sync::atomic::Ordering::Acquire) { std::thread::yield_now(); }
            }
            crate::warnings::dropped("test", serde_json::json!(i), "test warning".into());
            match i {
                0 => Ok(()),
                1 => {
                    second_started.store(true, std::sync::atomic::Ordering::Release);
                    anyhow::bail!("first error")
                }
                _ => anyhow::bail!("later error"),
            }
        }).unwrap_err();
        let order: Vec<_> = warnings.snapshot().into_iter().map(|warning| warning.requested).collect();
        assert_eq!(order, [0, 1, 2].map(|index| serde_json::json!(index)));
        assert_eq!(vork_scene::v2::diagnostics::primary(&error).root_cause().to_string(), "first error");
        assert_eq!(error.to_string(), "first error\nlater error");
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn surface_buffers_read_frame_outputs_after_simulation() -> Result<()> {
        use serde_json::json;
        let r = crate::test_renderer()?;
        let mut doc = json!({
            "version":2, "render":{"resolution":[64,32],"fps":4,"duration":1},
            "buffers":{
                "position":{"type":"vec3","data":[[-0.5,-0.5,0],[0.5,-0.5,0],[0,0.5,0]]},
                "red":{"type":"vec3","data":[[0,0,0]]},
                "output":{"type":"vec3","data":[[0,0,0]]},
                "green":{"type":"vec3","data":[[0,1,0]]}
            },
            "geometry":{"tri":{"attributes":{"POSITION":"position"}}},
            "programs":{
                "init":{"schedule":"simulation","dispatch":1,"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i){value_store(0,float3(1,0,0));}"},
                "copy":{"schedule":"frame","dispatch":1,"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i){dst_store(0,src_load(0));}"},
                "paint":{"source":"struct Inputs {}; Closure surface(ShadingContext c,Inputs i){return unlit(color_load(color_count-1)+color_load(color_count));}"}
            },
            "simulation":{"t0":0,"dt":0.25,"seed":1,"state":["red"],"init":["init"],"steps":["init"]},
            "materials":{
                "init":{"program":"init","inputs":{"value":{"buffer":"red"}}},
                "copy":{"program":"copy","inputs":{"src":{"buffer":"red"},"dst":{"buffer":"output"}}},
                "left":{"program":"paint","inputs":{"color":{"buffer":"output"}}},
                "right":{"program":"paint","inputs":{"color":{"buffer":"green"}}}
            },
            "nodes":[
                {"type":"camera","name":"camera","translation":[0,0,3],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":3}}},
                {"type":"mesh","geometry":"tri","translation":[-0.75,0,0],"materials":["left"]},
                {"type":"mesh","geometry":"tri","translation":[0.75,0,0],"materials":["right"]}
            ]
        });
        for integrator in ["path","raster"] {
            v2::replace_integrator(&mut doc, json!({"integrator":integrator,"samples":1,"denoiser":null}));
            let installed = r.install(v2::from_test_value(doc.clone())?, Path::new("."))?;
            let mut frame = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            frame.submit(&installed, &r, 0.25)?;
            let image = frame.collect(&r)?.linear_rgba.context("linear buffer witness")?;
            for (side, channel) in [(0,0),(1,1)] {
                let visible = image.iter().enumerate().filter(|(i, _)| (i % 64) / 32 == side)
                    .any(|(_, pixel)| pixel[channel] > 0.5 && pixel[1-channel] < 0.01);
                assert!(visible, "{integrator}: missing channel {channel} on side {side}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn surfaces_share_typed_buffer_code_and_have_read_only_access() -> Result<()> {
        let scene: v2::Scene = v2::from_test_value(serde_json::json!({
            "version":2, "nodes":[],
            "buffers":{"a":{"type":"vec4","data":[[1,2,3,4]]},"b":{"type":"vec4","data":[[0,0,0,0],[1,1,1,1]]}},
            "materials":{
                "one":{"program":"paint","inputs":{"events":{"buffer":"a"}}},
                "two":{"program":"paint","inputs":{"events":{"buffer":"b"}}}
            },
            "programs":{"paint":{"source":"struct Inputs {};"}}
        }))?;
        let first = SurfaceSource::material(&scene.materials["one"]);
        let second = SurfaceSource::material(&scene.materials["two"]);
        assert_eq!(first.buffer_header(&scene)?, second.buffer_header(&scene)?);
        let compiler = first.compiler(&scene, &Compiler::discover())?;
        let source = "import vork; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) {return unlit(events_load(events_count-1).xyz);} Closure lit(ShadingContext c, Inputs i, Lighting l) {return unlit(events_load(0).xyz);}";
        let origin = Path::new("surface-buffer.slang");
        let program = compiler.compile_surface(&abi(), source, origin, "bound")?;
        assert!(program.capabilities.lit);
        let invalid = source.replace("return unlit(events_load(0)", "events_store(0,float4(0));return unlit(events_load(0)");
        let error = compiler.compile_surface(&abi(), &invalid, origin, "readonly").err().context("surface accepted a buffer write")?;
        assert!(format!("{error:#}").contains("events_store"), "{error:#}");
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn volume_receivers_retain_coverage_ids_hair_and_shader_capacity() -> Result<()> {
        let compiler=Compiler::discover();let abi=abi();
        let bodies=[
            "Blend surface(ShadingContext ctx,Inputs i) {Closure c={};Blend s=add(c,c);s=add(s,s);return add(s,s);}",
            "Closure surface(ShadingContext ctx,Inputs i) {Closure c={};c.geometry_opacity=i.value;return c;}",
            "Hair surface(ShadingContext ctx,Inputs i) {Hair h={};return h;}",
            "Closure surface(ShadingContext ctx,Inputs i) {Closure c={};c.base_color=float3(.314159);return c;}",
        ];
        let programs=bodies.iter().enumerate().map(|(i,body)|compiler.compile_surface(&abi,
            &format!("import vork;struct Inputs {{float value;}};{body}"),Path::new("receiver-program.slang"),&format!("receiver{i}")))
            .collect::<Result<Vec<_>>>()?;
        assert!(!programs[0].capabilities.opacity && !programs[3].capabilities.opacity);
        assert!(programs[1].capabilities.opacity && programs[2].capabilities.hair);
        assert_eq!(programs[0].capabilities.blend_lobes,Some(8));
        let receivers=native(&abi,&programs,true,true)?;
        for (i,p) in programs.iter().enumerate() {
            assert_eq!(receivers.modules.iter().any(|(_,s)|s.starts_with(&p.slang)),i==1 || i==2);
        }
        let dispatch=&receivers.modules.iter().find(|(name,_)|name=="program_dispatch").unwrap().1;
        assert!(dispatch.contains("case 2u:"));
        assert!(!dispatch.contains("case 1u:") && !dispatch.contains("case 4u:"));
        let hair=&receivers.modules.iter().find(|(name,_)|name=="hair_dispatch").unwrap().1;
        assert!(hair.contains("case 3u:"));
        for (name,text) in abi.native_modules() {
            assert_eq!(receivers.modules.iter().find(|(n,_)|*n==name).unwrap().1,text);
        }
        Ok(())
    }
    /// Programs may set the coat's shading normal. Unset or set to the unperturbed normal,
    /// the coat shades the same; tilted away from the half vector, its highlight
    /// falls. Before the ABI exposed it, install failed with
    /// "'geometry_coat_normal' is not a member of 'Closure'".
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    #[cfg(vork_private_tests)]
    fn programs_shade_their_coat_normal() -> Result<()> {
        let r = crate::test_renderer()?;
        let render=|integrator:&str,coat_normal:&str|->Result<[f32;3]> {
            let mut scene:serde_json::Value=vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"), include_str!("../tests/presets/analytic-7fefd52a.json"))?;
            scene["animation"]=serde_json::json!([]);
            scene["render"]=serde_json::json!({"resolution":[8,8],"settings":{"integrator":integrator,"denoiser":null,"samples":4}});
            // The orthographic camera sees only the unit box's front face (+Z);
            // the sun shines along the view, so the half vector is the face normal.
            let mut camera=scene["nodes"][0].clone();camera["material"]["inputs"]["ortho_scale"]=serde_json::json!(0.5);
            scene["nodes"]=serde_json::json!([camera,scene["nodes"][1].clone(),
                {"name":"sun","type":"light","shape":"sun","energy":3}]);
            scene["nodes"][1]["materials"]=serde_json::json!(["coat"]);
            scene["programs"]=serde_json::json!({"coat":{"source":format!("import vork; struct Inputs {{}}; Closure surface(ShadingContext ctx,Inputs i) {{Closure c={{}};c.base_weight=0.;c.specular_weight=0.;c.coat_weight=1.;c.coat_roughness=.3;c.coat_ior=1.5;{coat_normal}return c;}}")}});
            scene["materials"]=serde_json::json!({"coat":{"program":"coat"}});
            crate::path_medium_tests::mean_color(&r,scene)
        };
        for integrator in ["raster","path"] {
            let unset=render(integrator,"")?;
            let unperturbed=render(integrator,"c.geometry_coat_normal=ctx.NORMAL;")?;
            // 30 degrees off the half vector: far outside a roughness .3 GGX lobe.
            let tilted=render(integrator,"c.geometry_coat_normal=ctx.NORMAL*cos(radians(30.))+float3(1.,0.,0.)*sin(radians(30.));")?;
            eprintln!("{integrator}: unset {unset:?} unperturbed {unperturbed:?} tilted {tilted:?}");
            for channel in 0..3 {
                assert!(unset[channel]>0.05,"{integrator}: no coat highlight {unset:?}");
                assert!((unset[channel]-unperturbed[channel]).abs()<=1e-3*unset[channel],"{integrator}: unset {unset:?} vs unperturbed {unperturbed:?}");
                assert!(tilted[channel]<0.5*unset[channel],"{integrator}: tilted {tilted:?} vs unset {unset:?}");
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn camera_programs_deduplicate_and_keep_independent_content() -> Result<()> {
        let mut r = crate::test_renderer()?;
        let cache = tempfile::tempdir()?;
        r.disk_cache = disk_cache::Store::for_test(cache.path().to_owned());
        let source = "import vork; struct Inputs {float value=0.25;}; Closure surface(ShadingContext ctx,Inputs i) {Closure c;c.base_color=float3(i.value);return c;}";
        let mut scene:v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({"version":2,"nodes":[],
            "programs":{"a":{"source":source},"duplicate":{"source":source},"z":{"source":source.replace("i.value)","i.value*0.5)")}},
            "materials":{"a":{"program":"a"},"duplicate":{"program":"duplicate","inputs":{"value":0.75}},"z":{"program":"z"}}
        }))?;
        let install=|scene:&v2::Scene|->Result<Programs> {
            let instances=scene.materials.keys().map(|name|Ok(instance(scene,name)?.map(|p|(name.as_str(),p)))).collect::<Result<Vec<_>>>()?;
            let base = Path::new(".");
            Ok(super::install(&r,scene,instances.iter().flatten().map(|(name,p)|(*name,p)),base,false)?.unwrap())
        };
        // Mesh stage discovery must also deduplicate aliases before compiling.
        scene.nodes=vork_scene::v2::from_test_value(serde_json::json!([
            {"type":"mesh","geometry":"unused","materials":["a","duplicate","z"]}
        ]))?;
        let before=crate::timing::creations(&r.device).len();
        let stages=mesh_stages(&r,&scene,Path::new("."))?;
        assert!(stages.values().all(|stage|stage.surface && !stage.medium));
        let creations=crate::timing::creations(&r.device);
        assert_eq!(creations[before..].iter().filter(|c|c.kind=="Slang").count(),2);
        // Repeating stage discovery against the warm cache performs no Slang work.
        let before_warm = creations.len();
        let warm_stages = mesh_stages(&r, &scene, Path::new("."))?;
        assert_eq!(warm_stages, stages);
        let warm_creations = crate::timing::creations(&r.device);
        assert_eq!(warm_creations[before_warm..].iter().filter(|c| c.kind == "Slang").count(), 0);
        scene.nodes.clear();
        let first=install(&scene)?;
        assert_eq!(first.compiled.len(),2,"identical source and input layouts share a program");
        assert_eq!(first.instances[instance_key(&instance(&scene,"a")?.unwrap())],first.instances[instance_key(&instance(&scene,"duplicate")?.unwrap())]);
        let identities = first.compiled.iter().map(|p| &p.install_identity.as_ref().unwrap().identity);
        assert!(identities.is_sorted(), "dispatch order follows compiler input identity");
        let z = first.instances[instance_key(&instance(&scene,"z")?.unwrap())];
        let unchanged=first.native.as_ref().unwrap().camera[z].clone();
        scene.programs.get_mut("a").unwrap().source=Some(source.replace("i.value)","i.value*0.8)"));
        let edited=install(&scene)?;
        let index=edited.instances[instance_key(&instance(&scene,"z")?.unwrap())];
        let after=&edited.native.as_ref().unwrap().camera[index];
        assert_eq!(unchanged.code,after.code);
        assert_eq!(unchanged.modules,after.modules,"editing another program, even renumbering ids, keeps native artifact content");
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn source_support_comes_only_from_surface_emission() -> Result<()> {
        let compiler=Compiler::discover();let abi=abi();
        for (body,lit,expected) in [
            ("return unlit(float3(0.));", "", false),
            ("return unlit(float3(1.));", "", true),
            ("return unlit(float3(10.),0.);", "", false),
            ("return unlit(float3(0.));", "Closure lit(ShadingContext c,Inputs i,Lighting l) {return unlit(float3(10.));}", false),
            ("return unlit(float3(i.strength));", "", true),
        ] {
            let source=format!("struct Inputs {{float strength=0.;}}; Closure surface(ShadingContext c,Inputs i) {{{body}}} {lit}");
            let program=compiler.compile_surface(&abi,&source,Path::new("source-support.slang"),"support")?;
            assert_eq!(program.capabilities.emission,expected,"{source}");
            if body.contains("i.strength") {
                let words=program.inputs.effect_words(&vork_scene::v2::from_test_value(serde_json::json!({"strength":0.}))?,&Default::default())?;
                assert!(!program.effect_probe()?.capabilities(&words).emission);
            }
        }
        for body in ["return blend(unlit(float3(0.)),unlit(float3(1.)),.5);", "return add(unlit(float3(0.)),unlit(float3(c.time)));"] {
            let source=format!("struct Inputs {{}}; Blend surface(ShadingContext c,Inputs i) {{{body}}}");
            let program=compiler.compile_surface(&abi,&source,Path::new("blend-source.slang"),"blendsource")?;
            assert!(program.capabilities.emission);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn source_emission_retains_only_real_time_dependencies() -> Result<()> {
        let compiler=Compiler::discover();let abi=abi();
        for (expression,timed) in [("float3(1.)",false),("float3(1.+ctx.time)",true)] {
            let source=format!("import vork; struct Inputs {{}}; Closure surface(ShadingContext ctx,Inputs inputs) {{return unlit({expression});}}");
            let program=compiler.compile_surface(&abi,&source,Path::new("emission-domain.slang"),"sourceemission")?;
            assert!(program.capabilities.emission);
            assert_eq!(program.capabilities.dependencies.time,timed);
            assert!(!program.capabilities.dependencies.camera);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn documented_stages_compile_against_the_renderer_abi() -> Result<()> {
        // One minimal module per stage the programs help page lists; the page must list each stage.
        const STAGES: &[(&str, &str)] = &[
            ("surface", r#"import vork;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; return c; }
"#),
            ("displace", r#"import vork;
struct Inputs { Attribute<float> height; float scale = 0.02; };
float3 displace(DisplacementContext ctx, Inputs inputs) {
    return ctx.NORMAL * read_attribute(inputs.height, ctx) * inputs.scale;
}
Closure surface(ShadingContext ctx, Inputs inputs) { return {}; }
"#),
            ("surface (Hair)", r#"import vork;
struct Inputs {};
Hair surface(ShadingContext ctx, Inputs inputs) { Hair h = {}; return h; }
"#),
            ("surface (Blend)", r#"import vork;
struct Inputs { float weight = .5; };
Blend surface(ShadingContext ctx, Inputs inputs) {
    Closure paint = {}; paint.base_color = float3(.6, .05, .02);
    Closure metal = {}; metal.base_metalness = 1.; metal.specular_roughness = .1;
    return blend(paint, metal, inputs.weight);
}
"#),
            ("aov", r#"import vork;
struct Inputs { Aov mask; };
Closure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; return c; }
void aov(ShadingContext ctx, Inputs inputs, inout AovOutputs output) {
    write_aov(output, inputs.mask, 1.);
}
"#),
            ("lit", r#"import vork;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; return c; }
Closure lit(ShadingContext ctx, Inputs inputs, Lighting light) {
    return unlit(dot(light.color, float3(.2126, .7152, .0722)) < .2 ? float3(.1) : float3(.8));
}
"#),
            ("medium", r#"import vork;
struct Inputs {};
MediumCoefficients medium(MediumContext ctx, Inputs inputs) { MediumCoefficients m = {}; return m; }
"#),
            ("environment", r#"import vork;
struct Inputs {};
float3 environment(EnvironmentContext ctx, Inputs inputs) { return float3(.1); }
"#),
            ("composite", r#"import vork;
struct Inputs {};
float4 composite(CompositeContext ctx, Inputs inputs) { return compositor_sample(ctx.uv); }
"#),
            ("view", r#"import vork;
struct Inputs {};
import std.view; ViewResult view(ViewContext ctx, Inputs inputs) { return finish_view(ctx.color / (1. + ctx.color),ctx,1.); }
"#),
            ("compute", r#"import vork;
struct Inputs {};
void compute(ComputeContext ctx, Inputs inputs) {}
"#),
        ];
        let compiler=Compiler::discover();
        let abi=abi();
        let page=include_str!("../../../docs/help/programs.md");
        for (count,(stage,source)) in STAGES.iter().enumerate() {
            let name=stage.split(' ').next().unwrap();
            ensure!(name=="medium" || page.contains(&format!(" {name}(")),"programs help does not list stage {name}");
            let tag=format!("help{count}");
            let origin=PathBuf::from(format!("help-{stage}.slang"));
            match *stage {
                "surface" | "surface (Blend)" | "surface (Hair)" | "aov" | "lit" | "displace" => compiler.compile_surface(&abi,source,&origin,&tag).map(|_|())?,
                "medium" => compiler.compile_medium(&abi,source,&origin,&tag).map(|_|())?,
                "environment" => compiler.compile_environment(&abi,source,&origin,&tag).map(|_|())?,
                "composite" => compiler.compile_composite(&abi,source,&origin,&tag).map(|_|())?,
                "view" => compiler.compile_display(&abi,source,&origin,&tag).map(|_|())?,
                "compute" => compiler.compile_compute(source,&origin,crate::compute::CONTEXT_BINDINGS,1).map(|_|())?,
                _ => anyhow::bail!("unknown documented stage {stage}"),
            }
        }
        Ok(())
    }
}

/// Bind reflected numeric words to the same ordered track evaluator as nodes.
/// Resource handles and enums select structure and cannot be interpolated.
pub(crate) fn bind_inputs(
    plan: &mut crate::animation::Plan,
    material: &str,
    layout: &vork_slang::InputLayout,
    words: &mut [u32],
    base: usize,
    offset: f32,
) -> Result<()> {
    bind_input_words(plan, material, layout, words, base, offset, false)
}
pub(crate) fn bind_input_words(
    plan: &mut crate::animation::Plan, material: &str, layout: &vork_slang::InputLayout,
    words: &mut [u32], base: usize, offset: f32, discrete: bool,
) -> Result<()> {
    let tracks = plan.material_inputs().into_iter().filter(|(name, _)| name == material);
    bind_input_tracks(plan, tracks, layout, words, base, offset, discrete)
}

pub(crate) fn bind_input_tracks(
    plan: &mut crate::animation::Plan, tracks: impl Iterator<Item = (String, String)>,
    layout: &vork_slang::InputLayout, words: &mut [u32], base: usize, offset: f32, discrete: bool,
) -> Result<()> {
    for (name, input) in tracks {
        let (index, field) = layout.fields.iter().enumerate().find(|(_, f)| f.name == input)
            .with_context(|| format!("track materials.{name}.inputs.{input}: unknown program input"))?;
        ensure!((discrete || field.enumeration.is_none()) && (matches!(field.ty, vork_slang::Type::Float | vork_slang::Type::Vector(_) | vork_slang::Type::Int | vork_slang::Type::Uint) || (discrete && field.ty == vork_slang::Type::Bool)),
            "track materials.{name}.inputs.{input}: resource handles, booleans and enums are structural program inputs");
        let value: Vec<f32> = words[field.offset..field.offset + field.ty.words()].iter().map(|&w| match field.ty {
            vork_slang::Type::Int => w as i32 as f32,
            vork_slang::Type::Uint => w as f32,
            _ => f32::from_bits(w),
        }).collect();
        let enum_tokens = field.enumeration.as_ref().map(|e| e.cases.iter().map(|c| c.to_ascii_lowercase()).collect::<Vec<_>>());
        let default = if let Some(tokens) = &enum_tokens {
            crate::animation::Sample::String(tokens[words[field.offset] as usize].clone().into())
        } else if field.ty == vork_slang::Type::Bool {
            crate::animation::Sample::Bool(words[field.offset] != 0)
        } else { crate::animation::Sample::numeric(value) };
        words[index / 32] |= 1 << (index % 32);
        plan.bind_material(&(name, input), vec![crate::animation::MaterialBinding {
            slot: base + field.offset, parameter: usize::MAX, storage: Some(field.ty),
            default, enum_tokens, offset,
        }])?;
    }
    Ok(())
}

pub(crate) fn sample_words(value: &crate::animation::Sample, binding: &crate::animation::MaterialBinding) -> Vec<u32> {
    let ty = binding.storage.unwrap();
    let value = match value {
        crate::animation::Sample::Numeric(value) => value,
        crate::animation::Sample::Bool(value) => return vec![u32::from(*value)],
        crate::animation::Sample::Style(_) => unreachable!("CSS/SVG channels do not bind material inputs"),
                crate::animation::Sample::String(value) => return vec![binding.enum_tokens.as_ref().unwrap().iter().position(|v| v == value.as_ref()).unwrap() as u32],
    };
    value.iter().map(|&v| match ty {
        vork_slang::Type::Int => (v as i32) as u32,
        vork_slang::Type::Uint => v as u32,
        _ => v.to_bits(),
    }).collect()
}

/// Standalone word consumers (environment and compute) retain the common plan,
/// binding only their own instance. There is no alternate interpolation path.
pub(crate) struct InputAnimation {
    plan: crate::animation::Plan,
}
impl InputAnimation {
    /// On its own, reading any media the plan needs itself.
    #[cfg(test)]
    pub(crate) fn new(scene: &v2::Scene, base: &Path, material: &str, layout: &vork_slang::InputLayout, words: &mut [u32]) -> Result<Option<Self>> {
        Self::with_discrete(scene, base, material, layout, words, false, &Default::default())
    }
    /// Within a document open: the plan reads media through the sources that open read.
    pub(crate) fn new_in(scene: &v2::Scene, base: &Path, material: &str, layout: &vork_slang::InputLayout, words: &mut [u32], opened: &crate::footage::Opened) -> Result<Option<Self>> {
        Self::with_discrete(scene, base, material, layout, words, false, opened)
    }
    pub(crate) fn with_discrete(scene: &v2::Scene, base: &Path, material: &str, layout: &vork_slang::InputLayout, words: &mut [u32], discrete: bool, opened: &crate::footage::Opened) -> Result<Option<Self>> {
        if !crate::materials::animated_inputs(scene)?.contains_key(material) { return Ok(None); }
        let mut plan = crate::animation::Plan::compile_in(scene, base, None, opened)?;
        bind_input_words(&mut plan, material, layout, words, 0, 0., discrete)?;
        Ok(Some(Self { plan }))
    }
    pub(crate) fn identity(&self) -> blake3::Hash { self.plan.input_identity() }
    pub(crate) fn words_request(&self, request:&vork_time::Request, time:f32, words:&mut [u32])->Result<()> {
        let mut samples=self.plan.samples();
        self.plan.sample_material_request(request,time,0.,&mut samples)?;
        for (binding,value) in self.plan.material_values(&samples,0.) {
            let value=sample_words(value,binding);
            words[binding.slot..binding.slot+value.len()].copy_from_slice(&value);
        }
        Ok(())
    }
    pub(crate) fn words(&self, time: f32, words: &mut [u32]) {
        let mut samples = self.plan.samples();
        self.plan.sample_material_offset(time, 0., &mut samples);
        for (binding, value) in self.plan.material_values(&samples, 0.) {
            let value = sample_words(value, binding);
            words[binding.slot..binding.slot + value.len()].copy_from_slice(&value);
        }
    }
}

#[cfg(test)]
mod bundled_origin_tests {
    use super::*;
    #[test]
    #[ignore = "requires pinned Slang"]
    fn mixed_surface_compute_installs_bugbash_file() -> Result<()> {
        let base=Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mixed-programs");
        for name in ["scene.json","geometry-scene.json"] {
            Renderer::check(&base.join(name),&vork_scene::Profile::load("std/final")?,false)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn mixed_surface_compute_discovers_and_compiles_surface() -> Result<()> {
        // BB039/BB055: pins.slang combines surface(), compute(), typed buffer
        // accessors and a Geometry input in one authored module.
        let mut scene = crate::test_scene(serde_json::json!({
            "version":2,"nodes":[{"type":"camera","name":"camera"}],"render":{},
            "buffers":{"p":{"type":"vec3","data":[[0.,0.,0.]]}},
            "materials":{"mixed":{"program":"mixed","inputs":{"positions":{"buffer":"p"}}}},
            "programs":{"mixed":{"source":"struct Inputs { Geometry paddle; }; Closure surface(ShadingContext c, Inputs i){return unlit(float3(.2,.4,.6));} void compute(ComputeContext c, Inputs i){positions_store(c.id.x,positions_load(c.id.x)+geometry_POSITION_load(i.paddle,0u));}","dispatch":1,"schedule":"install"}}
        }),Path::new("."))?;
        let (source,origin)=material_source(&scene,Path::new("."),"mixed")?;
        let compiler=Compiler::discover();
        compiler.prepare_program(&abi(),&source,&origin)?;
        let (stages,_)=compiler.stages(&abi(),&source,&origin)?;
        assert!(stages.contains("surface") && stages.contains("compute"));
        compiler.compile_surface(&abi(),&source,&origin,"mixedsurface")?;
        let mut alias=scene.programs["mixed"].clone();
        alias.dispatch=None;
        alias.schedule=None;
        scene.programs.insert("surface_alias".into(),alias);
        let (source,origin)=material_source(&scene,Path::new("."),"surface_alias")?;
        compiler.compile_surface(&abi(),&source,&origin,"mixedalias")?;
        let invalid=source.replace("float3(.2,.4,.6)","positions_load(0u)");
        assert!(compiler.compile_surface(&abi(),&invalid,&origin,"invalidsurface").is_err(),
            "compute-only accessors must not acquire surface implementations");
        Ok(())
    }


    fn launch_analysis_names<'a>(scene: &'a v2::Scene, stages: &std::collections::BTreeMap<String, Stages>, computed: bool) -> Vec<&'a str> {
        launch_analysis_programs(scene, stages, computed).into_iter().map(|source| source.program).collect()
    }

    #[test]
    fn launch_analysis_keeps_failures_in_traversal_order() -> Result<()> {
        let renderer = pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let mut scene = crate::test_scene(serde_json::json!({
            "version":2,
            "programs":{"a":{"file":"missing-second.slang"},"z":{"file":"missing-first.slang"}},
            "materials":{"first":{"program":"z"},"second":{"program":"a"}},
            "nodes":[{"type":"mesh","geometry":{"std":"rounded_box"},"materials":["first"]},
                {"type":"node","children":[{"type":"mesh","geometry":{"std":"rounded_box"},"materials":["second"]}]},{"type":"camera"}]
        }), Path::new("."))?;
        let stages = std::collections::BTreeMap::new();
        assert_eq!(launch_analysis_names(&scene, &stages, false), ["a", "z"]);
        let error = normalize_launch_bindings(&renderer, &mut scene, Path::new("."), &stages, false).unwrap_err();
        assert!(format!("{error:#}").contains("missing-first.slang"), "{error:#}");
        Ok(())
    }

    #[test]
    fn launch_analysis_shares_programs_and_preserves_warning_order() -> Result<()> {
        let renderer = pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let mut scene = crate::test_scene(serde_json::json!({
            "version":2,
            "programs":{
                "hair":{"source":"struct Inputs {}; Hair surface(ShadingContext c, Inputs i) {Hair h={};return h;}"},
                "unused":{"file":"must-not-read.slang"}},
            "materials":{"one":{"program":"hair"},"two":{"program":"hair"},"unused":{"program":"unused"}},
            "nodes":[{"type":"mesh","name":"one","geometry":{"std":"rounded_box"},"materials":["one"]},
                {"type":"mesh","name":"two","geometry":{"std":"rounded_box"},"materials":["two"]},{"type":"camera"}]
        }), Path::new("."))?;
        let stages = std::collections::BTreeMap::new();
        assert_eq!(launch_analysis_names(&scene, &stages, false), ["hair"]);
        let mut curves = scene.clone();
        for geometry in curves.geometry.values_mut() { geometry.topology = v2::Topology::Curves; }
        assert!(launch_analysis_programs(&curves, &stages, false).is_empty());
        assert_eq!(launch_analysis_names(&curves, &stages, true), ["hair"]);
        let media = ["one", "two"].into_iter().map(|name| (name.to_owned(), Stages {medium:true, ..Default::default()})).collect();
        assert!(launch_analysis_programs(&scene, &media, false).is_empty());
        let collector = crate::warnings::Collector::default();
        let _scope = collector.enter();
        normalize_launch_bindings(&renderer, &mut scene, Path::new("."), &stages, false)?;
        let warnings = collector.snapshot();
        let dropped = warnings.iter().filter(|w| w.code == "surface_geometry").collect::<Vec<_>>();
        assert_eq!(dropped.len(), 2);
        assert_eq!(dropped[0].requested["node"], "one");
        assert_eq!(dropped[1].requested["node"], "two");
        for node in &scene.nodes {
            let v2::NodeKind::Mesh { materials, .. } = &node.kind else { continue };
            assert_eq!(scene.materials[&materials[0]].program, "std/openpbr");
        }
        Ok(())
    }

    #[test]
    fn implicit_graph_launch_uses_the_bound_surface_weights() -> Result<()> {
        let renderer = pollster::block_on(Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;
        let graph = |weight: f32| serde_json::json!({"graph":{
            "nodes":{"paint":{"op":"noise3d","type":"color3"}},
            "surface":{"op":"open_pbr_surface","base_color":{"node":"paint"},"subsurface_weight":weight}
        }});
        let mut scene = crate::test_scene(serde_json::json!({
            "version":2,
            "buffers":{"field":{"type":"f32","dims":[2,2,2]}},
            "geometry":{"field":{"topology":"implicit","attributes":{"phi":"field"}}},
            "materials":{"paint":graph(0.),"skin":graph(1.)},
            "nodes":[{"type":"mesh","geometry":"field","materials":["paint"]},
                     {"type":"mesh","geometry":"field","materials":["skin"]},{"type":"camera"}]
        }), Path::new("."))?;
        scene.render.settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let stages = mesh_stages(&renderer, &scene, Path::new("."))?;
        normalize_launch_bindings(&renderer, &mut scene, Path::new("."), &stages, false)?;
        let v2::NodeKind::Mesh { materials, .. } = &scene.nodes[0].kind else { unreachable!() };
        assert_eq!(materials[0], "paint");
        let v2::NodeKind::Mesh { materials, .. } = &scene.nodes[1].kind else { unreachable!() };
        assert_eq!(scene.materials[&materials[0]].program, "std/openpbr");
        Ok(())
    }

    #[test]
    fn launch_analysis_preserves_static_and_animated_implicit_inputs() -> Result<()> {
        let renderer = pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let mut scene = crate::test_scene(serde_json::json!({
            "version":2,
            "buffers":{"field":{"type":"f32","dims":[2,2,2]}},
            "geometry":{"field":{"topology":"implicit","attributes":{"phi":"field"}}},
            "programs":{"skin":{"source":"struct Inputs {float weight=0.;}; Closure surface(ShadingContext c, Inputs i) {Closure o={};o.subsurface_weight=i.weight;return o;}"}},
            "materials":{"zero":{"program":"skin","inputs":{"weight":0}},
                "scattering":{"program":"skin","inputs":{"weight":1}},
                "animated":{"program":"skin","inputs":{"weight":0}}},
            "nodes":[{"type":"mesh","geometry":"field","materials":["zero"]},
                {"type":"mesh","geometry":"field","materials":["scattering"]},
                {"type":"mesh","geometry":"field","materials":["animated"]},{"type":"camera"}],
            "animation":[{"tracks":[{"path":["materials","animated","inputs","weight"],"keys":[[0,0],[1,1]],"interpolation":"LINEAR"}]}]
        }), Path::new("."))?;
        let stages = std::collections::BTreeMap::new();
        assert_eq!(launch_analysis_names(&scene, &stages, false), ["skin"]);
        normalize_launch_bindings(&renderer, &mut scene, Path::new("."), &stages, false)?;
        for (index, node) in scene.nodes.iter().enumerate() {
            let v2::NodeKind::Mesh { materials, .. } = &node.kind else { continue };
            assert_eq!(scene.materials[&materials[0]].program, if index == 0 { "skin" } else { "std/openpbr" });
        }
        Ok(())
    }

    #[test]
    fn implicit_bindings_share_one_animated_openpbr_fallback() -> Result<()> {
        let renderer = pollster::block_on(Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;
        let mut scene = crate::test_scene(serde_json::json!({
            "version": 2,
            "buffers": {"phi": {"type": "f32", "dims": [2,2,2]}},
            "geometry": {"field": {"topology": "implicit", "attributes": {"phi": "phi"}}},
            "materials": {"skin": {"inputs": {"subsurface_weight": 0, "specular_roughness": 0.2}}},
            "nodes": [
                {"type": "mesh", "name": "first", "geometry": "field", "materials": ["skin"]},
                {"type": "mesh", "name": "second", "geometry": "field", "materials": ["skin"]},
                {"type": "mesh", "name": "solid", "geometry": {"std": "rounded_box"}, "materials": ["skin"]},
                {"type": "camera"}
            ],
            "animation": [{"tracks": [
                {"path": ["materials","skin","inputs","subsurface_weight"], "keys": [[0,0],[1,1]]},
                {"path": ["materials","skin","inputs","specular_roughness"], "keys": [[0,0.2],[1,0.8]]}
            ]}]
        }), Path::new("."))?;
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        normalize_launch_bindings(&renderer, &mut scene, Path::new("."), &Default::default(), false)?;

        let bindings: Vec<_> = scene.nodes.iter().filter_map(|node| match &node.kind {
            v2::NodeKind::Mesh { materials, .. } => Some(materials[0].as_str()),
            _ => None,
        }).collect();
        let fallback = bindings[0];
        assert_eq!(bindings, [fallback, fallback, "skin"]);
        assert_ne!(fallback, "skin");
        assert_eq!(scene.materials.len(), 2);
        assert!(matches!(scene.materials[fallback].inputs["subsurface_weight"], v2::Input::Number(0.)));

        let tracks = scene.animation[0].tracks.as_ref().unwrap();
        assert_eq!(tracks.len(), 3);
        assert_eq!(tracks[0].path, ["materials", "skin", "inputs", "subsurface_weight"]);
        assert_eq!(tracks[1].path, ["materials", "skin", "inputs", "specular_roughness"]);
        assert_eq!(tracks[2].path, ["materials", fallback, "inputs", "specular_roughness"]);
        assert_eq!(serde_json::to_value(&tracks[2].keys)?, serde_json::to_value(&tracks[1].keys)?);

        let warnings = warnings.snapshot();
        assert_eq!(warnings.len(), 2);
        for (warning, node) in warnings.iter().zip(["first", "second"]) {
            assert_eq!(warning.code, "implicit_subsurface");
            assert_eq!(warning.requested, serde_json::json!({
                "node": node, "material": "skin", "field": "subsurface_weight"
            }));
        }
        Ok(())
    }

    #[test]
    fn admission_parallel_map_preserves_results_and_propagates_errors() -> Result<()> {
        assert_eq!(parallel_map(&[3, 1, 2], |n| Ok(n * 2))?, [6, 2, 4]);
        assert!(parallel_map::<u32, u32>(&[], |_| unreachable!())?.is_empty());
        let error = parallel_map(&[0, 1, 2], |n| {
            anyhow::ensure!(*n != 1, "authored surface compilation failed");
            Ok(*n)
        }).unwrap_err();
        assert!(error.to_string().contains("authored surface compilation failed"));
        Ok(())
    }

    #[test]
    fn workers_report_every_failure_and_finish_all_inputs() {
        let visited = std::sync::Mutex::new(Vec::new());
        let items = (0..9).collect::<Vec<_>>();
        let error = parallel_map_with_limit(&items, 2, |index| -> Result<()> {
            visited.lock().unwrap().push(*index);
            anyhow::bail!("broken program {index}")
        }).unwrap_err();
        let message = format!("{error:#}");
        assert_eq!(visited.lock().unwrap().len(), items.len());
        for index in items { assert!(message.contains(&format!("broken program {index}")), "{message}"); }
    }

    #[test]
    fn program_diagnostics_keep_authored_filename_and_line() {
        let error = program_key(b"diagnostic", &abi(),
            "struct Inputs {};\nClosure surface(ShadingContext c, Inputs i) {return missing_author_symbol;}\n",
            Path::new("author-palette.slang")).err().expect("invalid program");
        let message = format!("{error:#}");
        assert!(message.contains("author-palette.slang:2:"), "{message}");
        assert!(!message.contains("material.slang"), "{message}");
    }

    #[test]
    fn display_proof_cache_tracks_shadowing_and_real_edits() -> Result<()> {
        let root=std::env::temp_dir().join(format!("vork-display-proof-{}",std::process::id()));
        let _=std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("sub"))?;
        let store=disk_cache::Store::for_test(root.join("cache"));
        let compiler=Compiler::discover(); let abi=abi();
        let origin=root.join("main.slang");
        let source="import sub.wrapper; struct Inputs {}; import std.view; ViewResult view(ViewContext ctx, Inputs inputs){return finish_view(float3(wrapped()),ctx,1.);}";
        let helper=root.join("helper.slang"); let sibling=root.join("sub/helper.slang");
        std::fs::write(root.join("sub/wrapper.slang"),"import helper; public float wrapped(){return value();}")?;
        std::fs::write(&helper,"public float value(){return 0.25;}")?;
        // Keep the raw source/options key identical through all dependency edits.
        let key=blake3::hash(b"display-proof-test");
        let build=|compiler:&Compiler|compiler.compile_display(&abi,source,&origin,"cachetest");
        let first=cached_proof(&store,key,&compiler,&abi,source,&origin,build)?;
        let hit:vork_slang::DisplayProgram=cached_proof(&store,key,&compiler,&abi,source,&origin,|_|anyhow::bail!("unchanged inputs recompiled"))?;
        assert_eq!(hit.wgsl,first.wgsl);
        std::fs::write(&sibling,"public float value(){return 0.75;}")?;
        let shadowed=cached_proof(&store,key,&compiler,&abi,source,&origin,build)?;
        assert_ne!(first.wgsl,shadowed.wgsl,"a new preferred import must never reuse stale WGSL");
        std::fs::write(&sibling,"public float value(){return 0.5;}")?;
        let edited=cached_proof(&store,key,&compiler,&abi,source,&origin,build)?;
        assert_ne!(shadowed.wgsl,edited.wgsl,"real edits must never reuse stale WGSL");
        std::fs::remove_file(&sibling)?;
        let restored=cached_proof(&store,key,&compiler,&abi,source,&origin,build)?;
        assert_eq!(restored.wgsl,first.wgsl);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn display_proof_cache_rejects_publication_races() -> Result<()> {
        let root=std::env::temp_dir().join(format!("vork-display-race-{}",std::process::id()));
        let _=std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root)?;
        let store=disk_cache::Store::for_test(root.join("cache"));
        let compiler=Compiler::discover(); let abi=abi();
        let origin=root.join("main.slang"); let sibling=root.join("helper.slang");
        let source="import helper; struct Inputs {}; import std.view; ViewResult view(ViewContext ctx, Inputs inputs){return finish_view(float3(value()),ctx,1.);}";
        std::fs::write(&sibling,"public float value(){return 0.5;}")?;
        let build=|compiler:&Compiler|compiler.compile_display(&abi,source,&origin,"cachetest");
        let race_key=blake3::hash(b"display-publication-race");
        let raced:Result<vork_slang::DisplayProgram>=cached_proof(&store,race_key,&compiler,&abi,source,&origin,|compiler| {
            let program=build(compiler)?;
            // Deterministically edit after compiler reads but before publication.
            std::fs::write(&sibling,"public float value(){return 0.875;}")?;
            Ok(program)
        });
        assert!(raced.is_err(),"old output must not be associated with new bytes");
        let mut rebuilt=false;
        let fresh=cached_proof(&store,race_key,&compiler,&abi,source,&origin,|compiler| {rebuilt=true;build(compiler)})?;
        assert!(rebuilt,"a raced compilation must not publish a cache entry");
        assert!(fresh.wgsl.contains("0.875"));
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn removed_modules_never_publish_proofs() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-removed-proof-{}", std::process::id()));
        let store = disk_cache::Store::for_test(root.join("cache"));
        let compiler = Compiler::discover();
        let abi = abi();
        for (module, replacement) in [("post.white_balance", "std.white_balance"), ("std.particles", "fluid.particles")] {
            let source = format!("import {module}; struct Inputs {{}}; import std.view; ViewResult view(ViewContext c, Inputs i) {{return finish_view(float3(0.25),c,1.);}}");
            for _ in 0..2 {
                let result: Result<vork_slang::DisplayProgram> = cached_proof(&store, blake3::hash(source.as_bytes()), &compiler, &abi, &source, &root.join("main.slang"), |_| {
                    panic!("removed imports must refuse before building a proof")
                });
                let error = format!("{:#}", result.err().expect("removed module accepted"));
                assert_eq!(error.lines().count(), 1, "{error}");
                assert!(error.contains(replacement) && error.contains("vork help upgrade"), "{error}");
            }
        }
        if root.exists() { std::fs::remove_dir_all(root)?; }
        Ok(())
    }

    #[test]
    fn display_proof_cache_rejects_unidentified_imports() -> Result<()> {
        let root=std::env::temp_dir().join(format!("vork-proof-extra-inputs-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        std::fs::write(root.join("helper.slang"),"public float value(){return 0.75;}")?;
        let store=disk_cache::Store::for_test(root.join("cache"));
        let compiler=Compiler::discover(); let abi=abi(); let origin=root.join("main.slang");
        let source="struct Inputs {}; import std.view; ViewResult view(ViewContext ctx, Inputs i){return finish_view(float3(0.25),ctx,1.);}";
        let actual="import helper; struct Inputs {}; import std.view; ViewResult view(ViewContext ctx, Inputs i){return finish_view(float3(value()),ctx,1.);}";
        let key=blake3::hash(b"proof-extra-inputs");
        let result=cached_proof(&store,key,&compiler,&abi,source,&origin,|compiler|
            compiler.compile_display(&abi,actual,&origin,"extra"));
        assert!(result.is_err(),"a wrapper-only dependency must not escape the proof key");
        let mut rebuilt=false;
        let fresh=cached_proof(&store,key,&compiler,&abi,source,&origin,|compiler| {
            rebuilt=true;compiler.compile_display(&abi,source,&origin,"extra")
        })?;
        assert!(rebuilt,"an incomplete identity must not publish an artifact");
        assert!(fresh.wgsl.contains("0.25"));
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn embedded_proof_cache_remains_portable_across_origins() -> Result<()> {
        let root=std::env::temp_dir().join(format!("vork-portable-proof-{}",std::process::id()));
        let store=disk_cache::Store::for_test(root.clone());
        let key=blake3::hash(b"portable-display-proof");
        let source="struct Inputs {}; import std.view; ViewResult view(ViewContext ctx, Inputs inputs){return finish_view(ctx.color,ctx,1.);}";
        let abi=abi(); let compiler=Compiler::discover();
        let first_origin=root.join("setup/embedded.slang");
        let other_origin=root.join("scene/embedded.slang");
        std::fs::create_dir_all(first_origin.parent().unwrap())?;
        std::fs::create_dir_all(other_origin.parent().unwrap())?;
        let first=cached_proof(&store,key,&compiler,&abi,source,&first_origin,|compiler|
            compiler.compile_display(&abi,source,&first_origin,"portable"))?;
        let hit:vork_slang::DisplayProgram=cached_proof(&store,key,&compiler,&abi,source,&other_origin,
            |_|anyhow::bail!("embedded proof lost portability"))?;
        assert_eq!(first.wgsl,hit.wgsl);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn all_authored_stages_use_checked_cache_boundary() -> Result<()> {
        let root=std::env::temp_dir().join(format!("vork-stage-smoke-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        let store=disk_cache::Store::for_test(root.join("cache"));
        let compiler=Compiler::discover();let abi=abi();
        macro_rules! stage {($name:literal,$source:expr,$method:ident)=>{{
            let source=$source;let origin=root.join(concat!($name,".slang"));
            let key=blake3::hash($name.as_bytes());
            let _:serde_json::Value=cached_proof(&store,key,&compiler,&abi,source,&origin,|compiler|
                Ok(serde_json::to_value(compiler.$method(&abi,source,&origin,"stagesmoke")?)?))?;
            let _:serde_json::Value=cached_proof(&store,key,&compiler,&abi,source,&origin,
                |_|anyhow::bail!("unchanged {} stage recompiled",$name))?;
        }}}
        stage!("surface","struct Inputs {}; Closure surface(ShadingContext c,Inputs i){Closure o={};o.base_color=float3(0.3);return o;}",compile_surface);
        stage!("camera",vork_slang::module_source("std/camera").unwrap(),compile_camera);
        stage!("environment","struct Inputs {}; float3 environment(EnvironmentContext c,Inputs i){return float3(c.direction.y);}",compile_environment);
        stage!("medium",include_str!("../../vork-scene/tests/fixtures/medium.slang"),compile_medium);
        stage!("composite","struct Inputs {float gain=1.;}; float4 composite(CompositeContext c,Inputs i){return compositor_sample(c.uv)*i.gain;}",compile_composite);
        stage!("propagation","struct Inputs {}; PropagationStep propagation(PropagationContext c,Inputs i){PropagationStep s;s.direction=c.direction;s.distance=1.;return s;}",compile_propagation);
        let source="struct Inputs {uint amount=3;}; void compute(ComputeContext c,Inputs i){result_store(c.id.x,i.amount);}";
        let bindings="struct Tick {uint frame;float time;float dt;uint reserved;}; [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick; struct Offset {uint4 value;}; [[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset; [[vk::binding(2,0)]] RWStructuredBuffer<uint> result; void result_store(uint i,uint v){result[i]=v;}";
        let origin=root.join("compute.slang");let key=blake3::hash(b"compute");
        let inputs=bound_program_identity(&store,&compiler,&abi,source,&origin,bindings)?;
        let compiler=compiler.with_identity(&inputs);
        let _:vork_slang::ComputeProgram=cached_proof(&store,key,&compiler,&abi,source,&origin,|compiler|
            compiler.compile_compute(source,&origin,bindings,64))?;
        let _:vork_slang::ComputeProgram=cached_proof(&store,key,&compiler,&abi,source,&origin,
            |_|anyhow::bail!("unchanged compute stage recompiled"))?;
        assert!(compiler.prepare_bound_program(&abi,"struct Inputs {}; uint bad=vork_tick.frame;",&origin,bindings).is_err(),"generated bindings must not relax authored reserved-name checks");
        std::fs::remove_dir_all(root)?;Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn closed_program_lookup_preserves_non_utf8_origins() -> Result<()> {
        use std::os::unix::ffi::OsStringExt;
        let root=std::env::temp_dir().join(format!("vork-closed-origin-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        let origin=root.join(std::ffi::OsString::from_vec(b"material\xff.slang".to_vec()));
        let compiler=Compiler::discover();let abi=abi();
        let source="struct Inputs {}; Closure surface(ShadingContext c,Inputs i){Closure o={};return o;}";
        let expected=compiler.prepare_program(&abi,source,&origin)?.receipt();
        let store=disk_cache::Store::for_test(root.join("cache"));
        let actual=program_identity(&store,&compiler,&abi,source,&origin)?;
        assert_eq!(actual.identity,expected.identity);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn semantic_program_aliases_keep_ids_when_only_comments_change() -> Result<()> {
        let compiler=Compiler::discover(); let abi=abi(); let origin=Path::new("material.slang");
        let source="struct Inputs {}; Closure surface(ShadingContext ctx,Inputs i){Closure c={};c.base_color=float3(0.25);return c;}";
        let base=compiler.prepare_program(&abi,source,origin)?;
        let comment=compiler.prepare_program(&abi,&format!("// alias description\n{source}"),origin)?;
        let edited=compiler.prepare_program(&abi,&source.replace("0.25","0.75"),origin)?;
        assert_eq!(semantic_indices([base.identity(),comment.identity(),edited.identity(),base.identity()].into_iter()),vec![0,0,1,0]);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn a_compiler_that_is_not_the_pinned_one_is_refused_before_any_cache_decision() -> Result<()> {
        // audit-3d 9: receipt and proof reuse answered before the version check, so a wrong
        // compiler was refused only on a miss. `echo` runs and reports no Slang version.
        let root=std::env::temp_dir().join(format!("vork-compiler-admission-{}",std::process::id()));
        let _=std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root)?;
        let store=disk_cache::Store::for_test(root.join("cache"));
        let cache=|key|store.path("slang-variant",1,key);
        let compiler=Compiler::new("/bin/echo");
        let refused=|error:Option<anyhow::Error>,path:&str| {
            let error=error.unwrap_or_else(||panic!("{path} accepted an unadmitted compiler"));
            assert!(error.downcast_ref::<vork_slang::CompilerUnavailable>().is_some(),"{path}: {error:#}");
        };
        refused(admit(&cache,&compiler).err(),"admit");
        let modules=[("main","[numthreads(1,1,1)] void main(){}")];
        let entries=[("main","compute")];
        let args=["-target","spirv"];
        // The lookup that never compiles: on an empty store it used to answer "a miss".
        refused(cached_native_input_identity(&cache,&compiler,&modules,"main",&entries,&args,&Default::default(),&[]).err(),"scheduling lookup");
        refused(native_input_receipt_path(&cache,&compiler,&modules,"main",&entries,&args,&Default::default(),&[]).err(),"receipt path");
        refused(native_input_identity(&cache,&compiler,&modules,"main",&entries,&args,&Default::default(),&[]).err(),"native identity");
        let abi=abi();
        let source="struct Inputs {}; float3 environment(EnvironmentContext c,Inputs i){return float3(c.direction.y);}";
        let origin=root.join("environment.slang");
        refused(bound_program_identity(&store,&compiler,&abi,source,&origin,"").err(),"program identity");
        let key=blake3::hash(b"admission");
        let proof:Result<serde_json::Value>=cached_proof(&store,key,&compiler,&abi,source,&origin,
            |_|anyhow::bail!("an unadmitted compiler reached the build"));
        refused(proof.err(),"proof");
        // The warm case: the pinned compiler leaves a receipt and a proof in the store. The
        // other executable, handed that valid receipt, would be answered from the proof.
        let pinned=Compiler::discover();
        let receipt=bound_program_identity(&store,&pinned,&abi,source,&origin,"")?;
        let proved:serde_json::Value=cached_proof(&store,key,&pinned.with_identity(&receipt),&abi,source,&origin,|compiler|
            Ok(serde_json::to_value(compiler.compile_environment(&abi,source,&origin,"admission")?)?))?;
        let again:serde_json::Value=cached_proof(&store,key,&pinned.with_identity(&receipt),&abi,source,&origin,
            |_|anyhow::bail!("the stored proof was not reused"))?;
        assert_eq!(proved,again);
        let warm:Result<serde_json::Value>=cached_proof(&store,key,&compiler.with_identity(&receipt),&abi,source,&origin,
            |_|anyhow::bail!("an unadmitted compiler reached the build"));
        refused(warm.err(),"stored proof with a supplied receipt");
        // A refused toolchain is never recorded as admitted. (Which store holds the pinned
        // one's record depends on the test that first checked it in this process.)
        use vork_slang::AdmissionLedger as _;
        let toolchain=compiler.toolchain()?;
        let by_input=Admissions(&|key|store.path("slang-input",1,key));
        let by_variant=Admissions(&cache);
        // Every kind of lookup in one store names the same admission entry.
        assert_eq!(by_input.entry(toolchain),by_variant.entry(toolchain));
        let entry=by_input.entry(toolchain).context("admission entry")?;
        assert!(!by_input.admitted(&entry,toolchain));
        // An admission written through one kind is read through the other.
        let pinned_toolchain=pinned.toolchain()?;
        let entry=by_variant.entry(pinned_toolchain).context("admission entry")?;
        by_variant.record(&entry,pinned_toolchain);
        assert!(by_input.admitted(&entry,pinned_toolchain));
        std::fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[test]
    fn native_store_reuses_comments_and_rebuilds_imported_values() -> Result<()> {
        for target in ["spirv", "metal"] {
        let root=std::env::temp_dir().join(format!("vork-program-identity-store-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        let store=disk_cache::Store::for_test(root.join("cache"));
        let cache=|key|store.path("slang-variant",1,key);
        let helper=root.join("helper.slang");
        std::fs::write(&helper,"public float value(){return 0.25;}")?;
        let main="import helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}";
        let compiler=Compiler::discover();
        let include=root.display().to_string();
        let args=["-target",target,"-I",include.as_str()];
        let entries=[("main","compute")];
        let modules=[("main",main)];
        assert!(cached_native_input_identity(&cache,&compiler,&modules,"main",&entries,&args,&Default::default(),&[])?.is_none(),"cold scheduling probe must only report a miss");
        let (original,prepared)=native_input_identity(&cache,&compiler,&modules,"main",&entries,&args,&Default::default(),&[])?;
        // Even disjoint resolver closures must distinguish a native receipt.
        let mut other = original.clone();
        other.identity = b"different installed program".to_vec();
        let receipt_key = |args: &[&str], input: &vork_slang::InputIdentity|
            native_input_receipt_path(&cache,&compiler,&modules,"main",&entries,args,&Default::default(),std::slice::from_ref(input));
        assert_ne!(receipt_key(&args,&original)?,receipt_key(&args,&other)?);
        let cwd = vork_inputs::current_dir()?.to_string_lossy().into_owned();
        assert_eq!(receipt_key(&["-target",target,"-I","."],&original)?,receipt_key(&["-target",target,"-I",&cwd],&original)?);
        let binary=prepared.context("first input must be captured")?.compile()?;
        let artifact=cache(blake3::hash(&original.identity));
        disk_cache::write(&artifact,&binary)?;
        let (_,prepared)=native_input_identity(&cache,&compiler,&modules,"main",&entries,&args,&Default::default(),&[])?;
        ensure!(prepared.is_none(),"exact unchanged input should reuse its receipt");
        assert_eq!(cached_native_input_identity(&cache,&compiler,&modules,"main",&entries,&args,&Default::default(),&[])?.unwrap().identity,original.identity);
        // A complete but stale receipt used to abort on an artifact miss.
        let receipt_path = native_input_receipt_path(&cache, &compiler, &modules, "main", &entries, &args, &Default::default(), &[])?;
        let mut stale = original.clone();
        stale.identity = b"stale normalized identity".to_vec();
        write_input_receipt(&receipt_path, &stale)?;
        std::fs::remove_file(&artifact)?;
        let (lookup, prepared) = native_input_identity(&cache, &compiler, &modules, "main", &entries, &args, &Default::default(), &[])?;
        assert_eq!(lookup.identity, stale.identity);
        let (recovered, installed) = native_code(lookup, prepared, &[], &receipt_path,
            |identity| cache(blake3::hash(identity)),
            || compiler.prepare_identified_modules(&modules, "main", &entries, &args, &Default::default()),
            |prepared| prepared.compile())?;
        assert_eq!(recovered, binary);
        assert_eq!(installed.identity, original.identity);
        assert_eq!(read_native_input_receipt(&receipt_path).unwrap().identity, original.identity);
        assert!(disk_cache::read(&cache(blake3::hash(&stale.identity))).is_none(), "fresh code must never be published under stale identity");
        // Both receipt and native artifact truncation are misses that heal.
        std::fs::OpenOptions::new().write(true).open(&receipt_path)?.set_len(17)?;
        std::fs::OpenOptions::new().write(true).open(&artifact)?.set_len(17)?;
        let (lookup, prepared) = native_input_identity(&cache, &compiler, &modules, "main", &entries, &args, &Default::default(), &[])?;
        assert!(prepared.is_some());
        assert_eq!(native_code(lookup, prepared, &[], &receipt_path,
            |identity| cache(blake3::hash(identity)),
            || anyhow::bail!("captured snapshot must be retained"), |prepared| prepared.compile())?.0, binary);
        std::fs::write(&helper,"// explanatory comment\npublic float value() { return 0.25; }")?;
        assert!(cached_native_input_identity(&cache,&compiler,&modules,"main",&entries,&args,&Default::default(),&[])?.is_none(),"changed resolver input must not be reported stored");
        let (comment,prepared)=native_input_identity(&cache,&compiler,&modules,"main",&entries,&args,&Default::default(),&[])?;
        ensure!(prepared.is_some(),"changed bytes require compiler revalidation");
        assert_eq!(disk_cache::read(&cache(blake3::hash(&comment.identity))),Some(binary.clone()),"comment must hit the existing artifact");
        std::fs::write(&helper,"public float value(){return 0.75;}")?;
        let (edited,prepared)=native_input_identity(&cache,&compiler,&modules,"main",&entries,&args,&Default::default(),&[])?;
        assert!(disk_cache::read(&cache(blake3::hash(&edited.identity))).is_none(),"real imported edit must miss the store");
        assert_ne!(binary,prepared.context("edited input must be captured")?.compile()?);
        std::fs::remove_dir_all(root)?;
        }
        Ok(())
    }

    #[test]
    fn closed_native_inputs_relocate_without_skipping_import_precedence() -> Result<()> {
        let root=std::env::temp_dir().join(format!("vork-closed-native-{}",std::process::id()));
        let first=root.join("first");let second=root.join("second");
        std::fs::create_dir_all(&first)?;std::fs::create_dir_all(&second)?;
        let store=disk_cache::Store::for_test(root.join("cache"));
        let cache=|key|store.path("slang-variant",1,key);
        let compiler=Compiler::discover();
        let first_text=first.to_string_lossy();let second_text=second.to_string_lossy();
        let a=["-target","spirv","-I",first_text.as_ref()];
        let b=["-target","spirv","-I",second_text.as_ref()];
        let modules=[("main","import helper; RWStructuredBuffer<float> output; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){output[id.x]=value();}"),
            ("helper","public float value(){return 0.25;}")];
        let entries=[("main","compute")];let identities=Default::default();
        let (before,prepared)=native_input_identity(&cache,&compiler,&modules,"main",&entries,&a,&identities,&[])?;
        assert!(prepared.is_some());
        let (after,prepared)=native_input_identity(&cache,&compiler,&modules,"main",&entries,&b,&identities,&[])?;
        assert!(prepared.is_none(),"closed request must use the relocated receipt");
        assert_eq!(before.identity,after.identity);
        let fresh=compiler.prepare_identified_modules(&modules,"main",&entries,&b,&identities)?.receipt();
        assert_eq!(fresh.identity,after.identity,"relocation must match fresh compiler capture");
        assert!(after.valid());
        let changed=[modules[0],("helper","public float value(){return 0.5;}")];
        assert!(cached_native_input_identity(&cache,&compiler,&changed,"main",&entries,&b,&identities,&[])?.is_none());
        // Slang probes serialized modules ahead of the supplied source. Adding
        // one invalidates both the local and the portable receipt.
        let (closed_path,roots)=native_closed_input_receipt(&cache,&compiler,&modules,"main",&entries,&b,&identities,&[])?;
        assert!(read_closed_input_receipt(&closed_path,&roots).is_some());
        std::fs::write(second.join("helper.slang-module"),b"not a valid module")?;
        assert!(cached_native_input_identity(&cache,&compiler,&modules,"main",&entries,&b,&identities,&[])?.is_none());
        assert!(read_closed_input_receipt(&closed_path,&roots).is_none());
        std::fs::remove_dir_all(root)?;Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn setup_surface_artifacts_are_reused_from_another_scene_directory() -> Result<()> {
        let r = crate::test_renderer()?;
        let scene:v2::Scene=serde_json::from_value(serde_json::json!({"version":2,"nodes":[]}))?;
        let (source,origin)=material_source(&scene,Path::new("/setup"),"std/hair")?;
        let abi=abi();
        let first=compile(&r,&Compiler::discover(),&abi,&source,&origin)?;
        let (source,origin)=material_source(&scene,Path::new("/scenes/shot"),"std/hair")?;
        // Probe the store exactly as `compile` reads it: same identity, same key.
        let compiler=Compiler::discover();
        let unit=MaterialProgram::resolve(&r.disk_cache,&compiler,&abi,&source,&origin)?;
        let second:Program=cached(&r,unit.artifact_key(PROGRAM_FAMILY)?,&compiler.with_identity(&unit.inputs),&abi,&source,&origin,
            |_|anyhow::bail!("bundled hair recompiled in another scene directory"))?;
        assert_eq!(first.slang,second.slang);
        assert_eq!(first.wgsl,second.wgsl);
        Ok(())
    }

    #[test]
    fn bundled_material_origins_are_independent_of_the_scene_directory() -> Result<()> {
        let scene:v2::Scene=serde_json::from_value(serde_json::json!({"version":2,"nodes":[]}))?;
        for name in ["std/hair"] {
            let a=material_source(&scene,Path::new("/setup"),name)?;
            let b=material_source(&scene,Path::new("/scenes/shot"),name)?;
            assert_eq!(a,b);
            assert_eq!(a.1,PathBuf::from(format!("{name}.slang")));
            assert_eq!(program_key(b"program-v2",&abi(),&a.0,&a.1)?.finalize(),
                program_key(b"program-v2",&abi(),&b.0,&b.1)?.finalize());
        }
        let program:v2::Program=serde_json::from_value(serde_json::json!({"source":"import local;"}))?;
        let a=program_source(Path::new("/one"),"custom",&program)?;
        let b=program_source(Path::new("/two"),"custom",&program)?;
        assert_ne!(a.1.parent(),b.1.parent(),"authored relative imports retain their scene directory");
        Ok(())
    }

    #[test]
    fn stage_key_length_frames_tag_extra_source_and_origin() -> Result<()> {
        let abi = abi();
        let a = stage_key(b"ab", b"c", &abi, "src", Path::new("x.slang"))?;
        let b = stage_key(b"a", b"bc", &abi, "src", Path::new("x.slang"))?;
        assert_ne!(a, b);
        let c = stage_key(b"tag", b"", &abi, "ab", Path::new("c"))?;
        let d = stage_key(b"tag", b"", &abi, "a", Path::new("bc"))?;
        assert_ne!(c, d);
        let scene: v2::Scene = serde_json::from_value(serde_json::json!({
            "version": 2,
            "programs": { "custom": { "source": "struct Inputs {};" } },
            "nodes": []
        }))?;
        let (bundled_src, bundled_origin, bundled) = resolve_program_source(&scene, Path::new("/tmp"), "std/camera", "camera")?;
        assert!(bundled && !bundled_src.is_empty() && bundled_origin == PathBuf::from("std/camera.slang"));
        let (custom_src, _, custom_bundled) = resolve_program_source(&scene, Path::new("/tmp"), "custom", "camera")?;
        assert!(!custom_bundled && custom_src == "struct Inputs {};");
        assert!(resolve_program_source(&scene, Path::new("/tmp"), "missing", "camera").is_err());
        Ok(())
    }

    #[test]
    fn non_surface_stage_and_uncompiled_program_queries_do_not_panic() -> Result<()> {
        assert!(!Stages { surface: false, medium: true, displacement: true, aov: false }.displaces());
        assert!(Stages { surface: true, medium: false, displacement: true, aov: false }.displaces());
        assert!(Stages { surface: true, medium: true, displacement: true, aov: false }.displaces());
        assert!(!Stages { surface: true, medium: false, displacement: false, aov: false }.displaces());

        let scene: v2::Scene = serde_json::from_value(serde_json::json!({
            "version": 2,
            "programs": {
                "med": { "source": "import vork; struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) { MediumCoefficients m = {}; return m; } float3 displace(DisplacementContext ctx, Inputs i) { return float3(0.); }" }
            },
            "materials": { "med": { "program": "med" } },
            "nodes": []
        }))?;
        let uncompiled = instance(&scene, "med")?.context("medium material instance")?;
        let programs = Programs::default();
        assert!(programs.capabilities(&uncompiled).is_err());
        assert!(programs.attribute_type(&uncompiled, "x").is_none());
        assert!(!programs.reads_time(&uncompiled));
        assert!(!programs.is_hair(&uncompiled));
        assert!(!programs.is_subsurface(&uncompiled));
        assert!(!programs.coverage_varies(&uncompiled));
        assert!(programs.pack(&uncompiled, &Default::default(), &scene, Path::new(".")).is_err());
        Ok(())
    }

    #[test]
    fn parallel_map_joins_multiple_errors_without_duplicating_first() {
        let err = parallel_map_with_limit(&[0u32, 1], 2, |&i| -> Result<()> {
            if i == 0 {
                Err(anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::NotFound)).context("alpha_program_err"))
            } else {
                Err(anyhow::anyhow!("beta_program_err"))
            }
        }).unwrap_err();
        let text = format!("{err:#}");
        assert_eq!(text.matches("alpha_program_err").count(), 1, "first error must not repeat: {text}");
        assert_eq!(text.matches("beta_program_err").count(), 1, "second error must appear once: {text}");
        assert_eq!(
            vork_scene::v2::diagnostics::primary(&err).downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::NotFound
        );
    }

    #[test]
    fn program_blend_lobes_distinguishes_static_and_dynamic_blends() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = abi();
        let sources = [
            "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { return unlit(float3(.5)); }",
            "import vork; struct Inputs {}; Blend surface(ShadingContext ctx, Inputs i) { Closure c = unlit(float3(.125)); var s = add(c, c); s = add(s, s); return add(s, c); }",
            "import vork; struct Inputs { int count = 5; }; Blend surface(ShadingContext ctx, Inputs i) { Closure c = unlit(float3(.125)); var s = blend(c); for (int k = 1; k < i.count; k++) s = add(s, c); return s; }",
        ];
        let compiled = sources
            .iter()
            .enumerate()
            .map(|(idx, src)| Ok(std::sync::Arc::new(compiler.compile_surface(&abi, src, Path::new("blend-lobes.slang"), &format!("bl{idx}"))?)))
            .collect::<Result<Vec<_>>>()?;
        let programs = Programs { compiled, ..Default::default() };
        assert_eq!(programs.program_blend_lobes(1), Some(1));
        assert_eq!(programs.program_blend_lobes(2), Some(5));
        assert_eq!(programs.program_blend_lobes(3), None);
        Ok(())
    }

    #[test]
    fn eval_unit_preparation_shares_scaffolding_between_camera_and_hit() -> Result<()> {
        let compiler = Compiler::discover();
        let origin = Path::new("eval_unit_test.slang");
        let source = "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = float3(0.4, 0.5, 0.6); return c; }";
        let mut prog = compiler.compile_surface(&abi(), source, origin, "evaltest")?;
        prog.aov = Some("vork_aov_evaltest".into());
        prog.include = vec![PathBuf::from("z_inc"), PathBuf::from("a_inc"), PathBuf::from("z_inc")];
        let receipt = compiler.prepare_program(&abi(), source, origin)?.receipt();
        let expected_identity = receipt.identity.clone();
        prog.install_identity = Some(receipt);
        let programs = Programs { compiled: vec![std::sync::Arc::new(prog)], ..Default::default() };

        let cam = programs.camera_eval_unit(1, 3)?;
        let hit = programs.hit_eval_unit(1)?;
        assert_eq!(cam.aov_count, 3);
        assert_eq!(hit.aov_count, 0);
        assert_eq!(cam.include, vec![PathBuf::from("a_inc"), PathBuf::from("z_inc")]);
        assert_eq!(hit.include, cam.include);
        assert_eq!(cam.identities, hit.identities);
        assert_eq!(cam.identities.get("program_evaltest"), Some(&expected_identity));
        assert_eq!(cam.inputs.len(), 1);
        assert_eq!(hit.inputs.len(), 1);
        assert_eq!(cam.name, hit.name);
        assert_eq!(cam.requires_trace, hit.requires_trace);
        let cam_constants = cam.modules.iter().find(|(n, _)| n == "vork_constants").map(|(_, s)| s.as_str()).unwrap();
        let hit_constants = hit.modules.iter().find(|(n, _)| n == "vork_constants").map(|(_, s)| s.as_str()).unwrap();
        assert!(cam_constants.contains("#define VORK_AOV_COUNT 3"));
        assert!(hit_constants.contains("#define VORK_AOV_COUNT 0"));
        assert!(cam.modules.iter().any(|(n, _)| n == "program_evaltest"));
        assert!(hit.modules.iter().any(|(n, _)| n == "program_evaltest"));
        assert!(!cam.modules.iter().any(|(n, _)| n == "hair_lighting"));
        assert!(!hit.modules.iter().any(|(n, _)| n == "hair_lighting"));
        assert!(cam.code.contains("void camera_program_eval"));
        assert!(hit.code.contains("void hit_program_eval"));
        Ok(())
    }
}

#[cfg(all(test, vork_private_tests))]
#[path = "programs_texture_tests_private.rs"]
mod texture_install_tests;

// A cold stage holds both its compiler inputs and its native pipeline build.
// Allow 2 GiB per stage (the 595 fog install peaked near 8 GiB at four)
// and leave room for the renderer. Slang and nested driver calls also pass
// through process-wide compile_memory admission as headroom changes.
pub(crate) fn preparation_workers() -> usize {
    let gib = 1u64 << 30;
    vork_slang::host_memory::Monitor::new()
        .and_then(|monitor| monitor.sample())
        .map_or(1, |sample| (sample.available.saturating_sub(gib) / (2 * gib)).max(1) as usize)
        .min(std::thread::available_parallelism().map_or(1, usize::from))
}

pub(crate) use graph_binding::validate_attributes as validate_graph_attributes;
mod graph_binding;
