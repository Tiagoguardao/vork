//! World-medium install; one reflected word buffer and the existing pipeline/cache path.
use super::*;
use ::vork_scene::v2;
use vork_slang::{Compiler, MediumProgram};

pub(crate) const DIVERGENT_WORLD_EMISSION: &str = "unbounded medium emission has no proven finite integral: a constant zero-extinction channel diverges; varying emission without asymptotic closure is unsupported; use a finite mesh boundary";

/// Sampled transport cannot bound this scene's world medium: the scene's refusal, and the one
/// refusal shader warm-up expects from a library scene.
#[derive(Debug)]
pub(crate) struct SampledRefusal(pub String);
impl std::fmt::Display for SampledRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for SampledRefusal {}

#[derive(Clone, Default)]
pub(crate) struct Native {
    /// Resource-free point dispatch over the same reflected programs/words.
    pub point: String,
    pub point_entries: Vec<String>,
    /// Certified plane specialization; other closed carriers use the boundary BVH.
    pub convex: bool,
    pub work_limit: Option<u32>,
    pub point_work: u32,
    pub world_only: bool,
    pub has_world: bool,
    pub tracking: bool,
    pub spatial_majorants: bool,
    pub sampled_error: Option<String>,
    pub modules: Vec<(String, String)>,
    pub includes: Vec<PathBuf>,
    /// Every installed view, including render images, has opaque film.
    pub opaque_views: bool,
    pub homogeneous: bool,
    pub repeated_homogeneous_binding: bool,
    /// All finite components are homogeneous or named height fog.
    pub finite_analytic: bool,
    /// The scene has dense grids and no sparse one, so no program in its
    /// kernel can reach the sparse accessor and std/grid compiles without it.
    pub dense_grids_only: bool,
    pub motion_grids: bool,
    pub time_dependent: bool,
    /// All installed medium instances prove zero scattering for every input pose.
    pub scattering_free: bool,
    pub emission_free: bool,
    pub mesh_sources: bool,
    pub local_lights: bool,
    pub volume_emitters: bool,
    pub punctual_lights: bool,
}
impl Native {
    #[cfg(test)]
    pub(crate) fn defines(&self) -> Vec<String> {
        // Numeric oracles use the same installed point/domain capabilities.
        vec![format!("-DVORK_MEDIUM_WORLD_ONLY={}",u8::from(self.world_only))]
    }
}
pub(crate) struct Installed {
    pub native: Native,
    pub words: Vec<u32>,
    pub instances: bounded::Installed,
    pub inputs: Vec<(String, usize, vork_slang::InputLayout, f32)>,
}
pub(crate) fn install(
    r: &Renderer,
    scene: &v2::Scene,
    name: Option<&str>,
    base: &Path,
    transport: &install::TransportFacts,
) -> Result<Option<Installed>> {
    let finite = &transport.finite_media;
    if !finite.is_empty() {
        ensure!(
            scene.render.root.is_none()
                && scene.images.values().all(|image| image
                    .render
                    .as_ref()
                    .is_none_or(|render| render.root.is_none())),
            "stage 1 finite fog does not support subtree renders; render the whole scene or composite an externally rendered plate"
        );
        ensure!(
            !transport.computed_carriers,
            "stage 1 fog does not support computed carrier instance counts; bake fixed carrier instances or render the volume externally"
        );
        let mut installed = bounded::install(r, scene, name, base, finite)?;
        installed.prepare_point_work(scene)?;
        return Ok(Some(installed));
    }
    let Some(name) = name else {return Ok(None);};
    let mut installed = bounded::install(r, scene, Some(name), base, finite)?;
    // Prove termination before a vacuum identity can erase evaluation. An
    // unbounded callback is invalid even when its coefficients appear constant.
    installed.prepare_point_work(scene)?;
    if installed.instances.world_is_vacuum(scene, name)? {return Ok(None);}
    Ok(Some(installed))
}


/// A medium program's compiled module (cached by source).
pub(crate) fn compiled(r: &Renderer, source: &str, origin: &Path) -> Result<MediumProgram> {
    let abi = programs::abi();
    let key = programs::stage_key(b"native-medium-7", &[], &abi, source, origin)?;
    let tag = key.to_hex();
    programs::cached(
        r,
        key,
        &Compiler::discover(),
        &abi, source, origin,
        |compiler| compiler.compile_medium(&abi, source, origin, &tag[..12]),
    )
}

pub(crate) fn compile(
    r: &Renderer,
    scene: &v2::Scene,
    name: &str,
    base: &Path,
    world: bool,
) -> Result<(MediumProgram, Vec<u32>)> {
    let material = scene
        .materials
        .get(name)
        .with_context(|| format!("unknown world medium {name}"))?;
    let builtin = material.implementation() == v2::MaterialImplementation::OpenPbr;
    let (source, origin) = if builtin {
        // The reflected program is compiled in an isolated material workspace.
        let source = include_str!("../shaders/openpbr_medium.slang").replace(
            r#"#include "vork_spectral_basis.slang""#, include_str!("../shaders/vork_spectral_basis.slang"));
        (source, PathBuf::from("openpbr_medium.slang"))
    } else {
        let (source, origin, _) = programs::resolve_program_source(scene, base, &material.program, "medium")?;
        (source, origin)
    };
    let abi = programs::abi();
    let mut program = compiled(r, &source, &origin)?;
    if !program.warnings.trim().is_empty() {
        crate::warnings::diagnostic(program.warnings.trim());
    }
    let words = programs::pack_inputs(
        &program.inputs,
        &material.inputs.iter().filter(|(name, _)| !builtin || program.inputs.fields.iter().any(|f| f.name == **name))
            .map(|(input, value)| {
                ensure!(!builtin || matches!(value, v2::Input::Number(_) | v2::Input::Vector(_)),
                    "material {name}: interior {input} needs a numeric value inside the mesh");
                Ok((input.clone(), serde_json::to_value(value)?))
            }).collect::<Result<_>>()?,
        scene,
        base,
        |name, _| bail!("medium resource input {name} is unsupported in stage 1; use scalar/RGB physical coefficient programs, or render the volume externally"),
    )?;
    let dynamic = crate::materials::animated_inputs(scene)?.remove(name).unwrap_or_default();
    let generic_transport = crate::proofs::Group::Fog.disabled();
    if material.program == "std/height_fog" {
        if world && scene.render.settings.integrator.is_path() {
            admit_height_fog_world(&program.inputs, &words, &dynamic).with_context(|| {
                let sites = crate::install::medium_use_sites(&scene.nodes, &[name].into_iter().collect());
                format!("{}: inputs.emission", sites.join(", "))
            })?;
        }
        // Spatial transport is selected by the binding. Only static socket values
        // can remove a scattering or emission stage across all animation poses.
        let static_zero = |name: &str, zero_default: bool| -> Result<bool> {
            let (index, field) = program.inputs.fields.iter().enumerate()
                .find(|(_, field)| field.name == name).context("missing height fog input")?;
            Ok(!dynamic.contains(name) && if words[index / 32] & (1 << (index % 32)) == 0 {
                zero_default
            } else {
                words[field.offset..field.offset + field.ty.words()].iter().all(|&word| f32::from_bits(word) == 0.)
            })
        };
        program.scattering_free = !generic_transport && (static_zero("color", false)? || static_zero("density", false)?)
            && (static_zero("color2", false)? || static_zero("density2", true)?);
        program.emission_free = !generic_transport && static_zero("emission", true)?;
        program.time_dependent = false;
        program.homogeneous = false;
        return Ok((program, words));
    }
    let proof = program.inputs.varying_words(&words, &dynamic);
    program.time_dependent=program.time_dependent_for_inputs(&abi,&proof)?;
    program.scattering_free = !generic_transport && program.scattering_free_for_inputs(&abi, &proof)?;
    program.emission_free = !generic_transport && program.emission_free_for_inputs(&abi, &proof)?;
    // Finite carriers have a general tracking path. World transport also
    // uses homogeneity for admission because it has no finite tracking box.
    if generic_transport && !world {
        force_tracking(&mut program);
    } else if !program.homogeneous && program.homogeneous_for_inputs(&abi,&proof)? {
        program.homogeneous=true;
        // Two kernel variants per module share the reflected material words.
        // Distinct bridge names let homogeneous and varying instances coexist.
        let entry=format!("{}_homogeneous",program.native_point);
        program.native=program.native.replace(&program.native_point,&entry);
        program.native_point=entry;
    }
    Ok((program, words))
}

fn admit_height_fog_world(layout: &vork_slang::InputLayout, packed: &[u32],
    dynamic: &std::collections::BTreeSet<String>) -> Result<()> {
    let input = |name: &str, default: f32, channel: usize| -> Option<f32> {
        let (index, field) = layout.fields.iter().enumerate().find(|(_, field)| field.name == name)?;
        if dynamic.contains(name) { return None; }
        if packed[index / 32] & (1 << (index % 32)) == 0 { return Some(default); }
        Some(f32::from_bits(packed[field.offset + channel]))
    };
    // Each exponential term with positive falloff has finite optical depth
    // towards +Y. Only a constant positive extinction term can bound the
    // integral of the world program's position-independent emission there.
    // Leave animated or otherwise unknown coefficients to the frame guard.
    for channel in 0..3 {
        let no_tail = |density, falloff, color, absorption, default_density, default_falloff| {
            input(density, default_density, 0) == Some(0.)
                || input(falloff, default_falloff, 0).is_some_and(|v| v > 0.)
                || (input(color, 1., channel) == Some(0.) && input(absorption, 0., channel) == Some(0.))
        };
        if input("emission", 0., channel).is_some_and(|v| v > 0.)
            && no_tail("density", "falloff", "color", "absorption_color", 0.01, 0.1)
            && no_tail("density2", "falloff2", "color2", "absorption_color2", 0., 0.) {
            return Err(anyhow::Error::new(SampledRefusal(DIVERGENT_WORLD_EMISSION.into())));
        }
    }
    Ok(())
}

fn force_tracking(program: &mut MediumProgram) {
    program.homogeneous = false;
    // Give the tracking variant its own bridge when the world uses this module.
    let entry = format!("{}_tracked", program.native_point);
    program.native = program.native.replace(&program.native_point, &entry);
    program.native_point = entry;
}

#[cfg(test)]
#[path = "medium_numeric_tests.rs"]
mod numeric_tests;

#[path = "medium_bounded.rs"]
mod bounded;
pub(crate) use bounded::init_dense;
pub(crate) use bounded::VacuumCertificate;
pub(crate) use bounded::{EditLayout,sparse_sample_range};
#[path = "medium_bound.rs"]
pub(crate) mod bound;
pub(crate) use bound::certification_times;

/// Register one reflected point program and adapt world to medium coordinates.
fn native_coefficients(program: &MediumProgram,id:u32,bounded:bool,native:&mut Native) -> String {
    let module = format!("medium_program_{id}");
    native
        .modules
        .push((module.clone(), program.native.clone()));
    for path in &program.native_includes {
        if !native.includes.contains(path) {
            native.includes.push(path.clone());
        }
    }
    let base="context.input_base";
    let point = &program.native_point;
    let position = if bounded {
        "mul(float4(position,1.),context.inverse).xyz"
    } else {
        "position"
    };
    native.point_entries.push(format!("{point}_coefficients"));
    format!("import {module};\nMediumSample volume_{id}_medium_point(float3 position,MediumTransportContext context) {{let m={point}_coefficients({position},frame.scene.x,{base},position,vork_path_wavelength);return MediumSample(m.absorption,m.scattering,m.emission,medium_phase_parameter(m.anisotropy,m.diameter));}}\n")
}

/// Numerical tests run the same native modules as production with tiny buffers.
/// Their entry is `numerical_test`: MSL reserves and renames `main`.
#[cfg(test)]
pub(crate) fn test_pipeline(r: &Renderer, source: &str, native: &Native, entries: &[wgpu::BindGroupLayoutEntry], threads: (u32, u32, u32)) -> Result<wgpu::ComputePipeline> {
    test_pipeline_defines(r,source,native,entries,threads,&[])
}
/// Numerical kernels that call guarded engine helpers bind a real diagnostics
/// buffer after their own resources in group zero.
#[cfg(test)]
pub(crate) fn test_loop_pipeline(r: &Renderer, source: &str, native: &Native, entries: &[wgpu::BindGroupLayoutEntry], threads: (u32,u32,u32)) -> Result<(wgpu::ComputePipeline,wgpu::Buffer)> {
    test_loop_pipeline_defines(r, source, native, entries, threads, &[])
}

#[cfg(test)]
pub(crate) fn test_loop_pipeline_defines(r: &Renderer, source: &str, native: &Native,
    entries: &[wgpu::BindGroupLayoutEntry], threads: (u32,u32,u32), extra: &[&str],
) -> Result<(wgpu::ComputePipeline,wgpu::Buffer)> {
    let binding = entries.iter().map(|entry| entry.binding).max().map_or(0, |index| index + 1);
    let register = entries.iter().filter(|entry| matches!(entry.ty,
        wgpu::BindingType::Buffer { .. } | wgpu::BindingType::AccelerationStructure { .. })).count();
    let mut layout = entries.to_vec();
    layout.push(pipelines::buffer_entry(binding, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage {read_only:false}));
    let binding_define = format!("-DVORK_LOOP_ERROR_BINDING={binding}");
    let register_define = format!("-DVORK_LOOP_ERROR_REGISTER=u{register}");
    let mut defines = extra.to_vec();
    defines.extend([binding_define.as_str(), register_define.as_str()]);
    let pipeline = test_pipeline_defines(r, source, native, &layout, threads, &defines)?;
    let errors = init(&r.device,"numerical kernel diagnostics",bytemuck::cast_slice(&materials::SHADER_DIAGNOSTICS_INIT),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    Ok((pipeline,errors))
}

#[cfg(test)]
pub(crate) fn test_pipeline_defines(r: &Renderer, source: &str, native: &Native, entries: &[wgpu::BindGroupLayoutEntry], threads: (u32,u32,u32), extra: &[&str]) -> Result<wgpu::ComputePipeline> {
    let mut owned = programs::abi().native_modules();
    owned[0].1=programs::abi().module();
    owned.extend(native.modules.clone());
    let mut modules = crate::native::SOURCES.to_vec();
    modules.extend(owned.iter().map(|(n,s)| (n.as_str(),s.as_str())));
    // Match wgpu's dense per-resource-class Metal slots even when imported
    // declarations precede the output or an unused resource is eliminated.
    let mut source = source.to_owned();
    let mut sorted: Vec<_> = entries.iter().collect();
    sorted.sort_by_key(|e| e.binding);
    let mut slots = [0u32; 3];
    for entry in sorted {
        let (class, counter) = match entry.ty {
            wgpu::BindingType::Buffer {ty, ..} => (match ty {
                wgpu::BufferBindingType::Uniform => 'b',
                wgpu::BufferBindingType::Storage {read_only:true} => 't',
                wgpu::BufferBindingType::Storage {read_only:false} => 'u',
            }, 0),
            wgpu::BindingType::AccelerationStructure {..} => ('t', 0),
            wgpu::BindingType::Texture {..} => ('t', 1),
            wgpu::BindingType::StorageTexture {..} => ('u', 1),
            wgpu::BindingType::Sampler(_) => ('s', 2),
            _ => anyhow::bail!("unsupported numerical test resource"),
        };
        let annotation = format!("[[vk::binding({},0)]]", entry.binding);
        // Page tables declare a Metal argument buffer and a Vulkan array.
        let mut from = 0;
        while let Some(start) = source[from..].find(&annotation).map(|at| from + at) {
            let end = start + source[start..].find(';').context("numerical resource declaration")?;
            let mut declaration = source[start..end].to_owned();
            if let Some(register) = declaration.find(" : register(") {declaration.truncate(register);}
            let class = if declaration.contains("ParameterBlock<") {'b'} else {class};
            declaration.push_str(&format!(" : register({class}{})", slots[counter]));
            source.replace_range(start..end, &declaration);
            from = start + declaration.len();
        }
        slots[counter] += 1;
    }
    modules.push(("medium_test", &source));
    // Passthrough modules require the native target's representation, not a
    // backend restriction on the numerical kernel being tested.
    let metal = r.adapter_info.backend == wgpu::Backend::Metal;
    let (_, target, flags) = if metal {crate::forward_variant::METAL_TARGET} else {crate::forward_variant::SPIRV_TARGET};
    let mut args = vec!["-target", target];
    args.extend_from_slice(crate::forward_variant::SLANG_FLAGS);
    args.extend_from_slice(flags);
    let defines=native.defines();
    args.extend(defines.iter().map(String::as_str));
    args.extend_from_slice(extra);
    // Numerical transport oracles exercise the certified path arithmetic contract.
    args.extend(vork_slang::MEDIUM_FP_FLAGS);
    let include: Vec<_> = native.includes.iter().map(|p| p.display().to_string()).collect();
    for path in &include {args.extend(["-I",path]);}
    let code = Compiler::discover().compile_modules(&modules, "medium_test", &[("numerical_test","compute")], &args)?;
    let msl = metal.then(|| std::str::from_utf8(&code)).transpose()?;
    let math_mode = wgpu::ShaderMathMode::from_safe(vork_slang::metal_source::requests_safe_math(&args));
    let shader = crate::native::module(&r.device, "native medium numerical test", (!metal).then_some(code.as_slice()), msl, threads, math_mode);
    let bind = r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label: None, entries});
    let layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {label: None, bind_group_layouts: &[Some(&bind)], immediate_size: 0});
    let pipeline = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label: None, layout: Some(&layout), module: &shader, entry_point: Some("numerical_test"), compilation_options: Default::default(), cache: None});
    r.errors.check()?;
    Ok(pipeline)
}

impl Installed {
    pub(crate) fn bind_inputs(&self, plan: &mut animation::Plan, words: &mut [u32], base: usize) -> Result<()> {
        for (name, offset, layout, time_offset) in &self.inputs {
            let tracks = plan.material_inputs().into_iter().filter(|(material, input)|
                material == name && layout.fields.iter().any(|field| &field.name == input));
            programs::bind_input_tracks(plan, tracks, layout, &mut words[*offset..*offset + layout.words],
                base + offset, *time_offset, false)?;
        }
        Ok(())
    }
}

// Receiver support does not link illumination, point programs or their exported
// transport adapters. Keep this reduction small on both native backends.
