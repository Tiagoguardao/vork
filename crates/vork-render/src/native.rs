//! Native backend code paths (DESIGN §5: native calls live in one module).
//! Slang compiles every renderer entry point at build time to SPIR-V for
//! Vulkan and MSL for Metal. A build embeds the form its platform runs: MSL on
//! Apple, SPIR-V everywhere else (tests embed both). wgpu receives native backend code
//! through its passthrough path, so naga neither translates nor validates
//! them. `tests` checks Slang's reflection against the pipeline layout tables
//! instead, including the Metal resource indices wgpu-hal assigns.
include!(concat!(env!("OUT_DIR"), "/slang_shaders.rs"));

/// One entry point compiled by `build_slang.rs`, its own shader module.
pub(crate) struct Compiled {
    pub name: &'static str,
    pub entry: &'static str,
    spirv: &'static [u8],
    msl: &'static str,
    metal_math_mode: wgpu::ShaderMathMode,
    /// Exact shipped-entry identities, computed with the immutable code at build time.
    input_keys: [[u8; 32]; 2],
    /// Compute threadgroup size (Metal reads it from the module descriptor); zero otherwise.
    pub(crate) threads: (u32, u32, u32),
    #[cfg(test)]
    stage: &'static str,
    #[cfg(test)]
    spirv_reflection: &'static str,
    #[cfg(test)]
    msl_reflection: &'static str,
}

impl Compiled {
    pub(crate) fn input_key(&self,metal:bool)->blake3::Hash {
        self.input_keys[usize::from(metal)].into()
    }
}

/// The shader module for `shader` on this device's backend.
pub(crate) fn shader_module(device: &wgpu::Device, shader: &Compiled) -> wgpu::ShaderModule {
    shader_module_for_stage(device, shader, vork_slang::compile_memory::DriverStage::Standard)
}

pub(crate) fn shader_module_for_stage(
    device: &wgpu::Device,
    shader: &Compiled,
    stage: vork_slang::compile_memory::DriverStage,
) -> wgpu::ShaderModule {
    // An Apple build embeds no SPIR-V; hand wgpu only code that exists. Metal
    // source is always passed: its capture refuses an empty module by name.
    module_with_stage(
        device,
        shader.name,
        Some(shader.spirv).filter(|code| !code.is_empty()),
        Some(shader.msl),
        shader.threads,
        stage,
        shader.metal_math_mode,
    )
}

/// Built-in surface capabilities are late constants, independent of the
/// module's resource interface. Change their defaults before driver compilation;
/// dependent OpSpecConstantOp expressions remain for the driver to fold.
pub(crate) fn surface_module_for_stage(
    device: &wgpu::Device,
    shader: &Compiled,
    capabilities: &[(&str, crate::forward_variant::Capability)],
    stage: vork_slang::compile_memory::DriverStage,
) -> anyhow::Result<wgpu::ShaderModule> {
    let mut code=shader.spirv.to_vec();
    specialize_surface(&mut code,capabilities)?;
    Ok(module_with_stage(device,shader.name,Some(&code),None,shader.threads,stage,wgpu::ShaderMathMode::Fast))
}

fn specialize_surface(code: &mut [u8], capabilities: &[(&str, crate::forward_variant::Capability)]) -> anyhow::Result<()> {
    use crate::forward_variant::Capability;
    use vork_slang::spirv::SpecConstant;
    // Keep Slang's shared functions without constraining the device compiler's register allocation.
    crate::slang_forward::allow_driver_inlining(code)?;
    let values: Vec<SpecConstant> = capabilities
        .iter()
        .map(|(_, value)| match *value {
            Capability::Bool(v) => SpecConstant::Bool(v),
            Capability::Uint(v) => SpecConstant::Uint(v),
        })
        .collect();
    vork_slang::spirv::specialize_constants(code, &values)
}

/// A native shader module. wgpu selects the code for this device's backend.
pub(crate) fn module(
    device: &wgpu::Device,
    label: &str,
    spirv: Option<&[u8]>,
    msl: Option<&str>,
    threads: (u32, u32, u32),
    math_mode: wgpu::ShaderMathMode,
) -> wgpu::ShaderModule {
    module_with_stage(
        device,
        label,
        spirv,
        msl,
        threads,
        vork_slang::compile_memory::DriverStage::Standard,
        math_mode,
    )
}

pub(crate) fn module_with_stage(
    device: &wgpu::Device,
    label: &str,
    spirv: Option<&[u8]>,
    msl: Option<&str>,
    threads: (u32, u32, u32),
    _stage: vork_slang::compile_memory::DriverStage,
    math_mode: wgpu::ShaderMathMode,
) -> wgpu::ShaderModule {
    #[cfg(test)]
    if let (Some(directory), Some(source)) = (std::env::var_os("VORK_INSTALLED_METAL_DIR"), msl) {
        assert!(!source.trim().is_empty(), "empty installed MSL module: {label}");
        let name = blake3::hash(source.as_bytes()).to_hex();
        crate::output_run::write_atomic_once(
            &std::path::PathBuf::from(directory).join(format!("{name}.metal")),
            source.as_bytes(),
        ).expect("capture installed MSL");
    }
    // MacCI supplies only MSL to the no-op device, which otherwise picks SPIR-V.
    #[cfg(all(test, feature = "macci-capture"))]
    let capturing_metal = crate::macci_capture::enabled();
    #[cfg(all(test, feature = "macci-capture"))]
    let spirv = spirv.filter(|_| !capturing_metal || msl.is_none());

    // Slang does not annotate vertex positions. Depth-equal prepass/forward
    // pairs need invariance even when their vertex entry points differ.
    #[cfg(all(test, feature = "macci-capture", not(target_vendor = "apple")))]
    let invariant = msl.filter(|_| capturing_metal).map(invariant_vertex_positions);
    #[cfg(all(test, feature = "macci-capture", not(target_vendor = "apple")))]
    let msl = invariant.as_deref().or(msl);
    #[cfg(target_vendor = "apple")]
    let msl = msl.map(invariant_vertex_positions);

    // Metal also compiles on library creation, before a pipeline descriptor exists.
    #[cfg(target_vendor = "apple")]
    let _permit = vork_slang::compile_memory::driver(
        vork_slang::compile_memory::DriverWork::new(
            vork_slang::compile_memory::DriverTarget::Metal,
            _stage,
            msl.as_ref().map_or(0, |source| source.len()),
        ),
    );

    // SAFETY: callers supply code emitted by the pinned shader compilers for
    // this entry point and its pipeline layout.
    let start=std::time::Instant::now();
    let _event=vork_slang::progress::announce("shader module",label);
    let module=unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some(label),
            spirv: spirv.map(wgpu::util::make_spirv_raw),
            msl: msl.map(Into::into),
            num_workgroups: threads,
            math_mode,
            ..Default::default()
        })
    };
    crate::timing::creation(device,label,"shader module",0.,start.elapsed().as_secs_f64()*1000.);
    module
}

/// Each Slang module contains one entry point. Never annotate fragment inputs.
#[cfg(any(target_vendor = "apple", test))]
fn invariant_vertex_positions(source: &str) -> std::borrow::Cow<'_, str> {
    if source.contains("[[vertex]]") {
        source.replace("[[position]];", "[[position, invariant]];").into()
    } else {
        source.into()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::Value;
    use wgpu::{BindGroupLayoutEntry, BindingType, ShaderStages};

    #[test]
    fn shipped_spirv_allows_driver_inlining() {
        for shader in ALL {
            if shader.spirv.is_empty() { continue; }
            let mut normalized = shader.spirv.to_vec();
            vork_slang::spirv::allow_driver_inlining(&mut normalized).unwrap();
            assert_eq!(
                shader.spirv, normalized,
                "shipped SPIR-V shader {} must not retain OpFunction DontInline",
                shader.name
            );
        }
    }

    #[test]
    fn shipped_reflections_retain_compiler_boundaries_with_driver_inlining() {
        let code = REFLECTIONS_HITS_COMPUTE.spirv;
        let mut normalized = code.to_vec();
        vork_slang::spirv::allow_driver_inlining(&mut normalized).unwrap();
        assert_eq!(code, normalized, "shipped reflection boundaries must permit driver inlining");
        let words: Vec<u32> = code.chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let mut at = 5;
        let mut calls = 0;
        while at < words.len() {
            if words[at] & 0xffff == 57 { calls += 1; } // OpFunctionCall
            at += (words[at] >> 16) as usize;
        }
        assert!(calls > 0, "reflection lighting must remain shared through Slang optimization");
    }

    #[test]
    fn shipped_input_keys_match_embedded_code() {
        for shader in ALL {
            for metal in [false, true] {
                let mut hash = blake3::Hasher::new();
                hash.update(b"shipped-entry-v2");
                hash.update(&[u8::from(metal)]);
                if metal {
                    hash.update(&[u8::from(shader.metal_math_mode.is_safe())]);
                }
                let code = if metal { shader.msl.as_bytes() } else { shader.spirv };
                for part in [code, shader.entry.as_bytes()] {
                    hash.update(&(part.len() as u64).to_le_bytes());
                    hash.update(part);
                }
                let threads = if metal { shader.threads } else { (0, 0, 0) };
                for size in [threads.0, threads.1, threads.2] {
                    hash.update(&size.to_le_bytes());
                }
                assert_eq!(shader.input_key(metal), hash.finalize(), "{}, metal={metal}", shader.name);
            }
        }
    }

    #[test]
    fn shipped_metal_math_mode_matches_precise_modules() {
        if !slang_shaders_metal::EMBEDDED_METAL {
            return;
        }
        assert!(!ENVIRONMENT_FILTER_MAIN.msl.is_empty());
        assert_eq!(ENVIRONMENT_FILTER_MAIN.metal_math_mode, wgpu::ShaderMathMode::Safe);
        assert_eq!(DENOISE_PACK.metal_math_mode, wgpu::ShaderMathMode::Safe);
        assert_eq!(DECOUPLED_VISIBILITY_FS.metal_math_mode, wgpu::ShaderMathMode::Fast);
        for shader in ALL.iter().filter(|shader| !shader.msl.is_empty()) {
            let has_pragma = shader.msl.contains("#pragma METAL fp math_mode(safe)");
            assert_eq!(
                shader.metal_math_mode.is_safe(),
                has_pragma,
                "shipped shader {} math_mode metadata drifted from its compiler flags",
                shader.name,
            );
        }
    }

    #[test]
    fn absent_anisotropy_prunes_base_and_coat_inputs() -> anyhow::Result<()> {
        use crate::forward_variant::*;
        let body = r#"
import closure;
import bsdf;
[[vk::binding(0,7)]] StructuredBuffer<float> base_anisotropy;
[[vk::binding(1,7)]] RWStructuredBuffer<float3> result;
[[vk::binding(2,7)]] StructuredBuffer<Closure> closures;
[[vk::binding(3,7)]] StructuredBuffer<float> coat_anisotropy;
[shader("compute")][numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID) {
    Surface s={};s.closure=closures[id.x];
    s.closure.specular_roughness_anisotropy=base_anisotropy[id.x];
    s.closure.coat_roughness_anisotropy=coat_anisotropy[id.x];
    let c=surface_response<Key>(s).closure;
    result[id.x]=float3(c.specular_roughness_anisotropy,c.coat_roughness_anisotropy,
        coat_directional_albedo<Key>(c,float3(0.,0.,1.)));
}
"#;
        let owned = crate::programs::abi().native_modules();
        for prune_dielectric in [false, true] {
        for (flags, base, coat) in [(0,false,false), (FEATURE_ANISOTROPY,true,false),
            (FEATURE_ANISOTROPY|FEATURE_COAT_ANISOTROPY,true,true)] {
            let source = variant_module(FEATURE_SPECIALIZED | FEATURE_COAT | flags,
                false, false, false, None, body);
            let mut modules = SOURCES.to_vec();
            modules.extend(owned.iter().map(|(name, source)| (name.as_str(), source.as_str())));
            modules.push(("anisotropy_pruning", &source));
            let mut args = vec!["-target", "spirv", "-zero-initialize"];
            if prune_dielectric {args.extend_from_slice(&["-DVORK_UNIT_IOR", "-DVORK_UNIT_BOUNDARY_IOR", "-DVORK_NO_GLTF_TINT"]);}
            args.extend_from_slice(SLANG_FLAGS);
            args.extend_from_slice(SPIRV_TARGET.2);
            let code = vork_slang::Compiler::discover().compile_modules(
                &modules, "anisotropy_pruning", &[("main", "compute")], &args)?;
            let decorations=spirv_decorations(&code);
            for (binding, enabled) in [(0,base),(3,coat)] {
                assert_eq!(decorations.iter().any(|&(id,d,v)| d==33 && v==binding
                    && decorations.contains(&(id,34,7))),
                    enabled,"anisotropy binding {binding}, flags {flags:x}");
            }
            let words:Vec<u32>=code.chunks_exact(4).map(|w|u32::from_le_bytes(w.try_into().unwrap())).collect();
            let mut at=5;let mut quadrature=false;
            while at<words.len() {
                quadrature |= words[at]&0xffff==246; // OpLoopMerge
                at+=(words[at]>>16) as usize;
            }
            assert_eq!(quadrature,coat,"coat quadrature, flags {flags:x}");
        }
        }
        Ok(())
    }

    #[test]
    fn native_queues_and_buffers_keep_their_instance_identity() {
        let (first_device, first_queue) = wgpu::Device::noop(&Default::default());
        let (second_device, second_queue) = wgpu::Device::noop(&Default::default());
        let desc = wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        };
        let first_buffer = first_device.create_buffer(&desc);
        let second_buffer = second_device.create_buffer(&desc);

        fn check<T: Clone + std::fmt::Debug + Ord + std::hash::Hash>(first: T, second: T) {
            assert_eq!(first, first.clone());
            assert_ne!(first, second);
            let ordered = std::collections::BTreeMap::from([(first.clone(), 1), (second.clone(), 2)]);
            let hashed = std::collections::HashMap::from([(first.clone(), 1), (second.clone(), 2)]);
            assert_eq!((ordered[&first], ordered[&second]), (1, 2));
            assert_eq!((hashed[&first], hashed[&second]), (1, 2));
        }

        check(first_queue, second_queue);
        check(first_buffer, second_buffer);
    }

    #[test]
    fn embedded_metal_flag_matches_shipped_msl() {
        assert_eq!(
            ALL.iter().any(|shader| !shader.msl.is_empty()),
            slang_shaders_metal::EMBEDDED_METAL,
            "EMBEDDED_METAL must match whether shipped MSL was compiled",
        );
        assert_eq!(
            ALL.iter().any(|shader| !shader.msl_reflection.is_empty()),
            slang_shaders_metal::EMBEDDED_METAL,
            "EMBEDDED_METAL must match whether shipped Metal reflection was compiled",
        );
    }

    #[test]
    fn installed_metal_capture_rejects_empty_implicit_modules() -> anyhow::Result<()> {
        const CHILD: &str = "VORK_TEST_EMPTY_IMPLICIT_MSL";
        if std::env::var_os(CHILD).is_some() {
            let (device, _) = wgpu::Device::noop(&Default::default());
            let shader = Compiled {
                name: "empty implicit witness", entry: "main", spirv: &[], msl: "",
                metal_math_mode: wgpu::ShaderMathMode::Fast,
                input_keys: [[0; 32]; 2],
                threads: (1, 1, 1), stage: "compute",
                spirv_reflection: "", msl_reflection: "",
            };
            let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| shader_module(&device, &shader)));
            let panic = rejected.err().expect("an empty implicit module must fail capture");
            let message = panic.downcast_ref::<String>().map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied()).unwrap_or("");
            assert!(message.contains("empty installed MSL module: empty implicit witness"), "{message}");
            return Ok(());
        }
        // Keep the capture environment local to a subprocess: other tests may
        // deliberately create check-only placeholders with no native code.
        let directory = std::env::temp_dir().join(format!("vork-empty-msl-{}", std::process::id()));
        std::fs::create_dir_all(&directory)?;
        let result = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "native::tests::installed_metal_capture_rejects_empty_implicit_modules", "--nocapture"])
            .env(CHILD, "1").env("VORK_INSTALLED_METAL_DIR", &directory).output()?;
        std::fs::remove_dir_all(directory)?;
        anyhow::ensure!(result.status.success(), "empty implicit capture: {}{}",
            String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
        Ok(())
    }

    #[test]
    fn late_surface_artifacts_keep_dispatch_sizes_and_accept_capabilities() -> anyhow::Result<()> {
        use crate::{forward_variant::*,surface_native::SurfaceKernel};
        use std::collections::HashSet;

        let mut interfaces = HashSet::new();
        for &(interface, shader) in SURFACES {
            assert!(interfaces.insert(interface),
                "duplicate surface interface {}", shader.name);
            let threads=match interface.family {
                SurfaceKernel::Gi=>GI_RAY_COMPUTE.threads,
                SurfaceKernel::Reflections=>REFLECTIONS_HITS_COMPUTE.threads,
                SurfaceKernel::Probes=>PROBE_UPDATE_TRACE.threads,
                SurfaceKernel::Directional=>PROBE_UPDATE_DIRECTIONAL_TRACE.threads,
                SurfaceKernel::Evaluate=>CAMERAS.iter().find(|(_,stage,_)|*stage=="evaluate").unwrap().2.threads,
                SurfaceKernel::Indirect=>(vork_slang::registry::CAMERA_INDIRECT_GROUP,1,1),
                SurfaceKernel::Occupancy=>(8,8,1),
            };
            assert_eq!(shader.threads,threads,"{}",shader.name);
            let mut minimal=shader.spirv.to_vec();
            specialize_surface(&mut minimal,&variant_capabilities(FEATURE_SPECIALIZED,false,false,false))?;
            let mut complete=shader.spirv.to_vec();
            specialize_surface(&mut complete,&variant_capabilities(u128::MAX,true,true,true))?;
            assert_ne!(minimal,complete,"{} has no late capabilities",shader.name);
        }

        let mut expected = HashSet::new();
        for family in SurfaceKernel::ALL {
            for coverage in [false, true] {
                let base = SurfaceInterface {
                    family, rays: false, probes: false, coverage, boundaries: 0, packed_attributes: false,
                };
                match family {
                    SurfaceKernel::Evaluate => {
                        for probes in [false, true] {
                            expected.insert(SurfaceInterface { rays: true, probes, ..base });
                            if !coverage {
                                expected.insert(SurfaceInterface { probes, ..base });
                                for rays in [false, true] {
                                    expected.insert(SurfaceInterface {
                                        rays, probes, packed_attributes: true, ..base
                                    });
                                }
                            }
                        }
                    }
                    SurfaceKernel::Indirect => {
                        expected.insert(SurfaceInterface { rays: true, probes: true, ..base });
                    }
                    SurfaceKernel::Occupancy => {}
                    SurfaceKernel::Gi | SurfaceKernel::Reflections => {
                        for probes in [false, true] {
                            expected.insert(SurfaceInterface { probes, ..base });
                        }
                        expected.insert(SurfaceInterface { coverage: false, packed_attributes: true, ..base });
                    }
                    SurfaceKernel::Probes | SurfaceKernel::Directional => {
                        expected.insert(SurfaceInterface { probes: true, ..base });
                    }
                }
            }
        }
        // Boundary-aware entries require ray bindings, probes and coverage.
        for family in [SurfaceKernel::Evaluate, SurfaceKernel::Occupancy] {
            expected.insert(SurfaceInterface {
                family, rays: true, probes: true, coverage: true, boundaries: 1, packed_attributes: false,
            });
        }
        assert_eq!(interfaces, expected);
        Ok(())
    }

    #[test]
    fn shipped_cameras_match_typed_recipes() {
        use std::collections::HashSet;
        use crate::camera_native::{CameraRays, CameraThreads, RECIPES, recipe};
        let mut seen = HashSet::new();
        for &(ray, stage, shader) in CAMERAS {
            assert!(seen.insert((ray, stage)), "duplicate shipped camera ({ray}, {stage})");
            let spec = recipe(stage);
            let expected_threads = match spec.threads {
                CameraThreads::BinWidth => (vork_slang::registry::CAMERA_BIN_GROUP_WIDTH, 1, 1),
                CameraThreads::Tile8x8 => (8, 8, 1),
            };
            assert_eq!(shader.entry, spec.entry, "{stage}");
            assert_eq!(shader.threads, expected_threads, "{stage}");
        }
        let expected: HashSet<_> = RECIPES.iter().flat_map(|spec| {
            let rays: &[u8] = match spec.rays {
                CameraRays::Both | CameraRays::SharedNoRays => &[0, 1],
                CameraRays::RaysOnly => &[1],
            };
            rays.iter().map(move |&ray| (ray, spec.stage))
        }).collect();
        assert_eq!(seen, expected);
    }

    #[test]
    fn runtime_sources_contain_registered_generated_modules_without_build_wrappers() {
        use std::collections::{HashMap, HashSet};
        let mut by_name = HashMap::new();
        for &(name, source) in SOURCES {
            assert!(by_name.insert(name, source).is_none(), "duplicate runtime module {name}");
        }
        let generated: HashSet<&str> = GENERATED_RUNTIME_MODULES.iter().copied().collect();
        assert_eq!(generated.len(), GENERATED_RUNTIME_MODULES.len());
        for &name in GENERATED_RUNTIME_MODULES {
            assert!(by_name.contains_key(name), "missing generated runtime module {name}");
        }
        let decoupled = by_name["decoupled"];
        assert!(decoupled.contains("evaluation_load"), "runtime decoupled must be the generated module");
        assert!(!decoupled.contains("// EVALUATION_STORAGE"), "runtime decoupled kept raw placeholder");
        for forbidden in ["camera_environment", "camera_dispatch"] {
            assert!(!by_name.contains_key(forbidden), "build-only module leaked into SOURCES: {forbidden}");
        }
        let build_wrappers = CAMERAS
            .iter()
            .map(|(_, _, shader)| shader.name)
            .chain(SURFACES.iter().map(|(_, shader)| shader.name))
            .chain(STREAMS.iter().map(|(_, _, _, shader)| shader.name))
            .chain(CONTROL_GENERICS.iter().map(|(_, _, _, shader)| shader.name))
            .chain(ALL.iter().map(|shader| shader.name).filter(|name| name.starts_with("resolve_")));
        for wrapper in build_wrappers {
            assert!(
                !by_name.contains_key(wrapper),
                "build-only wrapper leaked into SOURCES: {wrapper}",
            );
        }
    }

    #[test]
    fn late_surface_defaults_preserve_dependent_expressions() -> anyhow::Result<()> {
        use crate::forward_variant::Capability;
        let words=[0x07230203u32,0x00010500,0,32,0,
            (4<<16)|71,2,1,0, (4<<16)|71,3,1,1,
            (3<<16)|49,1,2, (4<<16)|50,4,3,0,
            (6<<16)|52,4,5,128,3,3,
            (5<<16)|54,1,6,2,7,(1<<16)|56];
        let mut code:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
        specialize_surface(&mut code,&[("bool",Capability::Bool(true)),("uint",Capability::Uint(0x87654321))])?;
        let mut expected=words;
        expected[13]=(3<<16)|48;expected[19]=0x87654321;expected[29]=0;
        assert_eq!(code,expected.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
        assert!(specialize_surface(&mut code,&[("wrong",Capability::Uint(1))]).is_err());
        Ok(())
    }

    #[test]
    fn metal_callbacks_link_without_unreachable_mutable_library_exports() -> anyhow::Result<()> {
        let modules = [
            ("callbacks", "internal extern uint callback(out uint value); public uint read_callback() {uint v;return callback(v)+v;}"),
            ("main", r#"import callbacks; export uint callback(out uint value) {value=7u;return 3u;} [[vk::binding(0,0)]] RWStructuredBuffer<uint> output; [shader("compute")][numthreads(1,1,1)] void entry() {output[0]=1u;}"#),
        ];
        let (_, target, flags) = crate::forward_variant::METAL_TARGET;
        let args: Vec<_> = ["-target",target].into_iter().chain(flags.iter().copied()).collect();
        let code = vork_slang::Compiler::discover().compile_modules(&modules,"main",&[("entry","compute")],&args)?;
        assert!(!String::from_utf8(code)?.contains("uint callback("));
        Ok(())
    }

    #[test]
    fn emitted_vertex_locations_match_stream_bindings() {
        fn inputs(v: &Value, out: &mut std::collections::BTreeMap<String,u64>) {
            if v["binding"]["kind"]=="varyingInput" {
                if let (Some(name),Some(index))=(v["name"].as_str(),v["binding"]["index"].as_u64()) {
                    out.insert(name.to_owned(),index);
                }
            }
            match v {
                Value::Object(o)=>for child in o.values() {inputs(child,out);},
                Value::Array(a)=>for child in a {inputs(child,out);},
                _=>(),
            }
        }
        for &(_,_,_,shader) in STREAMS.iter().filter(|s|s.3.stage=="vertex") {
            let mut locations=std::collections::BTreeMap::new();
            inputs(&serde_json::from_str::<Value>(shader.spirv_reflection).unwrap()["entryPoints"][0],&mut locations);
            if !locations.contains_key("next_p") {continue;}
            for (name,index) in [("POSITION",0),("NORMAL",1),("TEXCOORD_0",2),
                ("previous_p",3),("COLOR_0",4),("TANGENT",5),("TEXCOORD_1",6),("rest",15),("next_p",16)] {
                assert_eq!(locations.get(name),Some(&index),"{}: {name}",shader.name);
            }
        }
    }

    #[test]
    fn shipped_attribute_stages_preserve_their_varying_interface() {
        fn attributes(reflection: &str, kind: &str) -> std::collections::BTreeMap<String,u64> {
            fn walk(v:&Value, kind:&str, out:&mut std::collections::BTreeMap<String,u64>) {
                if let Some(name) = v.get("name").and_then(Value::as_str) {
                    if name.starts_with("attr") && v["binding"]["kind"]==kind {
                        out.insert(name.into(),v["binding"]["index"].as_u64().unwrap());
                    }
                }
                match v {
                    Value::Object(o)=>for child in o.values() {walk(child,kind,out);},
                    Value::Array(a)=>for child in a {walk(child,kind,out);},
                    _=>(),
                }
            }
            let mut out=std::collections::BTreeMap::new();
            let json:Value=serde_json::from_str(reflection).unwrap();
            walk(&json["entryPoints"][0],kind,&mut out);out
        }
        assert_eq!(CONTROL_GENERICS.iter().map(|p| p.0 as usize).max(), Some(crate::constants::PRECOMPILED_ATTRIBUTE_SLOTS));
        assert_eq!(STREAMS.iter().map(|s|s.0 as usize).max(), Some(crate::constants::PRECOMPILED_ATTRIBUTE_SLOTS));
        for &(count,_,_,vertex) in STREAMS.iter().filter(|s|s.3.stage=="vertex") {
            if slang_shaders_metal::EMBEDDED_METAL {
                assert!(!vertex.msl_reflection.is_empty(), "{}: missing Metal reflection", vertex.name);
            }
            for reflection in [vertex.spirv_reflection,vertex.msl_reflection].into_iter().filter(|r|!r.is_empty()) {
                assert_eq!(attributes(reflection,"varyingOutput").len(),count as usize,"{}",vertex.name);
            }
        }
        for &(count,_,_,fragment) in CONTROL_GENERICS {
            let vertex = if count==0 {&DEPTH_MAIN_VS} else {
                STREAMS.iter().find(|&&(a,m,e,_)|a==count && m=="depth" && e=="main_vs").unwrap().3
            };
            if slang_shaders_metal::EMBEDDED_METAL {
                assert!(!vertex.msl_reflection.is_empty(), "{}: missing Metal reflection", vertex.name);
                assert!(!fragment.msl_reflection.is_empty(), "{}: missing Metal reflection", fragment.name);
            }
            for (v,f) in [(vertex.spirv_reflection,fragment.spirv_reflection),(vertex.msl_reflection,fragment.msl_reflection)].into_iter().filter(|(v,f)|!v.is_empty() && !f.is_empty()) {
                assert_eq!(attributes(v,"varyingOutput"),attributes(f,"varyingInput"),
                    "{} -> {}",vertex.name,fragment.name);
            }
        }
    }

    #[test]
    fn metal_invariance_only_changes_vertex_position_outputs() {
        let destination = std::env::var_os("VORK_CHECK_METAL_DIR").map(std::path::PathBuf::from);
        if !slang_shaders_metal::EMBEDDED_METAL {
            assert!(
                destination.is_none(),
                "VORK_CHECK_METAL_DIR requires embedded Metal shaders (include metal in VORK_SHADER_TARGETS)",
            );
            return;
        }
        let mut vertex_shaders = 0;
        for shader in ALL.iter().filter(|shader| !shader.msl.is_empty()) {
            let invariant = invariant_vertex_positions(shader.msl);
            if let Some(destination) = &destination {
                std::fs::write(destination.join(format!("{}.metal", shader.name)), invariant.as_bytes()).unwrap();
            }
            if shader.stage == "vertex" {
                vertex_shaders += 1;
                assert!(shader.msl.contains("[[position]];"), "{}", shader.name);
                assert!(!invariant.contains("[[position]];"), "{}", shader.name);
                assert!(invariant.contains("[[position, invariant]];"), "{}", shader.name);
                assert_eq!(
                    invariant.replace("[[position, invariant]];", "[[position]];"),
                    shader.msl,
                    "{}: only vertex output annotations may change", shader.name,
                );
            } else {
                assert_eq!(invariant, shader.msl, "{}: fragment/compute unchanged", shader.name);
            }
        }
        assert!(vertex_shaders > 0, "no vertex shader emitted MSL; invariance check is vacuous");
    }

    /// Every fragment SV_Depth must reach MSL as a depth attribute.
    #[test]
    fn metal_fragment_depth_outputs_write_depth() {
        if !slang_shaders_metal::EMBEDDED_METAL {
            return;
        }
        let mut depth_writers = 0;
        for shader in ALL.iter().filter(|shader| shader.stage == "fragment" && !shader.msl.is_empty()) {
            if shader.msl_reflection.contains("\"SV_DEPTH\"") {
                depth_writers += 1;
                assert!(shader.msl.contains("[[depth(any)]]"), "{}: SV_Depth is not a Metal depth output", shader.name);
            }
        }
        assert!(depth_writers > 0, "no fragment shader writes SV_Depth; the check is vacuous");
    }

    fn stage(name: &str, stage: &str) -> ShaderStages {
        match stage {
            "vertex" => ShaderStages::VERTEX,
            "fragment" => ShaderStages::FRAGMENT,
            "compute" => ShaderStages::COMPUTE,
            other => panic!("{name}: stage {other}"),
        }
    }

    /// Parameters entry point `entry` uses, from Slang's reflection JSON.
    fn used(json: &str, entry: &str) -> Vec<(String, Value)> {
        let reflection: Value = serde_json::from_str(json).unwrap();
        let globals = reflection["parameters"].as_array().unwrap();
        let point = reflection["entryPoints"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == entry)
            .unwrap_or_else(|| panic!("no entry point {entry}"));
        let bindings = point["bindings"].as_array().map_or(&[][..], |b| &b[..]);
        assert!(
            bindings.iter().all(|b| b.to_string().contains("\"used\"")),
            "{entry}: reflection without usage (compile the entry alone)"
        );
        bindings
            .iter()
            .filter(|b| {
                b.get("binding")
                    .into_iter()
                    .chain(b["bindings"].as_array().into_iter().flatten())
                    .any(|b| b["used"] == 1 && b["count"].as_u64() != Some(0))
            })
            .map(|b| {
                let name = b["name"].as_str().unwrap().to_owned();
                let global = globals.iter().find(|g| g["name"] == name.as_str()).unwrap();
                (name, global.clone())
            })
            .collect()
    }

    /// (path, offset, size) of every field in a buffer's element type.
    fn fields(ty: &Value, path: &str, out: &mut Vec<(String, u64, u64)>) {
        let ty = match ty["kind"].as_str() {
            Some("constantBuffer" | "parameterBlock") => &ty["elementType"],
            Some("resource") => &ty["resultType"],
            _ => ty,
        };
        let ty = if ty["kind"] == "array" {
            &ty["elementType"]
        } else {
            ty
        };
        for f in ty["fields"].as_array().into_iter().flatten() {
            let name = format!("{path}.{}", f["name"].as_str().unwrap());
            let b = &f["binding"];
            if let (Some(offset), Some(size)) = (b["offset"].as_u64(), b["size"].as_u64()) {
                out.push((name.clone(), offset, size));
            }
            fields(&f["type"], &name, out);
        }
    }

    #[derive(Debug, PartialEq)]
    enum Kind {
        Uniform,
        Storage,
        Texture,
        StorageTexture,
        Sampler,
        AccelerationStructure,
    }

    fn layout_kind(ty: &BindingType) -> Kind {
        match ty {
            BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                ..
            } => Kind::Uniform,
            BindingType::Buffer { .. } => Kind::Storage,
            BindingType::Texture { .. } => Kind::Texture,
            BindingType::StorageTexture { .. } => Kind::StorageTexture,
            BindingType::Sampler(_) => Kind::Sampler,
            BindingType::AccelerationStructure { .. } => Kind::AccelerationStructure,
            other => panic!("unchecked binding type {other:?}"),
        }
    }

    /// The Slang type's binding kind and array count (None: not an array).
    fn slang_kind(ty: &Value) -> (Kind, Option<u64>) {
        if ty["kind"] == "array" {
            let (kind, _) = slang_kind(&ty["elementType"]);
            return (kind, ty["elementCount"].as_u64());
        }
        if ty["kind"] == "parameterBlock" {
            // A Metal argument buffer wraps exactly one array.
            let fields = ty["elementType"]["fields"].as_array().unwrap();
            assert_eq!(fields.len(), 1, "argument buffer {ty}");
            return slang_kind(&fields[0]["type"]);
        }
        let kind = match ty["kind"].as_str().unwrap() {
            "constantBuffer" => Kind::Uniform,
            "samplerState" => Kind::Sampler,
            "resource" => match ty["baseShape"].as_str().unwrap() {
                "structuredBuffer" | "byteAddressBuffer" => Kind::Storage,
                "accelerationStructure" => Kind::AccelerationStructure,
                _ if ty["access"] == "readWrite" || ty["access"] == "write" => Kind::StorageTexture,
                _ => Kind::Texture,
            },
            other => panic!("unchecked Slang parameter kind {other}: {ty}"),
        };
        (kind, None)
    }

    /// wgpu-hal Metal's per-stage resource index for each (group, binding):
    /// buffers, textures and samplers each count up across groups in order,
    /// entries in binding order, and a binding array takes one buffer slot
    /// (its argument buffer). Slot consumption is owned by the binding type,
    /// shared with the HAL allocator; native pipeline reflection verifies it independently.
    fn metal_slots(
        groups: &[&[BindGroupLayoutEntry]],
        stage: ShaderStages,
    ) -> Vec<(u32, u32, &'static str, u32)> {
        let (mut buffers, mut textures, mut samplers) = (0, 0, 0);
        let mut slots = Vec::new();
        for (group, entries) in groups.iter().enumerate() {
            let mut entries = entries.to_vec();
            entries.sort_by_key(|e| e.binding);
            for e in entries.iter().filter(|e| e.visibility.contains(stage)) {
                let counter = match e.ty.metal_resource_slots(e.count) {
                    [1, 0, 0] => (&mut buffers, "buffer"),
                    [0, 1, 0] => (&mut textures, "texture"),
                    [0, 0, 1] => (&mut samplers, "sampler"),
                    other => panic!("unsupported passthrough resource slots {other:?}"),
                };
                slots.push((group as u32, e.binding, counter.1, *counter.0));
                *counter.0 += 1;
            }
        }
        crate::pipelines::check_stage_limits("native shader ABI",groups,stage).unwrap();
        slots
    }



    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn path_argument_tables_follow_metal_layout() {
        use crate::binding_abi::{PATH_MATERIAL_TEXTURES, PATH_MATERIAL_SAMPLERS, PATH_RAY_HITS};
        use crate::passes::path::TraceLayout;
        use vork_slang::registry::{MATERIAL_SAMPLER_CAPACITY, MATERIAL_TEXTURE_CAPACITY};
        let stage = ShaderStages::COMPUTE;
        let globals = TraceLayout::global_entries(stage);
        let materials = TraceLayout::material_entries((MATERIAL_TEXTURE_CAPACITY, MATERIAL_SAMPLER_CAPACITY), stage, true);
        let hits = [crate::rt::hit_buffers_entry(0, stage)];
        let slots = metal_slots(&[&globals, &materials, &[], &hits], stage);
        let registers = crate::forward_variant::hit_kernel_registers("path", false);
        for (group, binding, slot, register) in [
            (1, 1, PATH_MATERIAL_TEXTURES, "VORK_MATERIAL_TEXTURES_REGISTER"),
            (1, 2, PATH_MATERIAL_SAMPLERS, "VORK_MATERIAL_SAMPLERS_REGISTER"),
            (3, 0, PATH_RAY_HITS, "VORK_HIT_REGISTER"),
        ] {
            assert!(slots.contains(&(group, binding, "buffer", slot)));
            assert!(registers.contains(&format!("-D{register}=b{slot}")));
        }
    }

    #[test]
    fn gi_accumulation_preserves_native_binding_slots() {
        let globals=crate::rt::gi_entries();let materials=crate::pipelines::material_entries(true);
        for probes in [false,true] {
            let read=if probes {crate::probes::read_entries(0,ShaderStages::COMPUTE).to_vec()} else {vec![]};
            let hits=crate::rt::gi_read_entries();
            let slots=metal_slots(&[&globals,&materials,&read,&hits],ShaderStages::COMPUTE);
            let registers=crate::forward_variant::hit_kernel_registers("gi_ray",probes);
            assert_eq!(hits.len(),4);
            let slot=slots.iter().find(|s|s.0==3 && s.1==1).unwrap().3;
            assert!(registers.contains(&format!("-DVORK_GI_QUERY_REGISTER=u{slot}")));
            let guide=slots.iter().find(|s|s.0==3 && s.1==2).unwrap().3;
            assert!(registers.contains(&format!("-DVORK_GI_GUIDE_REGISTER=u{guide}")));
            let light=slots.iter().find(|s|s.0==3 && s.1==3).unwrap().3;
            assert!(registers.contains(&format!("-DVORK_GI_LIGHT_REGISTER=t{light}")));
        }
    }

    #[test]
    fn secondary_wavefront_registers_match_metal_layout() {
        let materials = crate::pipelines::material_entries(true);
        let wf = crate::rt::hit_eval_wavefront_entries();
        let check_wf = |slots: &[(u32, u32, &'static str, u32)], registers: &[String]| {
            for (binding, kind, name) in [
                (0, "b", "VORK_WF_CONFIG_REGISTER"),
                (1, "u", "VORK_WF_REQUESTS_REGISTER"),
                (2, "u", "VORK_WF_BINS_REGISTER"),
                (3, "u", "VORK_WF_TRANSFER_REGISTER"),
                (4, "u", "VORK_WF_PENDING_REGISTER"),
            ] {
                let slot = slots.iter().find(|s| s.0 == 4 && s.1 == binding).unwrap().3;
                assert!(
                    registers.contains(&format!("-D{name}={kind}{slot}")),
                    "missing -D{name}={kind}{slot} in {registers:?}"
                );
            }
        };
        let gi = crate::rt::gi_entries();
        let gi_hits = crate::rt::gi_read_entries();
        for probes in [false, true] {
            let read = if probes { crate::probes::read_entries(0, ShaderStages::COMPUTE).to_vec() } else { vec![] };
            let slots = metal_slots(&[&gi, &materials, &read, &gi_hits, &wf], ShaderStages::COMPUTE);
            check_wf(&slots, &crate::forward_variant::hit_kernel_registers("gi_ray", probes));
        }
        let refl = crate::rt::reflections_hits_entries();
        let refl_hits = crate::rt::reflection_read_entries();
        for probes in [false, true] {
            let read = if probes { crate::probes::read_entries(0, ShaderStages::COMPUTE).to_vec() } else { vec![] };
            let slots = metal_slots(&[&refl, &materials, &read, &refl_hits, &wf], ShaderStages::COMPUTE);
            check_wf(&slots, &crate::forward_variant::hit_kernel_registers("reflections_hits", probes));
        }
        let eval_globals = crate::rt::hit_eval_global_entries();
        let hits = [crate::rt::hit_buffers_entry(0, ShaderStages::COMPUTE)];
        let slots = metal_slots(&[&eval_globals, &materials, &[], &hits, &wf], ShaderStages::COMPUTE);
        let registers = crate::forward_variant::hit_kernel_registers("hit_program_eval", false);
        let hit_slot = slots.iter().find(|s| s.0 == 3 && s.1 == 0).unwrap().3;
        assert!(registers.contains(&format!("-DVORK_HIT_REGISTER=b{hit_slot}")));
        check_wf(&slots, &registers);
    }

    #[test]
    fn installed_engine_loops_have_progress_on_every_back_edge() {
        let mut failures = Vec::new();
        let mut count = 0;
        for shader in ALL.iter().filter(|s| !s.spirv.is_empty()) {
            match vork_slang::spirv::check_engine_loop_bounds(shader.spirv) {
                Ok(loops) => count += loops,
                Err(error) => failures.push(format!("{}: {error}", shader.name)),
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
        assert!(count > 0);
    }

    #[test]
    fn installed_query_loops_have_a_counted_back_edge() {
        let mut count = 0;
        for shader in ALL.iter().filter(|s| !s.spirv.is_empty()) {
            count += vork_slang::spirv::check_query_loop_bounds(shader.spirv)
                .unwrap_or_else(|e| panic!("{}: {e}", shader.name));
        }
        assert!(count > 0, "qualification did not visit any query loops");
    }

    // Exported resource accessors can leave false-positive "used" flags in
    // Slang reflection after linking. The emitted SPIR-V is authoritative.
    /// Single-operand OpDecorate instructions: (target, decoration, operand).
    fn spirv_decorations(bytes: &[u8]) -> Vec<(u32, u32, u32)> {
        let words: Vec<u32> = bytes.chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut decorations = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            assert!(count > 0 && at + count <= words.len());
            if words[at] & 0xffff == 71 && count == 4 { // OpDecorate
                decorations.push((words[at + 1], words[at + 2], words[at + 3]));
            }
            at += count;
        }
        decorations
    }
    fn spirv_descriptor_slots(bytes: &[u8]) -> Vec<(u32, u32)> {
        let mut sets = std::collections::HashMap::new();
        let mut bindings = std::collections::HashMap::new();
        for (id, decoration, operand) in spirv_decorations(bytes) {
            match decoration {
                33 => { bindings.insert(id, operand); } // Binding
                34 => { sets.insert(id, operand); } // DescriptorSet
                _ => {}
            }
        }
        bindings.into_iter().map(|(id, binding)| (sets[&id], binding)).collect()
    }

    pub(crate) fn check_named_buffers(shader: &Compiled, entries: &[(&str, BindGroupLayoutEntry)]) {
        let reflection: Value = serde_json::from_str(shader.spirv_reflection).unwrap();
        for parameter in reflection["parameters"].as_array().unwrap() {
            let name = parameter["name"].as_str().unwrap();
            let (_, entry) = entries.iter().find(|(entry, _)| *entry == name)
                .unwrap_or_else(|| panic!("{}: no host role for {name}", shader.name));
            assert_eq!(parameter["binding"]["index"].as_u64(), Some(u64::from(entry.binding)), "{}: {name}", shader.name);
            if let BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, .. } = entry.ty {
                let writes = matches!(parameter["type"]["access"].as_str(), Some("readWrite" | "write"));
                assert_eq!(!writes, read_only, "{}: {name} storage access", shader.name);
            }
        }
    }

    /// Check `shader` against the pipeline layout it runs with.
    pub(crate) fn check(shader: &Compiled, groups: &[&[BindGroupLayoutEntry]]) {
        {
            let (entry, spirv_reflection, msl_reflection) =
                (shader.entry, shader.spirv_reflection, shader.msl_reflection);
            let name = shader.name;
            let stage = stage(name, shader.stage);
            // Metal validates the complete layout, including stages unused by
            // this entry. Run this on CPU/Linux even when MSL was not built.
            for visible in [ShaderStages::VERTEX,ShaderStages::FRAGMENT,ShaderStages::COMPUTE] {
                crate::pipelines::check_stage_limits(name, groups, visible).unwrap();
            }
            // wgpu-hal Vulkan renumbers each group's entries 0..n in binding order
            // and remaps only naga shaders; passthrough SPIR-V keeps our numbers.
            for (group, entries) in groups.iter().enumerate() {
                let mut bindings: Vec<u32> = entries.iter().map(|e| e.binding).collect();
                bindings.sort_unstable();
                assert!(
                    bindings.iter().copied().eq(0..bindings.len() as u32),
                    "{name}: group {group} bindings {bindings:?} are not 0..n"
                );
            }
            let declared = spirv_descriptor_slots(shader.spirv);
            let spirv: Vec<_> = used(spirv_reflection, entry).into_iter().filter(|(_, r)| {
                r["binding"]["kind"] == "descriptorTableSlot" && declared.contains(&(r["binding"]["space"].as_u64().unwrap_or(0) as u32,
                    r["binding"]["index"].as_u64().unwrap() as u32))
            }).collect();
            for &(group, binding) in &declared {
                assert!(spirv.iter().any(|(_, r)|
                    r["binding"]["space"].as_u64().unwrap_or(0) == u64::from(group)
                    && r["binding"]["index"].as_u64() == Some(u64::from(binding))),
                    "{name}: emitted descriptor ({group}, {binding}) missing from reflection");
            }
            for (param, reflection) in &spirv {
                let binding = &reflection["binding"];
                let group = binding["space"].as_u64().unwrap_or(0) as usize;
                let index = binding["index"].as_u64().unwrap() as u32;
                assert_eq!(binding["kind"], "descriptorTableSlot", "{name}: {param}");
                let entry = groups
                    .get(group)
                    .and_then(|g| g.iter().find(|e| e.binding == index))
                    .unwrap_or_else(|| {
                        panic!("{name}: {param} at ({group}, {index}) is not in the layout")
                    });
                assert!(
                    entry.visibility.contains(stage),
                    "{name}: {param} is not visible to {stage:?}"
                );
                let (kind, count) = slang_kind(&reflection["type"]);
                assert_eq!(kind, layout_kind(&entry.ty), "{name}: {param} kind");
                if reflection["type"]["kind"]=="array" && count.is_none_or(|n|n==0 || n==u64::MAX) {
                    assert!(entry.count.is_some(),"{name}: {param} runtime descriptor array");
                } else {
                    assert_eq!(count,entry.count.map(|c|c.get() as u64),"{name}: {param} array count");
                }
            }
            if msl_reflection.is_empty() { return; }
            let slots = metal_slots(groups, stage);
            let declarations: Value = serde_json::from_str(spirv_reflection).unwrap();
            for (param, reflection) in used(msl_reflection, entry) {
                // Metal can retain a declared buffer that SPIR-V eliminates.
                let vulkan = spirv.iter().find(|(p, _)| *p == param).map(|(_, r)| r)
                    .or_else(|| declarations["parameters"].as_array().unwrap().iter()
                        .find(|p| p["name"] == param))
                    .unwrap_or_else(|| panic!("{name}: missing declaration for {param}"));
                let group = vulkan["binding"]["space"].as_u64().unwrap_or(0) as u32;
                let binding = vulkan["binding"]["index"].as_u64().unwrap() as u32;
                let &(_, _, kind, slot) = slots
                    .iter()
                    .find(|s| (s.0, s.1) == (group, binding))
                    .unwrap_or_else(|| panic!("{name}: {param} at ({group}, {binding}) is not in the layout"));
                let metal = reflection
                    .get("binding")
                    .into_iter()
                    .chain(reflection["bindings"].as_array().into_iter().flatten())
                    .next()
                    .unwrap();
                let metal_kind = match metal["kind"].as_str().unwrap() {
                    "constantBuffer" | "metalArgumentBufferElement" => "buffer",
                    "shaderResource" | "unorderedAccess" => "texture",
                    "samplerState" => "sampler",
                    other => panic!("{name}: {param} Metal binding kind {other}"),
                };
                assert_eq!(
                    (metal_kind, metal["index"].as_u64().unwrap() as u32),
                    (kind, slot),
                    "{name}: {param} Metal index must match wgpu-hal's {stage:?} counter"
                );
                // The buffer data is laid out once (the WGSL/Vulkan rules); Metal must agree.
                let (mut vk, mut mtl) = (Vec::new(), Vec::new());
                fields(&vulkan["type"], &param, &mut vk);
                fields(&reflection["type"], &param, &mut mtl);
                assert_ne!(reflection["type"]["kind"], "array",
                    "{name}: {param} Metal resource arrays require an argument buffer");
                if reflection["type"]["kind"] == "parameterBlock" {
                    // wgpu-hal fills a binding array's argument buffer with 8-byte
                    // MTLResourceIDs, one per element, from offset 0.
                    let (_, count) = slang_kind(&vulkan["type"]);
                    if count == Some(0) {
                        let fields=reflection["type"]["elementType"]["fields"].as_array().unwrap();
                        assert_eq!(fields.len(),1,"{name}: {param} runtime argument-buffer tail");
                        assert_eq!(fields[0]["binding"]["index"],0,"{name}: {param} resource IDs begin at zero");
                        assert_eq!(fields[0]["type"]["uniformStride"],8,"{name}: {param} resource ID stride");
                    } else {
                        assert!(matches!(&mtl[..], [(_,0,size)] if Some(*size)==count.map(|c|c*8)),
                            "{name}: {param} argument buffer {mtl:?} is not {count:?} resource IDs");
                    }
                } else {
                    assert_eq!(
                        mtl, vk,
                        "{name}: {param} Metal struct layout differs from Vulkan"
                    );
                }
            }
        }
    }

    /// Runtime controls have imports that the shipped generic entries do not.
    /// Compile their generated modules on Linux and inspect the actual MSL ABI,
    /// using Vulkan reflection only to recover each resource's group/binding.
    #[test]
    fn runtime_metal_resources_match_pipeline_layouts() -> anyhow::Result<()> {
        use crate::forward_variant::{ForwardKey, Stage, METAL_TARGET, SPIRV_TARGET, SLANG_FLAGS};
        let compiler = vork_slang::Compiler::discover();
        let directory = std::env::temp_dir().join(format!("vork-runtime-metal-layout-{}", std::process::id()));
        std::fs::create_dir_all(&directory)?;
        let reflection_path = directory.join("reflection.json");
        let global = crate::pipelines::global_entries();
        let material = crate::pipelines::material_entries(true);
        let fragments = crate::passes::decoupled::fragments_entries();
        let geometry = crate::passes::decoupled::fragments_geometry_entries();
        let depth = [&global[..], &material[..]];
        let retained = [&global[..], &material[..], &fragments[..], &geometry[..]];
        let check = |name: &str, source: &str, entry: (&str, &str), defines: &[&str],
                     groups: &[&[BindGroupLayoutEntry]], required: &[&str]| -> anyhow::Result<()> {
            let mut modules = SOURCES.to_vec();
            modules.push((name, source));
            let mut outputs = Vec::new();
            for (_, target, flags) in [SPIRV_TARGET, METAL_TARGET] {
                let mut args = vec!["-target", target];
                args.extend_from_slice(SLANG_FLAGS);
                args.extend_from_slice(flags);
                args.extend(["-reflection-json", reflection_path.to_str().unwrap()]);
                args.extend_from_slice(defines);
                let code = compiler.compile_modules(&modules, name, &[entry], &args)?;
                outputs.push((code, std::fs::read_to_string(&reflection_path)?));
            }
            let msl = std::str::from_utf8(&outputs[1].0)?;
            let declarations: Value = serde_json::from_str(&outputs[0].1)?;
            let visibility = if entry.1 == "compute" { ShaderStages::COMPUTE } else { ShaderStages::FRAGMENT };
            let slots = metal_slots(groups, visibility);
            let mut checked = Vec::new();
            for kind in ["buffer", "texture", "sampler"] {
                let marker = format!("[[{kind}(");
                for (prefix, _) in msl.match_indices(&marker) {
                    let parameter = msl[..prefix].split_whitespace().next_back().unwrap()
                        .trim_start_matches(['&', '*']);
                    let index: u32 = msl[prefix + marker.len()..].split(')').next().unwrap().parse()?;
                    let declaration = declarations["parameters"].as_array().unwrap().iter()
                        .find(|p| {
                            let name = p["name"].as_str().unwrap();
                            parameter == name || parameter.strip_prefix(name)
                                .and_then(|suffix| suffix.strip_prefix('_'))
                                .is_some_and(|suffix| !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()))
                        }).unwrap_or_else(|| panic!("{name}: emitted {kind} parameter {parameter} has no descriptor declaration"));
                    let binding = &declaration["binding"];
                    let group = binding["space"].as_u64().unwrap_or(0) as u32;
                    let binding = binding["index"].as_u64().unwrap() as u32;
                    let expected = slots.iter().find(|s| (s.0,s.1) == (group,binding))
                        .unwrap_or_else(|| panic!("{name}: {parameter} ({group},{binding}) absent from pipeline layout"));
                    assert_eq!((kind,index), (expected.2,expected.3),
                        "{name}: emitted {parameter} ({group},{binding}) must match wgpu-hal's fragment slot map");
                    checked.push(declaration["name"].as_str().unwrap().to_owned());
                }
            }
            assert!(!checked.is_empty(), "{name}: no emitted resources checked");
            for resource in required {
                assert!(checked.iter().any(|name| name == resource), "{name}: runtime path must consume {resource}");
            }
            Ok(())
        };
        for field in [true, false] {
            for stage in [Stage::OpaqueControls, Stage::Controls] {
                let key = ForwardKey::generic(stage);
                let name = format!("runtime_{}_field_{field}", key.name());
                let mut defines = if field {vec!["-DVORK_IMPLICIT_CONTROLS", "-DVORK_FIELD_OUTLINE"]} else {vec!["-DVORK_NO_IMPLICIT"]};
                defines.extend(crate::forward_variant::raster_film_flag(&name, Some(key.entry().0)));
                let groups: &[&[BindGroupLayoutEntry]] = if field {&retained} else {&depth};
                let required: &[&str] = if field {&["frame", "fragment_hit_buffers", "fragment_draw_table", "fragment_object_draws"]} else {&["frame"]};
                check(&name, &key.module_with(None), key.entry(), &defines, groups, required)?;
            }
        }
        check("runtime_masked", r#"
            import decoupled_fragments;
            import surface;
            import stream;
            [shader("fragment")]
            VisibilityOutput masked_fs(Varying v, bool front : SV_IsFrontFace, uint primitive : SV_PrimitiveID) {
                return masked_visibility<NoPrograms>(v,front,primitive);
            }
        "#, ("masked_fs", "fragment"), &[], &retained,
            &["fragments", "fragment_hit_buffers", "fragment_draw_table", "fragment_object_draws", "fragment_camera_samples"])?;
        let fibre = crate::fibre_transport::capture_entries();
        check("runtime_fibre", r#"
            import fibre_capture;
            [shader("fragment")]
            float4 accumulate_fs(Varying v, bool front : SV_IsFrontFace) : SV_Target0 {
                return fibre_accumulate<NoPrograms>(v,front);
            }
        "#, ("accumulate_fs", "fragment"), &["-DVORK_NO_IMPLICIT"], &[&global, &material, &fibre],
            &["fibre_first", "fibre_last"])?;
        let camera_shadow = crate::pipelines::camera_shadow_entries(true);
        let camera_geom = crate::passes::decoupled::camera_geometry_entries();
        let camera_eval = crate::passes::decoupled::camera_entries(false);
        let camera_prepare_groups = [&global[..], &material[..], &camera_shadow[..], &camera_geom[..], &camera_eval[..]];
        let hit_reg = format!("-D{}", crate::camera_native::HIT_REGISTER_DEFINE);
        for curves in [false, true] {
            let mut defines = vec!["-DVORK_AOV_COUNT=0", "-DVORK_NO_IMPLICIT", "-DVORK_NO_PROCEDURAL_HITS", "-DVORK_CAMERA_SPLIT", hit_reg.as_str()];
            if curves {
                defines.push("-DVORK_NATIVE_CURVES");
            } else {
                defines.push("-DVORK_NO_CURVES");
            }
            check(
                if curves { "runtime_camera_program_eval_curves" } else { "runtime_camera_program_eval" },
                r#"
                    import vork_constants;
                    import camera_config;
                    import camera_program_eval;
                    [shader("compute")]
                    [numthreads(REG_CAMERA_BIN_GROUP_WIDTH, 1, 1)]
                    void camera_program_eval(uint3 gid : SV_DispatchThreadID) {
                        PreparedEvalSite site;
                        if (!camera_eval_prepare(gid, site)) { return; }
                        camera_transfer_store(0u, site.local_eval, float4(1., 1., 0., 1.));
                    }
                "#,
                ("camera_program_eval", "compute"),
                &defines,
                &camera_prepare_groups,
                &["visibility_keys", "camera_samples", "camera_config", "camera_write_vectors", "camera_hit_buffers", "camera_read_words", "camera_write_words"],
            )?;
        }
        std::fs::remove_dir_all(directory)?;
        Ok(())
    }

    /// Compile all secondary-hit wavefront compute shaders (`gi_trace/shade/resolve`,
    /// `reflections_trace/shade/continue/resolve`, and `hit_program_eval`) for both
    /// SPIR-V and Metal, verifying clean compilation, SPIR-V loop bounds, and Metal
    /// buffer slot agreement with the pipeline layouts.
    #[test]
    fn secondary_wavefront_compiles_spirv_and_metal() -> anyhow::Result<()> {
        use anyhow::Context as _;
        use crate::forward_variant::{METAL_TARGET, NATIVE_OPTIMIZATION, SLANG_FLAGS, SPIRV_TARGET};
        let compiler = vork_slang::Compiler::discover();
        let directory = std::env::temp_dir().join(format!("vork-wf-layout-{}", std::process::id()));
        std::fs::create_dir_all(&directory)?;
        let reflection_path = directory.join("reflection.json");
        let material = crate::pipelines::material_entries(true);
        let wf = crate::rt::hit_eval_wavefront_entries();
        let gi = crate::rt::gi_entries();
        let gi_hits = crate::rt::gi_read_entries();
        let refl = crate::rt::reflections_hits_entries();
        let refl_hits = crate::rt::reflection_read_entries();
        let eval_globals = crate::rt::hit_eval_global_entries();
        let hits = [crate::rt::hit_buffers_entry(0, ShaderStages::COMPUTE)];
        let prepared = crate::programs::hit_prepared_programs_source(true, true);

        let check_compute = |name: &str, source: &str, entry: &str, module_for_regs: &str,
                             extra_defines: &[&str], groups: &[&[BindGroupLayoutEntry]]| -> anyhow::Result<()> {
            let mut modules = SOURCES.to_vec();
            modules.push((name, source));
            let metal_regs = crate::forward_variant::hit_kernel_registers(module_for_regs, false);
            let mut outputs = Vec::new();
            for (is_metal, (_, target, flags)) in [(false, SPIRV_TARGET), (true, METAL_TARGET)] {
                let mut args: Vec<&str> = vec!["-target", target, NATIVE_OPTIMIZATION];
                args.extend_from_slice(SLANG_FLAGS);
                args.extend_from_slice(flags);
                args.extend(["-reflection-json", reflection_path.to_str().unwrap()]);
                args.extend_from_slice(extra_defines);
                if is_metal {
                    args.extend(metal_regs.iter().map(String::as_str));
                } else if matches!(module_for_regs, "gi_ray" | "reflections_hits") {
                    args.push("-DVORK_SURFACE_SLANG_OUTLINE");
                }
                let code = compiler.compile_modules(&modules, name, &[(entry, "compute")], &args)?;
                if !is_metal {
                    vork_slang::spirv::check_engine_loop_bounds(&code)
                        .with_context(|| format!("{name}: check_engine_loop_bounds"))?;
                    vork_slang::spirv::check_query_loop_bounds(&code)
                        .with_context(|| format!("{name}: check_query_loop_bounds"))?;
                }
                outputs.push((code, std::fs::read_to_string(&reflection_path)?));
            }
            let msl = std::str::from_utf8(&outputs[1].0)?;
            let declarations: Value = serde_json::from_str(&outputs[0].1)?;
            let slots = metal_slots(groups, ShaderStages::COMPUTE);
            for kind in ["buffer", "texture", "sampler"] {
                let marker = format!("[[{kind}(");
                for (prefix, _) in msl.match_indices(&marker) {
                    let parameter = msl[..prefix].split_whitespace().next_back().unwrap()
                        .trim_start_matches(['&', '*']);
                    let index: u32 = msl[prefix + marker.len()..].split(')').next().unwrap().parse()?;
                    let declaration = declarations["parameters"].as_array().unwrap().iter()
                        .find(|p| {
                            let pname = p["name"].as_str().unwrap();
                            parameter == pname || parameter.strip_prefix(pname)
                                .and_then(|suffix| suffix.strip_prefix('_'))
                                .is_some_and(|suffix| !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()))
                        }).unwrap_or_else(|| panic!("{name}: emitted {kind} parameter {parameter} has no descriptor declaration"));
                    let binding = &declaration["binding"];
                    let group = binding["space"].as_u64().unwrap_or(0) as u32;
                    let binding = binding["index"].as_u64().unwrap() as u32;
                    let expected = slots.iter().find(|s| (s.0, s.1) == (group, binding))
                        .unwrap_or_else(|| panic!("{name}: {parameter} ({group},{binding}) absent from pipeline layout"));
                    assert_eq!((kind, index), (expected.2, expected.3),
                        "{name}: {parameter} ({group},{binding}) emitted {kind}({index}), layout puts it at {}({})",
                        expected.2, expected.3);
                }
            }
            Ok(())
        };

        let base_defines = ["-DVORK_NO_IMPLICIT", "-DVORK_NO_CURVES", "-DVORK_NO_POINTS", "-DVORK_HIT_WAVEFRONT", "-DVORK_RASTER_FILM"];
        let shade_defines = ["-DVORK_NO_IMPLICIT", "-DVORK_NO_CURVES", "-DVORK_NO_POINTS", "-DVORK_HIT_WAVEFRONT", "-DVORK_HIT_PREPARED", "-DVORK_RASTER_FILM"];
        let gi_groups: &[&[BindGroupLayoutEntry]] = &[&gi, &material, &[], &gi_hits, &wf];
        let refl_groups: &[&[BindGroupLayoutEntry]] = &[&refl, &material, &[], &refl_hits, &wf];
        let eval_groups: &[&[BindGroupLayoutEntry]] = &[&eval_globals, &material, &[], &hits, &wf];

        check_compute("gi_wf_trace_test", r#"
            import vork_constants; import variant; import gi_ray; import hit_eval_wavefront; import surface; import frame;
            [shader("compute")][numthreads(8,8,1)]
            void gi_wf_trace_test(uint3 gid : SV_DispatchThreadID) { gi_trace<Unspecialized, NoPrograms>(gid); }
        "#, "gi_wf_trace_test", "gi_ray", &base_defines, gi_groups)?;
        let gi_shade_src = format!(r#"
            import vork_constants; import variant; import gi_ray; import hit_eval_wavefront; import stream; import material_bindings; import material; import closure; import surface; import frame;
            {prepared}
            [shader("compute")][numthreads(64,1,1)]
            void gi_wf_shade_test(uint3 gid : SV_DispatchThreadID) {{ gi_shade<Unspecialized, PreparedHitPrograms, NoPrograms, NoPrograms>(gid); }}
        "#);
        check_compute("gi_wf_shade_test", &gi_shade_src, "gi_wf_shade_test", "gi_ray", &shade_defines, gi_groups)?;

        let refl_base = ["-DVORK_NO_IMPLICIT", "-DVORK_NO_CURVES", "-DVORK_NO_POINTS", "-DVORK_NO_PROCEDURAL_HITS", "-DVORK_HIT_WAVEFRONT", "-DVORK_NO_SPATIAL_LIGHTING", "-DVORK_RASTER_FILM"];
        let refl_shade_defs = ["-DVORK_NO_IMPLICIT", "-DVORK_NO_CURVES", "-DVORK_NO_POINTS", "-DVORK_NO_PROCEDURAL_HITS", "-DVORK_HIT_WAVEFRONT", "-DVORK_HIT_PREPARED", "-DVORK_NO_SPATIAL_LIGHTING", "-DVORK_RASTER_FILM"];
        check_compute("refl_wf_trace_test", r#"
            import vork_constants; import variant; import reflections_hits; import hit_eval_wavefront; import surface; import frame;
            [shader("compute")][numthreads(64,1,1)]
            void refl_wf_trace_test(uint3 gid : SV_DispatchThreadID) { reflections_trace<Unspecialized, NoPrograms>(gid); }
        "#, "refl_wf_trace_test", "reflections_hits", &refl_base, refl_groups)?;
        let refl_shade_src = format!(r#"
            import vork_constants; import variant; import reflections_hits; import hit_eval_wavefront; import stream; import material_bindings; import material; import closure; import surface; import frame;
            {prepared}
            [shader("compute")][numthreads(64,1,1)]
            void refl_wf_shade_test(uint3 gid : SV_DispatchThreadID) {{ reflections_shade<Unspecialized, PreparedHitPrograms, NoPrograms, NoPrograms>(gid); }}
        "#);
        check_compute("refl_wf_shade_test", &refl_shade_src, "refl_wf_shade_test", "reflections_hits", &refl_shade_defs, refl_groups)?;
        check_compute("refl_wf_continue_test", r#"
            import vork_constants; import variant; import reflections_hits; import hit_eval_wavefront; import surface; import frame;
            [shader("compute")][numthreads(64,1,1)]
            void refl_wf_continue_test(uint3 gid : SV_DispatchThreadID) { reflections_continue<Unspecialized, NoPrograms>(gid); }
        "#, "refl_wf_continue_test", "reflections_hits", &refl_base, refl_groups)?;
        check_compute("hit_program_eval_test", r#"
            import vork_constants; import frame; import stream; import material; import closure; import surface;
            import hit_eval_wavefront; import hit_program_eval;
            [shader("compute")][numthreads(64,1,1)]
            void hit_program_eval_test(uint3 gid : SV_DispatchThreadID) {
                PreparedHitEvalSite site;
                if (!hit_eval_prepare(gid, site)) { return; }
                hit_transfer_store(0u, site.pos, asfloat(uint4(0u, 0u, asuint(1.), 0u)));
            }
        "#, "hit_program_eval_test", "hit_program_eval", &["-DVORK_NO_IMPLICIT", "-DVORK_NO_CURVES", "-DVORK_NO_POINTS"], eval_groups)?;

        std::fs::remove_dir_all(directory)?;
        Ok(())
    }

    /// The Slang ABI structs read the Rust `#[repr(C)]` uploads field by field.
    #[test]
    fn slang_abi_structs_match_the_uploads() {
        use std::mem::{offset_of, size_of};
        macro_rules! fields {
            ($t:ty: $($f:ident),*) => {
                (size_of::<$t>() as u64, vec![$((stringify!($f), offset_of!($t, $f) as u64)),*])
            };
        }
        // Slang's Frame folds WGSL `background: vec3, light_count: f32` into one float4.
        let frame = fields!(crate::Uniform: vp, light_vp, eye, background, radiance, params, flags,
            previous_vp, next_vp, inverse_vp, view, ao, projection, lens, aperture, temporal, environment,
            environment_rotation, environment_color, environment_mean, scene, shadow_links,
            integrator, sampling, environment_links, medium, display, post, composite_projection, composite_optics, composite_sensor, composite_shutter, composite_step, camera_sample, camera_program, field_geometry, clay_key, clay_fill, clay_surface, photon_aperture, preview_film);
        let object = fields!(crate::GpuObject: model, previous_model, next_model, opacity, material_index, reserved, metadata, padding);
        let light = fields!(crate::lights::Light: shadow_offsets, position,
            direction, radiance, params, emitter_u, emitter_v, emission, falloff, projection);
        let reflection: Value = serde_json::from_str(GI_RAY_COMPUTE.spirv_reflection).unwrap();
        macro_rules! camera_fields {($($field:ident:$rust:ty=>$slang:ident),*) => {fields!(crate::passes::decoupled::CameraConfig: $($field),*)};}
        let camera=crate::camera_native::camera_config_fields!(camera_fields);
        let camera_reflection:Value=serde_json::from_str(CAMERAS[0].2.spirv_reflection).unwrap();
        for (param, (size, rust), reflection) in [("frame", frame, &reflection), ("objects", object, &reflection), ("lights", light, &reflection), ("camera_config", camera, &camera_reflection)] {
            let p = reflection["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p["name"] == param)
                .unwrap();
            let ty = &p["type"];
            let element = match ty["kind"].as_str() {
                Some("constantBuffer") => &ty["elementType"],
                _ => &ty["resultType"],
            };
            let slang: Vec<_> = element["fields"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| {
                    (
                        f["name"].as_str().unwrap(),
                        f["binding"]["offset"].as_u64().unwrap(),
                    )
                })
                .collect();
            let last = element["fields"].as_array().unwrap().last().unwrap();
            let end = last["binding"]["offset"].as_u64().unwrap()
                + last["binding"]["size"].as_u64().unwrap();
            assert_eq!(
                slang, rust,
                "{param}: Slang fields differ from the Rust upload"
            );
            assert_eq!(
                end, size,
                "{param}: Slang size differs from the Rust upload"
            );
        }
    }


    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    #[test]
    fn staged_path_shaders_match_installed_bindings() -> anyhow::Result<()> {
        use crate::passes::path::TraceLayout;
        use vork_slang::registry::{MATERIAL_SAMPLER_CAPACITY, MATERIAL_TEXTURE_CAPACITY};

        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let scene = crate::slang_forward::SlangScene::queued_mesh();
        let programs = crate::programs::Programs::default();
        let capacity = (MATERIAL_TEXTURE_CAPACITY, MATERIAL_SAMPLER_CAPACITY);
        let visibility = ShaderStages::COMPUTE | ShaderStages::RAY_GENERATION | ShaderStages::CALLABLE;
        let globals = TraceLayout::global_entries(visibility);
        let materials = TraceLayout::material_entries(capacity, visibility, false);
        let hits = [crate::rt::hit_buffers_entry(0, visibility)];
        let groups: &[&[BindGroupLayoutEntry]] = &[&globals, &materials, &[], &hits];

        let moments_binding = 28;
        let motion_binding = 32;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        for (mode, required) in [(0, (1, 0)), (0, (0, motion_binding)), (2, (3, 0)), (5, (0, moments_binding))] {
            let units = scene.path_stage_code(&renderer, &programs, mode, false, None)?;
            let descriptors = spirv_descriptor_slots(&units[0].bytes);
            assert!(descriptors.contains(&required), "path stage {mode} must use {required:?}");
            for (group, binding) in descriptors {
                let entry = groups.get(group as usize)
                    .and_then(|entries| entries.iter().find(|entry| entry.binding == binding))
                    .unwrap_or_else(|| panic!("path stage {mode}: ({group}, {binding}) absent from installed layout"));
                assert!(entry.visibility.contains(ShaderStages::RAY_GENERATION),
                    "path stage {mode}: ({group}, {binding}) is not visible to ray generation");
            }
        }
        assert!(matches!(globals.iter().find(|entry| entry.binding == moments_binding).unwrap().ty,
            BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, .. }));

        // This stage has no visible function table. Its moments buffer must use
        // the same native slot that wgpu assigns to the installed host binding.
        renderer.adapter_info.backend = wgpu::Backend::Metal;
        let globals = TraceLayout::global_entries(ShaderStages::COMPUTE);
        let materials = TraceLayout::material_entries(capacity, ShaderStages::COMPUTE, true);
        let hits = [crate::rt::hit_buffers_entry(0, ShaderStages::COMPUTE)];
        let slots = metal_slots(&[&globals, &materials, &[], &hits], ShaderStages::COMPUTE);
        let &(_, _, kind, slot) = slots.iter().find(|s| (s.0, s.1) == (0, moments_binding)).unwrap();
        let units = scene.path_stage_code(&renderer, &programs, 5, false, None)?;
        let msl = std::str::from_utf8(&units[0].bytes)?;
        let (_, signature) = msl.split_once("[[kernel]] void path_raygen(").unwrap();
        let (signature, _) = signature.split_once(")\n{").unwrap();
        assert!(signature.split("]], ").any(|parameter| parameter.contains("path_moments")
            && parameter.contains(&format!("[[{kind}({slot})"))), "moments binding in {signature}");
        Ok(())
    }

    #[test]
    fn every_shader_matches_its_layout() {
        use crate::pipelines::{raster_global_entries, material_entries};
        for samples in [1, crate::constants::RASTER_MSAA_SAMPLES] {
            for denoise in [false, true] {
                let entries = crate::pipelines::control_resolve_entries(samples, denoise);
                let shader = crate::pipelines::control_resolve_shader(samples, denoise);
                check(shader, &[&entries]);
            }
        }
        let denoise = crate::denoise::gpu::entries();
        let denoise_groups: &[&[BindGroupLayoutEntry]] = &[&denoise];
        let reconstruction = crate::denoise::spatial::entries();
        let reconstruction_groups: &[&[BindGroupLayoutEntry]] = &[&reconstruction];
        let mip: &[&[BindGroupLayoutEntry]] = &[&crate::materials::MIP_LAYOUT];
        let global = raster_global_entries();
        // Metal indices depend on visibility, so check both material table layouts.
        let tables = [material_entries(false), material_entries(true)];
        let depth: Vec<Vec<&[BindGroupLayoutEntry]>> =
            tables.iter().map(|m| vec![&global[..], &m[..]]).collect();
        let images: &[&[BindGroupLayoutEntry]] = &[&crate::render_images::PUBLICATION_LAYOUT];
        let cluster = crate::pipelines::cluster_entries();
        let cluster_groups: &[&[BindGroupLayoutEntry]] = &[&cluster];
        let deform: &[&[BindGroupLayoutEntry]] = &[&crate::passes::deform::LAYOUT];
        let hits = [crate::rt::hit_buffers_entry(0, ShaderStages::COMPUTE)];
        let mut checked = vec![(&CLUSTERS_CULL, cluster_groups), (&MIP_VS, mip), (&MIP_FS, mip), (&DEFORM_EVALUATE, deform), (&DEFORM_CHAIN_EVALUATE, deform)];
        let terrain = crate::terrain_erosion::layout_entries();
        let terrain_groups: &[&[BindGroupLayoutEntry]] = &[&terrain];
        checked.extend(crate::terrain_erosion::SHADERS.map(|shader| (shader, terrain_groups)));
        let movie: &[&[BindGroupLayoutEntry]] = &[&crate::footage::movie_upload::LAYOUT];
        checked.push((&MOVIE_UPLOAD_CONVERT, movie));
        let paint_movie: &[&[BindGroupLayoutEntry]] = &[&crate::footage::movie_upload::PAINT_LAYOUT];
        let paint_mip: &[&[BindGroupLayoutEntry]] = &[&crate::footage::movie_upload::REDUCTION_LAYOUT];
        checked.push((&PAINT_MOVIE_PUBLISH, paint_movie));
        checked.push((&PAINT_MIP_REDUCE, paint_mip));
        for shader in [&DENOISE_PACK, &DENOISE_UNPACK] {checked.push((shader,denoise_groups));}
        let aov = crate::aov::layout_entries();
        let aov_groups: &[&[BindGroupLayoutEntry]] = &[&aov];
        checked.push((&AOV_RESOLVE_AOV_ACCUMULATE, aov_groups));
        let crypto = crate::cryptomatte::layout_entries();
        let crypto_groups: &[&[BindGroupLayoutEntry]] = &[&crypto];
        checked.push((&CRYPTOMATTE_CRYPTO_ACCUMULATE, crypto_groups));
        checked.push((&CRYPTOMATTE_CRYPTO_RESOLVE, crypto_groups));
        let variance = crate::passes::path::variance_entries();
        let variance_groups: &[&[BindGroupLayoutEntry]] = &[&variance];
        checked.push((&PATH_VARIANCE_REDUCE, variance_groups));
        let indirect_args = crate::passes::decoupled::indirect_arguments_entries();
        let indirect_args_groups: &[&[BindGroupLayoutEntry]] = &[&indirect_args];
        checked.push((&CAMERA_INDIRECT_ARGS_PREPARE, indirect_args_groups));
        let emitter_weights = crate::emitter_weights::entries();
        let emitter_groups: &[&[BindGroupLayoutEntry]] = &[&emitter_weights, &[], &[], &hits];
        for shader in [&EMITTER_WEIGHTS_AREAS, &EMITTER_WEIGHTS_REDUCE] {checked.push((shader, emitter_groups));}
        let camera_cull = crate::passes::camera_cull::entries();
        for shader in [&RECONSTRUCT_FINISH] {checked.push((shader,reconstruction_groups));}
        let camera_cull_groups: &[&[BindGroupLayoutEntry]] = &[&camera_cull];
        for shader in [&CAMERA_CULL_CLASSIFY,&CAMERA_CULL_OFFSETS,&CAMERA_CULL_COMPACT] {checked.push((shader,camera_cull_groups));}
        checked.push((&RENDER_IMAGES_PUBLISH, images));
        let fragments = crate::passes::decoupled::fragments_entries();
        let fragments_geometry = crate::passes::decoupled::fragments_geometry_entries();
        let fragments_groups: Vec<Vec<&[BindGroupLayoutEntry]>> = tables.iter().map(|m| vec![&global[..], &m[..], &fragments[..], &fragments_geometry[..]]).collect();
        let decoupled_merge = crate::passes::decoupled::merge_entries();
        let decoupled_merge_groups: &[&[BindGroupLayoutEntry]] = &[&decoupled_merge];
        checked.push((&DECOUPLED_MERGE_MERGE, decoupled_merge_groups));

        let environment: &[&[BindGroupLayoutEntry]] = &[&crate::environment::REDUCE_LAYOUT];
        checked.push((&ENVIRONMENT_REDUCE_REDUCE_ENVIRONMENT, environment));
        let display_texture: &[&[BindGroupLayoutEntry]] = &[&crate::display_stats::TEXTURE_LAYOUT];
        let display_packed: &[&[BindGroupLayoutEntry]] = &[&crate::display_stats::PACKED_LAYOUT];
        checked.push((&DISPLAY_STATS_REDUCE, display_texture));
        checked.push((&DISPLAY_STATS_PACKED_REDUCE, display_packed));
        let light_temperature: &[&[BindGroupLayoutEntry]] = &[&crate::light_temperature::LAYOUT];
        checked.push((&LIGHT_TEMPERATURE_TABULATE, light_temperature));
        for i in 0..2 {
            for shader in [
                &DEPTH_MAIN_VS,
                &DEPTH_OPAQUE_SINGLE_DEPTH_VS,
                &DEPTH_OPAQUE_DEPTH_FS,
                &DEPTH_OPAQUE_SINGLE_DEPTH_FS,
                &DEPTH_SHADOW_VS,
            ] {
                checked.push((shader, &depth[i][..]));
            }
            for shader in [&DECOUPLED_VISIBILITY_VS,&DECOUPLED_VISIBILITY_FS,&DECOUPLED_VISIBILITY_SINGLE_FS,&DECOUPLED_VISIBILITY_MASKED_VS] {
                checked.push((shader,&fragments_groups[i][..]));
            }
            checked.push((&DECOUPLED_VISIBILITY_TRANSPARENT_FRAGMENTS_FS, &fragments_groups[i][..]));
            checked.push((&DECOUPLED_VISIBILITY_TRANSPARENT_TRIANGLES_FS, &fragments_groups[i][..]));
        }
        for &(_, module, _, shader) in STREAMS {
            let layouts = if module == "decoupled_visibility" { &fragments_groups } else { &depth };
            for groups in layouts { checked.push((shader, &groups[..])); }
        }
        // Controls share the depth layout; emitted descriptors stay in groups 0/1.
        for shader in CONTROL_GENERICS.iter().map(|s| s.3) {
            for groups in &depth { checked.push((shader, &groups[..])); }
        }
        let demand = crate::passes::ao::demand_entries();
        let demand_groups: &[&[BindGroupLayoutEntry]] = &[&demand];
        checked.push((&GI_DEMAND_BUILD, demand_groups));
        let hit_prefix = crate::rt::hit_eval_prefix_entries();
        let hit_prefix_groups: &[&[BindGroupLayoutEntry]] = &[&hit_prefix];
        checked.extend([
            (&HIT_EVAL_PREFIX_RESET, hit_prefix_groups),
            (&HIT_EVAL_PREFIX_PREFIX, hit_prefix_groups),
            (&HIT_EVAL_PREFIX_PREPARE_CONTINUE, hit_prefix_groups),
        ]);
        let hit_wf = crate::rt::hit_eval_wavefront_entries();
        let hit_wf_groups: &[&[BindGroupLayoutEntry]] = &[&hit_wf];
        checked.push((&HIT_EVAL_SCATTER_SCATTER, hit_wf_groups));
        let hit_gi_resolve = crate::rt::hit_eval_gi_resolve_entries();
        let hit_gi_resolve_groups: &[&[BindGroupLayoutEntry]] = &[&hit_gi_resolve];
        checked.push((&HIT_EVAL_GI_RESOLVE_GI_RESOLVE, hit_gi_resolve_groups));
        let hit_refl_resolve = crate::rt::hit_eval_refl_resolve_entries();
        let hit_refl_resolve_groups: &[&[BindGroupLayoutEntry]] = &[&hit_refl_resolve];
        checked.push((&HIT_EVAL_REFL_RESOLVE_REFLECTIONS_RESOLVE, hit_refl_resolve_groups));
        let blur = crate::passes::ao::slang_entries();
        let blur_groups: &[&[BindGroupLayoutEntry]] = &[&blur];
        checked.extend([
            (&AO_BLUR_HORIZONTAL, blur_groups),
            (&AO_BLUR_VERTICAL, blur_groups),
        ]);
        let ray_material = material_entries(true);
        let gi = crate::rt::gi_entries();
        let gi_hits = crate::rt::gi_read_entries();
        let gi_groups: &[&[BindGroupLayoutEntry]] = &[&gi, &ray_material, &[], &gi_hits];
        checked.push((&GI_RAY_COMPUTE, gi_groups));
        let probe_update = crate::probes::update_entries();
        let probe_read = crate::probes::read_entries(0, ShaderStages::COMPUTE);
        let probe_groups: &[&[BindGroupLayoutEntry]] = &[&probe_update, &ray_material, &probe_read, &hits];
        checked.extend([(&PROBE_UPDATE_TRACE, probe_groups), (&PROBE_UPDATE_GATHER, probe_groups), (&PROBE_UPDATE_CHOOSE,probe_groups), (&PROBE_UPDATE_DIRECTIONAL_TRACE,probe_groups), (&PROBE_UPDATE_DIRECTIONAL_GATHER,probe_groups), (&PROBE_UPDATE_FILTER,probe_groups)]);
        let reflection_hits = crate::rt::reflections_hits_entries();
        let reflection_fields=crate::rt::reflection_read_entries();
        let reflection_hit_groups: &[&[BindGroupLayoutEntry]] = &[&reflection_hits, &ray_material, &[], &reflection_fields];
        checked.push((&REFLECTIONS_HITS_COMPUTE, reflection_hit_groups));
        let bc7: &[&[BindGroupLayoutEntry]] = &[&crate::gpu_bc7::LAYOUT];
        for shader in [&BC7_TRYMODE456CS, &BC7_ENCODEBLOCKCS, &BC7_REFINEMODE56CS] {
            let reflection: Value = serde_json::from_str(shader.spirv_reflection).unwrap();
            let entry = reflection["entryPoints"].as_array().unwrap().iter()
                .find(|e| e["name"] == shader.entry).unwrap();
            assert_eq!(entry["threadGroupSize"], serde_json::json!([
                crate::constants::TEXTURE_BC7_GROUP_SIZE, 1, 1
            ]));
            checked.push((shader, bc7));
        }
        let filter = crate::passes::subsurface::entries(false);
        let composite = crate::passes::subsurface::entries(true);
        let filter_groups = [&filter[..]];
        let composite_groups = [&composite[..]];
        checked.extend([
            (&SUBSURFACE_SINGLE_SUBSURFACE_DIFFUSE, &filter_groups[..]),
            (&SUBSURFACE_COMPOSITE_SINGLE_SUBSURFACE_VS, &composite_groups[..]),
            (&SUBSURFACE_COMPOSITE_SINGLE_SUBSURFACE_COMPOSE, &composite_groups[..]),
        ]);
        let camera_layouts:Vec<_>=CAMERAS.iter().map(|(ray,stage,_)| {
            let shadow=crate::pipelines::camera_shadow_entries(*ray!=0);
            vec![global.clone(),crate::pipelines::material_entries(*ray!=0),shadow,crate::passes::decoupled::camera_geometry_entries(),crate::passes::decoupled::camera_entries(crate::camera_native::composition_entry(stage))]
        }).collect();
        let camera_groups:Vec<Vec<&[BindGroupLayoutEntry]>>=camera_layouts.iter().map(|groups|groups.iter().map(Vec::as_slice).collect()).collect();
        for ((_,_,shader),groups) in CAMERAS.iter().zip(&camera_groups) {checked.push((*shader,&groups[..]));}
        let surface_layouts:Vec<Vec<Vec<BindGroupLayoutEntry>>>=SURFACES.iter().map(|&(SurfaceInterface { family, rays, probes, .. }, _)| {
            if family.camera() {
                vec![global.clone(),ray_material.clone(),crate::pipelines::camera_shadow_entries(rays),crate::passes::decoupled::camera_geometry_entries(),crate::passes::decoupled::camera_entries(false)]
            } else {
                let entries=match family {
                    SurfaceKernel::Gi=>gi.clone(),
                    SurfaceKernel::Reflections=>reflection_hits.clone(),
                    SurfaceKernel::Probes|SurfaceKernel::Directional=>probe_update.clone(),
                    _=>unreachable!(),
                };
                let reads_probes=probes || matches!(family,SurfaceKernel::Probes|SurfaceKernel::Directional);
                let geometry=match family {
                    SurfaceKernel::Reflections=>reflection_fields.clone(),
                    SurfaceKernel::Gi=>gi_hits.clone(),
                    _=>hits.to_vec(),
                };
                vec![entries,ray_material.clone(),if reads_probes {probe_read.to_vec()} else {vec![]},geometry]
            }
        }).collect();
        let surface_groups:Vec<Vec<&[BindGroupLayoutEntry]>>=surface_layouts.iter().map(|groups|groups.iter().map(Vec::as_slice).collect()).collect();
        for ((_, shader), groups) in SURFACES.iter().zip(&surface_groups) {checked.push((*shader,&groups[..]));}
        for &(shader, groups) in &checked {
            check(shader, groups);
        }
        let environment = crate::environment::layout_entries();
        let environment_groups: &[&[BindGroupLayoutEntry]] = &[&environment];
        check(&ENVIRONMENT_FILTER_MAIN, environment_groups);
        checked.push((&ENVIRONMENT_FILTER_MAIN, environment_groups));
        let resolve_shaders = crate::passes::resolve::shaders();
        let resolve_layouts: Vec<_> = resolve_shaders.iter().map(|shader| {
            let mut entries = crate::passes::resolve::layout_entries(shader.entry);
            for (i,entry) in entries.iter_mut().enumerate() {entry.binding=i as u32;}
            entries
        }).collect();
        let output = [BindGroupLayoutEntry {binding:0,visibility:ShaderStages::COMPUTE,ty:BindingType::StorageTexture {access:wgpu::StorageTextureAccess::WriteOnly,format:wgpu::TextureFormat::Rgba8Unorm,view_dimension:wgpu::TextureViewDimension::D2},count:None}];
        let resolve_groups:Vec<Vec<&[BindGroupLayoutEntry]>> = resolve_layouts.iter().map(|entries|vec![&entries[..],&output[..]]).collect();
        for (shader,groups) in resolve_shaders.iter().zip(&resolve_groups) {check(shader,groups);checked.push((shader,&groups[..]));}
        for shader in ALL {
            assert!(
                checked.iter().any(|(s, _)| s.name == shader.name)
                    || [1, crate::constants::RASTER_MSAA_SAMPLES].into_iter().any(|samples| [false, true].into_iter().any(|denoise| crate::pipelines::control_resolve_shader(samples, denoise).name == shader.name)),
                "{} has no layout check",
                shader.name
            );
        }
        if slang_shaders_metal::EMBEDDED_METAL {
            assert!(
                checked.iter().any(|(shader, _)| !shader.msl_reflection.is_empty()),
                "no shipped shader emitted Metal reflection; Metal layout check is vacuous",
            );
        }
    }
}
