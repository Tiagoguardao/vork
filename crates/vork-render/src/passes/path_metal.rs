// Slang emits each unit independently. Convert its transport entry to a Metal
// visible function. Material resource slots are the same ones bound to the stage.
use anyhow::{Context, Result, ensure};
use std::fmt::Write;

use crate::binding_abi::{PATH_MATERIAL_FIRST, PATH_MATERIAL_TEXTURES, PATH_MATERIAL_SAMPLERS, PATH_RAY_HITS};

const RESOURCES: &[(u32,&str)] = &[(0,"constant"),(1,"device"),(7,"device"),
    (12,"device"),(15,"device"),(17,"device"),(PATH_MATERIAL_FIRST,"device"),(PATH_MATERIAL_TEXTURES,"constant"),(PATH_MATERIAL_SAMPLERS,"constant"),(PATH_MATERIAL_FIRST+3,"device"),(PATH_MATERIAL_FIRST+4,"device"),(PATH_RAY_HITS,"constant")];

fn bindings() -> String {
    let mut text=String::from("struct VorkBindings {\n");
    for (slot,space) in RESOURCES {writeln!(text,"    {space} void* b{slot};").unwrap();}
    text.push_str("    metal::raytracing::acceleration_structure<metal::raytracing::instancing> scene;\n};\nusing VorkFunction = void(thread void*, thread const VorkBindings*);\n");
    text
}

fn parameters(signature:&str) -> impl Iterator<Item=&str> {
    signature.split("]], ").map(|piece|piece.trim_end_matches("]]"))
}

fn buffer(parameter:&str) -> Option<(&str,&str,u32)> {
    let (parameter,slot)=parameter.split_once(" [[buffer(")?;
    let (ty,name)=parameter.rsplit_once(' ')?;
    Some((ty,name,slot.strip_suffix(')')?.parse().ok()?))
}

// Keep leading MSL floating-point pragmas (such as fp contract(off)) before
// assembly directives and headers so they cover the entire translation unit.
fn with_assembly_prefix(source: &str, assembly: &str) -> String {
    let preamble_end = source.split_inclusive('\n').take_while(|line| line.starts_with("#pragma"))
        .map(str::len).sum();
    let (preamble, body) = source.split_at(preamble_end);
    format!("{preamble}{assembly}{body}")
}

pub(crate) fn caller(source:&str, callable_table:bool, has_callables:bool) -> Result<String> {
    caller_with_dispatch(source, callable_table, has_callables, None)
}

fn caller_with_dispatch(source: &str, callable_table: bool, has_callables: bool, direct: Option<&str>) -> Result<String> {
    if !callable_table {return Ok(source.to_owned());}
    let table_arg = "uint device* vork_table_args_1 [[buffer(30)]]";
    if !has_callables {
        // Shared stages retain runtime-guarded calls even in native-only scenes.
        // Drop the transport argument and preserve the incoming payload at those sites.
        let (before, entry) = source.split_once("[[kernel]] void path_raygen(")
            .context("missing Metal stage entry")?;
        let (signature, body) = entry.split_once(")\n{").context("malformed Metal stage entry")?;
        let parameters: Vec<_> = signature.split(", ").filter(|&p| p != table_arg).collect();
        ensure!(parameters.len() < signature.split(", ").count(), "missing Metal table binding");
        let before = with_assembly_prefix(before, "#define vork_metal_call(slot, value, resources) (value)\n");
        return Ok(format!("{before}[[kernel]] void path_raygen({})\n{{{}",
            parameters.join(", "), body.replace("= vork_table_args_1;", "= nullptr;")));
    }
    let mut code=source.to_owned();
    let declaration="    uint device* vork_table_args_0;";
    ensure!(code.contains(declaration),"missing Slang table context");
    code=code.replace(declaration,"    thread VorkDispatch* vork_table_args_0;");
    let entry="[[kernel]] void path_raygen(";
    let (before,tail)=code.split_once(entry).context("missing Metal stage entry")?;
    let (signature,body)=tail.split_once(")\n{").context("malformed Metal stage entry")?;
    let mut signature=signature.to_owned();
    let mut setup=String::from("\n    VorkDispatch invocation={};\n");
    if direct.is_none() { setup.push_str("    invocation.table=table;\n"); }
    for &(slot,space) in RESOURCES {
        let name=parameters(&signature).filter_map(buffer).find(|&(_,_,index)|index==slot)
            .map(|(_,name,_)|name.to_owned()).unwrap_or_else(||{
                format!("vork_resource_{slot}")
            });
        if name.starts_with("vork_resource_") {write!(signature,", {space} void* {name} [[buffer({slot})]]")?;}
        writeln!(setup,"    invocation.bindings.b{slot}={name};")?;
    }
    let scene=parameters(&signature).filter_map(buffer).find(|&(_,_,index)|index==6)
        .map(|(_,name,_)|name.to_owned()).unwrap_or_else(||"vork_scene".into());
    if scene=="vork_scene" {write!(signature,", metal::raytracing::acceleration_structure<metal::raytracing::instancing> {scene} [[buffer(6)]]")?;}
    writeln!(setup,"    invocation.bindings.scene={scene};")?;
    ensure!(signature.contains(table_arg),"missing Metal table binding");
    let (signature, prefix) = if let Some(dispatch) = direct {
        (signature.replace(&format!(", {table_arg}"), ""), format!("{}\nstruct VorkDispatch {{ VorkBindings bindings; }};\n{dispatch}", bindings()))
    } else {
        (signature.replace(table_arg,"visible_function_table<VorkFunction> table [[buffer(30)]]"),
            format!("{}\nstruct VorkDispatch {{ visible_function_table<VorkFunction> table; VorkBindings bindings; }};\ntemplate<typename T> T vork_metal_call(uint slot,T value,thread VorkDispatch* d) {{ d->table[slot](&value,&d->bindings);return value; }}\ntemplate<typename T> void vork_metal_call(uint slot,thread T* value,thread VorkDispatch* d) {{ d->table[slot](value,&d->bindings); }}\n",bindings()))
    };
    let before=before.replacen("struct KernelContext_0\n{",&format!("{prefix}struct KernelContext_0\n{{"),1);
    Ok(format!("{before}{entry}{signature})\n{{{setup}{}",body.replace("= vork_table_args_1;","= &invocation;")))
}

// Slang emits the scalar coverage evaluator as a compute entry with explicit
// resources. The Metal triangle function supplies the same inputs at a candidate.
pub(crate) fn filtered_caller(source: &str, evaluator: &str, (textures,samplers): (u32,u32)) -> Result<String> {
    let (prefix, rest) = source.split_once("[[kernel]] void path_raygen(").context("missing closest entry")?;
    let (signature, body) = rest.split_once(")\n{").context("missing closest body")?;
    let (filter_prefix, rest) = evaluator.split_once("[[kernel]] void path_coverage(").context("missing coverage entry")?;
    let (filter_signature, filter_body) = rest.split_once(")\n{").context("missing coverage body")?;
    let mut signature = signature.to_owned();
    let mut fields = String::from("float2 pixel; float wavelength;\n");
    let mut setup = String::from("VorkTraversal traversal; traversal.table=table;\n");
    let mut filter_setup = String::new();
    for parameter in parameters(filter_signature) {
        let (ty,name,slot) = buffer(parameter).context("unexpected coverage entry parameter")?;
        if slot == 29 {
            writeln!(filter_setup,"thread uint* {name}=words;")?;
            continue;
        }
        let space = if ty.contains("constant") { "constant" } else { "device" };
        writeln!(fields,"{space} void* b{slot};")?;
        let resource = parameters(&signature).filter_map(buffer).find(|&(_,_,i)| i == slot)
            .map(|(_,n,_)| n.to_owned()).unwrap_or_else(|| format!("coverage_b{slot}"));
        if resource.starts_with("coverage_b") {
            write!(signature,", {space} void* {resource} [[buffer({slot})]]")?;
        }
        writeln!(setup,"traversal.payload.b{slot}={resource};")?;
        writeln!(filter_setup,"{ty} {name}=static_cast<{ty}>(payload.b{slot});")?;
    }
    let table = "uint device* coverage_table_1 [[buffer(29)]]";
    ensure!(signature.contains(table),"missing closest intersection table binding");
    let signature = signature.replace(table,"VorkIntersectionTable table [[buffer(29)]]");
    let traversal = format!("struct VorkCoveragePayload {{ {fields} }};\n{}",include_str!("closest_intersection.metal"));
    let prefix = prefix.replace("    uint device* coverage_table_0;","    thread VorkTraversal* coverage_table_0;");
    let prefix = prefix.replacen("struct KernelContext_0\n{",&format!("{traversal}\nstruct KernelContext_0\n{{"),1);
    let body = body.replace("coverage_table_1", "(&traversal)");
    // Each module owns its reflected type names. Only the payload ABI crosses
    // modules. Fix argument-buffer tails at the scene layout's actual capacity.
    let mut filter = String::new();
    let mut includes = String::new();
    for line in filter_prefix.lines() {
        if line.trim_start().starts_with("#include ") {
            writeln!(includes,"{line}")?;
            continue;
        }
        if line.trim_start().starts_with("texture") {
            writeln!(filter,"{}",line.replace("[];",&format!("[{textures}];")))?;
        } else if line.trim_start().starts_with("sampler ") {
            writeln!(filter,"{}",line.replace("[];",&format!("[{samplers}];")))?;
        } else {
            writeln!(filter,"{}",line.replace("uint device* coverage_io_","thread uint* coverage_io_"))?;
        }
    }
    let filter_body = filter_body.trim_end().strip_suffix('}').context("unterminated coverage entry")?;
    // Slang can take the output address before evaluating the scalar opacity.
    // Infer the address space of that local from its traversal payload field.
    let filter_body = filter_body.lines().map(|line| {
        if line.trim_start().starts_with("uint device* ") && line.contains("coverage_io_") {
            line.replacen("uint device* ", "auto ", 1)
        } else { line.to_owned() }
    }).collect::<Vec<_>>().join("\n");
    let wrapper = include_str!("closest_candidate.metal");
    let prefix = with_assembly_prefix(&prefix, &includes);
    Ok(format!("{prefix}[[kernel]] void path_raygen({signature})\n{{\n{setup}{body}\nnamespace vork_coverage {{\n{filter}\n{wrapper}\n{filter_setup}[&]() {{ {filter_body} }}();\nreturn words[0]!=0;\n}}\n}}"))
}

pub(crate) fn material(source:&str,name:&str) -> Result<String> {
    let (prefix,tail)=source.split_once("[[kernel]] void path_material(").context("missing Metal material entry")?;
    let (signature,body)=tail.split_once(")\n{").context("malformed Metal material entry")?;
    let mut setup=String::new();
    let mut payload=None;
    for parameter in parameters(signature) {
        let (ty,variable,slot)=buffer(parameter).context("unexpected Metal material parameter")?;
        if slot==29 {
            let ty=ty.strip_suffix(" device*").context("unexpected material payload")?;
            payload=Some(ty);
            writeln!(setup,"    {ty} thread* {variable}=static_cast<{ty} thread*>(payload);")?;
        } else if slot==6 {
            writeln!(setup,"    {ty} {variable}=bindings->scene;")?;
        } else {
            ensure!(RESOURCES.iter().any(|&(s,_)|s==slot),"unknown Metal material resource {slot}");
            writeln!(setup,"    {ty} {variable}=static_cast<{ty}>(bindings->b{slot});")?;
        }
    }
    let ty=payload.context("Metal material has no payload")?;
    let prefix=prefix.replacen("using namespace metal;", r#"using namespace metal;
// Each argument buffer holds a single contiguous array of resource handles.
template<typename T> struct VorkResourceTable {
    T operator[](uint index) const constant { return reinterpret_cast<constant T*>(this)[index]; }
};
template<typename T, typename P> T vork_load_payload(T, thread P* p) { return *reinterpret_cast<thread T*>(p); }
template<typename T, typename P> void vork_store_payload(T v, thread P* p) { *reinterpret_cast<thread T*>(p)=v; }
"#,1);
    let code=format!("{prefix}\n{}[[visible]] void {name}(thread void* payload, thread const VorkBindings* bindings)\n{{\n{setup}{body}",bindings());
    let code=code.replace(&format!("{ty} device*"),&format!("{ty} thread*"));
    let mut native=String::new();
    for line in code.lines() {
        let field = line.trim();
        if (field.starts_with("texture") || field.starts_with("sampler ")) && let Some(array) = field.strip_suffix("[];") {
            let (resource, name) = array.rsplit_once(char::is_whitespace).context("malformed Metal resource table")?;
            writeln!(native,"    VorkResourceTable<{}> {name};",resource.trim_end())?;
        } else {
            writeln!(native,"{line}")?;
        }
    }
    Ok(native)
}

// Slang emits private types and helpers with the same names in different units.
// Keep each unit in its own namespace, sharing only the transport bindings.
#[cfg(any(target_os = "macos", test))]
fn specialized(code: &[super::StageCode]) -> Result<(String, wgpu::ShaderMathMode)> {
    let mut dispatch = String::new();
    let mut cases = String::new();
    let mut ptr_cases = String::new();
    let mut seen = std::collections::HashSet::new();
    let mut includes = std::collections::BTreeSet::new();
    let mut safe_math = code[0].math_mode.is_safe();
    for (slot, unit) in code[1..].iter().enumerate() {
        if unit.is_unused() { continue; }
        safe_math |= unit.math_mode.is_safe();
        let namespace = format!("unit_{}", unit.digest.to_hex());
        if seen.insert(unit.digest) {
            let text = material(std::str::from_utf8(&unit.bytes)?, "evaluate")?
                .replace(&bindings(), "").replace("[[visible]] void evaluate", "[[clang::always_inline]] inline void evaluate");
            writeln!(dispatch, "namespace {namespace} {{")?;
            for line in text.lines() {
                if line.starts_with("#include") {
                    includes.insert(line.to_owned());
                } else {
                    writeln!(dispatch, "{line}")?;
                }
            }
            dispatch.push_str("}\n");
        }
        writeln!(cases, "case {slot}: {namespace}::evaluate(&value,&d->bindings); break;")?;
        writeln!(ptr_cases, "case {slot}: {namespace}::evaluate(value,&d->bindings); break;")?;
    }
    writeln!(dispatch, "template<typename T> T vork_metal_call(uint slot,T value,thread VorkDispatch* d) {{ switch(slot) {{ {cases} }} return value; }}")?;
    writeln!(dispatch, "template<typename T> void vork_metal_call(uint slot,thread T* value,thread VorkDispatch* d) {{ switch(slot) {{ {ptr_cases} }} }}")?;
    let stage = caller_with_dispatch(std::str::from_utf8(&code[0].bytes)?, code[0].callable_table, true, Some(&dispatch))?;
    let headers = includes.into_iter().map(|line| format!("{line}\n")).collect::<String>();
    Ok((with_assembly_prefix(&stage, &headers), wgpu::ShaderMathMode::from_safe(safe_math)))
}

#[cfg(target_os="macos")]
pub(super) fn pipeline(r:&crate::Renderer, layout:&wgpu::PipelineLayout,scene:&crate::slang_forward::SlangScene,mode:u32,code:&[super::StageCode],capacity:(u32,u32), specialize:bool)->Result<crate::graph::TraceVariant> {
    let plan = super::metal_caller_plan(mode, code[0].callable_table, code.len() > 1);
    pipeline_with_table(r, layout, mode, code, capacity, specialize, plan.table, super::metal_coverage_required(scene, mode), scene.stage_active_callables(mode))
}

#[cfg(target_os="macos")]
pub(super) fn warm_pipeline(r: &crate::Renderer, layout: &wgpu::PipelineLayout, scene: &crate::slang_forward::SlangScene, mode: u32,
    code: &[super::StageCode], capacity: (u32, u32)) -> Result<()> {
    let filtered = super::metal_coverage_required(scene, mode);
    visit_warm_callers(mode, code, filtered, |code, table| {
        pipeline_with_table(r, layout, mode, code, capacity, false, table, filtered, None).map(drop)
    })
}

fn visit_warm_callers(mode: u32, code: &[super::StageCode], filtered: bool,
    mut visit: impl FnMut(&[super::StageCode], bool) -> Result<()>,
) -> Result<()> {
    let plan = super::metal_caller_plan(mode, code[0].callable_table, code.len() > 1);
    for (index, table) in plan.warm_tables(filtered).into_iter().flatten().enumerate() {
        // The base caller has two native forms. A first scene can attach its
        // functions to the linkable form without recompiling the caller.
        visit(if index == 0 { code } else { &code[..1] }, table)?;
    }
    Ok(())
}

#[cfg(target_os="macos")]
fn hal_material_units(units: Vec<(String, String, wgpu::ShaderMathMode)>) -> Vec<wgpu::hal::metal::MaterialUnit> {
    units
        .into_iter()
        .map(|(name, source, math_mode)| wgpu::hal::metal::MaterialUnit { name, source, math_mode })
        .collect()
}

#[cfg(target_os="macos")]
pub(super) fn warm_construction(scene: &crate::slang_forward::SlangScene, mode: u32, code: &[super::StageCode], capacity: (u32, u32)) -> Result<Vec<String>> {
    let mut forms = Vec::new();
    let filtered = super::metal_coverage_required(scene, mode);
    visit_warm_callers(mode, code, filtered, |units, table| {
        let StageSources { caller, caller_math_mode, functions } = stage_sources(std::str::from_utf8(&units[0].bytes)?, units, capacity, table, filtered, None)?;
        use wgpu::hal::metal::StageTables;
        let hal_functions = functions.map(hal_material_units);
        let tables = StageTables::new("path_raygen", hal_functions.as_deref());
        let descriptor = tables.archive_descriptor();
        let caller = blake3::hash(caller.as_bytes()).to_hex().to_string();
        let functions = hal_functions.map(|units| units.into_iter().map(|unit| {
            (unit.name, blake3::hash(unit.source.as_bytes()).to_hex().to_string(), unit.math_mode.is_safe())
        }).collect::<Vec<_>>());
        forms.push(blake3::hash(&serde_json::to_vec(&(caller, caller_math_mode.is_safe(), functions, descriptor, "path_raygen", super::GROUP_WIDTH))?).to_hex().to_string());
        Ok(())
    })?;
    Ok(forms)
}

struct StageSources {
    caller: String,
    caller_math_mode: wgpu::ShaderMathMode,
    functions: Option<Vec<(String, String, wgpu::ShaderMathMode)>>,
}

// Build exactly the caller and ordered visible functions passed to Metal.
// An empty table and a caller with no table have distinct descriptors.
fn stage_sources(
    source: &str,
    code: &[super::StageCode],
    capacity: (u32,u32),
    table: bool,
    filtered: bool,
    active_callables: Option<&std::collections::BTreeSet<u32>>,
) -> Result<StageSources> {
        let has_active = if code.len() <= 1 {
            active_callables.is_none()
        } else {
            code[1..].iter().enumerate().any(|(slot, unit)| {
                let id = (slot + 1) as u32;
                !unit.is_unused() && active_callables.is_none_or(|active| active.contains(&id))
            })
        };
        let effective_table = table && has_active;
        let callable_table = code[0].callable_table;
        let (caller, caller_math_mode, units) = if filtered {
            let filter=code.get(1).context("missing closest intersection function")?;
            let math_mode = wgpu::ShaderMathMode::from_safe(code[0].math_mode.is_safe() || filter.math_mode.is_safe());
            (filtered_caller(source,std::str::from_utf8(&filter.bytes)?,capacity)?, math_mode, &code[0..0])
        } else {
            (caller(source, callable_table, effective_table)?, code[0].math_mode, &code[1..])
        };
        let functions = if effective_table && callable_table && !filtered {
            let mut materials=Vec::new();
            for (slot, unit) in units.iter().enumerate() {
                let id = (slot + 1) as u32;
                if unit.is_unused() || active_callables.is_some_and(|active| !active.contains(&id)) {
                    materials.push((String::new(), String::new(), wgpu::ShaderMathMode::Fast));
                    continue;
                }
                let name=format!("material_{}",unit.digest.to_hex());
                let native=material(std::str::from_utf8(&unit.bytes)?, &name)?;
                materials.push((name, native, unit.math_mode));
            }
            Some(materials)
        } else { None };
        Ok(StageSources { caller, caller_math_mode, functions })
}

#[cfg(target_os="macos")]
fn pipeline_with_table(
    r:&crate::Renderer,
    layout:&wgpu::PipelineLayout,
    mode:u32,
    code:&[super::StageCode],
    capacity:(u32,u32),
    specialize:bool,
    table:bool,
    filtered:bool,
    active_callables: Option<&std::collections::BTreeSet<u32>>,
)->Result<crate::graph::TraceVariant> {
        let source=std::str::from_utf8(&code[0].bytes)?;
        let driver_start = std::env::var_os("VORK_TRACE_OPEN").map(|_| std::time::Instant::now());
        let StageSources { caller, caller_math_mode, functions } = stage_sources(source, code, capacity, table, filtered, active_callables)?;
        #[cfg(all(test, feature = "macci-capture"))]
        let capture = crate::macci_capture::directory();
        let label = "path stage";
        #[cfg(all(test, feature = "macci-capture"))]
        let capture_label = capture.as_ref().map(|_| format!("path stage {mode}"));
        #[cfg(all(test, feature = "macci-capture"))]
        let label = capture_label.as_deref().unwrap_or(label);
        let module=crate::native::module_with_stage(&r.device,label,None,Some(&caller),(super::GROUP_WIDTH,1,1),vork_slang::compile_memory::DriverStage::Path,caller_math_mode);
        if !code[0].fixed || (filtered && !code[1].fixed) {
            crate::setup_audit::scene_dependent(&r.device, &module);
        }
        let stage_label = crate::setup_audit::enabled().then(|| if code[0].sensor_stage_53 { "path stage 53 with sensor".to_string() } else { format!("path stage {mode}") });
        let compiler = r.metal_path_compiler();
        let create = || compiler.compute_for_stage(&wgpu::ComputePipelineDescriptor {
            label:Some(stage_label.as_deref().unwrap_or("path stage")), layout:Some(layout), module:&module, entry_point:Some("path_raygen"),
            compilation_options:Default::default(),cache:compiler.cache()
        }, vork_slang::compile_memory::DriverStage::Path);
        let pipeline = if let Some(materials) = functions {
            let materials = hal_material_units(materials);
            #[cfg(all(test, feature = "macci-capture"))]
            if let Some(directory) = &capture {
                crate::macci_capture::path_materials(directory, &materials)?;
                create()
            } else {
                unsafe {r.device.as_hal::<wgpu::hal::api::Metal>()}.unwrap().with_stage_materials(materials, create)
            }
            #[cfg(not(all(test, feature = "macci-capture")))]
            unsafe {r.device.as_hal::<wgpu::hal::api::Metal>()}.unwrap().with_stage_materials(materials, create)
        } else { create() };
        if let Some(start) = driver_start {
            let _ = std::io::Write::write_fmt(&mut std::io::stderr(),
                format_args!("Metal stage {mode} pipeline and materials {:.3}s\n", start.elapsed().as_secs_f64()));
        }
        if specialize && super::specializes_stage(mode, code[1..].iter().filter(|unit| !unit.is_unused()).count(), 64) && code[0].callable_table {
            let code = code.to_vec();
            let layout = layout.clone();
            return Ok(crate::pipelines::Drawn::after_first_submit(pipeline, compiler, mode, vork_limits::compiler::PATH_DRIVER_WORKING_SET, move |worker, mut permit, cancel| {
                cancel.check()?;
                let (source, math_mode) = specialized(&code)?;
                cancel.check()?;
                permit.use_per_call_admission();
                worker.background_path_stage(&layout, &source, None, super::GROUP_WIDTH, math_mode)
            }));
        }
        Ok(crate::pipelines::Drawn::inline(pipeline))
}

// Query only the selected GPU. The registry property is optional, including
// on non-Apple devices and when the process cannot access the registry.
#[cfg(target_os="macos")]
fn shader_cores(device: &wgpu::Device) -> Option<u32> {
    use objc2_core_foundation::{CFNumber, CFRetained, CFString};
    use objc2_io_kit::{IOObjectRelease, IORegistryEntryCreateCFProperty,
        IORegistryEntryIDMatching, IOServiceGetMatchingService};
    use objc2_metal::MTLDevice;

    let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }?;
    let id = hal.raw_device().registryID();
    let key = CFString::from_str("gpu-core-count");
    // IOKit consumes the matching dictionary. Its mutable dictionary is
    // also a CFDictionary. Release the service even if the key is absent.
    let value = unsafe {
        let matching = IORegistryEntryIDMatching(id)?;
        let service = IOServiceGetMatchingService(0, Some(CFRetained::cast_unchecked(matching)));
        if service == 0 { return None; }
        let property = IORegistryEntryCreateCFProperty(service, Some(&key), None, 0);
        IOObjectRelease(service);
        property?
    };
    u32::try_from(value.downcast_ref::<CFNumber>()?.as_i64()?).ok()
}

// Metal consumes group counts while path stages consume item counts. Transfer
// the final queue size into threadgroup dimensions in the same serial encoder as
// its consumer. A separate indirect buffer keeps wgpu resource usages disjoint.
#[cfg(target_os="macos")]
pub(crate) struct Indirect {
    pub(super) shader_cores: Option<u32>,
    pipeline: wgpu::ComputePipeline,
    args: wgpu::Buffer,
}

#[cfg(target_os="macos")]
impl Indirect {
    pub(crate) fn new(r: &crate::Renderer) -> Self {
        use crate::pipelines::buffer_entry;
        use wgpu::BufferBindingType::{Storage, Uniform};
        let d = &r.device;
        let compute = wgpu::ShaderStages::COMPUTE;
        let mut settings = buffer_entry(2, compute, Uniform);
        if let wgpu::BindingType::Buffer { has_dynamic_offset, .. } = &mut settings.ty {
            *has_dynamic_offset = true;
        }
        let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("path indirect dimensions"),
            entries: &[buffer_entry(0, compute, Storage { read_only: true }),
                       buffer_entry(1, compute, Storage { read_only: false }), settings],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[Some(&group)], immediate_size: 0,
        });
        let group_width = super::GROUP_WIDTH;
        let group_row = wgpu::Limits::default().max_compute_workgroups_per_dimension
            .min(d.limits().max_compute_workgroups_per_dimension);
        let dispatch_vector = std::mem::offset_of!(super::PathUniform, metal_dispatch) / 16;
        let prefix_vectors = dispatch_vector + 1;
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("path indirect dimensions"),
            source: wgpu::ShaderSource::Wgsl(format!(r#"
                @group(0) @binding(0) var<storage,read> state: array<u32>;
                @group(0) @binding(1) var<storage,read_write> args: array<u32,3>;
                @group(0) @binding(2) var<uniform> settings: array<vec4<u32>,{prefix_vectors}>;
                @compute @workgroup_size(1) fn main() {{
                    let items = state[settings[{dispatch_vector}].x];
                    let groups = items / {group_width}u + u32(items % {group_width}u != 0u);
                    args[0] = min(groups, {group_row}u);
                    args[1] = max(1u, groups / {group_row}u + u32(groups % {group_row}u != 0u));
                    args[2] = 1u;
                }}"#).into()),
        });
        let pipeline = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("path indirect dimensions"), layout: Some(&layout), module: &shader,
            entry_point: Some("main"), compilation_options: Default::default(), cache: r.compiler.cache(),
        });
        let args = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("path indirect threadgroups"), size: 12,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        Self {pipeline,args,shader_cores:shader_cores(d)}
    }

    pub(super) fn bind(&self,d:&wgpu::Device,state:&wgpu::Buffer,settings:&wgpu::Buffer)
        -> (wgpu::ComputePipeline,wgpu::BindGroup,wgpu::Buffer) {
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("path indirect dimensions"), layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[crate::entry(0,state.as_entire_binding()),crate::entry(1,self.args.as_entire_binding()),
                crate::entry(2,wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer:settings,offset:0,size:std::num::NonZeroU64::new(std::mem::size_of::<super::PathUniform>() as u64)
                }))],
        });
        (self.pipeline.clone(),bind,self.args.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_coverage_linking_uses_the_installed_traversal() -> Result<()> {
        let mut scene = crate::slang_forward::SlangScene::default();
        let mode = super::super::CLOSEST_STAGE;
        let source = "// vork_filtered_intersect( is an unused spelling";
        let code = [super::super::StageCode::from(source.as_bytes().to_vec())];
        let filtered = super::super::metal_coverage_required(&scene, mode);
        assert_eq!(stage_sources(source, &code, (1, 1), false, filtered, None)?.caller, source);

        scene.native_triangle_closest = true;
        scene.closest_filter_programs.insert(0);
        assert!(super::super::metal_coverage_required(&scene, mode));
        assert!(!super::super::metal_coverage_required(&scene, 0));
        let error = stage_sources("", &code, (1, 1), false, true, None)
            .err().context("filtered caller without a coverage evaluator was accepted")?;
        assert_eq!(error.to_string(), "missing closest intersection function");
        Ok(())
    }

    #[test]
    fn medium_callers_preserve_leading_math_pragmas_and_explicit_policy() -> Result<()> {
        use super::super::StageCode;
        let math = "#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n";
        let stage = format!("{math}{}", r#"#include <metal_stdlib>
struct KernelContext_0
{
    uint device* vork_table_args_0;
};
[[kernel]] void path_raygen(uint unrelated, uint device* vork_table_args_1 [[buffer(30)]])
{
    vork_metal_call(0, unrelated, vork_table_args_1);
}"#);
        let material = r#"#include <metal_raytracing>
using namespace metal;
[[kernel]] void path_material(uint device* value [[buffer(29)]])
{
    *value = 1;
}"#;
        let standalone = caller(&stage, true, false)?;
        assert!(standalone.starts_with(&format!("{math}#define vork_metal_call(")));
        assert!(caller(&stage, true, true)?.starts_with(math));

        let mut caller_code = StageCode::new_with_math_mode(stage.as_bytes().to_vec(), false, wgpu::ShaderMathMode::Safe);
        caller_code.callable_table = true;
        let code = [
            caller_code,
            StageCode::new_with_math_mode(material.as_bytes().to_vec(), false, wgpu::ShaderMathMode::Safe),
        ];
        let assembled = stage_sources(&stage, &code, (1, 1), true, false, None)?;
        assert_eq!(assembled.caller_math_mode, wgpu::ShaderMathMode::Safe);
        let funcs = assembled.functions.as_ref().expect("callable table");
        assert_eq!(funcs.len(), 1);
        assert_eq!(funcs[0].2, wgpu::ShaderMathMode::Safe);

        let (source, math_mode) = specialized(&code)?;
        assert_eq!(math_mode, wgpu::ShaderMathMode::Safe);
        assert!(source.starts_with(&format!("{math}#include <metal_raytracing>\n")));

        // Explicit Safe policy propagates even when a comment precedes the pragma or no pragma is present.
        let commented_stage = format!("// comment\n{stage}");
        let mut mixed_caller = StageCode::new_with_math_mode(commented_stage.as_bytes().to_vec(), false, wgpu::ShaderMathMode::Fast);
        mixed_caller.callable_table = true;
        let mixed = [
            mixed_caller,
            StageCode::new_with_math_mode(material.as_bytes().to_vec(), false, wgpu::ShaderMathMode::Safe),
        ];
        let (_, specialized_mode) = specialized(&mixed)?;
        assert_eq!(specialized_mode, wgpu::ShaderMathMode::Safe);
        Ok(())
    }

    #[test]
    fn metal_callable_table_uses_stage_metadata_not_source_text() -> Result<()> {
        use super::super::StageCode;
        // A comment mentioning vork_metal_call( must not trigger caller
        // rewriting, function-table assembly, or alternate-caller warming when
        // the stage metadata marks the unit as non-callable.
        let commented = "// vork_metal_call(0, value, args)\n[[kernel]] void path_raygen() {}\n";
        let unit = r#"#include <metal_stdlib>
using namespace metal;
[[kernel]] void path_material(uint device* value [[buffer(29)]]) { *value = 1; }"#;
        let non_callable = [
            StageCode::from(commented.as_bytes().to_vec()),
            StageCode::from(unit.as_bytes().to_vec()),
        ];
        let built = stage_sources(commented, &non_callable, (1, 1), true, false, None)?;
        assert_eq!(built.caller, commented);
        assert!(built.functions.is_none());

        let mut warmed = Vec::new();
        visit_warm_callers(super::super::CLOSEST_STAGE, &non_callable, false, |_, table| {
            warmed.push(table);
            Ok(())
        })?;
        assert_eq!(warmed, vec![false]);

        // Conversely, a stage marked callable_table = true without the expected
        // Metal table binding fails loudly instead of silently skipping linking.
        let bare = "[[kernel]] void path_raygen() {}\n";
        let mut mislabeled = StageCode::from(bare.as_bytes().to_vec());
        mislabeled.callable_table = true;
        let err = stage_sources(
            bare,
            &[mislabeled, StageCode::from(unit.as_bytes().to_vec())],
            (1, 1),
            true,
            false,
            None,
        )
        .err()
        .context("callable stage missing Metal table binding was silently accepted")?;
        assert!(err.to_string().contains("missing Slang table context"), "{err}");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a Metal ray-query GPU, pinned Slang and VORK_GPU_TESTS=1"]
    fn metal_contract_callable_reads_the_stage_image_buffer() -> Result<()> {
        use crate::pipelines::buffer_entry;
        use wgpu::{BufferBindingType, BufferUsages, ShaderStages};

        let r = crate::test_renderer()?;
        let d = &r.device;
        let headers =
            "#include <metal_stdlib>\n#include <metal_raytracing>\nusing namespace metal;\n";
        let unit = format!(
            "{headers}{}",
            r#"
struct Payload { uint value; };
[[kernel]] void path_material(device uint* images [[buffer(17)]], Payload device* value [[buffer(29)]])
{
    value->value = images[1];
}"#
        );
        let unit = super::super::StageCode::from(unit.into_bytes());

        // Supply the native slots used by the callable ABI in order. The
        // fixture needs only the image input and the output. An empty TLAS and
        // buffer fill the other resource arguments passed to the visible function.
        let slots: Vec<_> = (0..=super::PATH_RAY_HITS)
            .map(|slot| {
                let ty = match slot {
                    0 | super::PATH_MATERIAL_TEXTURES | super::PATH_MATERIAL_SAMPLERS | super::PATH_RAY_HITS => BufferBindingType::Uniform,
                    _ => BufferBindingType::Storage {
                        read_only: slot != 1,
                    },
                };
                if slot == 6 {
                    wgpu::BindGroupLayoutEntry {
                        binding: slot,
                        visibility: ShaderStages::COMPUTE,
                        count: None,
                        ty: wgpu::BindingType::AccelerationStructure {
                            vertex_return: false,
                        },
                    }
                } else {
                    buffer_entry(slot, ShaderStages::COMPUTE, ty)
                }
            })
            .collect();
        let resources = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &slots,
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&resources)],
            immediate_size: 0,
        });
        let buffer = |size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let padding = buffer(256, BufferUsages::UNIFORM | BufferUsages::STORAGE);
        let pixels = crate::init(
            d,
            "two packed image words",
            bytemuck::cast_slice(&[17_u32, 93]),
            BufferUsages::STORAGE,
        );
        let output = buffer(8, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let readback = buffer(8, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let tlas = d.create_tlas(&wgpu::CreateTlasDescriptor {
            label: None,
            max_instances: 1,
            flags: wgpu::AccelerationStructureFlags::empty(),
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let entries: Vec<_> = slots
            .iter()
            .map(|slot| {
                let resource = match slot.binding {
                    1 => output.as_entire_binding(),
                    6 => wgpu::BindingResource::AccelerationStructure(&tlas),
                    17 => pixels.as_entire_binding(),
                    _ => padding.as_entire_binding(),
                };
                crate::entry(slot.binding, resource)
            })
            .collect();
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &resources,
            entries: &entries,
        });

        for caller_reads_image in [false, true] {
            let argument = if caller_reads_image {
                "device uint* images [[buffer(17)]], "
            } else {
                ""
            };
            let first = if caller_reads_image { "images[0]" } else { "0" };
            let stage = format!(
                r#"{headers}
struct Payload {{ uint value; }};
struct KernelContext_0
{{
    uint device* vork_table_args_0;
}};
[[kernel]] void path_raygen(device uint* out [[buffer(1)]], {argument}uint device* vork_table_args_1 [[buffer(30)]], uint lane [[thread_position_in_grid]])
{{
    if (lane != 0) return;
    KernelContext_0 ctx;
    ctx.vork_table_args_0 = vork_table_args_1;
    Payload p = {{0}};
    out[0] = {first};
    out[1] = vork_metal_call(0, p, ctx.vork_table_args_0).value;
}}"#
            );
            let mut stage_code = super::super::StageCode::from(stage.into_bytes());
            stage_code.callable_table = true;
            let variant = pipeline(
                &r,
                &layout,
                &crate::slang_forward::SlangScene::default(),
                crate::slang_forward::AUTHORED_SURFACE_STAGE,
                &[stage_code, unit.clone()],
                (1, 1),
                false,
            )?;
            let mut encoder = d.create_command_encoder(&Default::default());
            encoder.build_acceleration_structures(std::iter::empty(), [&tlas]);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(variant.current(true));
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 8);
            let (tx, rx) = std::sync::mpsc::channel();
            let submission = r.queue.submit([encoder.finish()]);
            readback.map_async(wgpu::MapMode::Read, .., move |result| {
                let _ = tx.send(result);
            });
            r.wait(Some(submission))?;
            rx.recv()??;
            let view = readback.get_mapped_range(..);
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(&view),
                &[if caller_reads_image { 17 } else { 0 }, 93],
                "caller_reads_image={caller_reads_image}"
            );
            drop(view);
            readback.unmap();
        }
        Ok(())
    }
}
