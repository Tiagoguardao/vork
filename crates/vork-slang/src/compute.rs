//! Standalone compute entries use the same compiler, depfile and WGSL validation.
use super::*;
use vork_scene::v2::BufferType;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComputeProgram {
    pub wgsl: String,
    pub slang: String,
    pub inputs: InputLayout,
    pub dependencies: Vec<PathBuf>,
    pub warnings: String,
    pub previous_columns: BTreeSet<u32>,
    pub queries: Vec<QueryFilter>,
    pub reads_rest_positions: bool,
    #[serde(default)]
    pub reads_surface_area: bool,
}
// The diagnostic module name is stable. Relative includes still resolve
// against the authored origin passed to the compiler, including on a cache miss.
pub(super) fn compute_source(source: &str) -> String {
    program_text(source, Path::new("compute.slang"))
}

/// Relocate only Slang's root location lines. Included modules retain their own locations.
pub fn compute_diagnostic(message: &str, origin: &Path) -> String {
    message.split_inclusive('\n').map(|line| {
        if let Some((prefix, location)) = line.split_once("--> compute.slang:") {
            if prefix.trim().is_empty() && location.starts_with(|c: char| c.is_ascii_digit()) {
                return format!("{prefix}--> {}:{location}", origin.display());
            }
        }
        line.to_owned()
    }).collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ComputeAccess {
    Writable,
    ReadOnly,
    CallbackInput,
    Previous,
}

pub struct ComputeBinding {
    pub alias: String,
    pub kind: BufferType,
    pub access: ComputeAccess,
}

impl ComputeBinding {
    /// A namespace cannot be called. Import these names at lower lookup priority
    /// so authored functions with the same spelling still resolve normally.
    pub fn declare_read_only_writes(&self, header: &mut String) -> Result<()> {
        let explanation = match self.access {
            ComputeAccess::Writable => return Ok(()),
            ComputeAccess::CallbackInput => "callback control inputs can only be read. Update the buffer in its producing pass.",
            ComputeAccess::Previous => "previous values are snapshots. Write through a writable current binding.",
            ComputeAccess::ReadOnly => "non-state simulation inputs, passes outside a recorded solver, and frame reads of simulation state are read-only. Declare mutable simulation buffers in simulation.state; a solver changes through its callbacks or by re-running its builder.",
        };
        let alias = &self.alias;
        let operations: &[&str] = match self.kind {
            BufferType::U32 => COMPUTE_ATOMICS,
            BufferType::F32 => &["add"],
            _ => &[],
        };
        writeln!(header, "namespace _vork_read_only_{alias} {{")?;
        let mut declare = |name: &str| writeln!(header,
            "[deprecated(\"hint: {alias} is bound read-only here: {explanation}\")] namespace {name} {{}}");
        declare(&format!("{alias}_store"))?;
        for op in operations { declare(&format!("{alias}_atomic_{op}"))?; }
        writeln!(header, "}}\nusing namespace _vork_read_only_{alias};")?;
        Ok(())
    }
}

/// Use Slang's constant-expression error code and logical source location. Resolve
/// it against the compiler's captured bytes, including includes and virtual roots.
pub(super) fn extent_hint(diagnostics: &str, work: &Path, files: &filesystem::Observations) -> &'static str {
    let read = |file: &str| {
        let bytes = files.get(&filesystem::Query { op: 0, path: work.join(file) })?.as_ref()?;
        std::str::from_utf8(bytes).ok()
    };
    let mut lines = diagnostics.lines();
    while let Some(header) = lines.next() {
        if !header.starts_with("error[E39999]:") { continue; }
        let Some(location) = lines.next().and_then(|line| line.trim().strip_prefix("--> ")) else { continue };
        let Some((file_line, column)) = location.rsplit_once(':') else { continue };
        let Some((file, line)) = file_line.rsplit_once(':') else { continue };
        let (Ok(line), Ok(column)) = (line.parse::<usize>(), column.parse::<usize>()) else { continue };

        let root = read(filesystem::PROGRAM_FILENAME).and_then(|s| s.split_once("#line 1 \"compute.slang\"\n"));
        let callback = read("sim_callback.slang").and_then(|s| s.split_once("#line 1 \"sim_callback.slang\"\n"));
        if root.is_none() && callback.is_none() { return ""; }
        // The compiler can report a logical filename introduced by any #line,
        // including in a generated authoring tool's source or an included file.
        let source = match file {
            "compute.slang" => root.map(|(_, source)| source),
            "sim_callback.slang" => callback.map(|(_, source)| source),
            _ => read(file),
        };
        let located = source.and_then(|source| {
            diagnostic_offset(source, true, file, line, column).map(|offset| (source, offset))
        }).or_else(|| files.iter().find_map(|(query, bytes)| {
            if query.op != 0 { return None; }
            let source = std::str::from_utf8(bytes.as_deref()?).ok()?;
            if !source.contains(file) { return None; }
            diagnostic_offset(source, false, file, line, column).map(|offset| (source, offset))
        }));
        let Some((source, offset)) = located else { continue };
        let tokens = metal_source::tokens(source);
        let mut brackets = Vec::new();
        for (index, &(pos, token)) in tokens.iter().enumerate() {
            if token == "[" { brackets.push(index); }
            if token != "]" { continue; }
            if let Some(open) = brackets.pop()
                && (tokens[open].0..pos).contains(&offset)
                && tokens[open+1..index].iter().any(|&(_, word)| {
                    let ty = if word.ends_with("_count") { "uint" } else if word.ends_with("_dims") { "uint3" } else { return false };
                    [root, callback].into_iter().flatten().any(|(header, _)| header.contains(&format!("property {ty} {word} "))
                        || header.contains(&format!("extern static const {ty} {word};")))
                })
            {
                return "\nhint: size a fixed array from a literal or a declared maximum, and bounds-check against the runtime count.";
            }
        }
    }
    ""
}

/// Slang counts columns in Unicode scalar values and reports one-based locations.
fn diagnostic_offset(source: &str, mut matches_file: bool, file: &str, line: usize, column: usize) -> Option<usize> {
    let mut next_line = 1usize;
    let mut start = 0;
    for physical in source.split_inclusive('\n') {
        let directive = physical.trim().strip_prefix('#').map(str::trim_start)
            .and_then(|s| s.strip_prefix("line")).and_then(|s| s.strip_prefix(char::is_whitespace));
        if let Some(args) = directive {
            let (number, name) = args.trim().split_once(char::is_whitespace).unwrap_or((args.trim(), ""));
            if let Ok(number) = number.parse() {
                next_line = number;
                if let Some(name) = name.trim().strip_prefix('"').and_then(|s| s.split('"').next()) {
                    matches_file = name == file;
                }
                start += physical.len();
                continue;
            }
        }
        if matches_file && next_line == line {
            let (byte, _) = physical.char_indices().nth(column.checked_sub(1)?)?;
            return Some(start + byte);
        }
        start += physical.len();
        next_line = next_line.saturating_add(1);
    }
    None
}

pub const COMPUTE_ATOMICS: &[&str] = &["add","sub","min","max","and","or","xor","exchange","compare_exchange"];

// Scalar binding slots are linked at pipeline creation. Slang compiles the
// authored module once, independently of how many physical pages back it.
pub const COMPUTE_PAGE_INTERFACE: &str = r#"
// The layout is immutable for the dispatch. Mark the opaque lookup pure so Slang
// can discard unused global initializer calls after moving live uses into functions.
[__readNone]
uint4 vork_binding_record(uint i) { __target_switch { case wgsl: __intrinsic_asm "vork_binding_record($0)"; } }
uint2 vork_binding_address(uint i,uint word) { __target_switch { case wgsl: __intrinsic_asm "vork_binding_address($0,$1)"; } }
uint vork_page_read(uint2 a) { __target_switch { case wgsl: __intrinsic_asm "vork_page_read($0)"; } }
uint vork_previous_read(uint2 a,uint column) { __target_switch { case wgsl: __intrinsic_asm "vork_previous_read($0,$1)"; } }
uint vork_geometry_read(uint2 a) { __target_switch { case wgsl: __intrinsic_asm "vork_geometry_read($0)"; } }
void vork_page_write(uint2 a,uint v) { __target_switch { case wgsl: __intrinsic_asm "vork_page_write($0,$1)"; } }
uint vork_page_atomic(uint2 a,uint op,uint v,uint desired) { __target_switch { case wgsl: __intrinsic_asm "vork_page_atomic($0,$1,$2,$3)"; } }
"#;

pub(super) const PAGE_VALIDATION: &str = r#"
@group(7) @binding(0) var<storage,read> vork_compute_proof_words:array<vec4<u32>>;
fn vork_binding_record(i:u32)->vec4<u32>{return vork_compute_proof_words[i];}
fn vork_binding_address(i:u32,word:u32)->vec2<u32>{return vork_compute_proof_words[i+word].xy;}
fn vork_page_read(a:vec2<u32>)->u32{return vork_compute_proof_words[a.y].x;}
fn vork_previous_read(a:vec2<u32>,column:u32)->u32{return vork_compute_proof_words[a.y].x;}
fn vork_geometry_read(a:vec2<u32>)->u32{return vork_compute_proof_words[a.y].x;}
fn vork_page_write(a:vec2<u32>,v:u32){}
fn vork_page_atomic(a:vec2<u32>,op:u32,v:u32,desired:u32)->u32{return vork_compute_proof_words[a.y].x;}
"#;

impl Compiler {
    /// Keep solver resources in the compute adapter. Its imported callback
    /// module sees only the generated read accessors for authored bindings.
    pub fn with_sim_callback(mut self, source: &str, readers: &str) -> Result<Self> {
        reject_reserved(source, "simulation callback")?;
        self.callback_module = Some(format!("import vork;\n{readers}\n#line 1 \"sim_callback.slang\"\n{source}\n").into());
        Ok(self)
    }

    /// `bindings` supplies install-resolved typed accessors before the authored module.
    /// The module defines `void compute(ComputeContext ctx, Inputs inputs)`.
    pub fn compile_compute(
        &self,
        source: &str,
        origin: &Path,
        bindings: &str,
        workgroup: u32,
    ) -> Result<ComputeProgram> {
        self.compile_compute_with_reflection(source, origin, bindings, workgroup, |reflect| reflect(self))
    }

    /// Reflection describes the module's Inputs and is independent of the
    /// executable entry configuration. The caller can cache it using the input
    /// identity for the source, imports and generated binding declarations.
    pub fn compile_compute_with_reflection(
        &self,
        source: &str,
        origin: &Path,
        bindings: &str,
        workgroup: u32,
        load_inputs: impl FnOnce(&mut dyn FnMut(&Compiler) -> Result<InputLayout>) -> Result<InputLayout>,
    ) -> Result<ComputeProgram> {
        self.version()?;
        let work = Workspace::new()?;
        // Standard modules share the canonical context and closure in every stage.
        write_modules(
            &work,
            &Abi::openpbr(0),
            source,
        )?;
        if let Some(module) = &self.callback_module {
            fs::write(work.0.join("sim_callback.slang"), module.as_bytes())?;
        }
        let mut includes = vec![work.0.clone()];
        includes.extend(include_paths(origin));
        let program = format!(
            "import vork;\n{bindings}\n{}",
            compute_source(source)
        );
        let probe = format!(
            "{program}ConstantBuffer<Inputs> vork_inputs; [shader(\"compute\")][numthreads(1,1,1)] void vork_entry() {{}}"
        );
        let diagnostic = |error: anyhow::Error| anyhow::anyhow!(compute_diagnostic(&format!("{error:#}"), origin));
        let inputs = load_inputs(&mut |compiler| {
            let _event = progress::announce("compute reflection probe", &origin.to_string_lossy());
            let reflected = compiler.run(&work, &probe, &includes, true).map_err(diagnostic)?;
            let mut inputs = InputLayout::reflect(&reflected.reflection)?;
            enums::reflect(&work.0, &mut inputs)?;
            ensure!(
                inputs.fields.iter().all(|f| !matches!(
                    f.ty,
                    Type::Image | Type::Aov | Type::FloatGrid | Type::VectorGrid
                )),
                "compute inputs must be numeric"
            );
            Ok(inputs)
        })?;
        let decode = inputs.slang_decode();
        let source = format!(
            "{program}\n[shader(\"compute\")][numthreads({workgroup},1,1)] void vork_entry(uint3 id:SV_DispatchThreadID) {{ if(id.x >= vork_offset.value.w) return; id+=vork_offset.value.xyz; uint base=0; {decode} compute(ComputeContext(id, vork_tick.frame, vork_tick.time, vork_tick.dt, vork_tick.reserved), inputs); }}"
        );
        let mut output = {
            let _event = progress::announce("compute executable miss", &origin.to_string_lossy());
            self.run(&work, &source, &includes, false).map_err(diagnostic)?
        };
        let abi = Abi::openpbr(0);
        output.wgsl.push_str("\nfn vork_decode_rest_position(words:vec3<u32>)->vec3<f32>{return bitcast<vec3<f32>>(words);}\nfn vork_decode_surface_area(word:u32)->f32{return bitcast<f32>(word);}\n");
        let module = validated_module(&output.wgsl, &abi)?;
        let [traces, reads_rest_positions, reads_surface_area] = effects::calls_intrinsics(&output.wgsl, "vork_entry", &abi,
            ["vork_trace_field", "vork_decode_rest_position", "vork_decode_surface_area"])?;
        let queries = if traces { effects::compute_query_filters(&output.wgsl, &abi)? } else { Vec::new() };
        output.dependencies.retain(|p| !p.starts_with(&work.0));
        Ok(ComputeProgram {
            previous_columns: effects::previous_columns(&module)?,
            queries,
            reads_rest_positions,
            reads_surface_area,
            slang: source,
            wgsl: output.wgsl,
            inputs,
            dependencies: output.dependencies,
            warnings: output.diagnostics,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cached_compute_warning_follows_each_authored_origin() {
        let cached = "warning: unused value\n --> compute.slang:2:4\n --> lib/compute.slang:7:2\n";
        for origin in ["first.slang","second.slang"] {
            let warning = compute_diagnostic(cached, Path::new(origin));
            assert!(warning.contains(&format!(" --> {origin}:2:4")));
            assert!(warning.contains(" --> lib/compute.slang:7:2"));
        }
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn callback_inputs_reflect_only_instance_fields() -> Result<()> {
        let compiler = Compiler::discover().with_sim_callback(
            "public struct Inputs {
                internal static const float defaultRate = 2.;
                public float rate = defaultRate;
                public float amount;
            };",
            "",
        )?;
        let program = compiler.compile_compute(
            "import sim_callback; void compute(ComputeContext c, Inputs i) {}",
            Path::new("callback-inputs.slang"),
            "struct Tick {uint frame;float time;float dt;uint reserved;};
             [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick;
             struct Offset {uint4 value;};
             [[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset;",
            64,
        )?;
        let names: Vec<_> = program.inputs.fields.iter().map(|field| field.name.as_str()).collect();
        assert_eq!(names, ["rate", "amount"]);
        let words = program.inputs.pack(&BTreeMap::new(), |_, _| unreachable!())?;
        assert!(words.iter().all(|&word| word == 0));
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn static_constants_use_runtime_binding_records_at_dispatch() -> Result<()> {
        let header = String::from(COMPUTE_PAGE_INTERFACE) + "
            struct Tick {uint frame;float time;float dt;uint reserved;};
            [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick;
            struct Offset {uint4 value;};
            [[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset;
            property uint3 grid_dims { get { return vork_binding_record(0u).xyz; } }
            property uint grid_count { get { return vork_binding_record(0u).w; } }
            void grid_store(uint j, float v) {
                vork_page_write(vork_binding_address(0u, j), asuint(v));
            }";
        let program = Compiler::discover().compile_compute(
            "struct Inputs {};
             static const float h = 1.0 / float(grid_dims.x);
             static const uint n = grid_count;
             void compute(ComputeContext c, Inputs i) {
                 if (c.id.x < n) grid_store(c.id.x, h);
             }",
            Path::new("runtime-grid.slang"),
            &header,
            64,
        )?;
        // Compilation validates the WGSL. Both runtime reads must remain live.
        assert!(program.wgsl.contains("vork_binding_record("));
        assert!(program.wgsl.contains("vork_page_write("));
        Ok(())
    }

    #[test]
    fn runtime_extent_uses_error_code_and_source_location() {
        let work = Path::new("workspace");
        let header = "property uint3 grid_dims { get { return shape; } }";
        let source = "struct Inputs {}; void f() { uint values[\n /* ] */ grid_dims.x]; }";
        let files = [(filesystem::Query { op: 0, path: work.join(filesystem::PROGRAM_FILENAME) },
            Some(format!("{header}\n{}", compute_source(source)).into_bytes()))].into();
        let location = "\n --> compute.slang:2:11";
        assert!(!extent_hint(&format!("error[E39999]: alternate wording{location}"), work, &files).is_empty());
        assert!(extent_hint(&format!("error[E30015]: alternate wording{location}"), work, &files).is_empty());
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn read_only_write_lookup_checks_expanded_calls_and_allows_authored_functions() -> Result<()> {
        let compiler = Compiler::discover();
        let mut header = String::from("struct Tick {uint frame;float time;float dt;uint reserved;};
            [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick; struct Offset {uint4 value;};
            [[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset;\n");
        ComputeBinding { alias: "mass".into(), kind: BufferType::F32, access: ComputeAccess::ReadOnly }
            .declare_read_only_writes(&mut header)?;
        let src = "#define STORE mass_store\nstruct Inputs {};
            void compute(ComputeContext c, Inputs i) { STORE(0, 1.0); }";
        let path = Path::new("expanded.slang");
        let error = compiler.compile_compute(src, path, &header, 1).unwrap_err();
        assert!(format!("{error:#}").contains("hint: mass is bound read-only here"), "{error:#}");
        let unsupported = src.replace("#define STORE mass_store", "#define STORE mass_atomic_min");
        let error = compiler.compile_compute(&unsupported, path, &header, 1).unwrap_err();
        assert!(!format!("{error:#}").contains("bound read-only here"), "{error:#}");
        let valid = format!("void mass_store(uint index, float value) {{}}\n{src}");
        let program = compiler.compile_compute(&valid, path, &header, 1)?;
        assert!(!program.warnings.contains("bound read-only here"), "{}", program.warnings);
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn runtime_count_extent_names_the_fix_and_authored_file() {
        let error = Compiler::discover().compile_compute(
            "struct Inputs {}; void compute(ComputeContext ctx, Inputs inputs) { uint scratch[result_count]; }",
            Path::new("extent.slang"),
            "StructuredBuffer<uint> sizes; property uint result_count { get { return sizes[0]; } }",
            64,
        ).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("extent.slang:1:"), "{message}");
        assert!(message.contains("size a fixed array from a literal or a declared maximum, and bounds-check against the runtime count"), "{message}");
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn runtime_extent_in_an_include_keeps_its_location() -> Result<()> {
        let work = Workspace::new()?;
        let include = work.0.join("extent.slangh");
        fs::write(&include, "#line 40 \"authored grid.slang\"\ntypedef uint Scratch[\n /* ] */ 2 + result_dims.x];")?;
        let error = Compiler::discover().compile_compute(
            "#include \"extent.slangh\"\nstruct Inputs {}; void compute(ComputeContext c, Inputs i) {}",
            &work.0.join("solver.slang"),
            "StructuredBuffer<uint3> shapes; property uint3 result_dims { get { return shapes[0]; } }",
            1,
        ).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("authored grid.slang:41:") && message.contains("hint: size a fixed array"), "{message}");
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn compute_error_names_authored_root() {
        let error = Compiler::discover().compile_compute(
            "struct Inputs {}; void compute(ComputeContext ctx, Inputs inputs) { missing_symbol(); }",
            Path::new("solver.slang"), "", 64,
        ).unwrap_err();
        assert!(format!("{error:#}").contains("solver.slang:1:"));
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn compute_query_filters_follow_arguments_and_reject_unbounded_work() -> Result<()> {
        let compiler=Compiler::discover();
        let header="struct Tick {uint frame;float time;float dt;uint reserved;}; [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick;struct Offset {uint4 value;};[[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset;[[vk::binding(2,0)]] RWStructuredBuffer<Atomic<uint>> result;void result_store(uint i,float v){result[i].store(asuint(v));}uint result_min(uint i,uint v){return result[i].min(v);}";
        for (index,body,expected) in [
            (0,"result_store(ctx.id.x,1.);",vec![]),
            (1,"result_store(ctx.id.x,probe(ctx.id,2u,1u));",vec![QueryFilter {mask:2,object:Some(1),include_hidden:false}]),
            (2,"result_store(ctx.id.x,probe(ctx.id,255u,inputs.target));",vec![QueryFilter {mask:255,object:None,include_hidden:false}]),
            (3,"for(uint k=0u;k<3u;k++) {result_store(ctx.id.x+k,probe(ctx.id,2u,k+1u));}",vec![QueryFilter {mask:2,object:Some(1),include_hidden:false},QueryFilter {mask:2,object:Some(2),include_hidden:false},QueryFilter {mask:2,object:Some(3),include_hidden:false}]),
            (4,"result_min(ctx.id.x,4u);result_store(ctx.id.x,probe(ctx.id,2u,1u));",vec![QueryFilter {mask:2,object:Some(1),include_hidden:false}]),
            (5,"result_store(ctx.id.x,probe(ctx.id,0x1ffu,1u));",vec![QueryFilter {mask:255,object:Some(1),include_hidden:false}]),
            (6,"result_store(ctx.id.x,_vork_trace_collider(float3(ctx.id),float3(0.,-1.,0.),0.,10.,10u).distance);",vec![QueryFilter {mask:255,object:Some(10),include_hidden:true}]),
        ] {
            let source=format!("struct Inputs {{uint target=1u;}};float probe(uint3 id,uint mask,uint object) {{return trace(float3(id),float3(0.,-1.,0.),0.,10.,mask,object).distance;}}void compute(ComputeContext ctx,Inputs inputs) {{{body}}}");
            let program=compiler.compile_compute(&source,Path::new(&format!("compute-query-{index}.slang")),header,64)?;
            assert_eq!(program.queries,expected,"case {index}");
        }
        let source="struct Inputs {bool again=false;};void compute(ComputeContext ctx,Inputs i) {while(i.again){result_store(ctx.id.x,trace(float3(0.),float3(0.,-1.,0.),0.,1.).distance);}}";
        assert!(format!("{:#}",compiler.compile_compute(source,Path::new("compute-query-loop.slang"),header,64).unwrap_err()).contains("provably finite"));
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn compute_reflects_numeric_defaults_and_enum_inputs() -> Result<()> {
        let program = Compiler::discover().compile_compute(
            "enum Mode {Add=7,Multiply=11}; struct Inputs {uint amount=3; Mode mode=Mode::Add;}; void compute(ComputeContext ctx, Inputs inputs) { result_store(ctx.id.x, inputs.mode==Mode::Add ? inputs.amount : 2*inputs.amount); }",
            Path::new("compute-inputs.slang"),
            "struct Tick {uint frame;float time;float dt;uint reserved;}; [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick; struct Offset { uint4 value; }; [[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset; [[vk::binding(2,0)]] RWStructuredBuffer<uint> result; void result_store(uint i,uint v){result[i]=v;}",
            64)?;
        assert_eq!(program.inputs.fields.len(), 2);
        assert_eq!(
            program.inputs.fields[1].enumeration.as_ref().unwrap().cases,
            ["Add", "Multiply"]
        );
        assert!(program.wgsl.contains("vork_material_word"));
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang; compile in code-only phase"]
    fn compute_imports_bundled_library_modules() -> Result<()> {
        // Simulation templates require caller-owned buffers/configuration; covered below.
        for module in library_modules().filter(|module| !module.material && !module.name.starts_with("fluid/") && !module.name.starts_with("sim/soft/") && !module.name.starts_with("sim/smoke/")) {
            let source = format!(
                "import {}; {} void compute(ComputeContext ctx, Inputs inputs) {{ uint3 id=ctx.id; uint frame=ctx.frame; float time=ctx.time; float dt=ctx.dt; }}",
                module.name.replace('/', "."),
                if module.source.contains("struct Inputs") {
                    ""
                } else {
                    "struct Inputs {};"
                }
            );
            let program=Compiler::discover().compile_compute(
            &source,
            Path::new("compute-import.slang"),
            "struct Tick {uint frame;float time;float dt;uint reserved;}; [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick; struct Offset { uint4 value; }; [[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset;",
            64,
        )?;
            ensure!(
                program.dependencies.is_empty(),
                "embedded module workspaces must not enter dependency paths"
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn compute_includes_smoke_templates() -> Result<()> {
        // Smoke is an inclusion template, like fluid and cloth: module imports
        // cannot see the caller's domain constants, typed bindings or callbacks.
        let mut bindings = String::from(
            "struct Tick {uint frame;float time;float dt;uint reserved;};
             [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick;
             struct Offset {uint4 value;};
             [[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset;");
        for (slot, (name, ty)) in [
            ("d", "float"), ("t", "float"), ("fuel", "float"),
            ("d1", "float"), ("t1", "float"), ("fuel1", "float"),
            ("v", "float3"), ("v1", "float3"), ("v2", "float3"),
            ("rhs", "float"), ("pressure", "float"), ("spheres", "float3"),
        ].into_iter().enumerate() {
            bindings += &format!(
                "[[vk::binding({},0)]] RWStructuredBuffer<{ty}> {name}_buffer;
                 {ty} {name}_load(uint i) {{return {name}_buffer[i];}}
                 void {name}_store(uint i,{ty} value) {{{name}_buffer[i]=value;}}",
                slot + 2);
        }
        for module in library_modules().filter(|module| module.name.starts_with("sim/smoke/")) {
            let (preamble, entry) = match module.name {
                "sim/smoke/grid" => ("", "d_store(ctx.id.x, smoke_position(float3(smoke_cell(ctx.id.x))).x);"),
                "sim/smoke/noise" => ("", "v1_store(ctx.id.x, smoke_curl_noise3(float3(float(ctx.id.x), inputs.strength, 0.)));"),
                "sim/smoke/velocity" => ("", "v1_store(ctx.id.x, smoke_velocity(float3(smoke_cell(ctx.id.x))));"),
                "sim/smoke/advect" => ("", "smoke_advect(ctx);"),
                "sim/smoke/sources" => ("", "smoke_sources(ctx, inputs);"),
                "sim/smoke/sphere" => (
                    "#define SMOKE_SURFACE_REGION 1\n",
                    "d_store(ctx.id.x, sphere_value(d_load(ctx.id.x), float3(0.), 0u, 0u, ctx.dt, inputs.sphere_count, inputs.cell.x));",
                ),
                "sim/smoke/surface_inflow" => (
                    "#include \"sim/smoke/grid.slang\"\n",
                    "v2_store(ctx.id.x, float3(smoke_inlet_velocity(v1_load(ctx.id.x).x, 0, smoke_cell(ctx.id.x), smoke_position(float3(smoke_cell(ctx.id.x))), ctx.dt, inputs), 0., 0.));",
                ),
                "sim/smoke/forces" => ("", "smoke_forces(ctx, inputs);"),
                "sim/smoke/divergence" => ("", "smoke_divergence(ctx);"),
                "sim/smoke/pressure" => ("", "smoke_pressure(ctx, inputs.colour, 1.5);"),
                "sim/smoke/project" => ("", "smoke_project(ctx);"),
                other => panic!("add a configured smoke entry for {other}"),
            };
            let source = format!(r#"
                static const int3 SMOKE_DIMS=int3(8,10,12);
                static const float3 SMOKE_CELL=float3(.15,.2,.25), SMOKE_ORIGIN=float3(-1.,2.,-3.);
                struct Inputs {{float3 cell=float3(.15,.2,.25); uint sphere_count=1u; int colour=0; float strength=1.;}};
                float3 smoke_source(float3 p,float time,float dt,float3 value,Inputs inputs) {{
                    return value + dt * inputs.strength * float3(p.x,time,0.);
                }}
                float3 smoke_force(float3 p,float time,float3 value,Inputs inputs) {{
                    return float3(0.,value.y * inputs.strength,0.);
                }}
                {preamble}#include "{}.slang"
                void compute(ComputeContext ctx,Inputs inputs) {{{entry}}}
            "#, module.name);
            let program = Compiler::discover().compile_compute(
                &source, Path::new("smoke-include.slang"), &bindings, 64)
                .with_context(|| format!("include {}", module.name))?;
            ensure!(program.dependencies.is_empty(),
                "bundled smoke includes must not depend on checkout paths");
            assert_eq!(program.inputs.fields.len(), 4);
            assert!(program.wgsl.contains("storage"), "the entry must retain real buffer work");
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn compute_compiles_soft_self_contact_programs() -> Result<()> {
        let mut bindings = String::from("struct Tick {uint frame;float time;float dt;uint reserved;}; [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick; struct Offset {uint4 value;}; [[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset;");
        bindings += "
            float3 geometry_POSITION_load(Geometry g,uint i){return float3(0);}
            float3 geometry_relative_translation(Geometry g,float3 origin,float3 residual){return float3(0);}
            float3 geometry_direction_to_world(Geometry g,float3 direction){return direction;}
        ";
        for (alias, ty) in [
            ("p", "float3"), ("old", "float3"), ("snapshot", "float3"), ("rest_position", "float3"),
            ("self_lo", "float3"), ("self_hi", "float3"), ("self_cone", "float4"), ("self_bounds", "float4"),
            ("self_rest_lo", "float3"), ("self_rest_hi", "float3"), ("self_rest_detour", "float"),
            ("self_feature_mask", "uint"), ("self_vertex_lca", "uint"), ("mass", "float"),
            ("triangles", "uint"), ("incident_offsets", "uint"), ("incidents", "uint"),
            ("neighbour_offsets", "uint"), ("neighbours", "uint"), ("self_order", "uint"),
            ("collider_triangles", "uint4"), ("collider_current", "float3"), ("collider_previous", "float3"),
            ("body_a", "float3"), ("body_b", "float3"), ("body_c", "float3"),
            ("body_old_a", "float3"), ("body_old_b", "float3"), ("body_old_c", "float3"),
            ("body_lo", "float3"), ("body_hi", "float3"),
            ("contact_count", "uint"), ("contact_coupled", "uint"), ("contact_start", "uint"), ("contact_kind", "uint"),
            ("contact_key", "uint4"), ("contact_ids", "uint4"),
            ("contact_weights", "float4"), ("contact_plane", "float4"),
            ("contact_lambda", "float"), ("contact_tangent_lambda", "float3"), ("contact_motion", "float3"),
            ("velocity", "float3"), ("split_shift", "float3"), ("uv", "float2"),
            ("visual_position", "float3"), ("visual_normal", "float3"), ("visual_tangent", "float4"),
            ("step_fraction", "float"), ("iteration", "uint"),
            ("hinges", "uint"), ("bend_rest", "float"), ("bend_compliance", "float"),
            ("bend_lambda", "float"), ("bend_order", "uint"),
        ] {
            bindings += &format!("property uint {alias}_count {{get {{return 16u;}}}} {ty} {alias}_load(uint i){{return {ty}(0);}} void {alias}_store(uint i,{ty} value){{}}");
        }
        for name in [
            "sim/soft_predict", "sim/soft_predict_pinned", "sim/soft_publish_surface", "sim/soft_bend",
            "sim/soft_self_refit", "sim/soft_self_count", "sim/soft_self_generate", "sim/soft_self_solve",
            "sim/soft_body_refit", "sim/soft_body_count", "sim/soft_body_generate",
            "sim/soft_surface_count", "sim/soft_surface_generate", "sim/soft_surface_solve", "sim/soft_apply_contacts",
        ] {
            let source = vork_scene::libraries::compute_program(name)
                .with_context(|| format!("resolve {name}"))?;
            let result = Compiler::discover()
                .compile_compute(source, Path::new("soft-self.slang"), &bindings, 64)
                .with_context(|| format!("compile {name}"))?;
            ensure!(result.dependencies.is_empty(), "{name}: bundled program must not depend on checkout paths");
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn compute_compiles_shared_rigid_programs() -> Result<()> {
        let recipe: serde_json::Value = serde_json::from_str(vork_scene::libraries::RIGID_RECIPE)?;
        let buffers = recipe["buffers"].as_object().context("rigid recipe buffers")?;
        let materials = recipe["materials"].as_object().context("rigid recipe materials")?;
        let slang_ty = |kind: &str| match kind {
            "f32" => "float",
            "u32" => "uint",
            "vec2" => "float2",
            "vec3" => "float3",
            "vec4" => "float4",
            "uvec2" => "uint2",
            "uvec3" => "uint3",
            "uvec4" => "uint4",
            other => panic!("unexpected rigid buffer type {other}"),
        };
        let push_binding = |out: &mut String, alias: &str, ty: &str| {
            *out += &format!(
                "property uint {alias}_count {{get {{return 16u;}}}} \
                 {ty} {alias}_load(uint i){{return {ty}(0);}} \
                 void {alias}_store(uint i,{ty} value){{}}"
            );
            if ty == "uint" {
                *out += &format!(
                    "uint {alias}_atomic_add(uint i,uint v){{return 0u;}} \
                     uint {alias}_atomic_min(uint i,uint v){{return 0xffffffffu;}} \
                     uint {alias}_atomic_max(uint i,uint v){{return 0u;}} \
                     uint {alias}_atomic_exchange(uint i,uint v){{return 0u;}} \
                     uint {alias}_atomic_compare_exchange(uint i,uint e,uint d){{return e;}}"
                );
            }
        };
        let extra_compound: &[(&str, &str)] = &[
            ("shape_a", "uint"), ("shape_b", "uint"),
            ("cached_shape_a", "uint"), ("cached_shape_b", "uint"),
            ("child_start", "uint"), ("child_count", "uint"),
            ("part_offset", "float3"), ("part_rotation", "float4"),
            ("local_min", "float3"), ("local_max", "float3"),
        ];
        let extra_joints: &[(&str, &str)] = &[
            ("joint_offsets", "uint"), ("joint_edges", "uint"),
            ("joint_endpoint", "uint"), ("joint_broken", "uint"), ("joint_flags", "uint"),
        ];
        for (stage, variants) in [
            ("convex_axes", &["", "_world", "_compound", "_world_compound"][..]),
            ("convex_axes_sat", &["", "_world", "_compound", "_world_compound"][..]),
            ("advance_limit", &["", "_world", "_compound", "_world_compound"][..]),
            ("analytic_contact", &["", "_world", "_compound", "_world_compound"][..]),
            ("sphere_contact", &["", "_world", "_compound", "_world_compound"][..]),
            ("face_contact", &["", "_world", "_compound", "_world_compound"][..]),
            ("edge_contact", &["", "_world", "_compound", "_world_compound"][..]),
            ("sort_bounds", &[""][..]),
            ("build_bounds", &[""][..]),
            ("query_pairs", &["", "_joints", "_compound", "_joints_compound"][..]),
        ] {
            let inputs = materials[stage]["inputs"].as_object().context(stage)?;
            for &suffix in variants {
                let mut bindings = String::from(
                    "struct Tick {uint frame;float time;float dt;uint reserved;}; \
                     [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick; \
                     struct Offset {uint4 value;}; \
                     [[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset;",
                );
                let mut bound = std::collections::BTreeSet::new();
                for (alias, value) in inputs {
                    let Some(buffer) = value.get("buffer").and_then(serde_json::Value::as_str) else { continue };
                    let ty = slang_ty(buffers[buffer]["type"].as_str().with_context(|| buffer.to_owned())?);
                    push_binding(&mut bindings, alias, ty);
                    bound.insert(alias.as_str());
                }
                if suffix.contains("compound") {
                    for &(alias, ty) in extra_compound {
                        if bound.insert(alias) { push_binding(&mut bindings, alias, ty); }
                    }
                    // query_pairs _compound also reads local_left/motion_range/velocity.
                    for &(alias, ty) in &[("local_left", "float"), ("motion_range", "uint2"), ("velocity", "float3")] {
                        if bound.insert(alias) { push_binding(&mut bindings, alias, ty); }
                    }
                }
                if suffix.contains("joints") {
                    for &(alias, ty) in extra_joints {
                        if bound.insert(alias) { push_binding(&mut bindings, alias, ty); }
                    }
                }
                let name = format!("sim/rigid_{stage}{suffix}");
                let source = vork_scene::libraries::compute_program(&name)
                    .with_context(|| format!("resolve {name}"))?;
                let result = Compiler::discover()
                    .compile_compute(source, Path::new("rigid-shared.slang"), &bindings, 64)
                    .with_context(|| format!("compile {name}"))?;
                ensure!(result.dependencies.is_empty(), "{name}: bundled program must not depend on checkout paths");
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    #[cfg(vork_private_tests)]
    fn compute_includes_fluid_templates() -> Result<()> {
        let json = include_str!("../../../examples/water/scene.json"); // export-example-private: only compiled with VORK_PRIVATE_TESTS=1
        let scene: serde_json::Value = serde_json::from_str(json)?;
        let programs: Vec<_> = scene["programs"].as_object().unwrap().iter()
            .filter(|(_, program)| program["schedule"] == "simulation")
            .map(|(name, _)| name.as_str()).collect();
        check_fluid_templates(json, &programs)
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    #[cfg(vork_private_tests)]
    fn fluid_pass_outside_the_module_table_does_not_compile() -> Result<()> {
        let scene: serde_json::Value = serde_json::from_str(include_str!("../../../examples/water/scene.json"))?; // export-example-private: only compiled with VORK_PRIVATE_TESTS=1
        let source = scene["programs"]["bin_clear"]["source"].as_str().unwrap();
        ensure!(source.contains("#define FLUID_PASS fluid_bin_clear\n"), "builder form changed");
        let source = source.replace("#define FLUID_PASS fluid_bin_clear\n", "void fluid_unlisted(ComputeContext ctx) {}\n#define FLUID_PASS fluid_unlisted\n");
        let error = Compiler::discover().compile_compute(&source, Path::new("fluid-unlisted.slang"), &fluid_bindings(&scene), 64).unwrap_err();
        let message = format!("{error:#}");
        ensure!(message.contains("fluid_unlisted") && message.contains("FluidPass"), "{message}");
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn compute_includes_fluid_without_status() -> Result<()> {
        // Original water with whitewater, impact without whitewater, and a
        // drop with a published film cover the old authored binding patterns.
        for scene in [
            include_str!("../../vork-render/tests/fixtures/water-0.4.0/scene.json"),
            include_str!("../../vork-render/tests/fixtures/water-0.4.0/impact.json"),
            include_str!("../../vork-render/tests/fixtures/water-0.4.0/drop-film.json"),
        ] {
            check_fluid_templates(scene, &["init","marker_publish","fit","film_publish"])?;
        }
        check_fluid_templates(include_str!("../../vork-render/tests/fixtures/water-0.4.0/scene.json"), &["white_step"])
    }
    #[test]
    #[cfg(vork_private_tests)]
    #[ignore = "requires pinned Slang"]
    fn compute_includes_greenlight_fluid_programs() -> Result<()> {
        // Fit and film use bundled modules. The Greenlight scenes also contain
        // standalone solver programs with their own stage input.
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/greenlight/scene");
        for name in ["sim-drop-tiny.json", "sim-drop-shift.json"] {
            let scene: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(directory.join(name))?)?;
            let bindings = fluid_bindings(&scene);
            let files: std::collections::BTreeSet<_> = scene["programs"].as_object().unwrap().values()
                .filter(|program| program["schedule"] == "simulation")
                .map(|program| program["file"].as_str().unwrap().to_owned()).collect();
            for file in files {
                let origin = directory.join(&file);
                let result = Compiler::discover().compile_compute(&std::fs::read_to_string(&origin)?, &origin, &bindings, 64)
                    .with_context(|| format!("{name}: {file}"))?;
                ensure!(result.dependencies.is_empty(), "{name}: {file} must include bundled fluid modules only");
            }
        }
        Ok(())
    }
    /// A frozen builder wrapper and its binding shapes, with source rewritten by
    /// `edit`. The fixture states the wrappers' shared preamble (constants,
    /// geometry, empty Inputs) once, as lines, and each wrapper's pass ending.
    fn water_program(name: &str, edit: impl FnOnce(&str) -> String) -> Result<(String, String)> {
        let scene: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/fluid-wrappers.json"))?;
        let mut source = String::new();
        for line in scene["preamble"].as_array().context("fixture preamble")? {
            source += line.as_str().context("fixture preamble line")?;
            source.push('\n');
        }
        source += scene["programs"][name].as_str().with_context(|| format!("fixture program {name}"))?;
        ensure!(source.contains(&format!("#define FLUID_PASS fluid_{name}\n")), "builder form changed");
        Ok((edit(&source), fluid_bindings(&scene)))
    }
    #[test]
    #[ignore = "requires pinned Slang"]
    fn fluid_entry_requires_a_named_pass() -> Result<()> {
        for name in ["bin_clear", "fit", "film_publish"] {
            let (source, bindings) = water_program(name, |source| source.replace(&format!("#define FLUID_PASS fluid_{name}\n"), ""))?;
            let error = Compiler::discover().compile_compute(&source, Path::new("missing-pass.slang"), &bindings, 64).unwrap_err();
            ensure!(format!("{error:#}").contains("define FLUID_PASS"), "{error:#}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn duplicate_compute_reports_slang_redefinition() -> Result<()> {
        let (source, bindings) = water_program("fit", |source| source.to_owned() + "void compute(ComputeContext ctx, Inputs inputs) { fluid_fit(ctx); }\n")?;
        let origin = Path::new("duplicate.slang");
        let compiler = Compiler::discover();
        let abi = Abi::openpbr(0);
        let identity = compiler.prepare_bound_program(&abi, &source, origin, &bindings).err().context("duplicate compute accepted by identity")?;
        let probe = compiler.compile_compute(&source, origin, &bindings, 64).unwrap_err();
        for error in [identity, probe] {
            let message = format!("{error:#}");
            ensure!(message.contains("error[E30201]") && message.contains("compute"), "{message}");
        }
        Ok(())
    }

    /// Compile each named fluid wrapper and verify its empty input layout.
    fn check_fluid_templates(json:&str, programs:&[&str]) -> Result<()> {
        let scene:serde_json::Value=serde_json::from_str(json)?;
        let bindings=fluid_bindings(&scene);
        for &name in programs {
            let source=scene["programs"][name]["source"].as_str().unwrap();
            let result=Compiler::discover().compile_compute(source,Path::new("fluid-include.slang"),&bindings,64)?;
            ensure!(result.dependencies.is_empty(),"bundled fluid includes must not depend on checkout paths");
            ensure!(result.inputs.fields.is_empty(), "fluid program {name} has unexpected inputs {:?}", result.inputs.fields);
        }
        Ok(())
    }
    fn fluid_bindings(scene:&serde_json::Value) -> String {
        let mut bindings=String::from("struct Tick {uint frame;float time;float dt;uint reserved;}; [[vk::binding(0,0)]] ConstantBuffer<Tick> vork_tick; struct Offset {uint4 value;}; [[vk::binding(1,0)]] ConstantBuffer<Offset> vork_offset;");
        for (name,b) in scene["buffers"].as_object().unwrap() {
            bindings += &format!("\n#define VORK_BOUND_{name} 1\n");
            let ty=match b["type"].as_str().unwrap() {"f32"=>"float","u32"=>"uint","vec3"=>"float3","vec4"=>"float4",_=>unreachable!()};
            let dims=b["dims"].as_array().map(|d|d.iter().map(|v|v.as_u64().unwrap()).collect::<Vec<_>>()).unwrap_or_else(||vec![b["data"].as_array().unwrap().len() as u64,1,1]);
            bindings+=&format!("static const uint {name}_count={}u; static const uint3 {name}_dims=uint3({},{},{}); {ty} {name}_load(uint i) {{return {ty}(0);}} void {name}_store(uint i,{ty} v) {{}}",dims.iter().product::<u64>(),dims[0],dims[1],dims[2]);
            if ty=="uint" {bindings+=&format!("uint {name}_atomic_min(uint i,uint v) {{return 0xffffffffu;}} uint {name}_atomic_compare_exchange(uint i,uint expected,uint desired) {{return expected;}}");}
        }
        bindings
    }

}

/// Entry resource use, including opaque query arguments, for installed compute views.
pub fn compute_used_bindings(source:&str)->Result<std::collections::BTreeSet<u32>> {
    let source=format!("{source}\n{}",crate::trace::validation_stubs());
    let module=naga::front::wgsl::parse_str(&source).map_err(|error|anyhow::anyhow!(error.emit_to_string(&source)))?;
    let info=naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32 | naga::valid::Capabilities::SHADER_FLOAT32_ATOMIC).validate(&module).map_err(|error|anyhow::anyhow!("{error:?}"))?;
    let entry=module.entry_points.iter().position(|entry|entry.name=="vork_entry").context("compute input reflection requires vork_entry")?;
    Ok(module.global_variables.iter().filter_map(|(handle,global)|global.binding.filter(|binding|binding.group==0 && !info.get_entry_point(entry)[handle].is_empty()).map(|binding|binding.binding)).collect())
}
