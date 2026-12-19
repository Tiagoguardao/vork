//! The callable bank is input until the selected surface finishes evaluating.
//! Returning the closure reuses the same storage, including the AOV tail.
use super::*;

/// The unit's output record contains only its reflected AOV handles.
fn native_callable(program: &Program) -> Result<Native> {
    let abi = vork_slang::Abi::openpbr(program.inputs.aov_count());
    native(&abi, std::slice::from_ref(program), program.capabilities.physical_hair, false)
}

fn pack_direct_emission_context(abi: &Abi) -> String {
    abi.pack_context_slang(|name, _| {
        let value = match name {
            "POSITION" => "world",
            "NORMAL" => "geometric",
            "incoming" => "-q.ray.xyz",
            "time" => "frame.scene.x",
            "wavelength" => "vork_path_wavelength",
            "object_id" => "uint(objects[q.hit.z].opacity.y)",
            "object_index" => "q.hit.z",
            "instance_index" => "objects[q.hit.z].padding.y",
            "front_facing" => "entering",
            "sample_spread" => "sample_spread",
            "rest_position" => "rest",
            _ => return None,
        };
        Some(value.to_owned())
    })
}

pub(super) fn closure_field_expr(abi: &Abi, name: &str) -> Result<String> {
    let mut offset = 0usize;
    for f in &abi.closure {
        let count = f.array.unwrap_or(1) as usize;
        let width = match f.ty {
            vork_slang::Type::Vector(n) => n as usize,
            _ => 1,
        };
        if f.name == name {
            return Ok(match f.ty {
                vork_slang::Type::Vector(3) => format!(
                    "float3(r[{}][{}],r[{}][{}],r[{}][{}])",
                    offset / 4, offset % 4,
                    (offset + 1) / 4, (offset + 1) % 4,
                    (offset + 2) / 4, (offset + 2) % 4,
                ),
                vork_slang::Type::Float => format!("r[{}][{}]", offset / 4, offset % 4),
                other => anyhow::bail!("unsupported direct emission closure field {name}: {other:?}"),
            });
        }
        offset += count * width;
    }
    anyhow::bail!("missing closure field {name}")
}

/// Assemble direct and SBT declarations from the same evaluator source.
pub(crate) struct DirectDispatch {
    imports: String,
    cases: String,
    payload: &'static str,
}

impl DirectDispatch {
    pub(crate) fn new(module: &str, payload: &'static str) -> Self {
        Self { imports: format!("import {module};\n"), cases: String::new(), payload }
    }

    pub(crate) fn add(&mut self, shell: &mut Native, unit: &Native, slot: usize,
        source: impl FnOnce(&str) -> String) -> Result<()> {
        for (name, source) in &unit.modules {
            if !shell.modules.iter().any(|(id, _)| id == name) {
                shell.modules.push((name.clone(), source.clone()));
            }
        }
        shell.include.extend(unit.include.iter().cloned());
        shell.inputs.extend(unit.inputs.iter().cloned());
        shell.identities.extend(unit.identities.clone());
        let name = format!("direct_path_slot_{slot}");
        let body = source(&format!("public void {name}"));
        let body = crate::forward_variant::variant_module(0, false, false, true, None, &body);
        shell.modules.push((name.clone(), body));
        writeln!(self.imports, "import {name};")?;
        writeln!(self.cases, "case {slot}: {name}(data); break;")?;
        Ok(())
    }

    pub(crate) fn finish(self, shell: &mut Native) -> Result<()> {
        let Self { mut imports, cases, payload } = self;
        ensure!(!cases.is_empty(), "stage has no {payload} callable");
        writeln!(imports, "public void direct_path_call(uint slot, inout {payload} data) {{switch(slot) {{{cases} default: CallShader(slot,data);}}}}")?;
        shell.modules.push(("direct_dispatch".into(), imports));
        Ok(())
    }
}

/// Shared hit-reconstruction imports for `VORK_MESH_SURFACE_CALLS` surface and lit units.
const CALLABLE_HIT_IMPORTS: &str = r#"#ifndef VORK_NO_IMPLICIT
import implicit_scene;
#endif
#ifndef VORK_NO_PROCEDURAL_HITS
import gaussian_geometry;
#endif
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
import surface;
import stream;"#;

/// Pack the shared `VORK_MESH_SURFACE_CALLS` bank slots (`bank[0..=8]`) at both
/// `apply` and `apply_lit`, leaving the caller-specific normal (`s.closure.geometry_normal`
/// or `s.normal`) and request/lighting tail at the caller.
fn pack_mesh_call_bank(normal: &str) -> String {
    format!(
        r#"        data.bank[0]=asfloat(uint4(k.triangle_id,v.object,asuint(vork_path_wavelength)));
        data.bank[1]=k.bary_pixel;
        data.bank[2]=float4(-k.incoming,material_texture_scale);
        [ForceUnroll] for(uint i=0;i<3;i++) data.bank[3+i]=float4(k.normal_matrix[i],v.rest[i]);
        data.bank[6]=float4({normal},0.);
        data.bank[7]=float4(k.material_filter,0.);
        data.bank[8]=float4(v.world,float(s.front_facing));"#
    )
}

/// Unpack the direct-bank `VORK_MESH_SURFACE_CALLS` payload (`bank[0..=8]`) when
/// a surface or lit unit needs no hit reconstruction.
fn callable_direct_bank_context(direct_pack: &str) -> String {
    format!(
        r#"    let id=asuint(data.bank[0]);
    material_texture_scale=data.bank[2].w;
    vork_path_wavelength=asfloat(id.w);
    {direct_pack}"#
    )
}

/// Unpack the `VORK_MESH_SURFACE_CALLS` bank payload (`bank[0..=8]`), reconstruct
/// the field or triangle/curve/gaussian hit, and populate `v`, `k`, `s` (minus the
/// caller-specific normal slot `data.bank[6].xyz`) and `true_normal`.
fn callable_hit_context(gradient: bool) -> String {
    format!(
        r#"    let id=asuint(data.bank[0]);
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let inverse=float3x4(data.bank[3],data.bank[4],data.bank[5]);
    HitSurface point;
#ifndef VORK_NO_IMPLICIT
    if (id.x==~0u) {{
        FieldHit field={{}};
        field.local=data.bank[3].xyz;
        field.normal=data.bank[4].xyz;
        field.shading_normal=data.bank[5].xyz;
        point=field_point(id.z,field,data.bank[2].xyz,data.bank[1].zw,{gradient});
    }} else
#endif
    {{
    HitTriangle triangle;
    var bary=data.bank[1].xy;
#ifdef VORK_NATIVE_CURVES
    if((id.x&0x40000000u)!=0u && (id.x&0x80000000u)==0u) {{
        let instance=id.x&0x3fffffffu;
        let model=object_model(id.z);
        let local=mul((float3x3)inverse,data.bank[8].xyz-model[3].xyz);
        triangle=curve_surface_plane<RayGeometry>(geom,instance,id.z,id.y,data.bank[1].x,
            local,data.bank[2].xyz,inverse,bary);
    }} else
#endif
#ifndef VORK_NO_PROCEDURAL_HITS
    if((id.x&0x80000000u)!=0u)
        triangle=gaussian_local_triangle<RayGeometry>(geom,id.x&0x7fffffffu,id.y,id.z,inverse,mul((float3x3)inverse,data.bank[8].xyz-object_model(id.z)[3].xyz));
    else
#endif
    triangle=hit_triangle<RayGeometry>(geom,id.x,id.y,id.z,inverse);
    point=triangle_point<false>(triangle,id.y,bary,data.bank[2].xyz,data.bank[1].zw,{gradient});
    }}
    // These values are already present at the caller for every geometry type.
    // A unit using only these inputs needs no second hit reconstruction.
    var v=point.v;
    v.world=data.bank[8].xyz;
    v.rest=float3(data.bank[3].w,data.bank[4].w,data.bank[5].w);
    v.object=id.z;
    var k=point.k;
    k.incoming=-data.bank[2].xyz;
    k.material_filter=data.bank[7].xyz;
    material_texture_scale=data.bank[2].w;
    vork_path_wavelength=asfloat(id.w);
    surface_material_context(v,k);
    Surface s={{}};
    s.front_facing=data.bank[8].w!=0.;
    s.geometric=surface_geometric(v,s.front_facing);
    let true_normal=coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);"#
    )
}

pub(crate) const CALLABLE_ENTRY: &str = r#"[shader("callable")] void path_material"#;

/// Shared leaf module for `path_surface_transfer` (binding 30), the active
/// authored slot index/stride, and the OpenPBR default closure row table so
/// both `scene_programs` and `path_raygen` share one source of truth.
pub(crate) fn surface_transfer_module() -> String {
    let defaults = vork_slang::openpbr_default_vec4s();
    let k = defaults.len();
    assert!(k <= 16, "sparse surface transfer mask expects <= 16 closure vec4 rows");
    let mut rows = String::new();
    for (i, [a, b, c, d]) in defaults.iter().enumerate() {
        if i > 0 { rows.push_str(",\n"); }
        write!(rows, "    uint4({a:#010x}u, {b:#010x}u, {c:#010x}u, {d:#010x}u)").unwrap();
    }
    format!(r#"[[vk::binding(30,0)]] RWStructuredBuffer<uint4> path_surface_transfer : register(u20);
static uint path_authored_surface_index = 0u;
static uint path_authored_surface_stride = 0u;
static const uint4 PATH_CLOSURE_DEFAULT_U4[{k}] = {{
{rows}
}};
"#)
}

/// Packed transfer helpers for `path_surface_transfer` (binding 30):
/// authored surface results use SoA `(K + 2) * stride`, and reflecting lit
/// closures reuse the same binding with disjoint lifetime (`slot * K`).
pub(crate) fn closure_transfer_helpers() -> String {
    let abi = abi();
    let k = abi.closure_vec4s();
    let position_limit = vork_slang::registry::SURFACE_PROOF_POSITION_LIMIT;
    let pack = abi.pack_closure_slang("c");
    let unpack = abi.unpack_closure_slang("c", "object");
    let canonicalize = vork_slang::openpbr_canonicalize_dead_lobes_slang("r");
    format!(r#"static const uint PATH_CLOSURE_VEC4S = {k}u;
static const uint PATH_SURFACE_TRANSFER_STRIDE = {stride}u;
static const float PATH_SURFACE_PROOF_POSITION_LIMIT = {position_limit:e}f;
void canonicalize_dead_closure_lobes(inout float4 r[{k}]) {{
{canonicalize}}}
void store_lit_closure(uint slot, Closure c) {{
    float4 r[{k}] = {{}};
{pack}
    uint base = slot * {k}u;
    [ForceUnroll] for (uint i = 0u; i < {k}u; ++i) path_surface_transfer[base + i] = asuint(r[i]);
}}
Closure load_lit_closure(uint slot, uint object, float3 normal, float3 tangent) {{
    float4 r[{k}];
    uint base = slot * {k}u;
    [ForceUnroll] for (uint i = 0u; i < {k}u; ++i) r[i] = asfloat(path_surface_transfer[base + i]);
    var c = closure_defaults(normal, tangent);
{unpack}
    return c;
}}
"#, stride = k + 2)
}

/// Empty `IProgram` shell for pure built-in `SURFACE_STAGE` (`shade_opaque<NoPrograms>`),
/// keeping built-in scenes free of closure transfer unpack code and register pressure.
pub(crate) fn empty_surface_shell() -> Result<Native> {
    let abi = abi();
    let mut shell = native(&abi, &[], false, false)?;
    shell.modules.push(("surface_transfer".into(), surface_transfer_module()));
    shell.code = r#"import stream;
import surface;
struct Programs : IProgram {
    static const bool surface = false;
    static const bool coverage = false;
    static bool mesh_request(uint program,uint instance,uint primitive,uint object,float3 location,float3 direction,float2 pixel,float3x3 inverse,bool emission,out float4 result) {result=float4(0.);return false;}
    static const bool lobes = false;
    static const bool lit = false;
    static const bool lit_reflects = false;
    static Surface apply(Varying v, Surface s, Coordinates k, Lobe lobe) {return s;}
    static bool gradient_material(uint object) {return false;}
    static bool lit_material(Varying v) {return false;}
    static Surface apply_lit(Varying v, Surface s, Coordinates k, SurfaceLighting lighting) {return s;}
};
"#.into();
    Ok(shell)
}

/// Fixed `IProgram` shell for `SURFACE_STAGE` (`shade_opaque`): consumes
/// pre-evaluated authored closures from `path_surface_transfer` with zero
/// callable invocation (`CallShader` / `vork_metal_call`).
pub(crate) fn prepared_surface_shell() -> Result<Native> {
    let abi = abi();
    let k = abi.closure_vec4s();
    let position_limit = vork_slang::registry::SURFACE_PROOF_POSITION_LIMIT;
    let mut shell = native(&abi, &[], false, false)?;
    shell.modules.push(("surface_transfer".into(), surface_transfer_module()));
    let unpack = abi.unpack_closure_slang("o.closure", "v.object") + CLAMPS;
    shell.code = format!(r#"import vork_constants;
import material;
import frame;
import stream;
import closure;
import surface;
import surface_transfer;
struct Programs : IProgram {{
    static const bool surface = true;
    static const bool coverage = false;
    static bool mesh_request(uint program,uint instance,uint primitive,uint object,float3 location,float3 direction,float2 pixel,float3x3 normal_matrix,bool emission,out float4 result) {{
        result=float4(0.);
        if(!emission || program==0u) return false;
        let stored=asfloat(path_surface_transfer[(1u+{k}u)*path_authored_surface_stride+path_authored_surface_index]);
        if(stored.w==0.) return false;
        result=stored;
        return true;
    }}
    static const bool lobes = true;
    static const bool lit = false;
    static const bool lit_reflects = false;
    // Surface stage never invokes authored programs; differentials were already evaluated in AUTHORED_SURFACE_STAGE.
    static bool gradient_material(uint object) {{ return false; }}
    static bool lit_material(Varying v) {{
        let record=material_records[material_record(v.object)];
        return (record.tag.z&REG_FLAG_LIT_HOOK)!=0u;
    }}
    static Surface apply_lit(Varying v, Surface s, Coordinates k, SurfaceLighting lighting) {{ return s; }}
    static Surface apply(Varying v, Surface s, Coordinates k, Lobe lobe) {{
        let record = material_records[material_record(v.object)];
        if (record.tag.x == 0u) return s;
        var o=s;
        float4 r[{k}];
        uint4 req=uint4(0u);
        bool from_transfer=false;
        if ((record.tag.z & REG_FLAG_CONSTANT_SURFACE) != 0u && all(abs(v.world)<={position_limit:e}f)) {{
            let optical=(record.tag.z & REG_FLAG_CONSTANT_BOUNDARY) != 0u ? OPTICAL_WORDS : 0u;
            let base=record.tag.w-2u-optical-4u*{k}u;
            [ForceUnroll] for(uint i=0u;i<{k}u;++i) {{
                let w=base+4u*i;
                r[i]=asfloat(uint4(material_words[w],material_words[w+1u],material_words[w+2u],material_words[w+3u]));
            }}
        }} else {{
            from_transfer=true;
            uint idx=path_authored_surface_index;
            uint stride=path_authored_surface_stride;
            req=path_surface_transfer[idx];
#ifndef VORK_BASE_SURFACE
            if (req.x == 3u) {{
                o.hair0=asfloat(path_surface_transfer[stride+idx]);
                o.hair1=asfloat(path_surface_transfer[2u*stride+idx]);
                let hair2=asfloat(path_surface_transfer[3u*stride+idx]);
                o.is_hair=hair2.w!=0.; o.strand=v.TANGENT.xyz;
                o.closure.specular_weight=0.; o.closure.coat_weight=0.; o.closure.fuzz_weight=0.;
                o.closure.base_color=hair2.xyz; o.closure.base_weight=select(o.is_hair,0.,1.);
                o.closure.base_metalness=0.; o.closure.transmission_weight=0.;
                return o;
            }}
#endif
            uint kind=req.x & 3u;
            uint mask=kind==1u ? req.y : (kind==2u ? (req.z>>16u) : 0xffffffffu);
            [ForceUnroll] for(uint i=0u;i<{k}u;++i) {{
                r[i]=(mask&(1u<<i))!=0u
                    ? asfloat(path_surface_transfer[(1u+i)*stride+idx])
                    : asfloat(PATH_CLOSURE_DEFAULT_U4[i]);
            }}
        }}
        o.closure=closure_defaults(s.closure.geometry_normal,v.TANGENT.xyz);
        {unpack}
#ifdef VORK_NO_FILM
        o.closure.thin_film_weight=0.;
#endif
#ifdef VORK_BASE_SURFACE
        o.closure.coat_weight=0.; o.closure.fuzz_weight=0.; o.closure.transmission_weight=0.; o.closure.subsurface_weight=0.;
#endif
        if (from_transfer && ((req.x & 3u)==2u || (req.x & 3u)==0u)) {{
            o.picked_leaf=asint(req.x)>>2;
            o.weight=asfloat(req.y);o.lobes=(req.x & 3u)==2u ? (req.z & 0xffffu) : req.z;o.picked_weight=asfloat(req.w);
        }}
        return o;
    }}
}};
"#);
    Ok(shell)
}

impl Programs {
    fn callable_variants(&self) -> (Vec<usize>, Vec<usize>) {
        let coverage = self.compiled.iter().any(|p| p.capabilities.opacity);
        let coverage_units = self.compiled.iter().enumerate()
            .filter_map(|(i, p)| (crate::proofs::Group::Coverage.disabled() || (coverage && (p.capabilities.opacity || p.capabilities.hair))).then_some(i))
            .collect();
        // One callable serves every installed instance of this program. Tracked
        // inputs are unknown in the proof; an edit changing these facts reinstalls.
        let mut emits = vec![crate::proofs::Group::Constant.disabled(); self.compiled.len()];
        for (instance, &index) in &self.instances {
            let facts = self.bound.get(instance).map_or(&self.compiled[index].capabilities, |bound| &bound.facts.transport.capabilities);
            emits[index] |= facts.emission;
        }
        let emission_units = emits.into_iter().enumerate()
            .filter_map(|(i, emits)| emits.then_some(i)).collect();
        (coverage_units, emission_units)
    }

    fn lit_units(&self) -> impl Iterator<Item = usize> + '_ {
        self.compiled.iter().enumerate()
            .filter_map(|(index, program)| program.capabilities.lit.then_some(index))
    }

    pub(crate) fn has_surface_programs(&self) -> bool { !self.compiled.is_empty() }

    pub(crate) fn callable_count(&self) -> u32 {
        let (coverage, emission) = self.callable_variants();
        (self.compiled.len() + coverage.len() + emission.len() + self.lit_units().count()) as u32
    }

    /// Coverage, emission and lit callable indices preceding the reflected input block.
    pub(crate) fn callable_slots(&self) -> Vec<[u32; 3]> {
        let mut slots = vec![[u32::MAX; 3]; self.compiled.len()];
        let (coverage, emission) = self.callable_variants();
        let mut next = self.compiled.len() as u32;
        for (column, programs) in [coverage, emission, self.lit_units().collect()].into_iter().enumerate() {
            for program in programs {
                slots[program][column] = next;
                next += 1;
            }
        }
        slots
    }

    pub(crate) fn path_stages(&self, slots: Option<&[usize]>, direct_surface: bool, lit_reads_direction: bool) -> Result<(Native, Vec<Option<Native>>)> {
        let abi = abi();
        let c = abi.context_vec4s();
        let k = abi.closure_vec4s();
        let a = abi.aov_count.max(1);
        let aov_count = abi.aov_count;
        let position_limit = vork_slang::registry::SURFACE_PROOF_POSITION_LIMIT;
        let answer = k + aov_count;
        let mesh_bank = answer.max(9);
        let scale = abi.context_components();
        let input = (scale + 1).div_ceil(4);
        let scale_slot = format!("bank[{}][{}]", scale / 4, scale % 4);
        let payload = format!("#ifndef VORK_ATTRIBUTES
            #define VORK_ATTRIBUTES 0
            #endif
            public struct SurfaceCall {{
            public uint4 request;
            // The callee consumes the scale, context and attributes before writing the closure.
            #ifdef VORK_MESH_SURFACE_CALLS
            public float4 bank[{mesh_bank}];
            #elif {input}+3*VORK_ATTRIBUTES > {answer}
            public float4 bank[{input}+3*VORK_ATTRIBUTES];
            #else
            public float4 bank[{answer}];
            #endif
        }};
        public struct MeshEmissionCall {{
            public float local_z;
            public uint4 hit;
            public float4 point;
            public float4 ray;
        }};
        public struct MeshCoverageCall {{
            public MeshEmissionCall sample;
            public float4 rows[3];
        }};");
        let lit_payload = |direction: bool| {
            let direction_slot = usize::from(direction);
            let lit_bank = (c + 2 + direction_slot).max(k);
            // AMD's Vulkan compiler returns a raygen's largest callable payload in registers
            // at every call. The lit request therefore matches SurfaceCall: the surface
            // request and lighting vectors go in, and the closure comes back.
            let lit_mesh_bank = k.max(11 + direction_slot);
            format!("public struct LitCall {{
            // One vector in both thread-local and structured-buffer payload layouts.
            public uint4 header;
            #ifdef VORK_MESH_SURFACE_CALLS
            public float4 bank[{lit_mesh_bank}];
            #else
            #ifdef VORK_HIT_ATTRIBUTE_TABLE
            public uint buffer, count, instance_row;
            public uint3 corner;
            public float3 weights;
            public float4 db;
            public uint surface_gradient;
            #elif VORK_ATTRIBUTES > 0
            public float4 attributes[3*VORK_ATTRIBUTES];
            #endif
            // The input context and lighting have been consumed when the closure returns.
            public float4 bank[{lit_bank}];
            #endif
        }};")
        };
        let geometry = r#"[[vk::binding(12,0)]] StructuredBuffer<uint> mesh_words : register(t7);
#if defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)
#define mesh_buffers staged_hit_buffers
#elif defined(VORK_METAL)
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> mesh_buffers : register(VORK_HIT_REGISTER);
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> mesh_buffers[REG_RAY_HIT_BUFFERS];
#endif"#;
        // In Vulkan's direct stage every inlined surface imports one authored API
        // module. It must hold the largest material-local result in this bank.
        let shared_aovs = if direct_surface {
            self.compiled.iter().map(|p| p.inputs.aov_count()).max().unwrap_or(0)
        } else { 0 };
        let shell_abi = abi.with_aov_count(shared_aovs);
        let mut shell = native(&shell_abi, &[], self.physical_hair, false)?;
        if direct_surface {
            if let Some((_, src)) = shell.modules.iter_mut().find(|(name, _)| name == "vork") {
                *src = shell_abi.pick_native_module();
            }
        }
        let pack = pack_surface_context(&abi);
        let direct_pack = pack_direct_bank_context(&abi);
        let lit_pack = pack.replace("s.closure.geometry_normal", "s.normal");
        let lit_unpack = abi.unpack_closure_slang("o.closure", "v.object");
        let unpack = abi.unpack_closure_slang("o.closure", "v.object") + CLAMPS;
        let (coverage_units, emission_units) = self.callable_variants();
        shell.capabilities.lit_reads_direction = lit_reads_direction;
        shell.modules.push(("surface_call".into(),payload.clone()));
        shell.modules.push(("lit_call".into(), lit_payload(lit_reads_direction)));
        let mesh_direction = if lit_reads_direction { "data.bank[11]=float4(lighting.direct_direction,0.);" } else { "" };
        let context_direction = if lit_reads_direction { format!("data.bank[{}]=float4(lighting.direct_direction,0.);", c + 2) } else { String::new() };
        let lit_mesh_bank = pack_mesh_call_bank("s.normal");
        let surface_mesh_bank = pack_mesh_call_bank("s.closure.geometry_normal");
        shell.code = format!(r#"import vork_constants;
import material;
import frame;
import stream;
import closure;
import surface;
import surface_call;
import lit_call;
#ifdef VORK_METAL
#define CallShader(slot,data) metal_path_call_inout(slot,data,vork_table_args)
#endif
struct Programs : IProgram {{
#ifdef VORK_MESH_SURFACE_CALLS
    override static bool mesh_lit_call() {{return true;}}
#endif
    static const bool surface = true;
    static const bool coverage = true;
    static bool mesh_request(uint program,uint instance,uint primitive,uint object,float3 location,float3 direction,float2 pixel,float3x3 normal_matrix,bool emission,out float4 result) {{
        result=float4(0.);
        if(program==0u) return false;
        #ifdef VORK_PROGRAM_TRACE
        return false;
        #endif
        MeshEmissionCall q;
        q.hit=uint4(instance,primitive,object,asuint(vork_path_wavelength));
        q.point=float4(location.xy,pixel);
        q.local_z=location.z;
        q.ray=float4(direction,material_texture_scale);
        if(emission) {{
            let slot=material_words[material_records[material_record(object)].tag.w-1u];
            if(slot==0xffffffffu) {{
                // A glTF unlit record transfers base color to emission after surface evaluation.
                return (material_records[material_record(object)].tag.z&REG_FLAG_GLTF_UNLIT)==0u;
            }}
            CallShader(slot,q);
            result=q.ray;
            return true;
        }}
        if(!coverage) return false;
        let slot=material_words[material_records[material_record(object)].tag.w-2u];
        if(slot==0xffffffffu) {{result.w=1.;return true;}}
        MeshCoverageCall cov;
        cov.sample=q;
        [ForceUnroll] for(uint i=0;i<3u;i++) cov.rows[i]=float4(normal_matrix[i],0.);
        CallShader(slot,cov);
        result.w=cov.sample.ray.w;
        return true;
    }}
    static const bool lobes = true;
    static const bool lit = false;
    static const bool lit_reflects = false;
#ifdef VORK_LIT_DIRECTION
    static const bool lit_reads_direction = {lit_reads_direction};
#endif
    static bool gradient_material(uint object) {{ return (material_records[material_record(object)].tag.z & REG_FLAG_SURFACE_DIFFERENTIALS) != 0u; }}
    static bool lit_material(Varying v) {{
        let record=material_records[material_record(v.object)];
        return (record.tag.z&REG_FLAG_LIT_HOOK)!=0u;
    }}
    static Surface apply_lit(Varying v, Surface s, Coordinates k, SurfaceLighting lighting) {{
        let record=material_records[material_record(v.object)];
        #ifdef VORK_MESH_SURFACE_CALLS
        // The lit unit rebuilds this hit exactly as its surface unit does.
        LitCall data = {{}};
        data.header=uint4(record.tag.w,0u,0u,0u);
{lit_mesh_bank}
        data.bank[9]=float4(lighting.color,lighting.alpha);
        data.bank[10]=float4(lighting.direct,0.);
        {mesh_direction}
        #else
        surface_material_context(v,k);
        let true_normal=coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);
        float4 a[{c}]={{}};
        {lit_pack}
        LitCall data;
        data.header=uint4(record.tag.w,asuint(material_texture_scale),0u,0u);
        [ForceUnroll] for(uint i=0;i<{c};++i) data.bank[i]=a[i];
        #ifdef VORK_HIT_ATTRIBUTE_TABLE
        data.buffer=attribute_buffer;
        data.count=attribute_count;
        data.instance_row=attribute_instance_row;
        data.corner=attribute_corner;
        data.weights=attribute_weights;
        data.db=attribute_db;
        data.surface_gradient=uint(attribute_surface_gradient);
        #elif VORK_ATTRIBUTES > 0
        data.header.z=attribute_instance_row;
        [ForceUnroll] for(uint i=0;i<VORK_ATTRIBUTES;i++) {{
            data.attributes[i]=material_attributes[i];
            data.attributes[i+VORK_ATTRIBUTES]=material_attribute_dx[i];
            data.attributes[i+2*VORK_ATTRIBUTES]=material_attribute_dy[i];
        }}
        #endif
        data.bank[{c}]=float4(lighting.color,lighting.alpha);
        data.bank[{c}+1]=float4(lighting.direct,0.);
        {context_direction}
        #endif
        let packed=(record.tag.z&REG_FLAG_CONSTANT_SURFACE)!=0u ? 4u*{k}u : 0u;
        let optical=(record.tag.z&REG_FLAG_CONSTANT_BOUNDARY)!=0u ? OPTICAL_WORDS : 0u;
        CallShader(material_words[record.tag.w-3u-packed-optical],data);
        float4 r[{k}];
        [ForceUnroll] for(uint i=0;i<{k};++i) r[i]=data.bank[i];
        var o=s;
        o.weight=1.;o.lobes=1u;
        o.closure=closure_defaults(s.normal,v.TANGENT.xyz);
        {lit_unpack}
        o.closure.geometry_opacity=s.closure.geometry_opacity;
        o.closure.transmission_weight=0.;
        return o;
    }}
    static void call_surface(uint slot, inout SurfaceCall data) {{
        #ifdef VORK_DIRECT_SURFACE
        direct_path_call(slot,data);
        #else
        CallShader(slot,data);
        #endif
    }}
    static Surface apply(Varying v, Surface s, Coordinates k, Lobe lobe) {{
        let record = material_records[material_record(v.object)];
        if (record.tag.x == 0u) return s;
        // The interval proof uses this same POSITION domain. Outside it,
        // including unordered coordinates, execute the original material.
        if ((record.tag.z & REG_FLAG_CONSTANT_SURFACE) != 0u && all(abs(v.world)<={position_limit:e}f)) {{
            float4 r[{k}];
            let optical=(record.tag.z & REG_FLAG_CONSTANT_BOUNDARY) != 0u ? OPTICAL_WORDS : 0u;
            let base=record.tag.w-2u-optical-4u*{k}u;
            [unroll] for(uint i=0;i<{k}u;++i) {{
                let w=base+4u*i;
                r[i]=asfloat(uint4(material_words[w],material_words[w+1u],material_words[w+2u],material_words[w+3u]));
            }}
            var o=s;
            for (uint i=0; i<{aov_count}; ++i) o.aovs[i]=float4(0.);
            o.closure=closure_defaults(s.closure.geometry_normal,v.TANGENT.xyz);
            {unpack}
            return o;
        }}
        SurfaceCall data = {{}};
        #ifdef VORK_MESH_SURFACE_CALLS
{surface_mesh_bank}
        data.request=uint4(record.tag.w,lobe.index,asuint(lobe.u),material_output_offset);
        #else
        let true_normal = coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);
        float4 a[{c}] = {{}};
        {pack}
        [ForceUnroll] for (uint i=0; i<{c}; ++i) data.bank[i] = a[i];
        data.request = uint4(record.tag.w,lobe.index,asuint(lobe.u),0);
        data.{scale_slot} = material_texture_scale;
        #if VORK_ATTRIBUTES > 0
        data.request.w = attribute_instance_row;
        [ForceUnroll] for (uint i=0; i<VORK_ATTRIBUTES; ++i) {{
            data.bank[{input}+i] = material_attributes[i];
            data.bank[{input}+i+VORK_ATTRIBUTES] = material_attribute_dx[i];
            data.bank[{input}+i+2*VORK_ATTRIBUTES] = material_attribute_dy[i];
        }}
        #endif
        #endif
        #ifdef VORK_DIRECT_SURFACE
        direct_path_call(record.tag.x-1u,data);
        #else
        CallShader(record.tag.x-1u,data);
        #endif
        var o = s;
        [ForceUnroll] for (uint i=0; i<{aov_count}; ++i) o.aovs[i] = data.bank[{k}+i];
        if (data.request.x == 3u) {{
            o.hair0=data.bank[0]; o.hair1=data.bank[1];
            o.is_hair=true && data.bank[2].w!=0.; o.strand=v.TANGENT.xyz;
            o.closure.specular_weight=0.; o.closure.coat_weight=0.; o.closure.fuzz_weight=0.;
            o.closure.base_color=data.bank[2].xyz; o.closure.base_weight=select(o.is_hair,0.,1.);
            o.closure.base_metalness=0.; o.closure.transmission_weight=0.;
            return o;
        }}
        float4 r[{k}];
        [ForceUnroll] for (uint i=0; i<{k}; ++i) r[i]=data.bank[i];
        o.closure=closure_defaults(s.closure.geometry_normal,v.TANGENT.xyz);
        {unpack}
        if ((data.request.x & 3u)==2u) {{
            o.picked_leaf=asint(data.request.x)>>2;
            o.weight=asfloat(data.request.y);o.lobes=data.request.z;o.picked_weight=asfloat(data.request.w);
        }}
        return o;
    }}
}};
"#);
        let mut units = Vec::with_capacity(self.compiled.len());
        let requested = |index: usize| slots.is_none_or(|slots| slots.contains(&(index + 1)));
        let mut dispatch = direct_surface.then(|| DirectDispatch::new("surface_call", "SurfaceCall"));
        for program in &self.compiled {
            if !requested(units.len()) { units.push(None); continue; }
            let mut unit = native_callable(program)?;
            if program.capabilities.lobes {
                let unit_abi = vork_slang::Abi::openpbr(program.inputs.aov_count());
                if let Some((_, src)) = unit.modules.iter_mut().find(|(name, _)| name == "vork") {
                    *src = unit_abi.pick_native_module();
                }
            }
            let tag = program.surface.strip_prefix("vork_surface_").context("surface export")?
                .split("_0_").next().context("surface tag")?;
            let prog_mod_name = format!("program_{tag}");
            if let Some((_, src)) = unit.modules.iter_mut().find(|(name, _)| name == &prog_mod_name) {
                if let Some(rewritten) = super::memoize::memoize_surface_helpers(src, tag) {
                    *src = rewritten;
                }
            }
            let mut eval = String::new();
            if program.aov.is_some() {
                let slots = program.inputs.aov_count().max(shared_aovs).max(1);
                writeln!(eval,"if(data.request.w!=0u) {{ float4 outputs[{slots}]; vork_aov_{tag}(a,base,outputs);")?;
                let first_local = program.inputs.words - program.inputs.aov_count();
                for (local, field) in program.inputs.fields.iter().filter(|f| f.ty == vork_slang::Type::Aov).enumerate() {
                    writeln!(eval,"{{let dst=material_words[base+{}u]; if(material_words[base+{}u]=={local}u) {{
                        if ((data.request.w&PATH_BATCH_AOV_OFFSET)==0u) film_aovs[data.request.w-1u+dst]=outputs[{local}];
                        else {{ uint at=(data.request.w&PATH_BATCH_AOV_ADDRESS)+4u*dst; for(uint c=0u;c<4u;++c) batch_fields[at+c]=asuint(outputs[{local}][c]); }}
                    }} }}",field.offset, first_local+local)?;
                }
                eval.push_str("}\n");
            }
            let kind = if program.capabilities.hair {
                writeln!(eval,"float4 h[{}]; vork_surface_{tag}(a,base,h); for(uint i=0;i<{};++i) r[i]=h[i];",
                    vork_slang::HAIR_VEC4S,vork_slang::HAIR_VEC4S)?;
                3
            } else if program.capabilities.lobes {
                writeln!(eval, "vork_blend_init(data.request.y,asfloat(data.request.z)); vork_surface_{tag}(a,base,data.request.y,asfloat(data.request.z),r,lobes);")?;
                2
            } else {
                writeln!(eval, "vork_surface_{tag}(a,base,r);")?;
                1
            };
            unit.modules.push(("surface_call".into(), payload.clone()));
            let gradient = program.capabilities.dependencies.surface_differentials;
            let uses_trace = u8::from(program.capabilities.dependencies.trace);
            let direct_context = !program.capabilities.dependencies.hit_reconstruction;
            let has_aov = program.aov.is_some();
            let mesh_imports = if direct_context {
                if has_aov {
                    r#"#ifdef VORK_MESH_SURFACE_CALLS
import vork_constants;
#include "path_uniform_flags.slang"
[[vk::binding(19,0)]] RWStructuredBuffer<float4> film_aovs : register(u12);
[[vk::binding(25,0)]] RWStructuredBuffer<uint> batch_fields : register(u15);
#endif"#.to_string()
                } else {
                    String::new()
                }
            } else {
                format!(r#"#ifdef VORK_MESH_SURFACE_CALLS
{CALLABLE_HIT_IMPORTS}
[[vk::binding(19,0)]] RWStructuredBuffer<float4> film_aovs : register(u12);
[[vk::binding(25,0)]] RWStructuredBuffer<uint> batch_fields : register(u15);
#endif
#if defined(VORK_MESH_SURFACE_CALLS) || {uses_trace}
import hit;
import vork_constants;
#include "path_uniform_flags.slang"
{geometry}
#endif"#)
            };
            let mesh_context = if direct_context {
                callable_direct_bank_context(&direct_pack)
            } else {
                format!(
                    "{}\n    s.closure.geometry_normal=data.bank[6].xyz;\n    {pack}",
                    callable_hit_context(gradient),
                )
            };
            let source = |entry: &str| {
                let mut code = format!(r#"import surface_call;
import vork_prelude;
import program_{tag};
import material;
import frame;
import vork;
{mesh_imports}
{entry}(inout SurfaceCall data) {{
    float4 a[{c}] = {{}};
    uint base=data.request.x;
    #ifdef VORK_MESH_SURFACE_CALLS
{mesh_context}
    #else
    [ForceUnroll] for(uint i=0;i<{c};++i) a[i]=data.bank[i];
    material_texture_scale=data.{scale_slot};
    vork_path_wavelength=vork_shading_context(a).wavelength;
    #if VORK_ATTRIBUTES > 0
    attribute_instance_row=data.request.w;
    [ForceUnroll] for(uint i=0;i<VORK_ATTRIBUTES;++i) {{
        material_attributes[i]=data.bank[{input}+i];
        material_attribute_dx[i]=data.bank[{input}+i+VORK_ATTRIBUTES];
        material_attribute_dy[i]=data.bank[{input}+i+2*VORK_ATTRIBUTES];
    }}
    #endif
    #endif
    float4 aovs[{a}]={{}};
    float4 r[{k}]={{}};
    float4 lobes=float4(1.,1.,-1.,1.);
    {eval}
    uint reply_tag={kind}u;
    if ({kind}u==2u) reply_tag|=uint(int(lobes.z))<<2u;
    data.request=uint4(reply_tag,asuint(lobes.x),uint(lobes.y),asuint(lobes.w));
    [ForceUnroll] for(uint i=0;i<{k};++i) data.bank[i]=r[i];
    #if {aov_count} > 0
    [ForceUnroll] for(uint i=0;i<{aov_count};++i) data.bank[{k}+i]=aovs[i];
    #endif
}}
"#);
                if program.capabilities.dependencies.trace {
                    code.push_str(QUERY_PROVIDER);
                }
                code
            };
            unit.code = source(CALLABLE_ENTRY);
            if let Some(dispatch) = &mut dispatch {
                dispatch.add(&mut shell, &unit, units.len(), source)?;
            }
            units.push(Some(unit));
        }
        // Reconstruct the same hit inside the selected material unit. Layer weights and
        // attenuation are evaluated here, so even a Blend returns only radiance and coverage.
        let direct_emission_pack = pack_direct_emission_context(&abi);
        let full_emission_pack = pack
            .replace("s.closure.geometry_normal", "geometric")
            .replace("s.geometric", "geometric")
            .replace("s.front_facing", "h.entering");
        let em_color = closure_field_expr(&abi, "emission_color")?;
        let em_lum = closure_field_expr(&abi, "emission_luminance")?;
        let em_opacity = closure_field_expr(&abi, "geometry_opacity")?;
        let em_base = closure_field_expr(&abi, "base_color")?;
        for (index, emission) in coverage_units.into_iter().map(|i|(i,false))
            .chain(emission_units.into_iter().map(|i|(i,true))) {
            if !requested(units.len()) { units.push(None); continue; }
            let program = &self.compiled[index];
            let mut unit = native_callable(program)?;
            let use_emission_module = program.capabilities.lobes
                && !program.capabilities.hair
                && (!emission || (!program.capabilities.coat && !program.capabilities.fuzz));
            if use_emission_module {
                let unit_abi = vork_slang::Abi::openpbr(program.inputs.aov_count());
                if let Some((_, src)) = unit.modules.iter_mut().find(|(name, _)| name == "vork") {
                    *src = unit_abi.emission_native_module();
                }
            }
            unit.modules.push(("surface_call".into(), payload.clone()));
            let direct_coverage = !emission && !program.capabilities.hair;
            if direct_coverage {
                let tag = program.surface.strip_prefix("vork_surface_").context("surface export")?
                    .split("_0_").next().context("surface tag")?;
                let gradient = program.capabilities.dependencies.surface_differentials;
                let eval_opacity = if use_emission_module {
                    format!(
                        "float4 r[{k}]={{}}; float4 lobes=float4(1.,1.,-1.,1.);\n    \
                         vork_surface_{tag}(a,rec.tag.w,0u,0.,r,lobes);"
                    )
                } else {
                    format!(
                        "float4 r[{k}]={{}};\n    \
                         vork_surface_{tag}(a,rec.tag.w,r);"
                    )
                };
                if !program.capabilities.dependencies.hit_reconstruction {
                    unit.code = format!(r#"import hit;
import vork_constants;
import vork_prelude;
import stream;
import surface;
import surface_call;
import program_{tag};
import material;
import frame;
import vork;
{geometry}
#ifndef VORK_NO_POINTS
[noinline]
void coverage_direct_fallback(RayGeometry geom,MeshEmissionCall q,float3x4 inverse,
    out float3 world,out float3 rest,out float3 geometric,out bool entering) {{
    let triangle=hit_triangle<RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse);
    let h=triangle_point<false>(triangle,q.hit.y,q.point.xy,q.ray.xyz,q.point.zw,false);
    world=h.v.world;
    rest=h.v.rest;
    entering=h.entering;
    geometric=surface_geometric(h.v,h.entering);
}}
#endif
[shader("callable")] void path_material(inout MeshCoverageCall data) {{
    let q=data.sample;
    let rec=material_records[material_record(q.hit.z)];
    vork_path_wavelength=asfloat(q.hit.w);
    material_texture_scale=0.;
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let m=float3x3(data.rows[0].xyz,data.rows[1].xyz,data.rows[2].xyz);
    float3 world,rest,geometric,sample_spread=float3(0.);
    bool entering;
    let row=geom.word(q.hit.x*REG_RAY_SLOT_WORDS+2u);
#ifndef VORK_NO_POINTS
    if(hit_point_row<RayGeometry>(geom,row) || hit_points<RayGeometry>(geom,row)!=REG_HIT_TRIANGLE_POINTS_NONE) {{
        let inverse=float3x4(float4(m[0],0.),float4(m[1],0.),float4(m[2],0.));
        coverage_direct_fallback(geom,q,inverse,world,rest,geometric,entering);
    }} else
#endif
    {{
        let tri=hit_ordinary_triangle_surface<RayGeometry>(geom,row,q.hit.y);
        let b=float3(1.-q.point.x-q.point.y,q.point.xy);
        let local_pos=tri.p[0]*b.x+tri.p[1]*b.y+tri.p[2]*b.z;
        world=mul(float4(local_pos,1.),object_model(q.hit.z)).xyz;
        rest=tri.rest[0]*b.x+tri.rest[1]*b.y+tri.rest[2]*b.z;
        let face_local=finite_unit_normal(cross(tri.p[1]-tri.p[0],tri.p[2]-tri.p[0]),tri.n[0]);
        let face_raw=mul(face_local,m);
        let face_world=finite_unit_normal(face_raw,float3(0.,0.,1.));
        entering=dot(face_world,q.ray.xyz)<0.;
        let n_world=winding_normal(mul(tri.n[0]*b.x+tri.n[1]*b.y+tri.n[2]*b.z,m),face_raw);
        geometric=finite_unit_normal(n_world,float3(0.,0.,1.))*select(entering,1.,-1.);
    }}
    float4 a[{c}]={{}};
    {direct_emission_pack}
    {eval_opacity}
    data.sample.ray.w=clamp({em_opacity},0.,1.);
}}
"#);
                } else {
                    unit.code = format!(r#"import hit;
import vork_constants;
import vork_prelude;
import stream;
import surface;
import surface_call;
import program_{tag};
import material;
import frame;
import vork;
{geometry}
[shader("callable")] void path_material(inout MeshCoverageCall data) {{
    let q=data.sample;
    let rec=material_records[material_record(q.hit.z)];
    vork_path_wavelength=asfloat(q.hit.w);
    material_texture_scale=0.;
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let m=float3x3(data.rows[0].xyz,data.rows[1].xyz,data.rows[2].xyz);
    let inverse=float3x4(float4(m[0],0.),float4(m[1],0.),float4(m[2],0.));
    let triangle=hit_triangle<RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse);
    let h=triangle_point<false>(triangle,q.hit.y,q.point.xy,q.ray.xyz,q.point.zw,{gradient});
    let v=h.v;
    let k=h.k;
    surface_material_context(v,k);
    let geometric=surface_geometric(v,h.entering);
    let true_normal=coordinates_true_normal(k,geometric)*select(h.entering,1.,-1.);
    float4 a[{c}]={{}};
    {full_emission_pack}
    {eval_opacity}
    data.sample.ray.w=clamp({em_opacity},0.,1.);
}}
"#);
                }
                if program.capabilities.dependencies.trace {
                    unit.code.push_str(QUERY_PROVIDER);
                }
                units.push(Some(unit));
                continue;
            }
            let single_lobe_emission = !program.capabilities.lobes || use_emission_module;
            let direct_emission = emission
                && single_lobe_emission
                && !program.capabilities.coat
                && !program.capabilities.fuzz
                && !program.capabilities.hair
                && !program.capabilities.lit;
            if direct_emission {
                let tag = program.surface.strip_prefix("vork_surface_").context("surface export")?
                    .split("_0_").next().context("surface tag")?;
                let gradient = program.capabilities.dependencies.surface_differentials;
                let eval_emission = if use_emission_module {
                    format!(
                        "float4 r[{k}]={{}}; float4 lobes=float4(1.,1.,-1.,1.);\n    \
                         vork_surface_{tag}(a,rec.tag.w,0u,0.,r,lobes);\n    \
                         var emitted={em_color}*{em_lum}*lobes.x;"
                    )
                } else {
                    format!(
                        "float4 r[{k}]={{}};\n    \
                         vork_surface_{tag}(a,rec.tag.w,r);\n    \
                         var emitted={em_color}*{em_lum};"
                    )
                };
                if !program.capabilities.dependencies.zero_footprint_hit_reconstruction {
                    let full_fallback_helper = if program.capabilities.dependencies.hit_reconstruction {
                        format!(r#"[noinline]
float4 emission_full_fallback(RayGeometry geom,MeshEmissionCall q,float3x4 inverse) {{
    let rec=material_records[material_record(q.hit.z)];
    let tag_z=rec.tag.z;
    HitSurface h;
#ifndef VORK_NO_IMPLICIT
    if(q.hit.x==~0u) {{
        FieldHit field={{}};
        uint at=q.hit.y;
        field.local=asfloat(uint3(hit_state[at],hit_state[at+1u],hit_state[at+2u]));
        field.normal=asfloat(uint3(hit_state[at+3u],hit_state[at+4u],hit_state[at+5u]));
        field.shading_normal=asfloat(uint3(hit_state[at+6u],hit_state[at+7u],hit_state[at+8u]));
        h=field_point(q.hit.z,field,q.ray.xyz,q.point.zw,{gradient});
    }} else
#endif
    {{
        HitTriangle triangle;
        var bary=q.point.xy;
#ifndef VORK_NO_PROCEDURAL_HITS
        if((q.hit.x&0x80000000u)!=0u) {{
            triangle=gaussian_local_triangle<RayGeometry>(geom,q.hit.x&0x7fffffffu,q.hit.y,q.hit.z,inverse,float3(bary,q.local_z));
            bary=float2(0.);
        }} else
#endif
        {{
            triangle=hit_triangle<RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse);
        }}
        h=triangle_point<false>(triangle,q.hit.y,bary,q.ray.xyz,q.point.zw,{gradient});
    }}
    if(((tag_z&REG_FLAG_DOUBLE_SIDED)==0u && !h.entering) || (tag_z&(h.entering ? REG_FLAG_NO_FRONT_EMISSION : REG_FLAG_NO_BACK_EMISSION))!=0u) return float4(0.);
    let v=h.v;
    let k=h.k;
    surface_material_context(v,k);
    let geometric=surface_geometric(v,h.entering);
    let true_normal=coordinates_true_normal(k,geometric)*select(h.entering,1.,-1.);
    float4 a[{c}]={{}};
    {full_emission_pack}
    {eval_emission}
#ifndef VORK_NO_GLTF_TINT
    if((tag_z&REG_FLAG_GLTF_UNLIT)!=0u) {{
        var bc={em_base};
        if((tag_z&REG_FLAG_VERTEX_COLOR)!=0u) bc*=v.COLOR_0.rgb;
        emitted=bc;
    }}
#endif
    return float4(emitted,clamp({em_opacity},0.,1.));
}}"#)
                    } else {
                        String::from(r#"[noinline]
void emission_direct_fallback(RayGeometry geom,MeshEmissionCall q,float3x4 inverse,
    out float3 world,out float3 rest,out float3 geometric,out float3 sample_spread,out float3 vertex_color,out bool entering) {
    HitSurface h;
#ifndef VORK_NO_IMPLICIT
    if(q.hit.x==~0u) {
        FieldHit field={};
        uint at=q.hit.y;
        field.local=asfloat(uint3(hit_state[at],hit_state[at+1u],hit_state[at+2u]));
        field.normal=asfloat(uint3(hit_state[at+3u],hit_state[at+4u],hit_state[at+5u]));
        field.shading_normal=asfloat(uint3(hit_state[at+6u],hit_state[at+7u],hit_state[at+8u]));
        h=field_point(q.hit.z,field,q.ray.xyz,q.point.zw,false);
    } else
#endif
    {
        HitTriangle triangle;
        var bary=q.point.xy;
#ifndef VORK_NO_PROCEDURAL_HITS
        if((q.hit.x&0x80000000u)!=0u) {
            triangle=gaussian_local_triangle<RayGeometry>(geom,q.hit.x&0x7fffffffu,q.hit.y,q.hit.z,inverse,float3(bary,q.local_z));
            bary=float2(0.);
        } else
#endif
        {
            triangle=hit_triangle<RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse);
        }
        h=triangle_point<false>(triangle,q.hit.y,bary,q.ray.xyz,q.point.zw,false);
    }
    world=h.v.world;
    rest=h.v.rest;
    entering=h.entering;
    geometric=surface_geometric(h.v,h.entering);
    sample_spread=h.k.material_filter;
    vertex_color=h.v.COLOR_0.rgb;
}"#)
                    };
                    let fallback_call = if program.capabilities.dependencies.hit_reconstruction {
                        "let inverse=float3x4(float4(m[0],0.),float4(m[1],0.),float4(m[2],0.));\n            data.ray=emission_full_fallback(geom,q,inverse); return;"
                    } else {
                        "let inverse=float3x4(float4(m[0],0.),float4(m[1],0.),float4(m[2],0.));\n            emission_direct_fallback(geom,q,inverse,world,rest,geometric,sample_spread,vertex_color,entering);"
                    };
                    unit.code = format!(r#"import hit;
#ifndef VORK_NO_PROCEDURAL_HITS
import gaussian_geometry;
#endif
#ifndef VORK_NO_IMPLICIT
import implicit_scene;
#endif
import vork_constants;
import vork_prelude;
import stream;
import surface;
import surface_call;
import program_{tag};
import material;
import frame;
import vork;
[[vk::binding(25,0)]] RWStructuredBuffer<uint> hit_state : register(u15);
{geometry}
{full_fallback_helper}
[shader("callable")] void path_material(inout MeshEmissionCall data) {{
    let q=data;
    let rec=material_records[material_record(q.hit.z)];
    let tag_z=rec.tag.z;
    vork_path_wavelength=asfloat(q.hit.w);
    material_texture_scale=q.ray.w;
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let m=(float3x3)object_normal(q.hit.z);
    float3 world,rest,geometric,sample_spread=float3(0.),vertex_color=float3(1.);
    bool entering;
    if((q.hit.x&0xc0000000u)==0u && all(q.point.zw==float2(0.)) && (tag_z&REG_FLAG_GLTF_UNLIT)==0u) {{
        let r=geom.word(q.hit.x*REG_RAY_SLOT_WORDS+2u);
#ifndef VORK_NO_POINTS
        if(hit_point_row<RayGeometry>(geom,r) || hit_points<RayGeometry>(geom,r)!=REG_HIT_TRIANGLE_POINTS_NONE) {{
            {fallback_call}
        }} else
#endif
        {{
            let tri=hit_ordinary_triangle_surface<RayGeometry>(geom,r,q.hit.y);
            let b=float3(1.-q.point.x-q.point.y,q.point.xy);
            let local_pos=tri.p[0]*b.x+tri.p[1]*b.y+tri.p[2]*b.z;
            world=mul(float4(local_pos,1.),object_model(q.hit.z)).xyz;
            rest=tri.rest[0]*b.x+tri.rest[1]*b.y+tri.rest[2]*b.z;
            let face_local=finite_unit_normal(cross(tri.p[1]-tri.p[0],tri.p[2]-tri.p[0]),tri.n[0]);
            let face_raw=mul(face_local,m);
            let face_world=finite_unit_normal(face_raw,float3(0.,0.,1.));
            entering=dot(face_world,q.ray.xyz)<0.;
            let n_world=winding_normal(mul(tri.n[0]*b.x+tri.n[1]*b.y+tri.n[2]*b.z,m),face_raw);
            geometric=finite_unit_normal(n_world,float3(0.,0.,1.))*select(entering,1.,-1.);
        }}
    }} else {{
        {fallback_call}
    }}
    if(((tag_z&REG_FLAG_DOUBLE_SIDED)==0u && !entering) || (tag_z&(entering ? REG_FLAG_NO_FRONT_EMISSION : REG_FLAG_NO_BACK_EMISSION))!=0u) {{ data.ray=float4(0.); return; }}
    float4 a[{c}]={{}};
    {direct_emission_pack}
    {eval_emission}
#ifndef VORK_NO_GLTF_TINT
    if((tag_z&REG_FLAG_GLTF_UNLIT)!=0u) {{
        var bc={em_base};
        if((tag_z&REG_FLAG_VERTEX_COLOR)!=0u) bc*=vertex_color;
        emitted=bc;
    }}
#endif
    data.ray=float4(emitted,clamp({em_opacity},0.,1.));
}}
"#);
                } else {
                    unit.code = format!(r#"import hit;
#ifndef VORK_NO_PROCEDURAL_HITS
import gaussian_geometry;
#endif
#ifndef VORK_NO_IMPLICIT
import implicit_scene;
#endif
import vork_constants;
import vork_prelude;
import stream;
import surface;
import surface_call;
import program_{tag};
import material;
import frame;
import vork;
[[vk::binding(25,0)]] RWStructuredBuffer<uint> hit_state : register(u15);
{geometry}
#ifndef VORK_NO_IMPLICIT
[noinline]
HitSurface emission_field_point(uint object,uint at,float3 direction,float2 pixel) {{
    FieldHit field={{}};
    field.local=asfloat(uint3(hit_state[at],hit_state[at+1u],hit_state[at+2u]));
    field.normal=asfloat(uint3(hit_state[at+3u],hit_state[at+4u],hit_state[at+5u]));
    field.shading_normal=asfloat(uint3(hit_state[at+6u],hit_state[at+7u],hit_state[at+8u]));
    return field_point(object,field,direction,pixel,{gradient});
}}
#endif
#ifndef VORK_NO_PROCEDURAL_HITS
[noinline]
HitTriangle emission_gaussian_triangle(RayGeometry geom,uint instance,uint primitive,uint object,float3x4 inverse,float3 coords) {{
    return gaussian_local_triangle<RayGeometry>(geom,instance,primitive,object,inverse,coords);
}}
#endif
[noinline]
HitSurface emission_footprint_point(HitTriangle triangle,uint primitive,float2 bary,float3 direction,float2 pixel) {{
    return triangle_point<false>(triangle,primitive,bary,direction,pixel,{gradient});
}}
[shader("callable")] void path_material(inout MeshEmissionCall data) {{
    let q=data;
    let rec=material_records[material_record(q.hit.z)];
    let tag_z=rec.tag.z;
    vork_path_wavelength=asfloat(q.hit.w);
    material_texture_scale=q.ray.w;
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let m=(float3x3)object_normal(q.hit.z);
    let inverse=float3x4(float4(m[0],0.),float4(m[1],0.),float4(m[2],0.));
    HitSurface h;
#ifndef VORK_NO_IMPLICIT
    if(q.hit.x==~0u) {{
        h=emission_field_point(q.hit.z,q.hit.y,q.ray.xyz,q.point.zw);
    }} else
#endif
    {{
        HitTriangle triangle;
        var bary=q.point.xy;
#ifndef VORK_NO_PROCEDURAL_HITS
        if((q.hit.x&0x80000000u)!=0u) {{
            triangle=emission_gaussian_triangle(geom,q.hit.x&0x7fffffffu,q.hit.y,q.hit.z,inverse,float3(bary,q.local_z));
            bary=float2(0.);
        }} else
#endif
        {{
            triangle=hit_triangle<RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse);
        }}
        if(all(q.point.zw==float2(0.))) {{
            h=(HitSurface)0;
            let b=float3(1.-bary.x-bary.y,bary);
            h.v=triangle_varying(triangle,q.hit.y,bary);
            h.face=hit_face(triangle);
            h.entering=dot(h.face,q.ray.xyz)<0.;
            h.k.incoming=-q.ray.xyz;
#ifdef VORK_HIT_ATTRIBUTE_TABLE
            attribute_buffer=triangle.attribute_buffer;
            attribute_count=triangle.attribute_count;
            attribute_corner=triangle.attribute_corner;
            attribute_weights=b;
            attribute_db=float4(0.);
            attribute_surface_gradient={gradient};
#endif
#ifdef VORK_MESH_SURFACE_CALLS
            h.k.triangle_id=uint2(triangle.instance,q.hit.y);
            h.k.bary_pixel=float4(bary,float2(0.));
            h.k.normal_matrix=triangle.normal_matrix;
#endif
        }} else {{
            h=emission_footprint_point(triangle,q.hit.y,bary,q.ray.xyz,q.point.zw);
        }}
    }}
    if(((tag_z&REG_FLAG_DOUBLE_SIDED)==0u && !h.entering) || (tag_z&(h.entering ? REG_FLAG_NO_FRONT_EMISSION : REG_FLAG_NO_BACK_EMISSION))!=0u) {{ data.ray=float4(0.); return; }}
    let v=h.v;
    let k=h.k;
    surface_material_context(v,k);
    let geometric=surface_geometric(v,h.entering);
    let true_normal=coordinates_true_normal(k,geometric)*select(h.entering,1.,-1.);
    float4 a[{c}]={{}};
    {full_emission_pack}
    {eval_emission}
#ifndef VORK_NO_GLTF_TINT
    if((tag_z&REG_FLAG_GLTF_UNLIT)!=0u) {{
        var bc={em_base};
        if((tag_z&REG_FLAG_VERTEX_COLOR)!=0u) bc*=v.COLOR_0.rgb;
        emitted=bc;
    }}
#endif
    data.ray=float4(emitted,clamp({em_opacity},0.,1.));
}}
"#);
                }
                if program.capabilities.dependencies.trace {
                    unit.code.push_str(QUERY_PROVIDER);
                }
                units.push(Some(unit));
                continue;
            }
            // This unit owns exactly one program. Its ordinary switch uses local tag one.
            unit.code = unit.code.replace("record.tag.x", "1u");
            let (ty,sample,matrix,answer) = if emission {
                let sum = if single_lobe_emission {
                    "emitter_mesh_first_lobe<Unspecialized>(h)"
                } else {
                    "emitter_mesh_sum<Key,Programs>(h)"
                };
                ("MeshEmissionCall","data","(float3x3)object_normal(q.hit.z)",
                 format!("data.ray=float4(h.s.discarded ? float3(0.) : {sum},h.s.closure.geometry_opacity);"))
            } else {
                ("MeshCoverageCall","data.sample","float3x3(data.rows[0].xyz,data.rows[1].xyz,data.rows[2].xyz)",
                 "data.sample.ray.w=h.s.closure.geometry_opacity;".to_string())
            };
            let emission_helpers = if emission {
                r#"[noinline]
HitSurface emission_field_point(uint object,uint at,float3 direction,float2 pixel) {
    FieldHit field={};
    field.local=asfloat(uint3(hit_state[at],hit_state[at+1u],hit_state[at+2u]));
    field.normal=asfloat(uint3(hit_state[at+3u],hit_state[at+4u],hit_state[at+5u]));
    field.shading_normal=asfloat(uint3(hit_state[at+6u],hit_state[at+7u],hit_state[at+8u]));
    return field_point(object,field,direction,pixel,Programs.gradient_material(object));
}
[noinline]
HitTriangle emission_gaussian_triangle(RayGeometry geom,uint instance,uint primitive,uint object,float3x4 inverse,float3 coords) {
    return gaussian_local_triangle<RayGeometry>(geom,instance,primitive,object,inverse,coords);
}
[noinline]
HitSurface emission_footprint_point(HitTriangle triangle,uint primitive,float2 bary,float3 direction,float2 pixel) {
    return triangle_point<false>(triangle,primitive,bary,direction,pixel,Programs.gradient_material(triangle.object));
}
"#
            } else {
                ""
            };
            let hit_context = if emission {
                r#"HitSurface h;
    if(q.hit.x==~0u) {
        h=emission_field_point(q.hit.z,q.hit.y,q.ray.xyz,q.point.zw);
    } else {
        HitTriangle triangle;
        var bary=q.point.xy;
        if((q.hit.x&0x80000000u)!=0u) {
            triangle=emission_gaussian_triangle(geom,q.hit.x&0x7fffffffu,q.hit.y,q.hit.z,inverse,float3(bary,q.local_z));
            bary=float2(0.);
        } else {
            triangle=hit_triangle<RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse);
        }
        if(all(q.point.zw==float2(0.))) {
            h=(HitSurface)0;
            let b=float3(1.-bary.x-bary.y,bary);
            h.v=triangle_varying(triangle,q.hit.y,bary);
            h.face=hit_face(triangle);
            h.entering=dot(h.face,q.ray.xyz)<0.;
            h.k.incoming=-q.ray.xyz;
#ifdef VORK_HIT_ATTRIBUTE_TABLE
            attribute_buffer=triangle.attribute_buffer;
            attribute_count=triangle.attribute_count;
            attribute_corner=triangle.attribute_corner;
            attribute_weights=b;
            attribute_db=float4(0.);
            attribute_surface_gradient=Programs.gradient_material(triangle.object);
#endif
#ifdef VORK_MESH_SURFACE_CALLS
            h.k.triangle_id=uint2(triangle.instance,q.hit.y);
            h.k.bary_pixel=float4(bary,float2(0.));
            h.k.normal_matrix=triangle.normal_matrix;
#endif
        } else {
            h=emission_footprint_point(triangle,q.hit.y,bary,q.ray.xyz,q.point.zw);
        }
    }
    h.s=surface_at<Key,Programs>(h.v,h.entering,-q.ray.xyz,h.k,Lobe(0u,0.));
    if(!h.entering) h.face=-h.face;"#
            } else {
                "let h=hit_surface<Unspecialized,Programs,RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse,q.point.xy,q.ray.xyz,q.point.zw,Lobe(0u,0.));"
            };
            writeln!(unit.code,r#"import hit;
import gaussian_geometry;
import implicit_scene;
import vork_constants;
import emitter_mesh;
import surface_call;
[[vk::binding(25,0)]] RWStructuredBuffer<uint> hit_state : register(u15);
{geometry}
{emission_helpers}
[shader("callable")] void path_material(inout {ty} data) {{
    let q={sample};
    vork_path_wavelength=asfloat(q.hit.w);
    material_texture_scale={scale};
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let m={matrix};
    let inverse=float3x4(float4(m[0],0.),float4(m[1],0.),float4(m[2],0.));
    {hit_context}
    {answer}
}}"#, scale=if emission {"q.ray.w"} else {"0."})?;
            if program.capabilities.dependencies.trace {
                unit.code.push_str(QUERY_PROVIDER);
            }
            units.push(Some(unit));
        }
        // Lit units receive the original receiver context and resolved local lighting.
        // The caller preserves coverage and applies the returned closure.
        let callee_payload = std::cell::LazyCell::new(|| lit_payload(self.has_lit_direction()));
        for index in self.lit_units() {
            if !requested(units.len()) { units.push(None); continue; }
            let program = &self.compiled[index];
            let mut unit = native_callable(program)?;
            let tag = program.surface.strip_prefix("vork_surface_").context("surface export")?
                .split("_0_").next().context("surface tag")?;
            unit.modules.push(("lit_call".into(), callee_payload.clone()));
            let reads_direction = program.capabilities.lit_reads_direction;
            let light_slots = if reads_direction { 3 } else { 2 };
            let mesh_direction = if reads_direction { ",data.bank[11]" } else { "" };
            let context_direction = if reads_direction { format!(",data.bank[{}]", c + 2) } else { String::new() };
            let gradient = program.capabilities.dependencies.surface_differentials;
            let uses_trace = u8::from(program.capabilities.dependencies.trace);
            let direct_context = !program.capabilities.dependencies.hit_reconstruction;
            let mesh_imports = if direct_context {
                r#"#ifdef VORK_MESH_SURFACE_CALLS
import frame;
#endif"#.to_string()
            } else {
                format!(r#"#ifdef VORK_MESH_SURFACE_CALLS
import frame;
{CALLABLE_HIT_IMPORTS}
#endif
#if defined(VORK_MESH_SURFACE_CALLS) || {uses_trace}
import hit;
import vork_constants;
{geometry}
#endif"#)
            };
            let mesh_context = if direct_context {
                callable_direct_bank_context(&direct_pack)
            } else {
                format!(
                    "{}\n    s.normal=data.bank[6].xyz;\n    {lit_pack}",
                    callable_hit_context(gradient),
                )
            };
            unit.code = format!(r#"import lit_call;
import vork_prelude;
import program_{tag};
import material;
import vork;
{mesh_imports}
[shader("callable")] void path_material(inout LitCall data) {{
    #ifdef VORK_MESH_SURFACE_CALLS
    float4 a[{c}] = {{}};
{mesh_context}
    float4 light[{light_slots}]={{data.bank[9],data.bank[10]{mesh_direction}}};
    float4 result[{k}];
    vork_lit_{tag}(a,data.header.x,light,result);
    #else
    #ifdef VORK_HIT_ATTRIBUTE_TABLE
    attribute_buffer=data.buffer;
    attribute_count=data.count;
    attribute_instance_row=data.instance_row;
    attribute_corner=data.corner;
    attribute_weights=data.weights;
    attribute_db=data.db;
    attribute_surface_gradient=data.surface_gradient!=0u;
    #elif VORK_ATTRIBUTES > 0
    attribute_instance_row=data.header.z;
    [ForceUnroll] for(uint i=0;i<VORK_ATTRIBUTES;i++) {{
        material_attributes[i]=data.attributes[i];
        material_attribute_dx[i]=data.attributes[i+VORK_ATTRIBUTES];
        material_attribute_dy[i]=data.attributes[i+2*VORK_ATTRIBUTES];
    }}
    #endif
    material_texture_scale=asfloat(data.header.y);
    float4 context[{c}];
    [ForceUnroll] for(uint i=0u;i<{c}u;i++) context[i]=data.bank[i];
    float4 light[{light_slots}]={{data.bank[{c}],data.bank[{c}+1]{context_direction}}};
    float4 result[{k}];
    vork_path_wavelength=vork_shading_context(context).wavelength;
    vork_lit_{tag}(context,data.header.x,light,result);
    #endif
    [ForceUnroll] for(uint i=0u;i<{k}u;i++) data.bank[i]=result[i];
}}
"#);
            if program.capabilities.dependencies.trace {
                unit.code.push_str(QUERY_PROVIDER);
            }
            units.push(Some(unit));
        }
        if let Some(dispatch) = dispatch { dispatch.finish(&mut shell)?; }
        Ok((shell,units))
    }
}

const QUERY_PROVIDER: &str = r#"
import geometric_trace;
[[vk::binding(11,0)]] RaytracingAccelerationStructure query_scene : register(t6);
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<RayGeometry>(RayGeometry(mesh_words,mesh_buffers),query_scene,origin,direction,minimum,maximum,mask,object);
}
"#;

#[cfg(test)]
mod direct_bank_tests {
    use super::*;

    #[test]
    fn direct_bank_path_material_omits_hit_reconstruction_while_uv_material_retains_it() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = abi();
        let pos_src = "import vork;\nstruct Inputs { float gain = 1.; };\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; c.base_color = ctx.POSITION * inputs.gain + ctx.NORMAL * 0.1; return c; }";
        let uv_src = "import vork;\nstruct Inputs { float gain = 1.; };\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; c.base_color = float3(ctx.TEXCOORD_0, 0.) * inputs.gain; return c; }";
        let pos = compiler.compile_surface(&abi, pos_src, std::path::Path::new("pos.slang"), "pos")?;
        let uv = compiler.compile_surface(&abi, uv_src, std::path::Path::new("uv.slang"), "uv")?;
        assert!(!pos.capabilities.dependencies.hit_reconstruction);
        assert!(uv.capabilities.dependencies.hit_reconstruction);

        let mut programs = Programs::default();
        programs.compiled.push(pos.into());
        programs.compiled.push(uv.into());
        let (_, units) = programs.path_stages(None, false, false)?;
        let pos_unit = units[0].as_ref().context("position path_material unit")?;
        let uv_unit = units[1].as_ref().context("uv path_material unit")?;

        assert!(!pos_unit.code.contains("implicit_scene"));
        assert!(!pos_unit.code.contains("field_point("));
        assert!(!pos_unit.code.contains("triangle_point<"));
        assert!(pos_unit.code.contains("data.bank[8].xyz"));
        assert!(pos_unit.code.contains("data.bank[6].xyz"));

        assert!(uv_unit.code.contains("implicit_scene"));
        assert!(uv_unit.code.contains("field_point("));
        assert!(uv_unit.code.contains("triangle_point<false>("));
        Ok(())
    }

    #[test]
    fn direct_emission_callable_skips_surface_at_and_hit_triangle_when_direct() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = abi();
        let direct_src = "import vork;\nstruct Inputs { float gain = 20.; };\nBlend surface(ShadingContext ctx, Inputs inputs) { Closure t = {}; t.geometry_opacity = 0.; Closure e = {}; e.emission_color = abs(reflect(-ctx.incoming, ctx.NORMAL)); e.emission_luminance = inputs.gain; return blend(t, e, ctx.front_facing ? 0. : 1.); }";
        let sky_src = "import vork;\nstruct Inputs { Image sky; float gain = 20.; };\nBlend surface(ShadingContext ctx, Inputs inputs) { Closure t = {}; t.geometry_opacity = 0.; float3 r = reflect(-ctx.incoming, ctx.NORMAL); Closure e = {}; e.emission_color = sample(inputs.sky, float2(r.x, r.y), ctx).rgb; e.emission_luminance = inputs.gain; return blend(t, e, ctx.front_facing ? 0. : 1.); }";
        let uv_src = "import vork;\nstruct Inputs { float gain = 5.; };\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; c.emission_color = float3(ctx.TEXCOORD_0, 1.); c.emission_luminance = inputs.gain; return c; }";
        let direct = compiler.compile_surface(&abi, direct_src, std::path::Path::new("direct_em.slang"), "directem")?;
        let sky = compiler.compile_surface(&abi, sky_src, std::path::Path::new("sky_em.slang"), "skyem")?;
        let uv = compiler.compile_surface(&abi, uv_src, std::path::Path::new("uv_em.slang"), "uvem")?;
        assert!(!direct.capabilities.dependencies.hit_reconstruction);
        assert!(sky.capabilities.dependencies.hit_reconstruction && !sky.capabilities.dependencies.zero_footprint_hit_reconstruction);
        assert!(uv.capabilities.dependencies.hit_reconstruction && uv.capabilities.dependencies.zero_footprint_hit_reconstruction);

        let mut programs = Programs::default();
        programs.compiled.push(direct.into());
        programs.compiled.push(sky.into());
        programs.compiled.push(uv.into());
        programs.instances.insert("direct".into(), 0);
        programs.instances.insert("sky".into(), 1);
        programs.instances.insert("uv".into(), 2);
        let slots = programs.callable_slots();
        let (_, units) = programs.path_stages(None, false, false)?;
        let direct_em = units[slots[0][1] as usize].as_ref().context("direct emission unit")?;
        let sky_em = units[slots[1][1] as usize].as_ref().context("sky emission unit")?;
        let uv_em = units[slots[2][1] as usize].as_ref().context("uv emission unit")?;

        assert!(!direct_em.code.contains("surface_at<"), "direct emission must bypass surface_at");
        assert!(!direct_em.code.contains("emitter_mesh_first_lobe"), "direct emission must bypass emitter_mesh_first_lobe");
        assert!(direct_em.code.contains("emission_direct_fallback"), "direct emission uses lean triangle path");
        assert!(direct_em.code.contains("hit_ordinary_triangle_surface<"), "direct emission must use shared ordinary-triangle accessor");
        assert!(!direct_em.code.contains("REG_HIT_TRIANGLE_ADDRESS"), "direct emission must not duplicate triangle record layout");
        assert!(direct_em.code.contains("vork_surface_directem("));

        assert!(sky_em.code.contains("emission_full_fallback("), "zero-footprint sky portal uses lean path + full fallback");
        assert!(!sky_em.code.contains("MaterialRecord"), "emission_full_fallback must not reference undefined MaterialRecord");
        assert!(sky_em.code.contains("vork_surface_skyem("));

        assert!(!uv_em.code.contains("surface_at<"), "uv unlayered emission must bypass surface_at");
        assert!(uv_em.code.contains("vork_surface_uvem("));
        Ok(())
    }

    #[test]
    fn direct_coverage_callable_and_closest_coverage_compile_without_surface_at_or_shadow_terminator() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = abi();
        let direct_cov_src = "import vork;\nstruct Inputs { float cut = 0.5; };\nBlend surface(ShadingContext ctx, Inputs inputs) { Closure a = {}; a.geometry_opacity = 0.; Closure b = {}; b.base_color = ctx.POSITION; b.geometry_opacity = inputs.cut; return blend(a, b, ctx.front_facing ? 1. : 0.25); }";
        let uv_cov_src = "import vork;\nstruct Inputs { Image img; };\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; c.base_color = float3(ctx.TEXCOORD_0, 0.); c.geometry_opacity = sample(inputs.img, ctx.TEXCOORD_0, ctx).a; return c; }";
        let mut direct_cov = compiler.compile_surface(&abi, direct_cov_src, std::path::Path::new("direct_cov.slang"), "directcov")?;
        let mut uv_cov = compiler.compile_surface(&abi, uv_cov_src, std::path::Path::new("uv_cov.slang"), "uvcov")?;
        direct_cov.install_identity = Some(compiler.prepare_program(&abi, direct_cov_src, std::path::Path::new("direct_cov.slang"))?.receipt());
        uv_cov.install_identity = Some(compiler.prepare_program(&abi, uv_cov_src, std::path::Path::new("uv_cov.slang"))?.receipt());
        assert!(!direct_cov.capabilities.dependencies.hit_reconstruction);
        assert!(uv_cov.capabilities.dependencies.hit_reconstruction);

        let mut programs = Programs::default();
        programs.compiled.push(direct_cov.into());
        programs.compiled.push(uv_cov.into());
        programs.instances.insert("direct".into(), 0);
        programs.instances.insert("uv".into(), 1);
        let slots = programs.callable_slots();
        let (_, units) = programs.path_stages(None, false, false)?;
        let direct_unit = units[slots[0][0] as usize].as_ref().context("direct coverage unit")?;
        let uv_unit = units[slots[1][0] as usize].as_ref().context("uv coverage unit")?;

        for (label, unit) in [("direct", direct_unit), ("uv", uv_unit)] {
            assert!(!unit.code.contains("surface_at<"), "{label} coverage must bypass surface_at");
            assert!(!unit.code.contains("hit_surface<"), "{label} coverage must bypass hit_surface");
            assert!(!unit.code.contains("import emitter_mesh"), "{label} coverage must not import emitter_mesh");
            assert!(!unit.code.contains("import implicit_scene"), "{label} coverage must not import implicit_scene");
            assert!(!unit.code.contains("import gaussian_geometry"), "{label} coverage must not import gaussian_geometry");
        }
        assert!(direct_unit.code.contains("coverage_direct_fallback"));
        assert!(direct_unit.code.contains("hit_ordinary_triangle_surface<"), "direct coverage must use shared ordinary-triangle accessor");
        assert!(!direct_unit.code.contains("REG_HIT_TRIANGLE_ADDRESS"), "direct coverage must not duplicate triangle record layout");
        assert!(uv_unit.code.contains("triangle_point<false>("));

        // Verify Metal Slang codegen compiles direct coverage, triangle-only SurfaceCall, and closest_coverage.
        let mut scene = crate::slang_forward::SlangScene::default();
        scene.mesh_surface_calls = true;
        scene.hit_attribute_table = true;
        scene.no_points = true;
        scene.procedural_hits = false;
        scene.path_fields = false;
        scene.native_triangle_closest = true;
        scene.closest_filter_programs = [1u32, 2u32].into_iter().collect();
        let dir = tempfile::tempdir()?;
        let target = crate::slang_forward::PathTarget::metal_for_test(dir.path());
        let surface_units = scene.path_stage_units(&target, &programs, crate::slang_forward::AUTHORED_SURFACE_STAGE, false, None, false)?;
        let uv_surface_msl = std::str::from_utf8(&surface_units[2].bytes)?;
        for dead in ["shadow_terminator_geometry", "gaussian_local_triangle", "field_point", "hit_point_row_vertex"] {
            assert!(!uv_surface_msl.contains(dead), "triangle-only SurfaceCall MSL retained dead {dead}");
        }
        let direct_cov_msl = std::str::from_utf8(&surface_units[slots[0][0] as usize + 1].bytes)?;
        let uv_cov_msl = std::str::from_utf8(&surface_units[slots[1][0] as usize + 1].bytes)?;
        for (label, msl) in [("direct_cov", direct_cov_msl), ("uv_cov", uv_cov_msl)] {
            for dead in ["surface_at", "material_closure", "shadow_terminator_geometry", "surface_normal", "vork_ggx_normal_inverse"] {
                assert!(!msl.contains(dead), "{label} MSL retained dead {dead}");
            }
        }
        let closest_units = scene.path_stage_units(&target, &programs, crate::slang_forward::CLOSEST_STAGE, false, None, false)?;
        let coverage_msl = std::str::from_utf8(&closest_units[1].bytes)?;
        for dead in ["surface_at", "material_closure", "shadow_terminator_geometry", "surface_normal", "vork_ggx_normal_inverse"] {
            assert!(!coverage_msl.contains(dead), "closest_coverage MSL retained dead {dead}");
        }

        // Verify real Metal path_material compiles actually hit CheckedImport::Native (fresh -> reused, never ordinary fallback).
        let fresh_dir = tempfile::tempdir()?;
        let fresh_target = crate::slang_forward::PathTarget::metal_for_test(fresh_dir.path());
        let mat_a_src = "import vork;\nstruct Inputs { float3 tint = float3(1., 0., 0.); };\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; c.base_color = inputs.tint + ctx.POSITION * 0.1; return c; }";
        let mat_b_src = "import vork;\nstruct Inputs { Image img; };\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; c.base_color = sample(inputs.img, ctx.TEXCOORD_0, ctx).rgb; return c; }";
        let mut mat_a = compiler.compile_surface(&abi, mat_a_src, std::path::Path::new("mat_a.slang"), "mata")?;
        let mut mat_b = compiler.compile_surface(&abi, mat_b_src, std::path::Path::new("mat_b.slang"), "matb")?;
        mat_a.install_identity = Some(compiler.prepare_program(&abi, mat_a_src, std::path::Path::new("mat_a.slang"))?.receipt());
        mat_b.install_identity = Some(compiler.prepare_program(&abi, mat_b_src, std::path::Path::new("mat_b.slang"))?.receipt());
        let mut single_a = Programs::default();
        single_a.compiled.push(mat_a.into());
        single_a.instances.insert("a".into(), 0);
        let mut single_b = Programs::default();
        single_b.compiled.push(mat_b.into());
        single_b.instances.insert("b".into(), 0);
        let dummy = vec![
            crate::passes::path::StageCode::new(Vec::new(), true),
            crate::passes::path::StageCode::new(Vec::new(), false),
        ];
        let (_, route_a) = vork_slang::checked_route(|| {
            scene.path_stage_units(&fresh_target, &single_a, crate::slang_forward::AUTHORED_SURFACE_STAGE, false, Some((&dummy, &[1])), false)
        })?;
        let (_, route_b) = vork_slang::checked_route(|| {
            scene.path_stage_units(&fresh_target, &single_b, crate::slang_forward::AUTHORED_SURFACE_STAGE, false, Some((&dummy, &[1])), false)
        })?;
        assert_eq!(
            std::str::from_utf8(&route_a)?,
            "fresh",
            "first Metal path_material fell back instead of starting checked native session"
        );
        assert_eq!(
            std::str::from_utf8(&route_b)?,
            "reused",
            "second Metal path_material did not reuse checked native session"
        );
        Ok(())
    }

    #[test]
    fn surface_and_lit_callables_share_hit_reconstruction_and_direct_bank_layout() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = abi();
        let direct_src = "import vork;\nstruct Inputs {};\nClosure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = ctx.POSITION * 0.1 + ctx.NORMAL * 0.5; return c; }\nClosure lit(ShadingContext ctx, Inputs i, Lighting l) { return unlit(l.color + ctx.NORMAL * 0.25); }";
        let hit_src = "import vork;\nstruct Inputs {};\nClosure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = float3(ctx.TEXCOORD_0, ctx.unperturbed_normal.z); return c; }\nClosure lit(ShadingContext ctx, Inputs i, Lighting l) { return unlit(float3(ctx.TEXCOORD_0, ctx.NORMAL.z) + l.direct * 0.1); }";
        let mut direct = compiler.compile_surface(&abi, direct_src, std::path::Path::new("direct_lit.slang"), "directlit")?;
        let mut hit = compiler.compile_surface(&abi, hit_src, std::path::Path::new("hit_lit.slang"), "hitlit")?;
        direct.install_identity = Some(compiler.prepare_program(&abi, direct_src, std::path::Path::new("direct_lit.slang"))?.receipt());
        hit.install_identity = Some(compiler.prepare_program(&abi, hit_src, std::path::Path::new("hit_lit.slang"))?.receipt());
        assert!(!direct.capabilities.dependencies.hit_reconstruction);
        assert!(direct.capabilities.lit);
        assert!(hit.capabilities.dependencies.hit_reconstruction);
        assert!(hit.capabilities.lit);

        let mut programs = Programs::default();
        programs.compiled.push(direct.into());
        programs.compiled.push(hit.into());
        programs.instances.insert("direct".into(), 0);
        programs.instances.insert("hit".into(), 1);
        let slots = programs.callable_slots();
        let (shell, units) = programs.path_stages(None, false, false)?;

        let direct_surface = units[0].as_ref().context("direct surface unit")?;
        let hit_surface = units[1].as_ref().context("hit surface unit")?;
        let direct_lit = units[slots[0][2] as usize].as_ref().context("direct lit unit")?;
        let hit_lit = units[slots[1][2] as usize].as_ref().context("hit lit unit")?;

        let shared_direct = callable_direct_bank_context(&pack_direct_bank_context(&abi));
        for (label, unit) in [("direct_surface", direct_surface), ("direct_lit", direct_lit)] {
            assert!(unit.code.contains(&shared_direct), "{label} must use shared direct-bank unpack");
            assert!(!unit.code.contains("field_point("), "{label} must omit field hit reconstruction");
            assert!(!unit.code.contains("triangle_point<"), "{label} must omit triangle hit reconstruction");
        }

        let shared_hit = callable_hit_context(false);
        assert!(hit_surface.code.contains(&shared_hit), "surface unit must embed shared hit/context block");
        assert!(hit_lit.code.contains(&shared_hit), "lit unit must embed shared hit/context block");
        assert!(hit_surface.code.contains("s.closure.geometry_normal=data.bank[6].xyz;"));
        assert!(!hit_surface.code.contains("s.normal=data.bank[6].xyz;"));
        assert!(hit_lit.code.contains("s.normal=data.bank[6].xyz;"));
        assert!(!hit_lit.code.contains("s.closure.geometry_normal=data.bank[6].xyz;"));

        assert!(shell.code.contains(&pack_mesh_call_bank("s.closure.geometry_normal")));
        assert!(shell.code.contains(&pack_mesh_call_bank("s.normal")));

        // Verify Slang compiles both surface and lit callable units with field + mesh paths enabled.
        let mut scene = crate::slang_forward::SlangScene::default();
        scene.mesh_surface_calls = true;
        scene.hit_attribute_table = true;
        scene.path_fields = true;
        scene.procedural_hits = true;
        scene.native_curves = true;
        let dir = tempfile::tempdir()?;
        let target = crate::slang_forward::PathTarget::metal_for_test(dir.path());
        let compiled = scene.path_stage_units(&target, &programs, crate::slang_forward::AUTHORED_SURFACE_STAGE, false, None, false)?;
        for (label, index) in [
            ("direct_surface", 1usize),
            ("hit_surface", 2usize),
            ("direct_lit", slots[0][2] as usize + 1),
            ("hit_lit", slots[1][2] as usize + 1),
        ] {
            let msl = std::str::from_utf8(&compiled[index].bytes)?;
            assert!(msl.contains("path_material"), "{label} failed to emit callable MSL");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn emission_native_module_matches_regular_replay_radiance_and_opacity() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let compiler = Compiler::discover();
        let abi = abi();
        let blend_src = r#"import vork;
struct Inputs {};
Blend surface(ShadingContext ctx, Inputs inputs) {
    if (ctx.POSITION.x < -1.5) {
        return add(unlit(float3(2., 1., 0.5), 0.3), unlit(float3(0.5, 2., 1.), 0.4));
    }
    if (ctx.POSITION.x < -0.5) {
        return blend(unlit(float3(2., 3., 4.), 0.), unlit(float3(5., 6., 7.), 0.), 0.4);
    }
    Closure a = unlit(float3(1.4, 0.2, 0.1), 0.55);
    a.emission_luminance = 4.;
    Closure b = unlit(float3(0.1, 1.1, 0.35), 0.85);
    b.emission_luminance = 3.;
    Closure c = unlit(float3(0.2, 0.4, 1.5), 0.70);
    c.emission_luminance = 5.;
    float t = saturate(ctx.NORMAL.y * 0.5 + 0.5);
    float mix_w = ctx.front_facing ? 0.35 : 0.70;
    Blend shared = blend(a, b, t);
    return blend(add(shared, shared), c, mix_w);
}"#;
        let program = compiler.compile_surface(&abi, blend_src, std::path::Path::new("em_replay.slang"), "emreplay")?;
        assert!(program.capabilities.lobes && !program.capabilities.coat && !program.capabilities.fuzz);

        let em_color = closure_field_expr(&abi, "emission_color")?;
        let em_lum = closure_field_expr(&abi, "emission_luminance")?;
        let em_opacity = closure_field_expr(&abi, "geometry_opacity")?;
        let (c, k) = (abi.context_vec4s(), abi.closure_vec4s());
        let pack = abi.pack_context_slang(|name, _| {
            let value = match name {
                "POSITION" => "pos",
                "NORMAL" => "normal",
                "front_facing" => "front",
                _ => return None,
            };
            Some(value.to_owned())
        });
        let material_stub = r#"module material;
public StructuredBuffer<uint> material_words;
public float4 material_image(uint slot, float2 uv, float2 ddx, float2 ddy) { return float4(1.); }
public struct MaterialAttribute { public float4 value; public float4 dx; public float4 dy; };
public MaterialAttribute material_attribute_sample(uint slot) { MaterialAttribute a = {}; return a; }
public float4 material_attribute(uint slot, uint differential) { return float4(0.); }
public uint4 material_instance_words(uint slot) { return uint4(0u); }
"#;
        let frame_stub = r#"module frame;
public struct ObjectRecord { public uint reserved; };
public static const ObjectRecord objects[1] = {{0u}};
public float4x4 object_model(uint i) { return float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1); }
public float4x4 object_normal(uint i) { return float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1); }
public struct FrameUniforms { public float4x4 view; public float4x4 vp; };
public static const FrameUniforms frame = { float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1), float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1) };
"#;
        let run = |vork_module: &str, sum_all_lobes: bool| -> Result<Vec<[f32; 4]>> {
            let eval_body = if sum_all_lobes {
                format!(
                    "float3 emitted = float3(0.); float3 first_lobe = float3(0.); float opacity = 0.; float lobe_count = 1.;\n\
                     for (uint lobe = 0u; lobe < 16u; ++lobe) {{\n\
                         float4 r[{k}] = {{}}; float4 lobes = float4(1., 1., -1., 1.);\n\
                         vork_surface_emreplay(a, 0u, lobe, 0., r, lobes);\n\
                         float3 lobe_em = ({em_color}) * ({em_lum}) * lobes.x;\n\
                         emitted += lobe_em;\n\
                         if (lobe == 0u) {{ first_lobe = lobe_em; opacity = clamp({em_opacity}, 0., 1.); lobe_count = lobes.y; }}\n\
                         if (lobe + 1u >= uint(lobes.y)) break;\n\
                     }}"
                )
            } else {
                // Production MeshEmissionCall evaluates only lobe 0 once when emission_native_module is active.
                format!(
                    "float4 r[{k}] = {{}}; float4 lobes = float4(1., 1., -1., 1.);\n\
                     vork_surface_emreplay(a, 0u, 0u, 0., r, lobes);\n\
                     float3 emitted = ({em_color}) * ({em_lum}) * lobes.x;\n\
                     float3 first_lobe = emitted;\n\
                     float opacity = clamp({em_opacity}, 0., 1.);\n\
                     float lobe_count = lobes.y;"
                )
            };
            let driver = format!(
                r#"module driver;
import vork;
import program_emreplay;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result : register(u0);
[shader("compute")][numthreads(1,1,1)] void eval_emission(uint3 id : SV_DispatchThreadID) {{
    static const float3 POSITIONS[6] = {{
        float3(1., 0., 0.), float3(1., 0., 0.), float3(1., 0., 0.),
        float3(1., 0., 0.), float3(-1., 0., 0.), float3(-2., 0., 0.),
    }};
    static const float3 NORMALS[6] = {{
        float3(0., -0.6, 0.8), float3(0., 0.5, 0.8660254), float3(0., 0.5, 0.8660254),
        float3(0., 0.9, 0.4358899), float3(0., 0., 1.), float3(0., 0., 1.),
    }};
    static const bool FRONTS[6] = {{ true, true, false, false, true, true }};
    float3 pos = POSITIONS[id.x];
    float3 normal = NORMALS[id.x];
    bool front = FRONTS[id.x];
    float4 a[{c}] = {{}};
    {pack}
    {eval_body}
    result[id.x * 2u] = float4(emitted, opacity);
    result[id.x * 2u + 1u] = float4(lobe_count, first_lobe);
}}
"#
            );
            let mut modules: Vec<(&str, &str)> = vec![
                ("program_trace", include_str!("../../../vork-slang/src/trace_types.slang")),
                ("material", material_stub),
                ("frame", frame_stub),
                ("vork_coordinates", include_str!("../../../vork-slang/src/vork_coordinates.slang")),
                ("vork", vork_module),
                ("program_emreplay", program.slang.as_str()),
                ("driver", driver.as_str()),
            ];
            let metal = renderer.adapter_info.backend == wgpu::Backend::Metal;
            let (_, target, flags) = if metal {
                crate::forward_variant::METAL_TARGET
            } else {
                crate::forward_variant::SPIRV_TARGET
            };
            let mut args = vec!["-target", target];
            args.extend_from_slice(crate::forward_variant::SLANG_FLAGS);
            args.extend_from_slice(flags);
            let code = compiler.compile_modules(&modules, "driver", &[("eval_emission", "compute")], &args)?;
            let msl = metal.then(|| std::str::from_utf8(&code)).transpose()?;
            let shader = crate::native::module(
                &renderer.device,
                "emission replay verification",
                (!metal).then_some(code.as_slice()),
                msl,
                (1, 1, 1),
                wgpu::ShaderMathMode::Fast,
            );
            let entries = [crate::pipelines::buffer_entry(
                0,
                wgpu::ShaderStages::COMPUTE,
                wgpu::BufferBindingType::Storage { read_only: false },
            )];
            let bind_layout = renderer.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
            let pipe_layout = renderer.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bind_layout)],
                immediate_size: 0,
            });
            let pipeline = renderer.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&pipe_layout),
                module: &shader,
                entry_point: Some("eval_emission"),
                compilation_options: Default::default(),
                cache: None,
            });
            renderer.errors.check()?;
            let rows = 12u64;
            let bytes = rows * 16;
            let d = &renderer.device;
            let output = d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bind_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: output.as_entire_binding(),
                }],
            });
            let mut encoder = d.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(6, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
            let submission = renderer.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            readback.map_async(wgpu::MapMode::Read, .., move |v| {
                let _ = tx.send(v);
            });
            d.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })?;
            rx.recv()??;
            let values = bytemuck::cast_slice(&readback.get_mapped_range(..)).to_vec();
            readback.unmap();
            let _ = &mut modules;
            Ok(values)
        };

        let emission_rows = run(&abi.emission_native_module(), false)?;
        let regular_rows = run(&abi.native_module(), true)?;

        let expected_case = |ny: f64, front: bool| -> [f64; 4] {
            let t = (ny * 0.5 + 0.5).clamp(0., 1.);
            let mix_w = if front { 0.35 } else { 0.70 };
            let wa = 2. * (1. - mix_w) * (1. - t);
            let wb = 2. * (1. - mix_w) * t;
            let wc = mix_w;
            let (oa, ob, oc) = (0.55, 0.85, 0.70);
            let transparency = wa * (1. - oa) + wb * (1. - ob) + wc * (1. - oc);
            let opacity = 1. - transparency.min(1.);
            let ea = [1.4 * 4., 0.2 * 4., 0.1 * 4.];
            let eb = [0.1 * 3., 1.1 * 3., 0.35 * 3.];
            let ec = [0.2 * 5., 0.4 * 5., 1.5 * 5.];
            let mut rgb = [0.; 3];
            for ch in 0..3 {
                rgb[ch] = if opacity > 0. {
                    (wa * oa * ea[ch] + wb * ob * eb[ch] + wc * oc * ec[ch]) / opacity
                } else {
                    0.
                };
            }
            [rgb[0], rgb[1], rgb[2], opacity]
        };
        let analytical = [
            expected_case(-0.6, true),
            expected_case(0.5, true),
            expected_case(0.5, false),
            expected_case(0.9, false),
            [0., 0., 0., 0.],
            [0., 0., 0., 0.],
        ];

        for i in 0..6 {
            let em = emission_rows[i * 2];
            let em_count = emission_rows[i * 2 + 1][0];
            let reg = regular_rows[i * 2];
            let reg_count = regular_rows[i * 2 + 1][0];
            assert_eq!(em_count, 1.0, "case {i}: emission_native_module must collapse Blend to 1 lobe, got {em_count}");
            if i < 4 {
                assert_eq!(reg_count, 5.0, "case {i}: regular replay should see 5 leaves, got {reg_count}");
                let first_only = &regular_rows[i * 2 + 1][1..4];
                let max_lobe_loss = (0..3)
                    .map(|ch| (first_only[ch] - reg[ch]).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_lobe_loss > 0.5,
                    "case {i}: fixture must lose significant radiance if evaluated first-lobe-only without emission replacement (first={first_only:?}, full={reg:?})"
                );
            }
            for ch in 0..4 {
                assert!(
                    em[ch].is_finite() && reg[ch].is_finite(),
                    "case {i} ch {ch}: non-finite emission={em:?}, regular={reg:?}"
                );
                assert!(
                    (em[ch] - reg[ch]).abs() < 1e-4,
                    "case {i} ch {ch}: emission_native_module {em:?} != regular replay {reg:?}"
                );
                assert!(
                    (f64::from(em[ch]) - analytical[i][ch]).abs() < 1e-4,
                    "case {i} ch {ch}: emission_native_module {em:?} != analytical {:?}",
                    analytical[i]
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn direct_emission_callable_branches_match_regular_replay_radiance_and_opacity() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let compiler = Compiler::discover();
        let abi = abi();

        // Branch 1 (!zero_footprint_hit_reconstruction): normal-dependent multi-lobe partially transparent Blend.
        let normal_blend_direct = r#"import vork;
struct Inputs { float gain = 6.; };
Blend surface(ShadingContext ctx, Inputs inputs) {
    float t = saturate(dot(ctx.NORMAL, ctx.incoming) * 0.6 + 0.25);
    Closure a = unlit(float3(1.4, 0.2, 0.1), 0.35);
    a.emission_luminance = inputs.gain;
    Closure b = unlit(float3(0.1, 1.1, 0.4), 0.85);
    b.emission_luminance = inputs.gain * 0.75;
    Closure c = unlit(float3(0.2, 0.3, 1.6), 0.60);
    c.emission_luminance = inputs.gain * 1.25;
    return blend(blend(a, b, t), c, ctx.front_facing ? 0.35 : 0.70);
}"#;
        let normal_blend_ref = r#"import vork;
struct Inputs { float gain = 6.; float coat_gate = 0.; };
Blend surface(ShadingContext ctx, Inputs inputs) {
    float t = saturate(dot(ctx.NORMAL, ctx.incoming) * 0.6 + 0.25);
    Closure a = unlit(float3(1.4, 0.2, 0.1), 0.35);
    a.emission_luminance = inputs.gain;
    a.coat_weight = inputs.coat_gate;
    Closure b = unlit(float3(0.1, 1.1, 0.4), 0.85);
    b.emission_luminance = inputs.gain * 0.75;
    Closure c = unlit(float3(0.2, 0.3, 1.6), 0.60);
    c.emission_luminance = inputs.gain * 1.25;
    return blend(blend(a, b, t), c, ctx.front_facing ? 0.35 : 0.70);
}"#;

        // Branch 2 (zero_footprint_hit_reconstruction): UV-dependent partially transparent Closure.
        let uv_closure_direct = r#"import vork;
struct Inputs { float gain = 5.; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    float2 uv = ctx.TEXCOORD_0;
    Closure c = unlit(float3(0.2 + 1.2 * uv.x, 0.3 + 0.9 * uv.y, 1.1 - 0.7 * uv.x), 0.35 + 0.5 * uv.y);
    c.emission_luminance = inputs.gain;
    return c;
}"#;
        let uv_closure_ref = r#"import vork;
struct Inputs { float gain = 5.; float coat_gate = 0.; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    float2 uv = ctx.TEXCOORD_0;
    Closure c = unlit(float3(0.2 + 1.2 * uv.x, 0.3 + 0.9 * uv.y, 1.1 - 0.7 * uv.x), 0.35 + 0.5 * uv.y);
    c.emission_luminance = inputs.gain;
    c.coat_weight = inputs.coat_gate;
    return c;
}"#;

        // Branch 2 + emission_native_module: UV-dependent multi-lobe partially transparent Blend.
        let uv_blend_direct = r#"import vork;
struct Inputs { float gain = 5.; };
Blend surface(ShadingContext ctx, Inputs inputs) {
    float2 uv = ctx.TEXCOORD_0;
    Closure a = unlit(float3(1.3, 0.2, 0.1), 0.35);
    a.emission_luminance = inputs.gain;
    Closure b = unlit(float3(0.1, 0.7 + 0.6 * uv.y, 1.4), 0.80);
    b.emission_luminance = inputs.gain * 0.85;
    return blend(a, b, saturate(0.2 + 0.6 * uv.x));
}"#;
        let uv_blend_ref = r#"import vork;
struct Inputs { float gain = 5.; float coat_gate = 0.; };
Blend surface(ShadingContext ctx, Inputs inputs) {
    float2 uv = ctx.TEXCOORD_0;
    Closure a = unlit(float3(1.3, 0.2, 0.1), 0.35);
    a.emission_luminance = inputs.gain;
    a.coat_weight = inputs.coat_gate;
    Closure b = unlit(float3(0.1, 0.7 + 0.6 * uv.y, 1.4), 0.80);
    b.emission_luminance = inputs.gain * 0.85;
    return blend(a, b, saturate(0.2 + 0.6 * uv.x));
}"#;

        // Verify each candidate actually enters the intended callable branch and each reference uses regular replay.
        let check_route = |src: &str, tag: &str, expect_direct: bool, expect_zero_fp_hit: bool, expect_lobes: bool| -> Result<()> {
            let compiled = compiler.compile_surface(&abi, src, std::path::Path::new(&format!("{tag}.slang")), tag)?;
            assert_eq!(compiled.capabilities.lobes, expect_lobes, "{tag}: lobes");
            assert_eq!(compiled.capabilities.dependencies.zero_footprint_hit_reconstruction, expect_zero_fp_hit, "{tag}: zero_footprint_hit_reconstruction");
            assert!(compiled.capabilities.constant_emission.is_none(), "{tag}: must not fold to constant emission");
            let mut programs = Programs::default();
            programs.compiled.push(compiled.into());
            programs.instances.insert(tag.into(), 0);
            let slots = programs.callable_slots();
            let (_, units) = programs.path_stages(None, false, false)?;
            let em = units[slots[0][1] as usize].as_ref().context("emission callable unit")?;
            if expect_direct {
                assert!(!em.code.contains("surface_at<"), "{tag}: expected direct emission branch");
                assert_eq!(em.code.contains("emission_direct_fallback"), !expect_zero_fp_hit, "{tag}: lean branch mismatch");
            } else {
                assert!(em.code.contains("surface_at<"), "{tag}: reference must use regular replay");
                assert!(
                    em.code.contains(if expect_lobes { "emitter_mesh_sum<" } else { "emitter_mesh_first_lobe<" }),
                    "{tag}: reference must use regular emitter sum"
                );
            }
            Ok(())
        };
        check_route(normal_blend_direct, "nbdir", true, false, true)?;
        check_route(normal_blend_ref, "nbref", false, false, true)?;
        check_route(uv_closure_direct, "uvcdir", true, true, false)?;
        check_route(uv_closure_ref, "uvcref", false, true, false)?;
        check_route(uv_blend_direct, "uvbdir", true, true, true)?;
        check_route(uv_blend_ref, "uvbref", false, true, true)?;

        // Render two 48x16 (3-column, aspect 3:1, ortho_scale 2 => x in [-3,3], y in [-1,1]) scenes
        // per variant so all three emitters run in one install per view:
        // - Column 0 (x in [-3,-1]): normal-dependent multi-lobe Blend (Branch 1)
        // - Column 1 (x in [-1, 1]): UV-dependent Closure (Branch 2)
        // - Column 2 (x in [ 1, 3]): UV-dependent multi-lobe Blend (Branch 2 + emission_native_module)
        // 1) NEE receiver view: diffuse white receivers at z=0 lit by emitters at z=1.5 facing -Z (q.point.zw == 0),
        //    separated by opaque black walls at x=-1 and x=+1 so each booth sees only its own emitter.
        // 2) Direct view: camera looking at partially transparent emitters at z=0 over a colored backdrop at z=-1.
        let render_columns = |sources: [&str; 3], inputs: serde_json::Value, direct_view: bool, seed: u32| -> Result<[[f64; 3]; 3]> {
            let centers = [-2.0f32, 0.0, 2.0];
            let n0 = glam::Vec3::new(-0.35, -0.25, -1.0).normalize().to_array();
            let n1 = glam::Vec3::new(-0.35, 0.25, -1.0).normalize().to_array();
            let n2 = glam::Vec3::new(0.35, 0.25, -1.0).normalize().to_array();
            let n3 = glam::Vec3::new(0.35, -0.25, -1.0).normalize().to_array();
            let nf0 = glam::Vec3::new(-0.35, -0.25, 1.0).normalize().to_array();
            let nf1 = glam::Vec3::new(0.35, -0.25, 1.0).normalize().to_array();
            let nf2 = glam::Vec3::new(0.35, 0.25, 1.0).normalize().to_array();
            let nf3 = glam::Vec3::new(-0.35, 0.25, 1.0).normalize().to_array();

            let mut buffers = serde_json::Map::new();
            let mut geometry = serde_json::Map::new();
            let mut programs = serde_json::Map::new();
            let mut materials = serde_json::Map::new();
            let mut nodes = Vec::new();
            buffers.insert("idx".into(), serde_json::json!({"type": "u32", "data": [0, 1, 2, 0, 2, 3]}));
            for (col, (&cx, &src)) in centers.iter().zip(&sources).enumerate() {
                let pname = format!("em{col}");
                programs.insert(pname.clone(), serde_json::json!({"source": src}));
                materials.insert(
                    pname.clone(),
                    serde_json::json!({"program": pname, "inputs": inputs, "double_sided": true, "opacity": "transmittance"}),
                );
                let (x0, x1) = (cx - 0.85, cx + 0.85);
                if direct_view {
                    buffers.insert(format!("ep{col}"), serde_json::json!({"type": "vec3", "data": [[x0, -0.85, 0], [x1, -0.85, 0], [x1, 0.85, 0], [x0, 0.85, 0]]}));
                    buffers.insert(format!("en{col}"), serde_json::json!({"type": "vec3", "data": [nf0, nf1, nf2, nf3]}));
                    buffers.insert(format!("euv{col}"), serde_json::json!({"type": "vec2", "data": [[0, 0], [1, 0], [1, 1], [0, 1]]}));
                } else {
                    buffers.insert(format!("ep{col}"), serde_json::json!({"type": "vec3", "data": [[x0, -0.85, 1.5], [x0, 0.85, 1.5], [x1, 0.85, 1.5], [x1, -0.85, 1.5]]}));
                    buffers.insert(format!("en{col}"), serde_json::json!({"type": "vec3", "data": [n0, n1, n2, n3]}));
                    buffers.insert(format!("euv{col}"), serde_json::json!({"type": "vec2", "data": [[0, 0], [0, 1], [1, 1], [1, 0]]}));
                    buffers.insert(format!("rp{col}"), serde_json::json!({"type": "vec3", "data": [[x0, -0.85, 0], [x1, -0.85, 0], [x1, 0.85, 0], [x0, 0.85, 0]]}));
                    buffers.insert(format!("rn{col}"), serde_json::json!({"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]]}));
                    geometry.insert(format!("recv{col}"), serde_json::json!({"attributes": {"POSITION": format!("rp{col}"), "NORMAL": format!("rn{col}")}, "indices": "idx"}));
                    nodes.push(serde_json::json!({"type": "mesh", "geometry": format!("recv{col}"), "materials": ["receiver"]}));
                }
                geometry.insert(
                    format!("emit{col}"),
                    serde_json::json!({"attributes": {"POSITION": format!("ep{col}"), "NORMAL": format!("en{col}"), "TEXCOORD_0": format!("euv{col}")}, "indices": "idx"}),
                );
                nodes.push(serde_json::json!({"type": "mesh", "geometry": format!("emit{col}"), "materials": [pname]}));
            }
            if direct_view {
                buffers.insert("bp".into(), serde_json::json!({"type": "vec3", "data": [[-4, -2, -1], [4, -2, -1], [4, 2, -1], [-4, 2, -1]]}));
                buffers.insert("bn".into(), serde_json::json!({"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]]}));
                geometry.insert("backdrop".into(), serde_json::json!({"attributes": {"POSITION": "bp", "NORMAL": "bn"}, "indices": "idx"}));
                materials.insert("backdrop".into(), serde_json::json!({"inputs": {"base_weight": 0, "specular_weight": 0, "emission_color": [0.15, 0.35, 0.70], "emission_luminance": 1.0}}));
                nodes.push(serde_json::json!({"type": "mesh", "geometry": "backdrop", "materials": ["backdrop"]}));
            } else {
                materials.insert("receiver".into(), serde_json::json!({"inputs": {"base_weight": 1, "base_color": [1, 1, 1], "specular_weight": 0}}));
                materials.insert("wall".into(), serde_json::json!({"double_sided": true, "inputs": {"base_weight": 0, "specular_weight": 0}}));
                for (wi, wx) in [-1.0f32, 1.0].into_iter().enumerate() {
                    buffers.insert(format!("wp{wi}"), serde_json::json!({"type": "vec3", "data": [[wx, -2, -0.5], [wx, 2, -0.5], [wx, 2, 2.5], [wx, -2, 2.5]]}));
                    buffers.insert(format!("wn{wi}"), serde_json::json!({"type": "vec3", "data": [[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]]}));
                    geometry.insert(format!("wall{wi}"), serde_json::json!({"attributes": {"POSITION": format!("wp{wi}"), "NORMAL": format!("wn{wi}")}, "indices": "idx"}));
                    nodes.push(serde_json::json!({"type": "mesh", "geometry": format!("wall{wi}"), "materials": ["wall"]}));
                }
            }
            nodes.push(serde_json::json!({
                "type": "camera",
                "translation": [0, 0, if direct_view { 2.0 } else { 1.0 }],
                "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 2.0}}
            }));
            let doc = serde_json::json!({
                "version": 2,
                "render": {
                    "resolution": [48, 16],
                    "background": [0, 0, 0],
                    "settings": {"integrator": "path", "samples": 96, "seed": seed, "denoiser": null}
                },
                "buffers": buffers,
                "geometry": geometry,
                "programs": programs,
                "materials": materials,
                "nodes": nodes
            });
            let mut installed = renderer.install(crate::test_scene(doc, std::path::Path::new("."))?, std::path::Path::new("."))?;
            let mut slot = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
            let linear = installed.render_frame(&renderer, &mut slot, 0.)?.linear_rgba.context("linear readback")?;
            let mut means = [[0f64; 3]; 3];
            for col in 0..3 {
                let mut sum = [0f64; 3];
                let mut count = 0u32;
                for y in 2..14 {
                    for x in (col * 16 + 2)..(col * 16 + 14) {
                        let px = linear[y * 48 + x];
                        for ch in 0..3 {
                            assert!(px[ch].is_finite(), "col {col} ({x},{y}) non-finite pixel {px:?}");
                            sum[ch] += f64::from(px[ch]);
                        }
                        count += 1;
                    }
                }
                for ch in 0..3 {
                    means[col][ch] = sum[ch] / f64::from(count);
                }
            }
            Ok(means)
        };

        let direct_sources = [normal_blend_direct, uv_closure_direct, uv_blend_direct];
        let ref_sources = [normal_blend_ref, uv_closure_ref, uv_blend_ref];
        let labels = ["normal_blend", "uv_closure", "uv_blend"];
        for (view_label, direct_view) in [("nee", false), ("direct_view", true)] {
            let actual = render_columns(direct_sources, serde_json::json!({}), direct_view, 7)?;
            let expected = render_columns(ref_sources, serde_json::json!({"coat_gate": 0.0}), direct_view, 13)?;
            for col in 0..3 {
                for ch in 0..3 {
                    assert!(
                        expected[col][ch] > 0.05,
                        "{}_{view_label} ch {ch}: reference radiance unexpectedly dark: {:?}",
                        labels[col],
                        expected[col]
                    );
                    let rel = (actual[col][ch] - expected[col][ch]).abs() / expected[col][ch];
                    assert!(
                        rel < 0.035,
                        "{}_{view_label} ch {ch}: direct emission {:?} diverged from regular replay {:?} (rel {rel:.4})",
                        labels[col],
                        actual[col],
                        expected[col]
                    );
                }
            }
        }
        Ok(())
    }
}
