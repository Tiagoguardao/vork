//! Fixed camera kernel ABI shared by build-time Slang and runtime dispatch.
// One field list owns the upload struct and its Slang declaration.
// Explicit padding aligns the trailing uint4 in both constant-buffer layouts.
macro_rules! camera_config_fields {
    ($consumer:ident) => { $consumer! { materials:u32=>uint, material:u32=>uint, samples:u32=>uint, direct:u32=>uint, diffusion:u32=>uint, aovs:u32=>uint, capacity:u32=>uint, words:u32=>uint, ray_shadows:u32=>uint, lit:u32=>uint, screen:u32=>uint, flags:u32=>uint, transparent:u32=>uint, transmittance_offset:u32=>uint, fibre_light_count:u32=>uint, band:u32=>uint, receiver_record_offset:u32=>uint, seed:u32=>uint, transport_parts:u32=>uint, transport_part:u32=>uint, packet_pixels:u32=>uint, packet_first_pixel:u32=>uint, evaluation_first:u32=>uint, evaluation_group_stride:u32=>uint, spatial_lights:u32=>uint, indirect_words:u32=>uint, band_end:u32=>uint, local_lights:u32=>uint, boundaries:[u32;4]=>uint4, packet_core_rows:[u32;4]=>uint4, transfer_layout:[u32;4]=>uint4 } };
}
#[allow(unused_imports)] // Build-time generator expands the macro locally.
pub(crate) use camera_config_fields;

use std::fmt::Write;
/// Prebuilt visibility variants are an install-time cache, never an admission limit.
// Camera samples and retained-map intervals use ordered arithmetic in shipped
// and runtime variants. Metal carries this contract into its native compiler.
pub const COMPILER_FLAGS: &[&str] = &["-fp-mode", "precise"];

// Triangle ray candidates use table scalars and texture/vertex alpha. The
// fixed interface has no authored casters, refraction, or fibre transport, and
// checks `camera_config.transparent` at runtime so one shipped pipeline serves
// both opaque and transparent-capable provisional fallback bins.
pub const OPAQUE_ATTRIBUTES_ENTRY: &str = "evaluate_opaque_attributes";
pub const SCALAR_COVERAGE_ENTRY: &str = "evaluate_opaque_scalar_coverage";
pub const PREPARED_OPAQUE_SCALAR_COVERAGE_ENTRY: &str = "evaluate_prepared_opaque_scalar_coverage";
pub const PREPARED_OPAQUE_ENTRY: &str = "evaluate_prepared_opaque";
pub const PREPARED_ENTRY: &str = "evaluate_prepared";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraThreads {
    BinWidth,
    Tile8x8,
}

impl CameraThreads {
    #[allow(dead_code)] // Used by build_slang.rs and runtime classification entries.
    pub const fn slang(self) -> &'static str {
        match self {
            Self::BinWidth => "REG_CAMERA_BIN_GROUP_WIDTH,1,1",
            Self::Tile8x8 => "8,8,1",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraKind {
    Evaluate,
    Binning,
    Compose,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraRays {
    /// Compiled for both ray-shadow and non-ray-shadow layouts.
    Both,
    /// Compiled only for the ray-shadow layout (`ray = true`).
    RaysOnly,
    /// Binning never traces rays: compiled once (`ray = false`) and shared across both layouts.
    SharedNoRays,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraBody {
    EvaluateTable,
    EvaluatePrepared,
    EvaluatePreparedOpaque,
    Index,
    Classify,
    Prefix,
    Scatter,
    Compose,
}

/// Typed recipe descriptor for each shipped camera stage, shared by
/// `build_slang.rs` and runtime dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CameraRecipe {
    pub stage: &'static str,
    pub entry: &'static str,
    pub threads: CameraThreads,
    pub lane_index: bool,
    pub kind: CameraKind,
    pub body: CameraBody,
    pub rays: CameraRays,
    /// Omits camera-slot screen/solid refraction (`VORK_CAMERA_OPAQUE`).
    pub opaque: bool,
    /// Specializes opaque-only visibility slots (`VORK_CAMERA_OPAQUE_SLOTS`) and opaque composition.
    pub opaque_slots: bool,
    /// Compact scalar coverage fallback (omits fibre, ray refraction, and prepared hair).
    pub scalar_coverage: bool,
    /// Reads packed per-hit attributes (`VORK_CAMERA_ATTRIBUTE_TABLE` + `VORK_HIT_ATTRIBUTE_TABLE`).
    pub packed_attributes: bool,
    /// Reads prepared closure records (`VORK_CAMERA_PREPARED` + `VORK_CAMERA_PREPARED_LOBES`).
    pub prepared: bool,
    /// Evaluates the shipped image environment (`VORK_CAMERA_ENVIRONMENT`).
    pub environment: bool,
    /// Omits spatial lighting filtering (`VORK_NO_SPATIAL_LIGHTING`).
    pub no_spatial_lighting: bool,
    /// Omits receiver outputs (`VORK_CAMERA_NO_RECEIVERS`).
    pub no_receivers: bool,
    /// Centroid composition (`VORK_CENTROID_COMPOSITION` + opaque composition).
    pub centroid: bool,
    /// Receiver diffusion (`VORK_RECEIVER_DIFFUSION`).
    pub diffusion: bool,
}

impl CameraRecipe {
    const fn evaluate(stage: &'static str, body: CameraBody, rays: CameraRays) -> Self {
        Self {
            stage,
            entry: "camera_evaluate",
            threads: CameraThreads::BinWidth,
            lane_index: false,
            kind: CameraKind::Evaluate,
            body,
            rays,
            opaque: false,
            opaque_slots: false,
            scalar_coverage: false,
            packed_attributes: false,
            prepared: false,
            environment: false,
            no_spatial_lighting: false,
            no_receivers: false,
            centroid: false,
            diffusion: false,
        }
    }

    const fn binning(stage: &'static str, entry: &'static str, body: CameraBody, lane_index: bool) -> Self {
        Self {
            stage,
            entry,
            threads: CameraThreads::Tile8x8,
            lane_index,
            kind: CameraKind::Binning,
            body,
            rays: CameraRays::SharedNoRays,
            opaque: false,
            opaque_slots: false,
            scalar_coverage: false,
            packed_attributes: false,
            prepared: false,
            environment: false,
            no_spatial_lighting: false,
            no_receivers: false,
            centroid: false,
            diffusion: false,
        }
    }

    const fn compose(stage: &'static str) -> Self {
        Self {
            stage,
            entry: "camera_combine",
            threads: CameraThreads::Tile8x8,
            lane_index: false,
            kind: CameraKind::Compose,
            body: CameraBody::Compose,
            rays: CameraRays::Both,
            opaque: false,
            opaque_slots: false,
            scalar_coverage: false,
            packed_attributes: false,
            prepared: false,
            environment: false,
            no_spatial_lighting: false,
            no_receivers: false,
            centroid: false,
            diffusion: false,
        }
    }

    const fn opaque(mut self) -> Self { self.opaque = true; self }
    const fn opaque_slots(mut self) -> Self { self.opaque_slots = true; self }
    const fn scalar_coverage(mut self) -> Self { self.scalar_coverage = true; self }
    const fn packed_attributes(mut self) -> Self { self.packed_attributes = true; self }
    const fn prepared(mut self) -> Self { self.prepared = true; self }
    const fn environment(mut self) -> Self { self.environment = true; self }
    const fn no_spatial_lighting(mut self) -> Self { self.no_spatial_lighting = true; self }
    const fn no_receivers(mut self) -> Self { self.no_receivers = true; self }
    const fn centroid(mut self) -> Self { self.centroid = true; self }
    const fn diffusion(mut self) -> Self { self.diffusion = true; self }

    /// Shared camera cache covers triangle-only scenes; fields compile at install.
    #[allow(dead_code)] // Used by build_slang.rs and unit tests.
    pub fn defines(self, rays: bool) -> Vec<String> {
        let mut defines = vec!["VORK_NO_IMPLICIT".to_owned(), "VORK_CAMERA_SPLIT".to_owned()];
        if !self.packed_attributes {
            defines.push("VORK_ATTRIBUTES=8".into());
        }
        defines.extend([
            HIT_REGISTER_DEFINE.into(),
            "VORK_PROBES".into(),
            "VORK_PROBE_BINDING=9".into(),
            "VORK_PROBE_IRRADIANCE_REGISTER=t16".into(),
            "VORK_PROBE_VISIBILITY_REGISTER=t17".into(),
            "VORK_PROBE_GRID_REGISTER=u18".into(),
        ]);
        if !self.scalar_coverage {
            defines.push("VORK_FIBRE".into());
        }
        defines.push("VORK_FIBRE_BINDING=4".into());
        if rays {
            defines.push("VORK_RAY_BINDINGS".into());
        }
        if rays && !self.scalar_coverage && !self.opaque {
            defines.push("VORK_RAY_REFRACTION".into());
        }
        // VORK_CAMERA_OPAQUE omits camera-slot screen/solid refraction (`slot_transmitted`),
        // keeping compact fallbacks small and fast to JIT. It does not affect transparent
        // slot color/alpha writes (controlled by `primary_transparent`).
        if self.opaque {
            defines.push("VORK_CAMERA_OPAQUE".into());
        }
        if self.kind == CameraKind::Evaluate {
            defines.extend([
                "VORK_NO_CONNECTION_TRANSMISSION".into(),
                "VORK_NO_SHADOW_CONTAINMENT".into(),
            ]);
        }
        if self.prepared {
            defines.push("VORK_CAMERA_PREPARED".into());
            defines.push("VORK_CAMERA_PREPARED_LOBES".into());
            if !self.scalar_coverage {
                defines.push("VORK_CAMERA_PREPARED_HAIR".into());
            }
        }
        if self.kind == CameraKind::Binning {
            defines.push("VORK_CAMERA_CLASSIFY".into());
        }
        if self.opaque_slots {
            defines.push("VORK_CAMERA_OPAQUE_SLOTS".into());
        }
        if self.no_receivers {
            defines.push("VORK_CAMERA_NO_RECEIVERS".into());
        }
        if self.kind == CameraKind::Compose {
            defines.push("VORK_COMPOSE_STORED".into());
        }
        if self.no_spatial_lighting {
            defines.push("VORK_NO_SPATIAL_LIGHTING".into());
        }
        if self.environment {
            defines.push("VORK_CAMERA_ENVIRONMENT".into());
        }
        if self.centroid {
            defines.push("VORK_CENTROID_COMPOSITION".into());
        }
        if self.diffusion {
            defines.push("VORK_RECEIVER_DIFFUSION".into());
        }
        if self.packed_attributes {
            defines.extend([
                "VORK_CAMERA_ATTRIBUTE_TABLE".into(),
                "VORK_HIT_ATTRIBUTE_TABLE".into(),
            ]);
        }
        defines
    }

    /// Shipped camera entry wrapper generated from this descriptor.
    #[allow(dead_code)] // Used by build_slang.rs and runtime classification entries.
    pub fn entry_source(self) -> String {
        let compose;
        let body = match self.body {
            CameraBody::EvaluateTable => "evaluate_material<CameraPolicy,NoPrograms>(gid);",
            CameraBody::EvaluatePrepared => "evaluate_material<CameraPolicy,PreparedCameraPrograms,false,NoPrograms>(gid);",
            CameraBody::EvaluatePreparedOpaque => "evaluate_material<CameraPolicy,PreparedCameraPrograms,false,NoPrograms,0>(gid);",
            CameraBody::Index => "index_evaluation_slots(gid,lane);",
            CameraBody::Classify => "classify_evaluations(gid,lane,false);",
            CameraBody::Prefix => "if(all(gid==uint3(0u))) {prefix_evaluations();}",
            CameraBody::Scatter => "classify_evaluations(gid,lane,true);",
            CameraBody::Compose => {
                compose = compose_body("CameraPolicy", self.centroid || self.opaque_slots);
                &compose
            }
        };
        let threads = self.threads.slang();
        let lane = if self.lane_index { ",uint lane:SV_GroupIndex" } else { "" };
        format!(
            "import camera_config;\nimport vork_constants;\nimport surface;\nimport decoupled;\n[shader(\"compute\")][numthreads({threads})] void {}(uint3 gid:SV_DispatchThreadID{lane}) {{{body}}}\n",
            self.entry
        )
    }
}

/// Every shipped camera recipe, in build order.
pub const RECIPES: &[CameraRecipe] = &[
    CameraRecipe::evaluate("evaluate", CameraBody::EvaluateTable, CameraRays::Both),
    CameraRecipe::evaluate("evaluate_opaque", CameraBody::EvaluateTable, CameraRays::Both).opaque(),
    CameraRecipe::evaluate(OPAQUE_ATTRIBUTES_ENTRY, CameraBody::EvaluateTable, CameraRays::Both)
        .opaque()
        .packed_attributes(),
    CameraRecipe::evaluate(PREPARED_ENTRY, CameraBody::EvaluatePrepared, CameraRays::Both).prepared(),
    CameraRecipe::evaluate(PREPARED_OPAQUE_ENTRY, CameraBody::EvaluatePreparedOpaque, CameraRays::Both)
        .opaque()
        .prepared(),
    CameraRecipe::binning("index", "camera_index", CameraBody::Index, true),
    CameraRecipe::binning("classify", "camera_classify", CameraBody::Classify, true),
    CameraRecipe::binning("classify_opaque", "camera_classify", CameraBody::Classify, true).opaque_slots(),
    CameraRecipe::binning("prefix", "camera_prefix", CameraBody::Prefix, false),
    CameraRecipe::binning("scatter", "camera_scatter", CameraBody::Scatter, true),
    CameraRecipe::binning("scatter_opaque", "camera_scatter", CameraBody::Scatter, true).opaque_slots(),
    CameraRecipe::compose("combine"),
    CameraRecipe::compose("combine_diffusion").no_spatial_lighting().diffusion(),
    CameraRecipe::compose("combine_unfiltered").no_spatial_lighting(),
    CameraRecipe::compose("combine_centroid").centroid(),
    CameraRecipe::compose("combine_opaque").opaque_slots(),
    CameraRecipe::compose("combine_opaque_unfiltered").opaque_slots().no_spatial_lighting(),
    CameraRecipe::compose("combine_opaque_color").opaque_slots().no_spatial_lighting().no_receivers(),
    CameraRecipe::compose("combine_environment").environment(),
    CameraRecipe::compose("combine_environment_unfiltered").environment().no_spatial_lighting(),
    CameraRecipe::evaluate(SCALAR_COVERAGE_ENTRY, CameraBody::EvaluateTable, CameraRays::RaysOnly)
        .opaque()
        .scalar_coverage(),
    CameraRecipe::evaluate(
        PREPARED_OPAQUE_SCALAR_COVERAGE_ENTRY,
        CameraBody::EvaluatePreparedOpaque,
        CameraRays::RaysOnly,
    )
    .opaque()
    .scalar_coverage()
    .prepared(),
];

#[allow(dead_code)] // Used by runtime entry_source/defines helpers.
pub fn recipe(stage: &str) -> &'static CameraRecipe {
    RECIPES
        .iter()
        .find(|recipe| recipe.stage == stage)
        .unwrap_or_else(|| panic!("unknown camera stage {stage}"))
}

#[allow(dead_code)] // Used by runtime decoupled and native modules.
pub fn composition_entry(entry: &str) -> bool {
    RECIPES.iter().any(|recipe| recipe.stage == entry && recipe.kind == CameraKind::Compose)
}

pub const CONFIG_BINDING:u32=10;
/// Metal argument buffer for group 3, binding 0, for both camera hit layouts.
pub const HIT_REGISTER_DEFINE: &str = "VORK_HIT_REGISTER=b19";
/// Shared camera cache covers triangle-only scenes; fields compile at install.
#[allow(dead_code)] // Used by unit tests.
pub fn defines(rays:bool, stage:&str)->Vec<String> {
    recipe(stage).defines(rays)
}
#[allow(dead_code)] // Used by build_slang.rs.
pub fn config_source()->String {
    let binding=CONFIG_BINDING;
    macro_rules! declare {
        ($($field:ident:$rust:ty=>$slang:ident),*) => {concat!("public struct CameraConfig {", $("public ",stringify!($slang)," ",stringify!($field),";",)* "};\n")};
    }
    format!("{}[[vk::binding({binding},4)]] public ConstantBuffer<CameraConfig> camera_config : register(b27);\n",camera_config_fields!(declare))
}
pub struct BufferTable {
    pub name:&'static str,
    pub element:&'static str,
    pub read_only:bool,
    pub binding:u32,
    pub resources:&'static [&'static str],
}
pub const TABLES:[BufferTable;3]=[
    BufferTable {name:"camera_read_words",element:"uint",read_only:true,binding:2,resources:&["slots","draw_table","object_draws","environment_images"]},
    BufferTable {name:"camera_write_words",element:"uint",read_only:false,binding:3,resources:&["reflection_guides","subsurface_records","evaluation_metadata","evaluation_bins","evaluation_allocator","composition_order","composition_weights","receiver_records"]},
    BufferTable {name:"camera_write_vectors",element:"float4",read_only:false,binding:4,resources:&["aov_values","refraction_receivers","camera_surface_transfer"]},
];
/// Maximum capacity of `camera_surface_transfer` in `float4` elements (64 MiB).
#[allow(dead_code)]
pub const TRANSFER_CAPACITY_VEC4S: u32 = 4 << 20;
#[allow(dead_code)]
pub fn closure_defaults_source(public_decl: bool) -> String {
    let defaults = vork_slang::openpbr_default_vec4s();
    let k = defaults.len();
    assert!(k <= 30, "sparse camera surface transfer mask expects <= 30 closure vec4 rows");
    let mut rows = String::new();
    for (i, [a, b, c, d]) in defaults.iter().enumerate() {
        if i > 0 { rows.push_str(",\n"); }
        write!(rows, "    uint4({a:#010x}u, {b:#010x}u, {c:#010x}u, {d:#010x}u)").unwrap();
    }
    let vis = if public_decl { "public " } else { "" };
    format!("{vis}static const uint4 CAMERA_CLOSURE_DEFAULT_U4[{k}] = {{\n{rows}\n}};\n")
}
#[allow(dead_code)]
pub fn tables_declarations(include_reflections: bool) -> String {
    let mut declarations=String::new();
    for table in &TABLES {
        let (name,binding,names)=(table.name,table.binding,table.resources);
        let ty=format!("{}StructuredBuffer<{}>",if table.read_only {""} else {"RW"},table.element);
        let count=names.len();
        let register=19+binding;
        writeln!(declarations,"#ifdef VORK_METAL\nstruct {name}Table {{{ty} buffers[{count}];}};\n[[vk::binding({binding},3)]] ParameterBlock<{name}Table> {name} : register(b{register});\n#else\n[[vk::binding({binding},3)]] {ty} {name}[{count}];\n#endif").unwrap();
        for (index,resource) in names.iter().enumerate() {
            writeln!(declarations,"#ifdef VORK_METAL\n#define {resource} {name}.buffers[{index}]\n#else\n#define {resource} {name}[{index}]\n#endif").unwrap();
        }
    }
    if include_reflections {
        declarations.push_str(r#"
#ifdef VORK_METAL
struct CameraReflectionFields {RWStructuredBuffer<uint> buffers[REG_VISIBILITY_REFLECTION_WORDS];};
[[vk::binding(5,3)]] ParameterBlock<CameraReflectionFields> camera_reflections : register(b24);
#define reflection_records camera_reflections.buffers
#else
[[vk::binding(5,3)]] RWStructuredBuffer<uint> camera_reflections[REG_VISIBILITY_REFLECTION_WORDS];
#define reflection_records camera_reflections
#endif
"#);
    }
    declarations
}
#[allow(dead_code)]
pub fn prepared_camera_programs_source() -> String {
    let abi = vork_slang::Abi::openpbr(0);
    let unpack = abi.unpack_sparse_closure_slang(
        "o.closure",
        "v.object",
        "mask",
        |row| format!("camera_surface_transfer[(lobe_plane + {}u) * plane_stride + camera_prepared_eval]", row + 1),
    );
    format!(r#"
struct PreparedCameraPrograms : IProgram {{
    static const bool surface = true;
    static const bool coverage = false;
    static bool mesh_request(uint program,uint instance,uint primitive,uint object,float3 location,float3 direction,float2 pixel,float3x3 inverse,bool emission,out float4 result) {{result=float4(0.);return false;}}
#ifdef VORK_CAMERA_PREPARED_LOBES
    static const bool lobes = true;
#else
    static const bool lobes = false;
#endif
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
        let max_lobes = max(camera_config.transfer_layout.x, 1u);
        let record_vec4s = camera_config.transfer_layout.y;
        let aov_slots = camera_config.transfer_layout.z & 0xffffu;
        let plane_stride = camera_config.transfer_layout.w;
        var o = s;
        if (aov_slots != 0u && VORK_AOV_CHANNELS != 0u) {{
            let aov_plane = max_lobes * record_vec4s;
            for (uint a = 0u; a < VORK_CAMERA_AOVS; a++) {{
                o.aovs[a] = a < aov_slots ? camera_surface_transfer[(aov_plane + a) * plane_stride + camera_prepared_eval] : float4(0.);
            }}
        }}
#ifdef VORK_CAMERA_PREPARED_LOBES
        let lobe_plane = min(lobe.index, max_lobes - 1u) * record_vec4s;
#else
        let lobe_plane = 0u;
#endif
        let header = camera_surface_transfer[lobe_plane * plane_stride + camera_prepared_eval];
        let packed_kind = asuint(header.z);
        let mask = packed_kind >> 2u;
#ifdef VORK_CAMERA_PREPARED_HAIR
        if ((packed_kind & 3u) == 2u) {{
            let h0 = camera_surface_transfer[(lobe_plane + 1u) * plane_stride + camera_prepared_eval];
            let h1 = camera_surface_transfer[(lobe_plane + 2u) * plane_stride + camera_prepared_eval];
            let h2 = camera_surface_transfer[(lobe_plane + 3u) * plane_stride + camera_prepared_eval];
            let physical_hair = ((camera_config.transfer_layout.z >> 16u) & 2u) != 0u;
            o.hair0 = h0; o.hair1 = h1; o.is_hair = physical_hair && h2.w != 0.; o.strand = v.TANGENT.xyz;
            o.closure.specular_weight = 0.; o.closure.coat_weight = 0.; o.closure.fuzz_weight = 0.;
            o.closure.base_color = h2.xyz; o.closure.base_weight = select(o.is_hair, 0., 1.);
            o.closure.base_metalness = 0.; o.closure.transmission_weight = 0.;
            return o;
        }}
#endif
        o.closure.geometry_opacity = 1.;
{unpack}
        o.closure.geometry_opacity = clamp(o.closure.geometry_opacity, 0., 1.);
        o.closure.transmission_weight = clamp(o.closure.transmission_weight, 0., 1.);
#ifdef VORK_CAMERA_PREPARED_LOBES
        if ((packed_kind & 3u) == 1u) {{
            o.weight = header.x;
            o.lobes = uint(header.y);
            o.picked_leaf = -1;
            o.picked_weight = header.w;
        }}
#endif
        return o;
    }}
}};
"#)
}
/// Each evaluation vector: its xyz field and its w component, in record order.
const EVALUATION_FIELDS:[(&str,&str);14]=[("response.color","e.response.roughness"),("response.baseline.diffuse","e.ray_distance"),("response.reflected","e.response.reflection.data[11].x"),("response.diffuse","0."),("response.normal","V.has_reflections ? e.response.reflection.data[11].y : 0."),("world","e.barycentrics.x"),("geometric","e.barycentrics.y"),("alpha.xyz","e.alpha.w"),("diffusion.light","0."),("diffusion.ambient","0."),("diffusion.radius","0."),("diffusion.albedo","0."),("diffusion.light_albedo","0."),("diffusion.ambient_albedo","0.")];
fn evaluation_field(w:&str)->usize {EVALUATION_FIELDS.iter().position(|(_,field)|*field==w).expect("evaluation field")}
#[allow(dead_code)] // Used by build_slang.rs.
pub fn evaluation_source(source:&str)->String {
    let source=format!("{}\n{}", tables_declarations(true), source);
    let mut code=String::new();
    writeln!(code,"#ifdef VORK_METAL\nstruct CameraEvaluationPages {{RWStructuredBuffer<float4> buffers[];}};\n[[vk::binding(1,3)]] ParameterBlock<CameraEvaluationPages> evaluation_pages : register(b20);\n#else\n[[vk::binding(1,3)]] RWStructuredBuffer<float4> evaluation_pages[] : register(u12);\n#endif").unwrap();
    code.push_str(r#"
float4 evaluation_load(uint page,uint at) {
#ifdef VORK_METAL
    return evaluation_pages.buffers[page][at];
#else
    return evaluation_pages[NonUniformResourceIndex(page)][at];
#endif
}
void evaluation_store(uint page,uint at,float4 value) {
#ifdef VORK_METAL
    evaluation_pages.buffers[page][at]=value;
#else
    evaluation_pages[NonUniformResourceIndex(page)][at]=value;
#endif
}
"#);
    // Composition orders layers by these two fields alone.
    code.push_str(r#"
uint2 evaluation_place(uint index) {return uint2(index/camera_config.capacity,(index%camera_config.capacity)*camera_config.words);}
float evaluation_alpha(uint index) {let p=evaluation_place(index);return evaluation_load(p.x,p.y+ALPHA_FIELDu).w;}
float evaluation_ray_distance(uint index) {let p=evaluation_place(index);return evaluation_load(p.x,p.y+DISTANCE_FIELDu).w;}
"#.replace("ALPHA_FIELD",&evaluation_field("e.alpha.w").to_string()).replace("DISTANCE_FIELD",&evaluation_field("e.ray_distance").to_string()).as_str());
    const CAMERA_NOINLINE: &str = "#ifdef VORK_CAMERA_SLANG_OUTLINE\n[noinline]\n#endif\n";
    for write in [false,true] {
        let (result,name,arg)=if write {("void","write",",EvaluatedSlot e")} else {("EvaluatedSlot","read","")};
        let attrs = if write { "" } else { CAMERA_NOINLINE };
        writeln!(code,"{attrs}{result} evaluation_{name}<V:IVariant>(uint index{arg}) {{uint page=index/camera_config.capacity;uint at=(index%camera_config.capacity)*camera_config.words;\n").unwrap();
        if !write {code.push_str("EvaluatedSlot e=(EvaluatedSlot)0;\n");}

            let fields=EVALUATION_FIELDS;
            for (i,(field,w)) in fields.iter().enumerate() {
                if i==8 {code.push_str("if(VORK_CAMERA_DIFFUSION!=0u) {\n");}
                let gate=match i {2=>Some("V.has_reflections"),3=>Some("V.has_indirect_controls"),4=>Some("V.has_camera_receivers || V.has_reflections"),5|6=>Some("V.has_camera_receivers || V.subsurface || camera_config.diffusion!=0u"),7=>Some("VORK_CAMERA_TRANSPARENT!=0"),_=>None};
                if let Some(gate)=gate {writeln!(code,"if({gate}) {{").unwrap();}
                if write {writeln!(code,"evaluation_store(page,at+{i}u,float4(e.{field},{w}));").unwrap();}
                else {
                    writeln!(code,"let v{i}=evaluation_load(page,at+{i}u);e.{field}=v{i}.xyz;").unwrap();
                    match i {0=>writeln!(code,"e.response.roughness=v{i}.w;"),1=>writeln!(code,"e.ray_distance=v{i}.w;"),2=>writeln!(code,"e.response.reflection.data[11].x=v{i}.w;"),4=>writeln!(code,"if(V.has_reflections) {{e.response.reflection.data[11].y=v{i}.w;}}"),5=>writeln!(code,"e.barycentrics.x=v{i}.w;"),6=>writeln!(code,"e.barycentrics.y=v{i}.w;"),7=>writeln!(code,"e.alpha.w=v{i}.w;"),_=>Ok(())}.unwrap();
                }
                if gate.is_some() {code.push_str("}\n");}
            }
            code.push_str("}\n");
            code.push_str("if(V.has_reflections) {for(uint i=0u;i<REG_REFLECTION_EVALUATION_VECTORS;i++) {let offset=8u+VORK_CAMERA_DIFFUSION*6u+VORK_CAMERA_AOVS+i;\n");
            if write {code.push_str("var value=e.response.reflection.data[i];if(i==9u) {value.w=e.response.reflection.data[11].z;}if(i==10u) {value.w=e.response.reflection.data[11].w;}evaluation_store(page,at+offset,value);\n");} else {code.push_str("e.response.reflection.data[i]=evaluation_load(page,at+offset);\n");}
            code.push_str("}\n");
            if !write {code.push_str("e.response.reflection.data[11].zw=float2(e.response.reflection.data[9].w,e.response.reflection.data[10].w);e.response.reflection.data[9].w=0.;e.response.reflection.data[10].w=0.;\n");}
            code.push_str("}\n");
            writeln!(code,"if(VORK_AOV_CHANNELS!=0u) for(uint a=0u;a<VORK_CAMERA_AOVS;a++) {{let offset=8u+VORK_CAMERA_DIFFUSION*6u+a;").unwrap();
            if write {writeln!(code,"evaluation_store(page,at+offset,e.aovs[a]);").unwrap();} else {writeln!(code,"e.aovs[a]=evaluation_load(page,at+offset);").unwrap();}
            code.push_str("}\n");
        code.push_str(if write {"}\n"} else {"return e;}\n"});
    }
    // Runtime camera variants consume the same generated module as the shipped
    // shaders. Embed these headers there so variants need only that module.
    source.replace("// EVALUATION_STORAGE", &code)
        .replace("// PREPARED_CAMERA_PROGRAMS", &prepared_camera_programs_source())
        .replace("#include \"incident_records.slangh\"", include_str!("../shaders/incident_records.slangh"))
        .replace("#include \"incident_gather.slangh\"", include_str!("../shaders/incident_gather.slangh"))
}

pub fn compose_body(policy: &str, opaque: bool) -> String {
    let shade = format!("shade_pixel<{policy},NoPrograms,CameraTransmittance,CameraDiffusion,3>(gid);");
    if opaque {
        shade
    } else {
        format!("if(camera_config.screen!=0u && camera_config.lit!=0u) {{composite_pixel<{policy},NoPrograms,CameraTransmittance,3>(gid);}} else {{{shade}}}")
    }
}

/// Shipped camera entries: classification, composition and generic table evaluators.
#[allow(dead_code)] // Build-time entry generation; runtime uses the embedded entries.
pub fn entry_source(stage:&str)->String {
    recipe(stage).entry_source()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compose_recipes_omit_dead_raster_msaa_define() {
        let compose: Vec<_> = RECIPES.iter().filter(|r| r.kind == CameraKind::Compose).collect();
        assert!(!compose.is_empty());
        for recipe in compose {
            assert_eq!(recipe.rays, CameraRays::Both, "{}", recipe.stage);
            for rays in [false, true] {
                let defines = recipe.defines(rays);
                assert!(defines.iter().any(|d| d == "VORK_COMPOSE_STORED"), "{}", recipe.stage);
                assert!(!defines.iter().any(|d| d == "VORK_RASTER_MSAA"), "{}", recipe.stage);
            }
        }
    }
}
