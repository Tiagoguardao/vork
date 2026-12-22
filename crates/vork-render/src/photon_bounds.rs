//! Per-sample GPU reduction of caustic-caster aperture, sun launch distance,
//! and distance-dependent photon lamp eligibility.
//!
//! Runs after all object transforms (host, instance-posed, rigid-take, and
//! compute-placed) and evaluated local bounds (static, deformed, displaced,
//! computed) have been published to GPU memory, and before `Pass::Path`.
use super::*;

// Static admission and per-frame aperture reduction must select the same casters.
pub(crate) struct CasterModes {
    pub(crate) refractive: bool,
    pub(crate) reflective: bool,
}

impl CasterModes {
    pub(crate) fn new(render: &vork_scene::Render) -> Self {
        let path = render.settings.integrator.path();
        Self {
            refractive: path.is_some_and(|p| p.quality.caustics.refractive && p.quality.bounces.transmission > 0),
            reflective: path.is_some_and(|p| p.quality.caustics.reflective && p.quality.bounces.glossy > 0),
        }
    }

    pub(crate) fn includes(&self, mat: &crate::materials::Material) -> bool {
        (self.refractive && mat.caustic_caster) || (self.reflective && mat.reflective_caster)
    }
}

const STATE_WORDS: u64 = 20;
const EMPTY_BYTES: u64 = 12 * 4;
const APERTURE_BYTE: u64 = 12 * 4;
const LAUNCH_BYTE: u64 = 16 * 4;
const COMPACT_EMITTERS_BYTE: u64 = 17 * 4;
const GROUP_WIDTH: u32 = 64;

const _: () = {
    assert!(constants::LIGHT_SHADOW_OFFSET_WORDS == 8);
    assert!(std::mem::size_of::<crate::lights::Light>() == 176);
    assert!(std::mem::offset_of!(crate::lights::Light, shadow_offsets) == 0);
    assert!(std::mem::offset_of!(crate::lights::Light, position) == 32);
    assert!(std::mem::offset_of!(crate::lights::Light, direction) == 48);
    assert!(std::mem::offset_of!(crate::lights::Light, radiance) == 64);
    assert!(std::mem::offset_of!(crate::lights::Light, params) == 80);
    assert!(std::mem::offset_of!(crate::lights::Light, emitter_u) == 96);
    assert!(std::mem::offset_of!(crate::lights::Light, emitter_v) == 112);
    assert!(std::mem::offset_of!(crate::lights::Light, emission) == 128);
    assert!(std::mem::offset_of!(crate::lights::Light, projection) == 160);
};

pub(crate) struct Pipelines {
    reduce: wgpu::ComputePipeline,
    finalize: wgpu::ComputePipeline,
    update_lights: wgpu::ComputePipeline,
    check_emitters: wgpu::ComputePipeline,
    empty: wgpu::Buffer,
}

impl Pipelines {
    pub(crate) fn get(r: &Renderer) -> &Self {
        r.pipelines.photon_bounds.get_or_init(|| {
            let reduce_code = format!(
                "{object_abi}\n\
const RAY_TRANSMISSION: u32 = {ray_transmission}u;\n\
const RAY_SPECULAR: u32 = {ray_specular}u;\n\
@group(0) @binding(0) var<storage, read> objects: array<GpuObject>;\n\
@group(0) @binding(1) var<storage, read> materials: array<u32>;\n\
@group(0) @binding(2) var<storage, read> caster_mask: array<u32>;\n\
@group(0) @binding(3) var<storage, read_write> state: array<atomic<u32>, 20>;\n\
var<workgroup> wg_c_lo: array<vec3<f32>, 64>;\n\
var<workgroup> wg_c_hi: array<vec3<f32>, 64>;\n\
var<workgroup> wg_s_lo: array<vec3<f32>, 64>;\n\
var<workgroup> wg_s_hi: array<vec3<f32>, 64>;\n\
var<workgroup> wg_has_c: array<u32, 64>;\n\
var<workgroup> wg_has_s: array<u32, 64>;\n\
fn finite_f32(v: f32) -> bool {{ return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u; }}\n\
fn finite3(v: vec3<f32>) -> bool {{ return finite_f32(v.x) && finite_f32(v.y) && finite_f32(v.z); }}\n\
fn finite4(v: vec4<f32>) -> bool {{ return finite3(v.xyz) && finite_f32(v.w); }}\n\
fn encode_ordered(v: f32) -> u32 {{\n\
    let bits = bitcast<u32>(v);\n\
    let mask = select(0x80000000u, 0xffffffffu, (bits & 0x80000000u) != 0u);\n\
    return bits ^ mask;\n\
}}\n\
@compute @workgroup_size(64)\n\
fn reduce(\n\
    @builtin(global_invocation_id) gid: vec3<u32>,\n\
    @builtin(local_invocation_index) lane: u32,\n\
    @builtin(num_workgroups) grid: vec3<u32>,\n\
) {{\n\
    let count = min(arrayLength(&objects), arrayLength(&caster_mask) * 32u);\n\
    let mat_len = arrayLength(&materials);\n\
    let stride = grid.x * 64u;\n\
    var c_lo = vec3<f32>(0.0);\n\
    var c_hi = vec3<f32>(0.0);\n\
    var s_lo = vec3<f32>(0.0);\n\
    var s_hi = vec3<f32>(0.0);\n\
    var has_c = false;\n\
    var has_s = false;\n\
    var i = gid.x;\n\
    while (i < count) {{\n\
        let obj = objects[i];\n\
        let mask = obj.metadata.y;\n\
        if (mask != 0u) {{\n\
            let base = obj.reserved + 6u;\n\
            if (base + 6u < mat_len && materials[base + 6u] != 0u) {{\n\
                let lo = vec3<f32>(bitcast<f32>(materials[base]), bitcast<f32>(materials[base + 1u]), bitcast<f32>(materials[base + 2u]));\n\
                let hi = vec3<f32>(bitcast<f32>(materials[base + 3u]), bitcast<f32>(materials[base + 4u]), bitcast<f32>(materials[base + 5u]));\n\
                let r0 = obj.model[0];\n\
                let r1 = obj.model[1];\n\
                let r2 = obj.model[2];\n\
                if (finite3(lo) && finite3(hi) && all(lo <= hi) && finite4(r0) && finite4(r1) && finite4(r2)) {{\n\
                    let center = lo * 0.5 + hi * 0.5;\n\
                    let extent = hi * 0.5 - lo * 0.5;\n\
                    let wc = vec3<f32>(dot(r0.xyz, center) + r0.w, dot(r1.xyz, center) + r1.w, dot(r2.xyz, center) + r2.w);\n\
                    let we = vec3<f32>(dot(abs(r0.xyz), extent), dot(abs(r1.xyz), extent), dot(abs(r2.xyz), extent));\n\
                    let wlo = wc - we;\n\
                    let whi = wc + we;\n\
                    if (finite3(wlo) && finite3(whi)) {{\n\
                        if (has_s) {{ s_lo = min(s_lo, wlo); s_hi = max(s_hi, whi); }}\n\
                        else {{ s_lo = wlo; s_hi = whi; has_s = true; }}\n\
                        let is_caster = (caster_mask[i >> 5u] & (1u << (i & 31u))) != 0u;\n\
                        if (is_caster && (mask & (RAY_TRANSMISSION | RAY_SPECULAR)) != 0u) {{\n\
                            if (has_c) {{ c_lo = min(c_lo, wlo); c_hi = max(c_hi, whi); }}\n\
                            else {{ c_lo = wlo; c_hi = whi; has_c = true; }}\n\
                        }}\n\
                    }}\n\
                }}\n\
            }}\n\
        }}\n\
        i += stride;\n\
    }}\n\
    wg_c_lo[lane] = c_lo;\n\
    wg_c_hi[lane] = c_hi;\n\
    wg_s_lo[lane] = s_lo;\n\
    wg_s_hi[lane] = s_hi;\n\
    wg_has_c[lane] = select(0u, 1u, has_c);\n\
    wg_has_s[lane] = select(0u, 1u, has_s);\n\
    workgroupBarrier();\n\
    for (var step = 32u; step > 0u; step >>= 1u) {{\n\
        if (lane < step) {{\n\
            let o = lane + step;\n\
            if (wg_has_c[o] != 0u) {{\n\
                if (wg_has_c[lane] != 0u) {{\n\
                    wg_c_lo[lane] = min(wg_c_lo[lane], wg_c_lo[o]);\n\
                    wg_c_hi[lane] = max(wg_c_hi[lane], wg_c_hi[o]);\n\
                }} else {{\n\
                    wg_c_lo[lane] = wg_c_lo[o];\n\
                    wg_c_hi[lane] = wg_c_hi[o];\n\
                    wg_has_c[lane] = 1u;\n\
                }}\n\
            }}\n\
            if (wg_has_s[o] != 0u) {{\n\
                if (wg_has_s[lane] != 0u) {{\n\
                    wg_s_lo[lane] = min(wg_s_lo[lane], wg_s_lo[o]);\n\
                    wg_s_hi[lane] = max(wg_s_hi[lane], wg_s_hi[o]);\n\
                }} else {{\n\
                    wg_s_lo[lane] = wg_s_lo[o];\n\
                    wg_s_hi[lane] = wg_s_hi[o];\n\
                    wg_has_s[lane] = 1u;\n\
                }}\n\
            }}\n\
        }}\n\
        workgroupBarrier();\n\
    }}\n\
    if (lane == 0u) {{\n\
        if (wg_has_c[0] != 0u) {{\n\
            let lo = wg_c_lo[0];\n\
            let hi = wg_c_hi[0];\n\
            atomicMin(&state[0], encode_ordered(lo.x));\n\
            atomicMin(&state[1], encode_ordered(lo.y));\n\
            atomicMin(&state[2], encode_ordered(lo.z));\n\
            atomicMax(&state[3], encode_ordered(hi.x));\n\
            atomicMax(&state[4], encode_ordered(hi.y));\n\
            atomicMax(&state[5], encode_ordered(hi.z));\n\
        }}\n\
        if (wg_has_s[0] != 0u) {{\n\
            let lo = wg_s_lo[0];\n\
            let hi = wg_s_hi[0];\n\
            atomicMin(&state[6], encode_ordered(lo.x));\n\
            atomicMin(&state[7], encode_ordered(lo.y));\n\
            atomicMin(&state[8], encode_ordered(lo.z));\n\
            atomicMax(&state[9], encode_ordered(hi.x));\n\
            atomicMax(&state[10], encode_ordered(hi.y));\n\
            atomicMax(&state[11], encode_ordered(hi.z));\n\
        }}\n\
    }}\n\
}}\n",
                object_abi = crate::object_abi::wgsl("GpuObject"),
                ray_transmission = constants::RAY_TRANSMISSION,
                ray_specular = constants::RAY_SPECULAR,
            );

            let finalize_code = r#"
@group(0) @binding(0) var<storage, read_write> state: array<u32, 20>;
fn finite_f32(v: f32) -> bool { return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u; }
fn finite3(v: vec3<f32>) -> bool { return finite_f32(v.x) && finite_f32(v.y) && finite_f32(v.z); }
fn decode_ordered(v: u32) -> f32 {
    let mask = select(0x80000000u, 0xffffffffu, (v & 0x80000000u) == 0u);
    return bitcast<f32>(v ^ mask);
}
@compute @workgroup_size(1)
fn finalize() {
    var aperture = vec4<f32>(0.0);
    var launch = 0.0;
    if (state[0] != 0xffffffffu) {
        let c_lo = vec3<f32>(decode_ordered(state[0]), decode_ordered(state[1]), decode_ordered(state[2]));
        let c_hi = vec3<f32>(decode_ordered(state[3]), decode_ordered(state[4]), decode_ordered(state[5]));
        let center = c_lo * 0.5 + c_hi * 0.5;
        let radius = length(c_hi * 0.5 - c_lo * 0.5);
        if (finite3(center) && finite_f32(radius) && radius > 0.0) {
            aperture = vec4<f32>(center, radius);
            var span = radius;
            if (state[6] != 0xffffffffu) {
                let s_lo = vec3<f32>(decode_ordered(state[6]), decode_ordered(state[7]), decode_ordered(state[8]));
                let s_hi = vec3<f32>(decode_ordered(state[9]), decode_ordered(state[10]), decode_ordered(state[11]));
                let s_span = length(max(abs(s_lo - center), abs(s_hi - center)));
                if (finite_f32(s_span)) {
                    span = max(span, s_span);
                }
            }
            let dist = span + radius;
            launch = select(radius * 2.0, dist, finite_f32(dist));
        }
    }
    state[12] = bitcast<u32>(aperture.x);
    state[13] = bitcast<u32>(aperture.y);
    state[14] = bitcast<u32>(aperture.z);
    state[15] = bitcast<u32>(aperture.w);
    state[16] = bitcast<u32>(launch);
    state[17] = 0u;
}
"#;

            let tan_half_035 = (0.175_f64.tan() as f32).to_bits();
            let frac_pi_4 = std::f32::consts::FRAC_PI_4.to_bits();
            let update_lights_code = format!(
                "\
struct Light {{\n\
    shadow_offsets: array<u32, 8>,\n\
    position: vec4<f32>,\n\
    direction: vec4<f32>,\n\
    radiance: vec4<f32>,\n\
    params: vec4<f32>,\n\
    emitter_u: vec4<f32>,\n\
    emitter_v: vec4<f32>,\n\
    emission: vec4<f32>,\n\
    falloff: vec4<f32>,\n\
    projection: vec4<f32>,\n\
}};\n\
const LIGHT_RAY_WORD: u32 = {ray_word}u;\n\
const LIGHT_RAY_PHOTON: u32 = {ray_photon}u;\n\
const LIGHT_RAY_PHOTON_CANDIDATE: u32 = {ray_candidate}u;\n\
const TAN_HALF_035: u32 = {tan_half_035}u;\n\
const FRAC_PI_4: u32 = {frac_pi_4}u;\n\
@group(0) @binding(0) var<storage, read> state: array<u32, 20>;\n\
@group(0) @binding(1) var<storage, read_write> lights: array<Light>;\n\
@compute @workgroup_size(64)\n\
fn update_lights(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {{\n\
    let count = arrayLength(&lights);\n\
    let stride = grid.x * 64u;\n\
    let aperture = vec4<f32>(\n\
        bitcast<f32>(state[12]),\n\
        bitcast<f32>(state[13]),\n\
        bitcast<f32>(state[14]),\n\
        bitcast<f32>(state[15]),\n\
    );\n\
    var i = gid.x;\n\
    while (i < count) {{\n\
        let flags = lights[i].shadow_offsets[LIGHT_RAY_WORD];\n\
        var eligible = false;\n\
        if ((flags & LIGHT_RAY_PHOTON_CANDIDATE) != 0u && aperture.w > 0.0) {{\n\
            let kind = lights[i].position.w;\n\
            if (kind == 0.0) {{\n\
                eligible = true;\n\
            }} else if (kind == 1.0 || kind == 2.0) {{\n\
                let r = lights[i].params.y;\n\
                if (r <= 0.0) {{\n\
                    eligible = true;\n\
                }} else {{\n\
                    let d = max(length(lights[i].position.xyz - aperture.xyz) - aperture.w, r);\n\
                    eligible = (r / d) <= 0.25;\n\
                }}\n\
            }} else if (kind == 3.0) {{\n\
                let spread_tan = lights[i].emitter_v.w;\n\
                if (spread_tan < 0.0 || (spread_tan > 0.0 && spread_tan <= bitcast<f32>(TAN_HALF_035))) {{\n\
                    eligible = true;\n\
                }} else {{\n\
                    let scale = select(1.0, bitcast<f32>(FRAC_PI_4), lights[i].emitter_u.w > 0.0);\n\
                    let area = lights[i].direction.w * scale;\n\
                    if (area > 0.0) {{\n\
                        let d = max(length(lights[i].position.xyz - aperture.xyz) - aperture.w, sqrt(area));\n\
                        eligible = (area / (d * d)) <= 0.15;\n\
                    }}\n\
                }}\n\
            }}\n\
        }}\n\
        lights[i].shadow_offsets[LIGHT_RAY_WORD] = select(flags & ~LIGHT_RAY_PHOTON, flags | LIGHT_RAY_PHOTON, eligible);\n\
        i += stride;\n\
    }}\n\
}}\n",
                ray_word = constants::LIGHT_RAY_WORD,
                ray_photon = vork_slang::registry::LIGHT_RAY_PHOTON,
                ray_candidate = vork_slang::registry::LIGHT_RAY_PHOTON_CANDIDATE,
                tan_half_035 = tan_half_035,
                frac_pi_4 = frac_pi_4,
            );

            let pi_bits = std::f32::consts::PI.to_bits();
            let check_emitters_code = format!(
                "{object_abi}\n\
const PI_BITS: u32 = {pi_bits}u;\n\
@group(0) @binding(0) var<storage, read> objects: array<GpuObject>;\n\
@group(0) @binding(1) var<storage, read> materials: array<u32>;\n\
@group(0) @binding(2) var<storage, read> emitter_mask: array<u32>;\n\
@group(0) @binding(3) var<storage, read_write> state: array<atomic<u32>, 20>;\n\
fn finite_f32(v: f32) -> bool {{ return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u; }}\n\
fn finite3(v: vec3<f32>) -> bool {{ return finite_f32(v.x) && finite_f32(v.y) && finite_f32(v.z); }}\n\
fn finite4(v: vec4<f32>) -> bool {{ return finite3(v.xyz) && finite_f32(v.w); }}\n\
@compute @workgroup_size(64)\n\
fn check_emitters(\n\
    @builtin(global_invocation_id) gid: vec3<u32>,\n\
    @builtin(num_workgroups) grid: vec3<u32>,\n\
) {{\n\
    let aperture = vec4<f32>(\n\
        bitcast<f32>(atomicLoad(&state[12])),\n\
        bitcast<f32>(atomicLoad(&state[13])),\n\
        bitcast<f32>(atomicLoad(&state[14])),\n\
        bitcast<f32>(atomicLoad(&state[15])),\n\
    );\n\
    if (aperture.w <= 0.0) {{ return; }}\n\
    let count = min(arrayLength(&objects), arrayLength(&emitter_mask) * 32u);\n\
    let mat_len = arrayLength(&materials);\n\
    let stride = grid.x * 64u;\n\
    let pi = bitcast<f32>(PI_BITS);\n\
    var i = gid.x;\n\
    while (i < count) {{\n\
        if ((emitter_mask[i >> 5u] & (1u << (i & 31u))) != 0u) {{\n\
            let obj = objects[i];\n\
            if (obj.metadata.y != 0u) {{\n\
                let base = obj.reserved + 6u;\n\
                if (base + 6u < mat_len && materials[base + 6u] != 0u) {{\n\
                    let lo = vec3<f32>(bitcast<f32>(materials[base]), bitcast<f32>(materials[base + 1u]), bitcast<f32>(materials[base + 2u]));\n\
                    let hi = vec3<f32>(bitcast<f32>(materials[base + 3u]), bitcast<f32>(materials[base + 4u]), bitcast<f32>(materials[base + 5u]));\n\
                    let r0 = obj.model[0];\n\
                    let r1 = obj.model[1];\n\
                    let r2 = obj.model[2];\n\
                    if (finite3(lo) && finite3(hi) && all(lo <= hi) && finite4(r0) && finite4(r1) && finite4(r2)) {{\n\
                        let center = lo * 0.5 + hi * 0.5;\n\
                        let extent = hi * 0.5 - lo * 0.5;\n\
                        let ec = vec3<f32>(dot(r0.xyz, center) + r0.w, dot(r1.xyz, center) + r1.w, dot(r2.xyz, center) + r2.w);\n\
                        let we = vec3<f32>(dot(abs(r0.xyz), extent), dot(abs(r1.xyz), extent), dot(abs(r2.xyz), extent));\n\
                        let er = length(we);\n\
                        if (finite3(ec) && finite_f32(er) && er > 0.0) {{\n\
                            let d = max(length(ec - aperture.xyz) - aperture.w, er);\n\
                            if ((pi * er * er) / (d * d) <= 0.25) {{\n\
                                atomicOr(&state[17], 0x3f800000u);\n\
                                return;\n\
                            }}\n\
                        }}\n\
                    }}\n\
                }}\n\
            }}\n\
        }}\n\
        i += stride;\n\
    }}\n\
}}\n",
                object_abi = crate::object_abi::wgsl("GpuObject"),
                pi_bits = pi_bits,
            );

            let reduce = crate::compute::pipeline_layout(
                r,
                &reduce_code,
                "photon bounds reduce",
                &[Some(true), Some(true), Some(true), Some(false)],
                "reduce",
            );
            let finalize = crate::compute::pipeline_layout(
                r,
                finalize_code,
                "photon bounds finalize",
                &[Some(false)],
                "finalize",
            );
            let update_lights = crate::compute::pipeline_layout(
                r,
                &update_lights_code,
                "photon bounds lights",
                &[Some(true), Some(false)],
                "update_lights",
            );
            let check_emitters = crate::compute::pipeline_layout(
                r,
                &check_emitters_code,
                "photon bounds emitters",
                &[Some(true), Some(true), Some(true), Some(false)],
                "check_emitters",
            );
            let empty_words: [u32; 12] = [
                u32::MAX, u32::MAX, u32::MAX, 0, 0, 0,
                u32::MAX, u32::MAX, u32::MAX, 0, 0, 0,
            ];
            let empty = init(
                &r.device,
                "photon bounds empty",
                bytemuck::cast_slice(&empty_words),
                wgpu::BufferUsages::COPY_SRC,
            );
            Self { reduce, finalize, update_lights, check_emitters, empty }
        })
    }
}

pub(crate) struct Frame {
    state: wgpu::Buffer,
    reduce_bind: wgpu::BindGroup,
    finalize_bind: wgpu::BindGroup,
    light_bind: Option<wgpu::BindGroup>,
    emitter_bind: Option<wgpu::BindGroup>,
    reduce_groups: u32,
    light_groups: u32,
    pub(crate) populated: bool,
}

impl Frame {
    pub(crate) fn new(
        r: &Renderer,
        s: &InstalledScene,
        objects: &wgpu::Buffer,
        materials: &wgpu::Buffer,
        lights: Option<&wgpu::Buffer>,
    ) -> Option<Self> {
        if !s.photon_caustics || s.objects.is_empty() {
            return None;
        }
        let pipelines = Pipelines::get(r);
        let max_groups = r.device.limits().max_compute_workgroups_per_dimension.max(1);
        let object_count = s.objects.len() as u32;
        let mut mask = vec![0u32; s.objects.len().div_ceil(32).max(1)];
        let mut emitter_mask = vec![0u32; mask.len()];
        let mut has_emitters = false;
        let modes = CasterModes::new(s.render());
        for draw in &s.draws {
            let mat = &s.materials[draw.material];
            if modes.includes(mat) {
                for object in draw.instances.clone() {
                    let idx = object as usize;
                    mask[idx >> 5] |= 1u32 << (idx & 31);
                }
            }
            if mat.constant_emission && crate::emitters::supports(draw, mat, false) {
                for object in draw.instances.clone() {
                    let idx = object as usize;
                    emitter_mask[idx >> 5] |= 1u32 << (idx & 31);
                    has_emitters = true;
                }
            }
        }
        let caster_mask = init(
            &r.device,
            "photon caster mask",
            bytemuck::cast_slice(&mask),
            wgpu::BufferUsages::STORAGE,
        );
        let state = crate::gpu_memory::buffer(
            &r.device,
            &wgpu::BufferDescriptor {
                label: Some("photon bounds state"),
                size: STATE_WORDS * 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let reduce_bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("photon bounds reduce"),
            layout: &pipelines.reduce.get_bind_group_layout(0),
            entries: &[
                entry(0, objects.as_entire_binding()),
                entry(1, materials.as_entire_binding()),
                entry(2, caster_mask.as_entire_binding()),
                entry(3, state.as_entire_binding()),
            ],
        });
        let finalize_bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("photon bounds finalize"),
            layout: &pipelines.finalize.get_bind_group_layout(0),
            entries: &[entry(0, state.as_entire_binding())],
        });
        let emitter_bind = has_emitters.then(|| {
            let emitter_mask = init(
                &r.device,
                "photon emitter mask",
                bytemuck::cast_slice(&emitter_mask),
                wgpu::BufferUsages::STORAGE,
            );
            r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("photon bounds emitters"),
                layout: &pipelines.check_emitters.get_bind_group_layout(0),
                entries: &[
                    entry(0, objects.as_entire_binding()),
                    entry(1, materials.as_entire_binding()),
                    entry(2, emitter_mask.as_entire_binding()),
                    entry(3, state.as_entire_binding()),
                ],
            })
        });
        let light_capacity = s.light_plan.capacity() as u32;
        let light_bind = lights.filter(|_| light_capacity > 0).map(|buf| {
            r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("photon bounds lights"),
                layout: &pipelines.update_lights.get_bind_group_layout(0),
                entries: &[
                    entry(0, state.as_entire_binding()),
                    entry(1, buf.as_entire_binding()),
                ],
            })
        });
        let light_groups = if light_capacity == 0 {
            0
        } else {
            light_capacity.div_ceil(GROUP_WIDTH).min(max_groups)
        };
        Some(Self {
            state,
            reduce_bind,
            finalize_bind,
            light_bind,
            emitter_bind,
            reduce_groups: object_count.div_ceil(GROUP_WIDTH).clamp(1, max_groups),
            light_groups,
            populated: false,
        })
    }

    pub(crate) fn update(
        &mut self,
        r: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        extra_lights: &[&wgpu::Buffer],
    ) {
        let pipelines = Pipelines::get(r);
        encoder.copy_buffer_to_buffer(&pipelines.empty, 0, &self.state, 0, EMPTY_BYTES);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("photon bounds"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipelines.reduce);
        pass.set_bind_group(0, &self.reduce_bind, &[]);
        pass.dispatch_workgroups(self.reduce_groups, 1, 1);

        pass.set_pipeline(&pipelines.finalize);
        pass.set_bind_group(0, &self.finalize_bind, &[]);
        pass.dispatch_workgroups(1, 1, 1);

        if let Some(bind) = &self.light_bind {
            pass.set_pipeline(&pipelines.update_lights);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups(self.light_groups, 1, 1);
        }
        if self.light_groups > 0 {
            for lights in extra_lights {
                let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("photon bounds image lights"),
                    layout: &pipelines.update_lights.get_bind_group_layout(0),
                    entries: &[
                        entry(0, self.state.as_entire_binding()),
                        entry(1, lights.as_entire_binding()),
                    ],
                });
                pass.set_pipeline(&pipelines.update_lights);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(self.light_groups, 1, 1);
            }
        }
        if let Some(bind) = &self.emitter_bind {
            pass.set_pipeline(&pipelines.check_emitters);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups(self.reduce_groups, 1, 1);
        }
        self.populated = true;
    }

    pub(crate) fn publish_uniform(&self, encoder: &mut wgpu::CommandEncoder, uniform: &wgpu::Buffer) {
        encoder.copy_buffer_to_buffer(
            &self.state,
            APERTURE_BYTE,
            uniform,
            std::mem::offset_of!(Uniform, photon_aperture) as u64,
            16,
        );
        encoder.copy_buffer_to_buffer(
            &self.state,
            LAUNCH_BYTE,
            uniform,
            std::mem::offset_of!(Uniform, photon_launch_distance) as u64,
            4,
        );
        encoder.copy_buffer_to_buffer(
            &self.state,
            COMPACT_EMITTERS_BYTE,
            uniform,
            std::mem::offset_of!(Uniform, post) as u64 + 8,
            4,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn install_path(document: serde_json::Value) -> Result<(InstalledScene, Vec<crate::warnings::RenderWarning>)> {
        let renderer = pollster::block_on(Renderer::create(
            DeviceNeeds::ALL,
            DeviceMode::Noop(NoopWork::Check { shaders: false }),
        ))?;
        let mut scene: vork_scene::Scene = vork_scene::v2::from_test_value(document)?;
        let profile = vork_scene::v2::Profile::load("std/path")?;
        let overrides = serde_json::from_value(json!({"samples": 4, "seed": 1, "denoise": false}))?;
        scene.apply_settings(profile.resolve(&overrides)?)?;
        let collector = crate::warnings::Collector::for_receipt();
        let _scope = collector.enter();
        let installed = renderer.install(scene, std::path::Path::new("."))?;
        Ok((installed, collector.snapshot()))
    }

    fn base_glass_scene() -> serde_json::Value {
        let (positions, indices) = crate::modelling::box_columns([1.; 3]);
        json!({
            "version": 2,
            "render": {"resolution": [32, 32], "fps": 24, "duration": 1.0, "background": [0.02, 0.02, 0.03]},
            "geometry": {
                "cube": {
                    "attributes": {"POSITION": {"type": "vec3", "data": positions}},
                    "indices": {"type": "u32", "data": indices}
                }
            },
            "materials": {
                "matte": {"inputs": {"base_color": [0.6, 0.6, 0.6], "specular_weight": 0.0}},
                "glass": {"inputs": {"base_color": [1.0, 1.0, 1.0], "transmission_weight": 1.0, "specular_ior": 1.5, "specular_roughness": 0.02}}
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0.0, 2.0, 5.0]},
                {"type": "light", "name": "sun", "shape": "sun", "energy": 5.0, "angle": 0.01, "rotation": [-0.5, 0.0, 0.0, 0.8660254]},
                {"type": "mesh", "name": "floor", "geometry": "cube", "translation": [0.0, -1.0, 0.0], "scale": [8.0, 0.2, 8.0], "materials": ["matte"]},
                {"type": "mesh", "name": "static_glass", "geometry": "cube", "translation": [-1.2, 0.5, 0.0], "materials": ["glass"]}
            ]
        })
    }

    #[test]
    fn effective_photon_state_admits_moving_and_computed_casters_and_reports_unavailable() -> Result<()> {
        // 1. Static glass + sun -> active, no warning.
        let (installed, warnings) = install_path(base_glass_scene())?;
        assert!(installed.photon_caustics);
        assert!(installed.render().settings.integrator.path().unwrap().quality.caustics.photon);
        assert!(warnings.iter().all(|w| w.code != "photon_caustics_unavailable"), "{warnings:?}");

        // 2. Static glass + keyframed moving glass -> still active, no warning.
        let mut keyframed = base_glass_scene();
        keyframed["nodes"].as_array_mut().unwrap().push(json!({
            "type": "mesh", "name": "moving_glass", "geometry": "cube",
            "translation": [0.6, 0.5, 0.0], "materials": ["glass"]
        }));
        keyframed["animation"] = json!([{
            "tracks": [{
                "path": ["nodes", "moving_glass", "translation"],
                "keys": [[0.0, [0.6, 0.5, 0.0]], [1.0, [1.8, 0.5, 0.0]]]
            }]
        }]);
        let (installed, warnings) = install_path(keyframed)?;
        assert!(installed.photon_caustics, "keyframed caster must keep photon caustics active");
        assert!(installed.render().settings.integrator.path().unwrap().quality.caustics.photon);
        assert!(warnings.iter().all(|w| w.code != "photon_caustics_unavailable"), "{warnings:?}");

        // 3. Static glass + compute-placed instanced glass (same computed_draw path as rigid takes).
        let mut computed = base_glass_scene();
        computed["buffers"] = json!({
            "inst_pos": {"type": "vec3", "data": [[0.6, 0.5, 0.0]]},
            "inst_rot": {"type": "vec4", "data": [[0.0, 0.0, 0.0, 1.0]]}
        });
        computed["programs"] = json!({
            "move_inst": {
                "schedule": "frame", "dispatch": 1,
                "source": "struct Inputs {}; void compute(ComputeContext ctx, Inputs inputs) { inst_pos_store(0u, float3(0.6 + ctx.time, 0.5, 0.0)); inst_rot_store(0u, float4(0.0, 0.0, 0.0, 1.0)); }"
            }
        });
        computed["materials"]["move_inst"] = json!({
            "program": "move_inst",
            "inputs": {"inst_pos": {"buffer": "inst_pos"}, "inst_rot": {"buffer": "inst_rot"}}
        });
        computed["nodes"].as_array_mut().unwrap().push(json!({
            "type": "mesh", "name": "computed_glass", "geometry": "cube",
            "instances": {"attributes": {"TRANSLATION": "inst_pos", "ROTATION": "inst_rot"}},
            "materials": ["glass"]
        }));
        let (installed, warnings) = install_path(computed)?;
        assert!(installed.photon_caustics, "compute/rigid-placed caster must keep photon caustics active");
        assert!(installed.render().settings.integrator.path().unwrap().quality.caustics.photon);
        assert!(warnings.iter().all(|w| w.code != "photon_caustics_unavailable"), "{warnings:?}");

        // 4. Diffuse-only scene (no glass casters) -> inactive, NO unavailable warning.
        let mut diffuse = base_glass_scene();
        diffuse["nodes"].as_array_mut().unwrap().pop();
        let (installed, warnings) = install_path(diffuse)?;
        assert!(!installed.photon_caustics);
        assert!(!installed.render().settings.integrator.path().unwrap().quality.caustics.photon);
        assert!(warnings.iter().all(|w| w.code != "photon_caustics_unavailable"), "{warnings:?}");

        // 5. Glass + sun + matte catcher (unsupported) -> effective photon=false AND explicit warning.
        let mut unsupported = base_glass_scene();
        unsupported["nodes"][2]["is_shadow_catcher"] = json!(true);
        let (installed, warnings) = install_path(unsupported)?;
        assert!(!installed.photon_caustics);
        assert!(!installed.render().settings.integrator.path().unwrap().quality.caustics.photon,
            "effective settings must report caustics.photon=false when photon transport is disabled");
        assert!(warnings.iter().any(|w| w.code == "photon_caustics_unavailable" && w.dropped.contains("matte catchers")),
            "expected photon_caustics_unavailable warning, got {warnings:?}");

        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang and a GPU"]
    fn compact_mesh_emitter_flag_reflects_live_solid_angle_on_gpu() -> Result<()> {
        let r = crate::test_renderer()?;
        if !r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY | crate::rt::HIT_BUFFER_FEATURES) {
            return Ok(());
        }
        let (positions, indices) = crate::modelling::box_columns([1.; 3]);
        let mut doc = json!({
            "version": 2,
            "render": {"resolution": [16, 16], "fps": 24, "duration": 2.0, "background": [0.0, 0.0, 0.0]},
            "buffers": {
                "live": {"type": "u32", "data": [1]},
                "pos": {"type": "vec3", "data": [[0.0, 0.0, 0.0]]},
                "rot": {"type": "vec4", "data": [[0.0, 0.0, 0.0, 1.0]]},
                "scl": {"type": "vec3", "data": [[0.2, 0.2, 0.2]]}
            },
            "geometry": {
                "cube": {
                    "attributes": {"POSITION": {"type": "vec3", "data": positions}},
                    "indices": {"type": "u32", "data": indices}
                }
            },
            "programs": {
                "place": {
                    "schedule": "frame",
                    "dispatch": 1,
                    "source": "struct Inputs {}; void compute(ComputeContext ctx, Inputs inputs) { pos_store(0u, ctx.time >= 0.25 ? float3(0.0, 6.0, 0.0) : float3(0.0, 0.0, 0.0)); live_store(0u, ctx.time >= 0.75 ? 0u : 1u); }"
                }
            },
            "materials": {
                "matte": {"inputs": {"base_color": [0.6, 0.6, 0.6], "specular_weight": 0.0}},
                "glass": {"inputs": {"base_color": [1.0, 1.0, 1.0], "transmission_weight": 1.0, "specular_ior": 1.5, "specular_roughness": 0.02}},
                "bulb": {"inputs": {"base_color": [0.0, 0.0, 0.0], "specular_weight": 0.0, "emission_color": [1.0, 1.0, 1.0], "emission_luminance": 5.0}},
                "place": {"program": "place", "inputs": {"live": {"buffer": "live"}, "pos": {"buffer": "pos"}}}
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0.0, 2.0, 5.0]},
                {"type": "mesh", "name": "floor", "geometry": "cube", "translation": [0.0, -1.0, 0.0], "scale": [8.0, 0.2, 8.0], "materials": ["matte"]},
                {"type": "mesh", "name": "glass", "geometry": "cube", "translation": [0.0, 0.5, 0.0], "materials": ["glass"]},
                {"type": "mesh", "name": "bulb", "geometry": "cube", "materials": ["bulb"], "instances": {
                    "count": "live",
                    "attributes": {"TRANSLATION": "pos", "ROTATION": "rot", "SCALE": "scl"}
                }}
            ]
        });
        vork_scene::v2::replace_integrator(&mut doc, json!({"integrator": "path", "samples": 1, "denoiser": null}));
        let installed = r.install(vork_scene::v2::from_test_value(doc)?, std::path::Path::new("."))?;
        assert!(installed.photon_caustics, "compute-placed emissive mesh with glass caster must admit photon caustics");
        let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;

        let read_compact_flag = |slot: &FrameSlot| -> Result<f32> {
            let state = &slot.photon_bounds.as_ref().expect("photon bounds allocated").state;
            let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("compact emitter flag readback"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = r.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(state, COMPACT_EMITTERS_BYTE, &readback, 0, 4);
            let submission = r.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            readback.map_async(wgpu::MapMode::Read, .., move |v| { let _ = tx.send(v); });
            r.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None })?;
            rx.recv()??;
            let mapped = readback.get_mapped_range(..);
            Ok(f32::from_bits(u32::from_le_bytes(mapped[..4].try_into().unwrap())))
        };

        // t=0.0: bulb sits inside the glass caster aperture -> non-compact (flag == 0).
        slot.submit(&installed, &r, 0.0)?;
        slot.collect(&r)?;
        assert_eq!(read_compact_flag(&slot)?, 0.0, "emitter inside caster aperture must clear compact flag");

        // t=0.5: bulb moves 6m away -> compact (solid angle << 0.25, flag == 1).
        slot.submit(&installed, &r, 0.5)?;
        slot.collect(&r)?;
        assert_eq!(read_compact_flag(&slot)?, 1.0, "distant compact emitter must set compact flag");

        // t=1.0: live count drops to 0 (metadata.y == 0) -> inactive (flag == 0).
        slot.submit(&installed, &r, 1.0)?;
        slot.collect(&r)?;
        assert_eq!(read_compact_flag(&slot)?, 0.0, "masked-out emitter must clear compact flag");

        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang and a GPU"]
    fn photon_finalize_metadata_matches_serial_reduction() -> Result<()> {
        use vork_slang::registry::PHOTON_META_WORDS;

        fn order_float(v: f32) -> u32 {
            let u = v.to_bits();
            if (u & 0x8000_0000) != 0 { !u } else { u | 0x8000_0000 }
        }

        fn serial_reduce(records: &[(bool, u32, [f32; 3])]) -> [u32; PHOTON_META_WORDS as usize] {
            let mut meta = [0u32; PHOTON_META_WORDS as usize];
            meta[1] = u32::MAX;
            meta[2] = u32::MAX;
            meta[3] = u32::MAX;
            for &(retained, object, pos) in records {
                if !retained {
                    continue;
                }
                meta[0] = 1;
                let word = 7 + (((object >> 5) & 31) as usize);
                meta[word] |= 1u32 << (object & 31);
                for k in 0..3 {
                    let ord = order_float(pos[k]);
                    meta[1 + k] = meta[1 + k].min(ord);
                    meta[4 + k] = meta[4 + k].max(ord);
                }
            }
            meta
        }

        let r = Renderer::new()?;
        let source = r#"
import photon_meta;
import vork_constants;
[[vk::binding(0,0)]] StructuredBuffer<uint> params;
[[vk::binding(1,0)]] StructuredBuffer<uint> records;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> meta_buf;

[shader("compute")][numthreads(64,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {
    let phase = params[0];
    let dispatch_width = params[1];
    let count = params[2];
    let meta = params[3];
    if (id.x >= dispatch_width) return;
    if (phase == 0u) {
        photon_meta_reset(meta_buf, meta, REG_PHOTON_META_WORDS, id.x, dispatch_width);
        return;
    }
    let trips = id.x < count ? 1u + (count - 1u - id.x) / dispatch_width : 0u;
    var acc = PhotonMetaAccumulator.empty();
    for (uint step = 0u; step < trips; ++step) {
        let slot = id.x + step * dispatch_width;
        let base = slot * 5u;
        if (records[base] == 0u) continue;
        let obj = records[base + 1u];
        let pos = float3(
            asfloat(records[base + 2u]),
            asfloat(records[base + 3u]),
            asfloat(records[base + 4u]),
        );
        acc.record(meta_buf, meta, obj, pos);
    }
    acc.flush(meta_buf, meta);
}
"#;
        let entries = [
            pipelines::buffer_entry(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
            pipelines::buffer_entry(1, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
            pipelines::buffer_entry(2, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        ];
        let pipeline = crate::medium::test_pipeline(&r, source, &crate::medium::Native::default(), &entries, (64, 1, 1))?;
        let layout = pipeline.get_bind_group_layout(0);
        let meta_offset = 8u32;
        let sentinel = 0xA5A5_5A5Au32;
        let total_meta_words = (meta_offset + PHOTON_META_WORDS + 8) as usize;

        let run_case = |label: &str, dispatch_width: u32, records: &[(bool, u32, [f32; 3])]| -> Result<()> {
            let mut packed = Vec::with_capacity(records.len().max(1) * 5);
            for &(retained, object, pos) in records {
                packed.extend_from_slice(&[
                    u32::from(retained),
                    object,
                    pos[0].to_bits(),
                    pos[1].to_bits(),
                    pos[2].to_bits(),
                ]);
            }
            if packed.is_empty() {
                packed.resize(5, 0);
            }
            let init_meta = vec![sentinel; total_meta_words];
            let reset_params = [0u32, dispatch_width, records.len() as u32, meta_offset];
            let final_params = [1u32, dispatch_width, records.len() as u32, meta_offset];

            let reset_buf = init(&r.device, "photon meta reset params", bytemuck::cast_slice(&reset_params), wgpu::BufferUsages::STORAGE);
            let final_buf = init(&r.device, "photon meta finalize params", bytemuck::cast_slice(&final_params), wgpu::BufferUsages::STORAGE);
            let rec_buf = init(&r.device, "photon meta records", bytemuck::cast_slice(&packed), wgpu::BufferUsages::STORAGE);
            let meta_buf = init(
                &r.device,
                "photon meta storage",
                bytemuck::cast_slice(&init_meta),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let meta_bytes = (total_meta_words * 4) as u64;
            let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("photon meta readback"),
                size: meta_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_reset = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    entry(0, reset_buf.as_entire_binding()),
                    entry(1, rec_buf.as_entire_binding()),
                    entry(2, meta_buf.as_entire_binding()),
                ],
            });
            let bind_final = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    entry(0, final_buf.as_entire_binding()),
                    entry(1, rec_buf.as_entire_binding()),
                    entry(2, meta_buf.as_entire_binding()),
                ],
            });
            let groups = dispatch_width.div_ceil(64);
            let mut encoder = r.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_reset, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_final, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&meta_buf, 0, &readback, 0, meta_bytes);
            let submission = r.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            readback.map_async(wgpu::MapMode::Read, .., move |v| { let _ = tx.send(v); });
            r.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None })?;
            rx.recv()??;
            let mapped = readback.get_mapped_range(..);
            let words: &[u32] = bytemuck::cast_slice(&mapped);

            for &guard in &words[..meta_offset as usize] {
                assert_eq!(guard, sentinel, "{label}: clobbered leading guard word");
            }
            for &guard in &words[(meta_offset + PHOTON_META_WORDS) as usize..] {
                assert_eq!(guard, sentinel, "{label}: clobbered trailing guard word");
            }
            let got = &words[meta_offset as usize..(meta_offset + PHOTON_META_WORDS) as usize];
            let expected = serial_reduce(records);
            assert_eq!(got, &expected, "{label}: GPU metadata diverged from serial reduction");
            Ok(())
        };

        // Case 1: Zero retained photons.
        let empty: Vec<_> = (0..1024).map(|i| (false, i, [1.0, 2.0, 3.0])).collect();
        run_case("zero-retained", 256, &empty)?;

        // Case 2: High-deposit multi-trip (8 trips/thread) with colliding object bits,
        // mixed uniform & divergent waves, and distant extrema in isolated lanes.
        let mut multi_trip = Vec::with_capacity(32_768);
        for slot in 0..32_768u32 {
            let retained = (slot % 5) != 0;
            // First half: waves share a bloom word with colliding object IDs (obj and obj + 1024*k).
            // Second half: divergent bloom words within waves and across strided trips, leaving bits 13, 500, 1000 unset.
            let obj = if slot < 16_384 {
                let wave = slot / 32;
                let base_bit = match wave % 4 {
                    0 => 0u32,
                    1 => 5u32,
                    2 => 31u32,
                    _ => 1023u32,
                };
                if base_bit == 1023 && (slot & 1) == 1 {
                    u32::MAX
                } else {
                    base_bit + 1024 * ((slot / 64) % 7)
                }
            } else {
                let mut candidate = ((slot * 37) ^ (slot >> 3)) & 1023;
                if matches!(candidate, 13 | 500 | 1000) {
                    candidate += 1;
                }
                candidate + 1024 * (slot & 3)
            };
            let pos = if slot == 31_999 {
                [-3.402_823_4e38, -0.0, 0.0]
            } else if slot == 17 {
                [1.0e30, 0.0, -0.0]
            } else if slot == 16_385 {
                [-12.5, -1.0e6, 0.5]
            } else if slot == 2_047 {
                [12.5, 3.402_823_4e38, -0.5]
            } else if slot == 8_193 {
                [0.0, 0.0, -1.0e-38]
            } else if slot == 24_575 {
                [0.0, 0.0, 1.0e-38]
            } else {
                let s = (slot as f32) * 1e-4 - 1.5;
                [s, -0.25 * s, 0.0]
            };
            multi_trip.push((retained, obj, pos));
        }
        run_case("high-deposit-multi-trip", 4096, &multi_trip)?;

        // Case 3: Single-trip with trailing partial wave and distant negative-only bounds.
        let mut neg_only = Vec::with_capacity(32_768);
        for slot in 0..32_768u32 {
            let retained = (slot & 3) == 1 || slot == 32_767;
            let obj = match slot % 6 {
                0 => 0,
                1 => 1024,
                2 => 31,
                3 => 1055,
                4 => 517,
                _ => 1541,
            };
            let pos = match slot {
                1 => [-1.0e30, -2.0e6, -1.0e12],
                32_767 => [-1.0e6, -1.0e-30, -3.402_823_4e38],
                _ => [-5.0e10, -4.0e3, -8.0e5],
            };
            neg_only.push((retained, obj, pos));
        }
        run_case("single-trip-negative-distant-bounds", 32_800, &neg_only)?;

        // Case 4: Distant positive-only bounds.
        let mut pos_only = Vec::with_capacity(4096);
        for slot in 0..4096u32 {
            let obj = (slot % 32) + 1024 * (slot / 32);
            let pos = if slot == 4095 {
                [1.0e6, 3.402_823_4e38, 1.0e20]
            } else if slot == 0 {
                [1.0e30, 1.0e6, 1.0e10]
            } else {
                [2.0e15, 5.0e12, 3.0e15]
            };
            pos_only.push((true, obj, pos));
        }
        run_case("positive-distant-bounds", 4096, &pos_only)?;

        r.errors.check()?;
        Ok(())
    }
}
