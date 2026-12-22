// Shared path resources and transport used by the fixed stages.
import vork_constants;
import frame;
import catcher;
#ifdef VORK_CAMERA_ENVIRONMENT
import camera_environment;
#endif
import light_tree;
import closure;
import material_layout;
import material_bindings;
import variant;
import shadows;
import material;
import openpbr_inputs;
import bsdf;
import emitter;
import emitter_mesh;
import emitter_implicit;
import openpbr_core;
import vork_ray_alpha;
import vork_shadow_coverage;
import surface;
import hair_lighting;
import hit;
import stream;
#ifndef VORK_NO_PROCEDURAL_HITS
import gaussian_geometry;
static uint gaussian_sample_identity;
#endif
import ray_coverage;
import forward;
import subsurface_transport;
import path_boundary;
import sample_clamp;
// Invocation-local: all main/catcher transport belongs to this camera sample.
static bool path_sample_nonfinite=false;
import dielectric_scene;
__exported import curve_candidate;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
import implicit_scene;
import path_subsurface;
import environment_proposal;
import path_sampler;
#include "path_work_arguments.slang"

// boundaries.xy are descriptor offsets; .z is the first logical sample plane; .w is the
// ray-table offset of the per-solid object-space occupancy bounds.
// propagation.x is the table offset. sampling.z bit 31 proves the camera is outside solids.
#include "path_uniform.slang"
#include "path_uniform_flags.slang"
import path_moment;
[[vk::binding(11,0)]] RaytracingAccelerationStructure path_scene : register(t6);
[[vk::binding(12,0)]] StructuredBuffer<uint> path_words : register(t7);
[[vk::binding(13,0)]] ConstantBuffer<PathSettings> path_settings : register(b8);
[[vk::binding(14,0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> path_output : register(u4);
// Raster geometry buffers ray hits read in place (rt::hit_record, rt::hits_layout).
#if defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)
#define path_hit_buffers staged_hit_buffers
#elif defined(VORK_METAL)
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> path_hit_buffers : register(VORK_HIT_REGISTER);
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> path_hit_buffers[REG_RAY_HIT_BUFFERS];
#endif

typedef RayGeometry PathGeometry;
#ifdef VORK_PROGRAM_TRACE
import geometric_trace;
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<PathGeometry>(PathGeometry(path_words,path_hit_buffers),path_scene,origin,direction,minimum,maximum,mask,object);
}
#endif

uint2 path_image_size() {uint width,height;path_output.GetDimensions(width,height);return uint2(width,height);}
[[vk::binding(15,0)]] StructuredBuffer<LightTreeNode> path_light_nodes : register(t9);
[[vk::binding(16,0)]] Texture2DArray<uint4> path_environment_source : register(t5);
[[vk::binding(17,0)]] StructuredBuffer<uint> path_environment_distribution : register(t10);
[[vk::binding(18,0)]] StructuredBuffer<float> path_emitter_weights : register(t11);
[[vk::binding(19,0)]] RWStructuredBuffer<float4> path_aovs : register(u12);
[[vk::binding(20,0)]] RWStructuredBuffer<uint> path_guides : register(u13);
[[vk::binding(21,0)]] [[vk::image_format("rg32f")]] RWTexture2D<float2> field_depth : register(u6);
[[vk::binding(22,0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> field_normals : register(u7);
[[vk::binding(23,0)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> field_ids : register(u8);
[[vk::binding(32,0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> field_motion : register(u9);
#ifndef VORK_CATCHER_REGISTER
#define VORK_CATCHER_REGISTER u14
#define VORK_CATCHER_PIXELS_REGISTER u15
#endif
[[vk::binding(24,0)]] RWStructuredBuffer<float4> path_catcher : register(VORK_CATCHER_REGISTER);
[[vk::binding(25,0)]] RWStructuredBuffer<uint> path_pixels : register(VORK_CATCHER_PIXELS_REGISTER);
#ifndef VORK_PATH_ENVIRONMENT_REGISTER
#define VORK_PATH_ENVIRONMENT_REGISTER t16
#endif
// The one evaluated value of a camera environment proven constant.
[[vk::binding(26,0)]] StructuredBuffer<float4> path_environment_constant : register(VORK_PATH_ENVIRONMENT_REGISTER);
static uint2 path_camera_pixel=uint2(0u);
#ifdef VORK_STAGED_CAMERA
static float3 escaped_environment=float3(0.);
#endif
bool direct_accumulate() {
    return (asuint(path_settings.adaptive.w) & PATH_DIRECT_ACCUMULATE) != 0u;
}
bool direct_guides() {
    return (asuint(path_settings.adaptive.w) & PATH_DIRECT_GUIDES) != 0u;
}
float4 load_path_guide(uint pixel, uint vec) {
    uint base = pixel * 8u + vec * 4u;
    return asfloat(uint4(path_guides[base], path_guides[base + 1u], path_guides[base + 2u], path_guides[base + 3u]));
}
void store_path_guide(uint pixel, uint vec, float4 value) {
    uint base = pixel * 8u + vec * 4u;
    for (uint k = 0u; k < 4u; ++k) path_guides[base + k] = asuint(value[k]);
}
uint output_guide_offset() {
    return 4u*(1u+path_settings.environment.z) + (asuint(path_settings.adaptive.w)&PATH_ADAPTIVE);
}
uint output_light_group_offset() {
    return output_guide_offset() + (direct_guides() ? 0u : path_settings.environment.w);
}
uint output_medium_coverage_offset() {
    return output_light_group_offset() + 3u * light_group_count();
}
uint output_world_normal_offset() {
    return output_medium_coverage_offset() + uint((path_settings.propagation.x & PATH_HAS_MEDIA) != 0u);
}
uint surface_pass_rows() {
#if defined(VORK_NO_SURFACE_PASSES) || defined(VORK_NO_PATH_AOV_PASSES)
    return 0u;
#else
    return countbits(path_settings.path_passes.x & (PATH_PASS_WORLD_NORMAL | PATH_PASS_UV | PATH_PASS_AO | PATH_PASS_MIST))
        + 3u * uint((path_settings.path_passes.x & PATH_PASS_LOBE_COLORS) != 0u);
#endif
}
uint output_address(uint sample, uint pixel, uint channel) {
    uint2 size = path_image_size();
    uint start = path_settings.pool.z;
    uint stride = output_world_normal_offset() + 4u * surface_pass_rows();
    return start + (sample * size.x * size.y + pixel)*stride + 4u*channel;
}
static uint path_environment_plane = 0u;
// The staged layout binds moments even for fixed sampling.
#ifdef VORK_METAL
[[vk::binding(28,0)]] RWStructuredBuffer<PathMoment> path_moments : register(u18);
#else
[[vk::binding(28,0)]] RWStructuredBuffer<PathMoment> path_moments;
#endif

#define VORK_PATH_SAMPLING_CONTEXT
#include "staged_spectrum.slang"

// Bound Slang's optimization graph; SPIR-V handoff restores driver inlining freedom.
#if defined(VORK_PATH_SLANG_OUTLINE)
#define VORK_PATH_HELPER [noinline]
#else
#define VORK_PATH_HELPER
#endif

#define VORK_PATH_CONTEXT
#if defined(VORK_PATH_MEDIA) || defined(VORK_PROPAGATION)
static bool transport_stalled=false;
#endif
#include "path_propagation.slang"
// Low 16 bits count transparent events. High 16 bits count solid transmissions.
uint solid_crossing_limit() { return min(path_settings.bounces.x,path_settings.bounces.w); }
uint remaining_crossings(uint packed,bool solid) {
    let limit=solid ? solid_crossing_limit() : path_settings.limits.z;
    let used=solid ? packed>>16u : packed&0xffffu;
    return limit-min(limit,used);
}
bool take_crossing(inout uint packed,bool solid,uint object) {
    if(remaining_crossings(packed,solid)>0u) {
        packed+=solid ? 1u<<16u : 1u;
        return true;
    }
    InterlockedMax(shader_errors[REG_TRANSPARENT_CROSSING_OBJECT_WORD], object + 1u);
    return false;
}
static const uint LIGHT_GROUP_NONE = 0xffffffffu;
static const uint PACKED_LIGHT_GROUP_NONE = 0x3ffu;
static const uint LAYER_CLASS_NONE = 0u;
static const uint LAYER_CLASS_DIFFUSE = 1u;
static const uint LAYER_CLASS_GLOSSY = 2u;
static const uint LAYER_CLASS_TRANSMISSION = 3u;
static const uint LAYER_CLASS_VOLUME = 4u;

static const uint LAYER_BUCKET_DIFFUSE_DIRECT = 0u;
static const uint LAYER_BUCKET_DIFFUSE_INDIRECT = 1u;
static const uint LAYER_BUCKET_GLOSSY_DIRECT = 2u;
static const uint LAYER_BUCKET_GLOSSY_INDIRECT = 3u;
static const uint LAYER_BUCKET_TRANSMISSION_DIRECT = 4u;
static const uint LAYER_BUCKET_TRANSMISSION_INDIRECT = 5u;
static const uint LAYER_BUCKET_VOLUME_DIRECT = 6u;
static const uint LAYER_BUCKET_VOLUME_INDIRECT = 7u;
static const uint LAYER_BUCKET_EMISSION = 8u;
static const uint LAYER_BUCKET_ENVIRONMENT = 9u;
static const uint LAYER_BUCKET_COUNT = 10u;

uint light_group_count() {
#ifdef VORK_NO_PATH_AOV_PASSES
    return 0u;
#else
    return path_settings.light_groups.x;
#endif
}
uint crypto_sample_base() { return path_settings.light_groups.w; }
uint path_pass_flags() { return path_settings.path_passes.x; }
bool has_lighting_passes() {
#ifdef VORK_NO_PATH_AOV_PASSES
    return false;
#else
    return (path_pass_flags() & PATH_PASS_LIGHTING) != 0u;
#endif
}
bool has_variance_pass() { return (path_pass_flags() & PATH_PASS_VARIANCE) != 0u; }
bool has_denoise_guide_pass() { return (path_pass_flags() & PATH_PASS_DENOISE_GUIDES) != 0u; }
bool has_extra_guide_pass() {
#ifdef VORK_NO_PATH_AOV_PASSES
    return false;
#else
    return (path_pass_flags() & PATH_PASS_EXTRA_GUIDES) != 0u;
#endif
}
uint lighting_plane_base() { return path_settings.path_passes.y; }
uint variance_plane_base() { return path_settings.path_passes.z & 0xffffu; }
uint denoise_guides_plane_base() { return path_settings.path_passes.z >> 16u; }
uint extra_guides_plane_base() { return path_settings.path_passes.w & 0xffffu; }
uint path_catcher_stride() {
    uint s = path_settings.path_passes.w >> 16u;
    return s != 0u ? s : ((path_settings.sampling.w & PATH_CATCHER_FILM) != 0u ? 3u : light_group_count());
}
uint path_lg_offset() { return (path_settings.sampling.w & PATH_CATCHER_FILM) != 0u ? 3u : 0u; }
uint path_lighting_offset() { return path_lg_offset() + light_group_count(); }
uint path_variance_offset() { return path_lighting_offset() + (has_lighting_passes() ? 13u : 0u); }
uint path_extra_guides_offset() { return path_variance_offset() + (has_variance_pass() ? 2u : 0u); }

uint light_group_remap(uint global_slot) {
    if (light_group_count() == 0u) return LIGHT_GROUP_NONE;
    uint view_base = path_settings.light_groups.z;
    uint global_count = material_words[view_base + 3u];
    if (global_slot >= global_count) return LIGHT_GROUP_NONE;
    return material_words[view_base + 4u + global_slot];
}
uint light_group_env() {
    if (light_group_count() == 0u) return LIGHT_GROUP_NONE;
    return material_words[path_settings.light_groups.z];
}
uint light_group_world_medium() {
    if (light_group_count() == 0u) return LIGHT_GROUP_NONE;
    return material_words[path_settings.light_groups.z + 1u];
}
uint light_group_for_light(uint light_index) {
    if (light_group_count() == 0u) return LIGHT_GROUP_NONE;
    return light_group_remap(lights[light_index].shadow_offsets[REG_LIGHT_GROUP_WORD]);
}
uint light_group_for_material(uint material_index) {
    if (light_group_count() == 0u) return LIGHT_GROUP_NONE;
    uint mat_base = material_words[path_settings.light_groups.z + 2u];
    return light_group_remap(material_words[mat_base + material_index]);
}
uint light_group_for_object(uint object_index) { return light_group_for_material(objects[object_index].material_index); }
void add_light_group_pixel_plane(uint2 pixel, uint plane, uint group_slot, float3 contrib) {
    uint gcount = light_group_count();
    if (gcount == 0u || group_slot >= gcount) return;
    uint address = pixel.y * path_image_size().x + pixel.x;
    if (path_settings.pool.y > 1u) {
        uint at = output_address(plane, address, 0u) + output_light_group_offset() + 3u * group_slot;
        for (uint c = 0u; c < 3u; ++c)
            path_pixels[at + c] = asuint(asfloat(path_pixels[at + c]) + contrib[c]);
    } else {
        path_catcher[address * path_catcher_stride() + path_lg_offset() + group_slot].rgb += contrib;
    }
}
void add_light_group_pixel(uint2 pixel, uint group_slot, float3 contrib) {
    add_light_group_pixel_plane(pixel, path_environment_plane, group_slot, contrib);
}

uint layer_class_for_event(uint event) {
    if (event == REG_RAY_DIFFUSE) return LAYER_CLASS_DIFFUSE;
    if (event == REG_RAY_SPECULAR) return LAYER_CLASS_GLOSSY;
    if (event == REG_RAY_TRANSMISSION) return LAYER_CLASS_TRANSMISSION;
    if (event == REG_RAY_VOLUME) return LAYER_CLASS_VOLUME;
    return LAYER_CLASS_NONE;
}
uint layer_bucket_for(uint cls, bool indirect) {
    if (cls == LAYER_CLASS_DIFFUSE) return indirect ? LAYER_BUCKET_DIFFUSE_INDIRECT : LAYER_BUCKET_DIFFUSE_DIRECT;
    if (cls == LAYER_CLASS_GLOSSY) return indirect ? LAYER_BUCKET_GLOSSY_INDIRECT : LAYER_BUCKET_GLOSSY_DIRECT;
    if (cls == LAYER_CLASS_TRANSMISSION) return indirect ? LAYER_BUCKET_TRANSMISSION_INDIRECT : LAYER_BUCKET_TRANSMISSION_DIRECT;
    if (cls == LAYER_CLASS_VOLUME) return indirect ? LAYER_BUCKET_VOLUME_INDIRECT : LAYER_BUCKET_VOLUME_DIRECT;
    return LAYER_BUCKET_EMISSION;
}
uint layer_pixel_base(uint address) {
    return address * path_catcher_stride() + path_lighting_offset();
}
uint load_layer_state(uint address) {
    return asuint(path_catcher[layer_pixel_base(address)].w);
}
void add_layer_pixel(uint2 pixel, uint bucket, float3 contrib) {
    if (has_lighting_passes() && bucket < LAYER_BUCKET_COUNT) {
        uint address = pixel.y * path_image_size().x + pixel.x;
        path_catcher[layer_pixel_base(address) + bucket].rgb += contrib;
    }
}
#include "staged_hit.slang"
#include "staged_medium.slang"
#include "staged_light.slang"
#include "staged_camera.slang"
#include "staged_film.slang"
#include "staged_environment.slang"
