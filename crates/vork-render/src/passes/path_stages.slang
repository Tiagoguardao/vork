import loop_bound;
import vork_medium_point;
#if defined(VORK_PATH_MEDIA) && VORK_PATH_HETEROGENEOUS
import volume_emission;
import vork_medium_domain;
import path_medium_scene;
#endif
import surface_lighting;
import emitter_mesh_proposal;
import light_tree;
import material_surface_bucket;
#ifdef VORK_MEDIUM_WORK_LIMIT
import path_medium_work;
#endif

import subsurface_transport;
// The queue header contains the indirect dispatch width, height and depth.
// Each column following a header has one word per slot in the camera band.
import staged_transport;
#ifdef VORK_STAGED_PROPAGATION
static const bool has_authored_flight=true;
#else
static const bool has_authored_flight=false;
#endif
import catcher;
import camera_dispatch;
import propagation_call;
import vork_spectrum;
import path_moment;
import gaussian_geometry;
import point_sphere;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
import vork_shadow_coverage;
import path_sampler;
import vork_ray_sampling;
import hair_lighting;
import frame;
import vork_constants;
import stream;
import vork_sampling;
import sample_clamp;
import output_diagnostics;
import vork_material_table;
import material_layout;
import openpbr_inputs;
import material;

#if defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)
import hit_geometry;
#define path_hit_buffers staged_hit_buffers
#endif

// The camera boundary queue borrows the blocker prefix before any lighting
// connections publish blockers. The photon map occupies a separate suffix.
[[vk::binding(29,0)]] RWStructuredBuffer<uint> path_blockers : register(u19);

[[vk::binding(31,0)]] RWStructuredBuffer<uint> film_pixels : register(u21);
uint path_sample_count() { return uint(frame.temporal.y); }

#include "path_uniform_flags.slang"
#include "camera_crossing_layout.slang"
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
#define VORK_SURFACE_OUTLINE [noinline]
#else
#define VORK_SURFACE_OUTLINE
#endif

bool tracks_optics() { return (path_settings.sampling.z&PATH_TRACK_OPTICS)!=0u; }
bool has_shadow_skip_solids() { return (path_settings.sampling.z&PATH_SHADOW_SKIP_SOLIDS)!=0u; }
bool nominal_controls() { return frame.integrator.x!=0u; }
bool writes_controls() {
    return (path_settings.sampling.w & PATH_OUTPUT_CONTROLS) != 0u
        && nominal_controls();
}
bool has_procedural_hits() { return (path_settings.sampling.w&PATH_PROCEDURAL_HITS)!=0u; }
bool catcher_pass() { return (path_settings.sampling.w&PATH_CATCHER_PASS)!=0u; }
bool has_catcher_film() { return (path_settings.sampling.w&PATH_CATCHER_FILM)!=0u; }
bool photon_pass() { return (path_settings.sampling.z & PATH_PHOTON_PASS) != 0u; }
bool photon_caustics_enabled() { return (path_settings.sampling.z & PATH_PHOTON_CAUSTICS) != 0u; }
static const float photon_max_roughness = 0.25;
static const float photon_reflective_max_roughness = 0.15;
static const uint photon_receiver_chain = 1u << 24u, photon_glass_chain = 1u << 25u, photon_pane_sun = 1u << 26u, photon_reflect_chain = 1u << 27u;
static const uint photon_caster_shift = 18u, photon_has_caster_bit = 1u << 28u, photon_b0_dielectric_reflect = 1u << 29u;
// Bit 30 marks photons emitted from finite (non-delta) sources so glossy photon
// gathers and eye-path endpoints apply matching power-heuristic MIS weights.
static const uint photon_finite_source_bit = 1u << 30u;
static const uint photon_deposit_tag_mask = (31u << photon_caster_shift) | photon_has_caster_bit | photon_b0_dielectric_reflect | photon_finite_source_bit;
// Eye-pass FilmFlags bits 18..22 (disjoint from FilmBit 0..17, film_slot_live 23,
// and photon_*_chain 24..27; never coinciding with photon-pass photon_caster_shift)
// carry a 5-bit quantized path-tracing MIS share for glossy caustic receivers
// (w_pt = q / 31, w_pm = (31 - q) / 31, w_pm + w_pt == 1).
// Dividing the glossy BRDF bound by the view cosine accounts for grazing screen-space
// foreshortening and narrower grazing GGX lobes where path tracing dominates photon
// gathering while preserving broad normal-incidence glossy photon caustics.
static const uint photon_eye_weight_shift = 18u;
static const uint photon_eye_weight_mask = 31u << photon_eye_weight_shift;
static const float photon_glossy_mis_scale = 9.0;
uint photon_glossy_pt_quant_from_bound(float g) {
    if (g <= 0.) return 0u;
    let r = g / photon_glossy_mis_scale;
    let w_pt = r >= 1e4 ? 1. : (r * r) / (1. + r * r);
    return min(31u, uint(ceil(w_pt * 31.)));
}
float photon_glossy_pm_weight(uint q) {
    return float(31u - q) * (1. / 31.);
}
float photon_eye_weight_from_flags(uint flags) {
    return float((flags & photon_eye_weight_mask) >> photon_eye_weight_shift) * (1. / 31.);
}
VORK_SURFACE_OUTLINE
uint photon_glossy_pt_quant(Closure c, float3 interface_normal, float3 view, float3 incoming) {
    float g = 0.;
    let sum = view + incoming;
    let len2 = dot(sum, sum);
    if (len2 > 1e-12) {
        let h = sum * rsqrt(len2);
        let vh = max(dot(view, h), 0.);
        let coat_nv = dot(c.geometry_coat_normal, view);
        if (c.coat_weight > 0. && c.coat_roughness > 0. && coat_nv > 0.) {
            if (dot(c.geometry_coat_normal, incoming) > 0.) {
                let coat = transport_coat_closure(c);
                let coat_f = c.coat_weight * fresnel(vh, c.coat_ior)
                    * microfacet_distribution(coat, h) * microfacet_visibility(coat, view, incoming);
                g += coat_f / max(coat_nv, 1e-4);
            }
        }
        c.geometry_normal = interface_normal;
        if (c.specular_roughness > 0. && dot(c.geometry_normal, incoming) > 0.) {
            let dielectric_f = c.thin_film_weight > 0. ? 1. : fresnel(vh, dielectric_ior(c)) * c.specular_weight;
            let f = max(dielectric_f, c.base_metalness * c.base_weight);
            let spec_nv = max(dot(c.geometry_normal, view), 1e-4);
            g += f * microfacet_distribution(c, h) * microfacet_visibility(c, view, incoming) / spec_nv;
        }
    }
    return photon_glossy_pt_quant_from_bound(g);
}
bool photon_lamp(uint index) {
    return (lights[index].shadow_offsets[REG_LIGHT_RAY_WORD] & REG_LIGHT_RAY_PHOTON) != 0u;
}
bool photon_mesh_emitters_active() {
    return frame.post.z != 0.;
}
bool photon_compact_mesh_emitter(uint object, float4 aperture) {
    if (aperture.w <= 0.) return false;
    let obj = objects[object];
    if (obj.metadata.y == 0u) return false;
    let b = obj.reserved + 6u;
    if (material_words[b + 6u] == 0u) return false;
    let lo = float3(asfloat(material_words[b]), asfloat(material_words[b + 1u]), asfloat(material_words[b + 2u]));
    let hi = float3(asfloat(material_words[b + 3u]), asfloat(material_words[b + 4u]), asfloat(material_words[b + 5u]));
    if (!all(isfinite(lo)) || !all(isfinite(hi)) || any(lo > hi)) return false;
    let center = (lo + hi) * .5;
    let extent = (hi - lo) * .5;
    let r0 = obj.model[0];
    let r1 = obj.model[1];
    let r2 = obj.model[2];
    if (!all(isfinite(r0)) || !all(isfinite(r1)) || !all(isfinite(r2))) return false;
    let ec = float3(dot(r0.xyz, center) + r0.w, dot(r1.xyz, center) + r1.w, dot(r2.xyz, center) + r2.w);
    let we = float3(dot(abs(r0.xyz), extent), dot(abs(r1.xyz), extent), dot(abs(r2.xyz), extent));
    let er = length(we);
    if (!all(isfinite(ec)) || !isfinite(er) || er <= 0.) return false;
    let d = max(length(ec - aperture.xyz) - aperture.w, er);
    return (REG_PI * er * er) / (d * d) <= 0.25;
}
bool photon_receiver(Closure c) {
    return (c.base_weight > 0. && c.base_metalness < 1. && c.transmission_weight < 1.)
        || c.fuzz_weight > 0.;
}
uint photon_receiver_events(Closure c) {
    return REG_RAY_DIFFUSE
        | ((c.transmission_weight == 0. && c.specular_roughness > 0. && (path_settings.limits.w & 3u) == 3u) ? REG_RAY_SPECULAR : 0u);
}
bool photon_dielectric(bool solid, Closure c) {
    return solid && !c.geometry_thin_walled && c.base_metalness < 1. &&
        c.transmission_weight > 0. && (c.specular_roughness <= photon_max_roughness || c.transmission_dispersion_scale > 0.);
}
bool photon_reflective_caster(uint material_flags, Closure c) {
    return (path_settings.limits.w & PATH_REFLECTIVE_CAUSTICS) != 0u
        && (material_flags & REG_FLAG_CAUSTIC_CASTER) != 0u
        && !photon_receiver(c)
        && c.base_weight > 0. && c.base_metalness >= 1.0
        && c.specular_roughness <= photon_reflective_max_roughness;
}

#include "path_work.slang"

uint pack_lg(uint g) { return g < PACKED_LIGHT_GROUP_NONE ? g : PACKED_LIGHT_GROUP_NONE; }
uint unpack_lg(uint packed, uint shift) {
    uint g = (packed >> shift) & PACKED_LIGHT_GROUP_NONE;
    return g == PACKED_LIGHT_GROUP_NONE ? LIGHT_GROUP_NONE : g;
}
void add_light_group_radiance(uint slot, uint group_slot, float3 contrib) {
    add_light_group_pixel_plane(slot_pixel(slot), sample_plane(slot), group_slot, contrib);
}
uint slot_pixel_address(uint slot) {
    uint2 p = slot_pixel(slot);
    return p.y * path_image_size().x + p.x;
}
void add_layer_radiance(uint slot, uint bucket, float3 contrib) {
    add_layer_pixel(slot_pixel(slot), bucket, contrib);
}
void add_classified_at(uint base, uint cls, bool indirect, float3 value) {
    path_catcher[base + layer_bucket_for(cls, indirect)].rgb += value;
}
void add_classified(uint slot, uint cls, bool indirect, float3 value) {
    add_classified_at(layer_pixel_base(slot_pixel_address(slot)),cls,indirect,value);
}
void add_direct_or_hit_layer_at(uint addr, uint zero_bucket, float3 contrib) {
    uint base = layer_pixel_base(addr);
    uint state = asuint(path_catcher[base].w);
    uint cls = state & 7u;
    uint scatters = (state >> 3u) & 3u;
    if (scatters == 0u) path_catcher[base + zero_bucket].rgb += contrib;
    else add_classified_at(base,cls,scatters >= 2u,contrib);
}
void add_direct_or_hit_layer(uint slot, uint zero_bucket, float3 contrib) {
    if (has_lighting_passes() && any(contrib != float3(0.))) {
        add_direct_or_hit_layer_at(slot_pixel_address(slot), zero_bucket, contrib);
    }
}
void snapshot_layer_vertex_at(uint addr, uint analytic_cont_cls, uint hair_env_cls, uint hair_mesh_cls) {
    uint base = layer_pixel_base(addr);
    uint state = asuint(path_catcher[base].w);
    uint cur_cls = state & 7u;
    uint cur_scat = (state >> 3u) & 3u;
    uint packed = (cur_cls)
        | (cur_scat << 3u)
        | (cur_cls << 5u)
        | (cur_scat << 8u)
        | ((analytic_cont_cls & 7u) << 10u)
        | ((hair_env_cls & 7u) << 13u)
        | ((hair_mesh_cls & 7u) << 16u);
    path_catcher[base].w = asfloat(packed);
}
void advance_layer_scatter(uint slot, uint scatter_cls) {
    if (has_lighting_passes() && scatter_cls != LAYER_CLASS_NONE) {
        uint base = layer_pixel_base(slot_pixel_address(slot));
        uint state = asuint(path_catcher[base].w);
        uint cur_cls = state & 7u;
        uint cur_scat = (state >> 3u) & 3u;
        if (cur_scat == 0u) {
            cur_cls = scatter_cls;
            cur_scat = 1u;
        } else {
            cur_scat = 2u;
        }
        path_catcher[base].w = asfloat((state & ~0x1fu) | cur_cls | (cur_scat << 3u));
    }
}
void store_analytic_fractions_at(uint addr, float3 frac_d, float3 frac_g, float3 frac_t) {
    uint base = layer_pixel_base(addr);
    path_catcher[base + 10u].rgb = frac_d;
    path_catcher[base + 11u].rgb = frac_g;
    path_catcher[base + 12u].rgb = frac_t;
}
void store_analytic_response(uint slot,float3 total,float3 diffuse,float3 glossy,float3 transmission) {
    let denom=select(total!=float3(0.),total,float3(1.));
    store_analytic_fractions_at(slot_pixel_address(slot),diffuse/denom,glossy/denom,transmission/denom);
}
static const float EXTRA_BOUNCE_ROUGH_THRESHOLD = 0.25;
bool extra_guides_enabled() {
    return has_extra_guide_pass() && !nominal_controls() && !catcher_pass();
}
uint extra_guide_pixel_base(uint address) {
    return address * path_catcher_stride() + path_extra_guides_offset();
}
float effective_closure_roughness_with(Closure c, float spec_roughness) {
    float spec_w = clamp(max(c.base_metalness, max(c.specular_weight, c.transmission_weight)), 0., 1.);
    float base_r = lerp(1., clamp(spec_roughness, 0., 1.), spec_w);
    float coat_w = clamp(c.coat_weight, 0., 1.);
    return lerp(base_r, clamp(c.coat_roughness, 0., 1.), coat_w);
}
float effective_closure_roughness(Closure c) {
    return effective_closure_roughness_with(c, c.specular_roughness);
}
float effective_surface_roughness(HitSurface h) {
    if (h.s.is_hair) return clamp(h.s.hair0.w, 0., 1.);
    return effective_closure_roughness(h.s.closure);
}
void record_spec_hit_distance_at(uint base, float dist) {
    uint flags = asuint(path_catcher[base + 2u].w);
    if ((flags & 2u) != 0u) {
        path_catcher[base + 2u].x = dist;
        path_catcher[base + 2u].y = 1.;
        path_catcher[base + 2u].w = asfloat(flags & ~2u);
    }
}
void record_spec_hit_distance(uint slot, float dist) {
    if (extra_guides_enabled()) {
        record_spec_hit_distance_at(extra_guide_pixel_base(slot_pixel_address(slot)), dist);
    }
}
void clear_spec_hit_wait(uint slot) {
    if (extra_guides_enabled()) {
        uint base = extra_guide_pixel_base(slot_pixel_address(slot));
        uint flags = asuint(path_catcher[base + 2u].w);
        if ((flags & 2u) != 0u) {
            path_catcher[base + 2u].w = asfloat(flags & ~2u);
        }
    }
}
void set_spec_hit_wait_at(uint base) {
    uint flags = asuint(path_catcher[base + 2u].w);
    path_catcher[base + 2u].w = asfloat(flags | 2u);
}
void set_spec_hit_wait(uint slot) {
    if (extra_guides_enabled()) {
        set_spec_hit_wait_at(extra_guide_pixel_base(slot_pixel_address(slot)));
    }
}
void record_primary_roughness_value_at(uint base, float roughness) {
    uint flags = asuint(path_catcher[base + 2u].w);
    if ((flags & 4u) == 0u) {
        path_catcher[base + 1u].w = roughness;
        path_catcher[base + 2u].z = 1.;
        path_catcher[base + 2u].w = asfloat(flags | 4u);
    }
}
void record_primary_roughness_at(uint base, HitSurface h) {
    record_primary_roughness_value_at(base, effective_surface_roughness(h));
}
bool bounce_guide_recorded_at(uint base) {
    return (asuint(path_catcher[base + 2u].w) & 1u) != 0u;
}
void record_bounce_guide_values_at(uint base, float3 albedo, float3 normal) {
    uint flags = asuint(path_catcher[base + 2u].w);
    if ((flags & 1u) == 0u) {
        path_catcher[base + 0u] = float4(clamp(albedo, float3(0.), float3(1.)), 1.);
        path_catcher[base + 1u].xyz = normal;
        path_catcher[base + 2u].w = asfloat(flags | 1u);
    }
}
void set_extra_guide_flag_at(uint base, uint bit) {
    uint flags = asuint(path_catcher[base + 2u].w);
    path_catcher[base + 2u].w = asfloat(flags | bit);
}
void set_extra_guide_flag(uint slot, uint bit) {
    if (extra_guides_enabled()) {
        set_extra_guide_flag_at(extra_guide_pixel_base(slot_pixel_address(slot)), bit);
    }
}

// Allocate film flag bit positions here so new entries cannot alias existing flags.
enum FilmBit : uint { Covered, Invalid, Stalled, MediumStall, ScatteredCamera, PendingCameraData, MediumEscape, ReceiverSegment, CameraNull, PendingLitArrival, Holdout, AnalyticEmitter, GeometryEndpoint, PaneEntry, PaneExit, InlineFirstOutputs, FirstAccepted, CurveOrigin }
static const uint film_covered=1u<<uint(FilmBit.Covered), film_invalid=1u<<uint(FilmBit.Invalid);
static const uint film_medium_stall=1u<<uint(FilmBit.MediumStall), film_medium_escape=1u<<uint(FilmBit.MediumEscape);
static const uint film_scattered_camera=1u<<uint(FilmBit.ScatteredCamera), film_pending_camera_data=1u<<uint(FilmBit.PendingCameraData);
static const uint film_receiver_segment=1u<<uint(FilmBit.ReceiverSegment), film_camera_null=1u<<uint(FilmBit.CameraNull);
static const uint film_stalled=1u<<uint(FilmBit.Stalled);
static const uint film_analytic_emitter=1u<<uint(FilmBit.AnalyticEmitter);
static const uint film_inline_first_outputs=1u<<uint(FilmBit.InlineFirstOutputs);
static const uint film_first_accepted=1u<<uint(FilmBit.FirstAccepted);
static const uint film_curve_origin=1u<<uint(FilmBit.CurveOrigin);
static const uint film_slot_live = 1u << 23u;
#define film_pending_ray_event_shift 24u

// The staged medium pass reads this tag after field crossings have been merged.
enum EndpointKind : uint { Open = 0, Analytic = film_analytic_emitter, Geometry = 1u<<uint(FilmBit.GeometryEndpoint) }

// Each round owns its indirect arguments until the exposure is complete.
bool builtin_surface_grid() { return (asuint(path_settings.adaptive.w) & PATH_BUILTIN_GRID) != 0u; }
bool stream_refill() { return (asuint(path_settings.adaptive.w) & PATH_STREAM_REFILL) != 0u; }
#define round_words ((has_media() ? PATH_MEDIUM_ROUND_WORDS : PATH_BASE_ROUND_WORDS) + PATH_COMPUTE_ROUND_WORDS * uint(builtin_surface_grid()))
bool has_volume_sources() { return (path_settings.propagation.x & PATH_VOLUME_SOURCES)!=0u; }
bool has_media() { return (path_settings.propagation.x & PATH_HAS_MEDIA)!=0u; }
float2 scene_clamp_limits() { return float2(path_settings.clamp.x * frame.params.z, path_settings.clamp.y); }
uint header(uint word) { return asuint(path_settings.clamp.w) + word; }
uint next_header(uint word) { return path_settings.queue_layout.y + word; }
uint work_id_word(uint slot) { return path_settings.queue_layout.w - path_settings.propagation.y + slot; }
uint stream_vertex_word(uint slot) { return path_settings.queue_layout.w - 2u * path_settings.propagation.y + slot; }
uint slot_work_id(uint slot) {
    return (stream_refill() && (path_settings.sampling.z & PATH_PHOTON_PASS) == 0u)
        ? path_pixels[work_id_word(slot)] : slot;
}
uint slot_vertex(uint slot) {
    uint v = path_pixels[stream_vertex_word(slot)];
    return v > 0u ? v - 1u : 0u;
}
uint queue_lane_offset() {
#ifdef VORK_METAL
    return WavePrefixSum(1u);
#else
    return WavePrefixCountBits(true);
#endif
}
bool uniform_queue_address(uint address) {
#ifdef VORK_METAL
    return WaveActiveAllTrue(address == WaveReadLaneFirst(address));
#else
    return WaveActiveAllEqual(address);
#endif
}
void reserve_queue(uint word, uint count, out uint first) {
    InterlockedAdd(path_pixels[header(word)], count, first);
    if (REG_SURFACE_CENSUS_ENABLED!=0u && word==PATH_QUEUE_SURFACE)
        InterlockedMax(shader_errors[REG_SURFACE_QUEUE_PEAK_WORD],first+count);
    if (builtin_surface_grid()) {
        uint grid = 0u;
        if (word == PATH_QUEUE_SURFACE || word == round_words + PATH_QUEUE_SURFACE)
            grid = word - PATH_QUEUE_SURFACE + round_words - PATH_COMPUTE_SURFACE_BACK;
        else if (word == PATH_QUEUE_WALK_EXIT) grid = round_words - PATH_COMPUTE_WALK_EXIT_BACK;
        else if (word == PATH_QUEUE_OPAQUE_ENDPOINT) grid = round_words - PATH_COMPUTE_OPAQUE_ENDPOINT_BACK;
        else if (word == PATH_QUEUE_BOUNDARY) grid = round_words - PATH_COMPUTE_BOUNDARY_BACK;
        else if (word == PATH_QUEUE_COMMIT) grid = round_words - PATH_COMPUTE_COMMIT_BACK;
        else if (word == PATH_QUEUE_ATTENUATE) grid = round_words - PATH_COMPUTE_ATTENUATE_BACK;
        else if (word == PATH_QUEUE_MISS) grid = round_words - PATH_COMPUTE_MISS_BACK;
        else if (word == PATH_QUEUE_FINISH) grid = round_words - PATH_COMPUTE_FINISH_BACK;
        if (grid != 0u) {
            uint groups = ((first + count + PATH_BUILTIN_SURFACE_WIDTH - 1u) / PATH_BUILTIN_SURFACE_WIDTH)
                - ((first + PATH_BUILTIN_SURFACE_WIDTH - 1u) / PATH_BUILTIN_SURFACE_WIDTH);
            if (groups > 0u) {
                InterlockedAdd(path_pixels[header(grid)], groups);
            }
        }
    }
}
void reserve_authored_queue(uint word, uint count, out uint first) {
    InterlockedAdd(path_pixels[header(word)], count, first);
}
void publish_regions(uint word, uint last) {
    InterlockedMax(path_pixels[header(word)], last);
    if (builtin_surface_grid() && word == PATH_QUEUE_REGION_PREFIX && last > 0u) {
        InterlockedMax(path_pixels[header(round_words - PATH_COMPUTE_REGION_PREFIX_BACK)], min(last, 65535u));
    }
}
uint column_address(PathColumn column, uint slot) {
    if (uint(column)>=uint(PathColumn.FirstAccepted)) {
        uint end=path_settings.queue_layout.w;
        uint medium_planes=(MediumColumn.Count+uint((frame.medium.w&2u)!=0u))*uint(has_media());
        uint stream_planes=2u;
        uint film_end=has_catcher_film() ? uint(PathColumn.End) : uint(PathColumn.CatcherSlots);
        return end-(medium_planes+stream_planes+film_end-uint(column))*path_settings.propagation.y+slot;
    }
    return work_column(column,path_settings.propagation.y,slot);
}
// The low byte is the traversal mask. A null crossing changes this mask but
// keeps the preceding proposal's event in the high byte for environment MIS.
#define ray_event_shift 8u
#define ray_permission_mask 255u
uint ray_permissions(uint slot) {
    return path_pixels[column_address(PathColumn.RayEvent,slot)] & ray_permission_mask;
}
uint last_scatter_event(uint events) {
    return events>ray_permission_mask ? events>>ray_event_shift : events;
}
// Bit 16 marks a continuation whose closest hit replays lamp hits for MIS.
// Surface sets it at launch. closest_hit consumes and clears it before any
// other stage reads the event word.
static const uint lamp_replay_event=0x10000u;
// Optional columns grow back from the first round header. Stock spectral
// paths retain their wavelength and precomputed color factors. Authored optics retain the observer,
// and a sensor retains the quantities it receives for each arrival.
enum CameraPlane : uint { PATH_CAMERA_COLUMNS }
uint survival_word(uint slot) {
    return path_settings.queue_layout.z-path_settings.propagation.y+slot;
}
bool early_surface_gate() {
    return !has_media() && !has_catcher_film() && !arrival_sensor();
}
float2 contribution_limits(uint slot) {
    // Clamp physical throughput, then compensate the surviving sample.
    return scene_clamp_limits() * asfloat(path_pixels[survival_word(slot)]);
}
uint optional_word(uint slot, uint plane) {
    return path_settings.queue_layout.z - (plane+2u)*path_settings.propagation.y + slot;
}
// The first seven optional planes hold this sample's guide until Finish accepts it.
uint camera_word(uint slot,uint plane) {
    return optional_word(slot,plane+path_settings.environment.w);
}
bool packed_direct_guides() { return direct_accumulate() && direct_guides(); }
// The host advances this range only after publishing every live plane.
uint film_start() { return path_pixels[PATH_FILM_WINDOW]; }
uint film_capacity() { return path_pixels[PATH_FILM_WINDOW + 1u]; }
uint film_window_pixels() { return min(film_capacity(), path_settings.pool.x - film_start()); }
uint packed_address(uint address) { return path_settings.pool.z + 4u * (address - film_start()); }
uint film_guide_address(uint plane, uint address) {
    uint stride = film_capacity();
    uint start = path_settings.pool.z + (packed_direct_guides() ? 4u * stride : 0u);
    return start + ((3u + uint(frame.flags.z != 0.)) * 12u + path_settings.environment.w * plane) * stride
        + (address - film_start());
}
bool guides_enabled() { return path_settings.environment.w != 0u || packed_direct_guides(); }
bool first_accepted(uint slot) {
    return packed_direct_guides()
        ? (path_pixels[column_address(PathColumn.FilmFlags, slot)] & film_first_accepted) != 0u
        : path_pixels[column_address(PathColumn.FirstAccepted, slot)] != 0u;
}
void mark_first_accepted(uint slot) {
    if (packed_direct_guides())
        path_pixels[column_address(PathColumn.FilmFlags, slot)] |= film_first_accepted;
    else
        path_pixels[column_address(PathColumn.FirstAccepted, slot)] = 1u;
}
void store_sample_guides(uint slot,float4 albedo,float3 normal) {
    for(uint k=0u;k<4u;++k) path_pixels[optional_word(slot,k)]=asuint(albedo[k]);
    for(uint k=0u;k<3u;++k) path_pixels[optional_word(slot,PATH_GUIDE_ALBEDO_PLANES+k)]=asuint(normal[k]);
}
void add_sample_guides(uint slot,float4 albedo,float3 normal) {
    if (packed_direct_guides()) {
        if (!all(isfinite(albedo)) || !all(isfinite(normal))) {
            path_pixels[column_address(PathColumn.FilmFlags, slot)] |= film_invalid;
            return;
        }
        uint cov = uint(round(clamp(albedo.w, 0., 1.)));
        if (cov == 0u) return;
        uint r10 = uint(round(clamp(albedo.x, 0., 1.) * 1022.));
        uint g10 = uint(round(clamp(albedo.y, 0., 1.) * 1022.));
        uint b10 = uint(round(clamp(albedo.z, 0., 1.) * 1022.));
        uint nx10 = uint(round(clamp(normal.x * 0.5 + 0.5, 0., 1.) * 1022.));
        uint ny10 = uint(round(clamp(normal.y * 0.5 + 0.5, 0., 1.) * 1022.));
        uint nz10 = uint(round(clamp(normal.z * 0.5 + 0.5, 0., 1.) * 1022.));
        uint2 size = path_image_size();
        uint addr = path_camera_pixel.y * size.x + path_camera_pixel.x;
        uint g_base = packed_address(addr);
        InterlockedAdd(path_pixels[g_base + 0u], r10 | (g10 << 16u));
        InterlockedAdd(path_pixels[g_base + 1u], b10 | (cov << 16u));
        InterlockedAdd(path_pixels[g_base + 2u], nx10 | (ny10 << 16u));
        InterlockedAdd(path_pixels[g_base + 3u], nz10);
        return;
    }
    for(uint k=0u;k<3u;++k)
        path_pixels[optional_word(slot,k)]=asuint(asfloat(path_pixels[optional_word(slot,k)])+albedo[k]);
    path_pixels[optional_word(slot,PATH_GUIDE_COVERAGE)]=asuint(max(asfloat(path_pixels[optional_word(slot,PATH_GUIDE_COVERAGE)]),albedo.w));
    for(uint k=0u;k<3u;++k)
        path_pixels[optional_word(slot,PATH_GUIDE_ALBEDO_PLANES+k)]=asuint(asfloat(path_pixels[optional_word(slot,PATH_GUIDE_ALBEDO_PLANES+k)])+normal[k]);
}
float3 camera_medium_transmittance(uint slot) {
    if(!has_media()) return float3(1.);
    float3 t;
    for(uint k=0u;k<3u;++k) t[k]=asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]);
    return max(t,float3(0.));
}
bool authored_camera() { return (frame.camera_program.z & 8u) != 0u; }
bool arrival_sensor() { return (frame.camera_program.z & 4u) != 0u; }
float camera_value(uint slot,uint plane) { return asfloat(path_pixels[camera_word(slot,plane)]); }
void store_camera_value(uint slot,uint plane,float value) { path_pixels[camera_word(slot,plane)]=asuint(value); }
float3 camera_vector(uint slot,uint plane) {
    return float3(camera_value(slot,plane),camera_value(slot,plane+1),camera_value(slot,plane+2));
}
float camera_depth(uint slot,float3 world) {
    if((frame.camera_program.z&2u)!=0u) {
        let distance=length(world-camera_vector(slot,CameraPlane.Observer));
        return distance/(1.+distance);
    }
    let clip=camera_world_clip(world,frame);
    return clip.z/clip.w;
}
void write_camera_depth(uint slot,float3 world) {
    if (writes_controls() && (path_settings.sampling.w&PATH_OUTPUT_DEPTH)!=0u)
        field_depth[slot_pixel(slot)]=float2(camera_depth(slot,world));
}
float4 path_hit_motion(DielectricHit hit,float3 world) {
    uint object=hit.object;
    float3 local=hit.field
        ? hit.field_hit.local
        : mul((float3x3)hit.world_to_object,world-object_model(object)[3].xyz);
    float3 previous=local;
    float3 following=local;
    if (!hit.field) {
        let g=PathGeometry(path_words,path_hit_buffers);
        let r=instance_hit_record<PathGeometry>(g,hit.instance);
        let kind=hit_geometry_kind<PathGeometry>(g,r);
        if (hit.barycentrics.x<0.) {
#ifdef VORK_NATIVE_CURVES
            if (kind==REG_HIT_KIND_CURVE) {
                if (g.word(r+REG_HIT_CURVE_COMPUTED)!=0u) {
                    let span=curve_span<PathGeometry>(g,r,hit.primitive);
                    float3 deriv;
                    let cur_center=curve_center(span,hit.barycentrics.y,deriv).xyz;
                    let offset=local-cur_center;
                    let first=g.load(g.word(r+REG_HIT_CURVE_SPANS),hit.primitive*5u)*8u;
                    let hist=g.word(r+REG_HIT_CURVE_HISTORY);
                    var prev_span=span;
                    prev_span.a=hit_vec4<PathGeometry>(g,hist,first);
                    prev_span.b=hit_vec4<PathGeometry>(g,hist,first+8u);
                    prev_span.c=hit_vec4<PathGeometry>(g,hist,first+16u);
                    prev_span.d=hit_vec4<PathGeometry>(g,hist,first+24u);
                    var next_span=span;
                    next_span.a=hit_vec4<PathGeometry>(g,hist,first+4u);
                    next_span.b=hit_vec4<PathGeometry>(g,hist,first+12u);
                    next_span.c=hit_vec4<PathGeometry>(g,hist,first+20u);
                    next_span.d=hit_vec4<PathGeometry>(g,hist,first+28u);
                    previous=curve_center(prev_span,hit.barycentrics.y,deriv).xyz+offset;
                    following=curve_center(next_span,hit.barycentrics.y,deriv).xyz+offset;
                }
            } else
#endif
            {
                let history=r+REG_RAY_HIT_RECORD_WORDS;
                let buf=g.word(history);
                if (buf!=0xffffffffu && point_surface_kind(kind)) {
                    let base=g.word(history+1u);
                    let stride=g.word(history+2u);
                    let next_off=g.word(history+3u);
                    let at=base+hit.primitive*stride;
                    let cur_pose=point_pose<PathGeometry>(g,r,hit.primitive);
                    let prev_pose=hit_vec4<PathGeometry>(g,buf,at);
                    let next_pose=hit_vec4<PathGeometry>(g,buf,at+next_off);
                    let offset=local-cur_pose.xyz;
                    // Analytic sphere/disc poses store radius in .w, while history stores diameter.
                    let cur_diam=2.*cur_pose.w;
                    previous=prev_pose.xyz+(cur_diam>0. ? offset*(prev_pose.w/cur_diam) : offset);
                    following=next_pose.xyz+(cur_diam>0. ? offset*(next_pose.w/cur_diam) : offset);
                }
            }
        } else {
            let history=r+REG_RAY_HIT_RECORD_WORDS;
            let buf=g.word(history);
            if (buf!=0xffffffffu) {
                let base=g.word(history+1u);
                let stride=g.word(history+2u);
                let next_off=g.word(history+3u);
                let weights=float3(1.-hit.barycentrics.x-hit.barycentrics.y,hit.barycentrics);
                let compact=hit_points<PathGeometry>(g,r)!=REG_HIT_TRIANGLE_POINTS_NONE;
                if (compact) {
                    let tr=hit_triangle_record<PathGeometry>(g,r);
                    let prev_pose=hit_vec4<PathGeometry>(g,buf,base);
                    let next_pose=hit_vec4<PathGeometry>(g,buf,base+next_off);
                    float3 prev_p=float3(0.);
                    float3 next_p=float3(0.);
                    [ForceUnroll] for (uint corner=0u;corner<3u;corner++) {
                        let ca=hit_compact_point_address<PathGeometry>(g,r,tr,hit.primitive,corner);
                        let cc=hit_compact_point_corner<PathGeometry>(g,tr,ca);
                        prev_p+=weights[corner]*(prev_pose.xyz+cc.offset*prev_pose.w*0.5);
                        next_p+=weights[corner]*(next_pose.xyz+cc.offset*next_pose.w*0.5);
                    }
                    previous=prev_p;
                    following=next_p;
                } else {
                    float3 prev_p=float3(0.);
                    float3 next_p=float3(0.);
                    [ForceUnroll] for (uint corner=0u;corner<3u;corner++) {
                        let row=hit_vertex_index<PathGeometry>(g,r,hit.primitive*3u+corner);
                        let at=base+row*stride;
                        prev_p+=weights[corner]*hit_vec3<PathGeometry>(g,buf,at);
                        next_p+=weights[corner]*hit_vec3<PathGeometry>(g,buf,at+next_off);
                    }
                    previous=prev_p;
                    following=next_p;
                }
            }
        }
    }
    if (collapsed_endpoint(objects[object].previous_model)) previous=local;
    if (collapsed_endpoint(objects[object].next_model)) following=local;
    let current_clip=mul(float4(world,1.),frame.vp);
    let previous_clip=mul(float4(previous,1.),mul(object_previous_model(object),frame.previous_vp));
    let next_clip=mul(float4(following,1.),mul(object_next_model(object),frame.next_vp));
    float4 motion=float4(0.);
    // The Vector control dispatch binds its adjacent camera as previous_vp.
    // Cycles maps a point on the perspective eye plane to the raster origin.
    let vector_endpoint = (uint(frame.projection.w) & (REG_OUTPUT_VECTOR_PREVIOUS | REG_OUTPUT_VECTOR_NEXT)) != 0u;
    let previous_ndc = vector_endpoint && previous_clip.w == 0. ? float2(-1., -1.) : previous_clip.xy / previous_clip.w;
    motion.xy=(current_clip.xy/current_clip.w-previous_ndc)*float2(.5,-.5);
    motion.zw=(next_clip.xy/next_clip.w-current_clip.xy/current_clip.w)*float2(.5,-.5);
    return motion;
}
uint world_surface_flags() {
#if defined(VORK_NO_SURFACE_PASSES) || defined(VORK_NO_PATH_AOV_PASSES)
    return 0u;
#else
    return path_pass_flags() & (PATH_PASS_WORLD_NORMAL | PATH_PASS_UV | PATH_PASS_AO | PATH_PASS_MIST | PATH_PASS_LOBE_COLORS | PATH_PASS_POSITION);
#endif
}
bool position_only() { return (world_surface_flags() & PATH_PASS_POSITION) != 0u; }
uint world_surface_scratch(uint address) {
    return address * path_catcher_stride() + path_extra_guides_offset() + (has_extra_guide_pass() ? 4u : 0u);
}
uint world_normal_row(uint plane, uint address) {
    return output_address(plane, address, 0u) + output_world_normal_offset();
}
uint camera_surface_marker(uint slot) {
    // The last optional camera plane belongs to the requested surface passes.
    let planes = (path_settings.sampling.z >> PATH_CAMERA_PLANES_SHIFT) & 255u;
    return camera_word(slot, planes - 1u);
}
void store_surface_sample(uint slot, uint address, uint row, float3 value, uint channels=7u) {
    let sample = float4(value, 1.);
    if (path_settings.pool.y > 1u) {
        let at = world_normal_row(sample_plane(slot), address) + 4u*row;
        var merged = sample;
        if (channels != 7u) {
            let previous = load_output(at);
            for (uint c=0u; c<3u; ++c) if ((channels & (1u << c)) == 0u) merged[c] = previous[c];
        }
        store_output(at, merged);
    } else {
        let at = world_surface_scratch(address) + row;
        var merged = sample;
        if (channels != 7u) {
            let previous = path_catcher[at];
            for (uint c=0u; c<3u; ++c) if ((channels & (1u << c)) == 0u) merged[c] = previous[c];
        }
        path_catcher[at].xyz = merged.xyz;
    }
}
float2 source_surface_uv(uint slot, uint object, float2 packed_uv) {
    if (path_settings.surface_tables.x == 0u) return packed_uv;
    let table = material_words[path_settings.surface_tables.x + 1u];
    if (table == 0u) return packed_uv;
    let column = material_words[table + material_record(object)];
    if (column == 0u) return packed_uv;
    let hit = load_hit(slot);
    if (hit.field || hit.barycentrics.x < 0.) return packed_uv;
    let g = PathGeometry(path_words, path_hit_buffers);
    let r = instance_hit_record<PathGeometry>(g, hit.instance);
    let tr = hit_triangle_record<PathGeometry>(g, r);
    let start = g.word(r + 9u) >> 24u;
    let offset = start + (column - 1u) * 4u;
    if (start == 0xffu || offset + 2u > tr.attribute_stride) return float2(0.);
    let bary = finite_barycentrics(hit.barycentrics);
    float2 uv = float2(0.);
    [ForceUnroll] for (uint corner = 0u; corner < 3u; ++corner) {
        let address = hit_ordinary_corner_address<PathGeometry>(g, r, tr, hit.primitive, corner);
        uv += bary[corner] * hit_vec4<PathGeometry>(g, tr.attributes, address.attribute + offset).xy;
    }
    return uv;
}
void write_world_surface(uint slot, uint object, float3 world, float3 face, Closure c, float3 view, float2 uv, float closure_weight, bool fibre=false, float3 fibre_albedo=float3(0.), bool null_crossing=false) {
#ifndef VORK_NO_PATH_AOV_PASSES
    let flags = world_surface_flags();
    if (flags == 0u || nominal_controls() || catcher_pass() || photon_pass()
        || (objects[object].metadata.y & REG_OBJECT_HOLDOUT) != 0u) return;
    let marker = camera_surface_marker(slot);
    // Geometry belongs to the nearest crossing. A null pane can itself receive
    // direct light, while lobes absent there can first contribute behind it.
    let claimed = path_pixels[marker];
    let geometric = (claimed & 1u) == 0u;
    let lobe_colors = (claimed >> 1u) != 0x1ffu && (flags & PATH_PASS_LOBE_COLORS) != 0u;
    if (!geometric && !lobe_colors) return;
    path_pixels[marker] = claimed | 1u;
    let address = slot_pixel_address(slot);
    if (geometric && (flags & PATH_PASS_POSITION) != 0u && slot_sample(slot) == 0u)
        store_world_position(address, world);
    if (geometric && (flags & PATH_PASS_MIST) != 0u) {
        let delta = world - (authored_camera() ? camera_vector(slot, CameraPlane.Observer) : frame.eye.xyz);
        let forward = -float3(frame.view[0].z, frame.view[1].z, frame.view[2].z);
        let distance = !authored_camera() && frame.flags.x > .5 ? dot(delta,forward) : length(delta);
        let start = asfloat(path_settings.surface_tables.z);
        let depth = asfloat(path_settings.surface_tables.w);
        let t = depth > 0. ? saturate((distance-start)/depth) : float(distance > start);
        let value = (path_pass_flags() & PATH_MIST_QUADRATIC) != 0u ? t*t
            : (path_pass_flags() & PATH_MIST_INVERSE_QUADRATIC) != 0u ? sqrt(t) : t;
        // Accumulate clear coverage so misses contribute full mist.
        store_surface_sample(slot, address, surface_pass_rows()-1u, float3(1.-value));
    }
    if (geometric && (flags & PATH_PASS_AO) != 0u) {
        let normal = dot(c.geometry_normal, view) < 0. ? -c.geometry_normal : c.geometry_normal;
        let sampler = path_sampler(slot_pixel(slot), slot_sample(slot), path_sample_count(), exposure_seed() ^ REG_SAMPLING_STREAM_RAY_GI);
        let disk = ray_concentric_disk(path_scatter(sampler).xy);
        let direction = mul(float3(disk, sqrt(max(0., 1.-dot(disk,disk)))), ray_basis(normal));
        queue_ao_visibility(slot, object, world, face, direction);
    }
    if (lobe_colors) {
        let row = countbits(flags & (PATH_PASS_WORLD_NORMAL | PATH_PASS_UV));
        float3 diffuse = float3(0.), glossy = fibre_albedo, transmission = fibre_albedo;
        if (!fibre) {
            let l = layers<Unspecialized,false>(c, view);
            let spec = specular_response<Unspecialized>(l.base,view);
            let diffuse_albedo = diffuse_quadrature(l.base) ? spec.directional_albedo : float3(-1.);
            var base = base_albedo<Unspecialized>(c,l,view,spec,diffuse_albedo,1.);
            // Both hemispheres of a thin subsurface sheet feed diffuse lighting.
            base.diffuse += REG_PI * thin_diffuse<false>(l.base,view,diffuse_albedo);
            let layer = material_layers<Unspecialized>(c,l,view,true,true);
            let reflected = layer.apply(base);
            transmission = l.throughput * l.crossing * (float3(1.) - base.reflected)
                * l.base.transmission_weight * (1. - l.base.base_metalness) * surface_transmission_tint(l.base);
            diffuse = reflected.diffuse;
            glossy = reflected.reflected;
        }
        float3 factors[3] = {diffuse * closure_weight, glossy * closure_weight, transmission * closure_weight};
        uint ownership = claimed | 1u;
        [ForceUnroll] for (uint family=0u; family<3u; ++family) {
            let shift = 1u + 3u*family;
            let available = 7u & ~(claimed >> shift);
            let value = factors[family];
            if (available != 0u) store_surface_sample(slot, address, row+family, value, available);
            let supported = uint(value.x > 0.) | (uint(value.y > 0.) << 1u) | (uint(value.z > 0.) << 2u);
            ownership |= (null_crossing ? supported : 7u) << shift;
        }
        path_pixels[marker] = ownership;
    }
    if (!geometric) return;
    if ((flags & PATH_PASS_UV) != 0u)
        store_surface_sample(slot, address, uint((flags & PATH_PASS_WORLD_NORMAL) != 0u), float3(source_surface_uv(slot, object, uv), 1.));
    if ((flags & PATH_PASS_WORLD_NORMAL) == 0u) return;
    float3 normal = c.geometry_normal;
    if (c.coat_weight > 0. && any(c.geometry_coat_normal != normal)) {
        float coat_fraction;
        transport_probabilities(c, view, coat_fraction);
        let combined = lerp(normal, c.geometry_coat_normal, coat_fraction);
        if (dot(combined, combined) > 0.) normal = normalize(combined);
    }
    store_surface_sample(slot, address, 0u, normal);
#endif
}
void write_world_surface(uint slot, HitSurface h, float3 view) {
    // The sampled strand event controls visibility. Both events transport the
    // marginal RGB response, so both must factor its white-environment integral.
    float3 fibre_albedo = float3(0.);
    if (h.s.is_hair && (world_surface_flags() & PATH_PASS_LOBE_COLORS) != 0u)
        fibre_albedo = strand_world(h.s.hair0, h.s.hair1, h.s.strand, h.s.geometric, view, float3(1.));
    write_world_surface(slot, h.v.object, h.v.world, h.face, h.s.closure, view, h.v.TEXCOORD_0,
        h.s.weight, h.s.is_hair, fibre_albedo);
}
void store_material_index(uint2 pixel, uint object) {
    if ((path_pass_flags() & PATH_PASS_MATERIAL_INDEX) == 0u || !nominal_controls()) return;
    let plane = (path_pass_flags() >> 16u) + 3u * surface_pass_rows() - 2u * uint((path_pass_flags() & PATH_PASS_MIST) != 0u);
    let size = path_image_size();
    let index = object == ~0u ? 0u : material_words[material_words[path_settings.surface_tables.x] + object];
    film_pixels[plane*size.x*size.y + pixel.y*size.x + pixel.x] = asuint(float(index));
}
// Vector endpoints keep their float32 pixel displacement through readback.
void store_path_motion(uint2 pixel, float4 motion) {
    let flags = uint(frame.projection.w);
    let previous = (flags & REG_OUTPUT_VECTOR_PREVIOUS) != 0u;
    if (previous || (flags & REG_OUTPUT_VECTOR_NEXT) != 0u) {
        let size = path_image_size();
        let count = size.x * size.y;
        let plane = REG_FLOAT_MOTION_PLANE + (previous ? 2u : 4u);
        let address = plane * count + pixel.y * size.x + pixel.x;
        let displacement = motion.xy * float2(size) * (previous ? float2(-1.,1.) : float2(1.,-1.));
        film_pixels[address] = asuint(displacement.x);
        film_pixels[address + count] = asuint(displacement.y);
    } else {
        field_motion[pixel] = motion;
    }
}
void write_path_controls(uint slot,DielectricHit hit,float3 world,float3 shading_normal) {
    if (!writes_controls()) return;
    let pixel=slot_pixel(slot);
    write_camera_depth(slot,world);
    store_material_index(pixel, hit.object);
    if ((path_settings.sampling.w&PATH_OUTPUT_IDS)!=0u) field_ids[pixel]=uint(objects[hit.object].opacity.y);
    if ((path_settings.sampling.w&PATH_OUTPUT_NORMALS)!=0u) field_normals[pixel]=float4(shading_normal,0.);
    if ((path_settings.sampling.w&PATH_OUTPUT_MOTION)!=0u) store_path_motion(pixel,path_hit_motion(hit,world));
}
void store_camera_vector(uint slot,uint plane,float3 value) {
    for(uint i=0;i<3;++i) store_camera_value(slot,plane+i,value[i]);
}
uint spectral_planes() { return arrival_sensor() ? uint(CameraPlane.SegmentSampledLightLength)+1u : (authored_camera() ? PATH_AUTHORED_CAMERA_PLANES : 1u); }
bool spectral_camera() { return (frame.camera_program.z & 1u) != 0u; }
bool visible_spectral_sampling() { return (frame.camera_program.z & (32u | 4u | 8u)) == 32u; }
bool weighted_camera() { return (frame.camera_program.z & 16u) != 0u; }
uint weight_plane() { return spectral_planes()+7u*uint(spectral_camera()); }
uint base_camera_planes() {
    return weighted_camera() ? weight_plane() + 3u
        : spectral_camera() ? spectral_planes() + 7u
        : arrival_sensor() ? uint(CameraPlane.SegmentSampledLightLength) + 1u
        : authored_camera() ? uint(CameraPlane.ObserverZ) + 1u : 0u;
}
void store_prefix_wavelength(uint slot,float nm) {
    store_camera_value(slot,spectral_planes()+wavelength_or_illuminant_offset,nm);
}
void store_illuminant(uint slot,float factor) {
    store_camera_value(slot,spectral_planes()+wavelength_or_illuminant_offset,factor);
}
void store_spectral_factors(uint slot) {
    uint at=spectral_planes();
    store_camera_vector(slot,at,spectral_basis(vork_path_wavelength));
    store_illuminant(slot,spectral_illuminant(vork_path_wavelength));
    let nm=path_sensor_context.wavelength;
    let vis=visible_spectral_sampling() ? spectral_visible_weight(nm) : 1.;
    store_camera_vector(slot,at+4u,spectral_response(nm)*vis);
}
void restore_wavelength(uint slot) {
    if (spectral_camera()) {
        float wavelength = camera_value(slot,CameraPlane.Wavelength);
        path_sensor_context.wavelength = wavelength;
        path_wavelength_scale = authored_camera() ? camera_value(slot,CameraPlane.Scale) : 1.;
        vork_path_wavelength = wavelength*path_wavelength_scale;
        path_basis_word=camera_word(slot,spectral_planes());
    }
}
// All stages reconstruct the same scramble throughout a nominal exposure.
uint exposure_seed() {
    let seed = path_settings.sampling.y;
    let flags = path_settings.sampling.z;
    let nominal_frame = asuint(frame.scene.y);
    return seed ^ pixel_hash((flags & PATH_ANIMATED_SEED) != 0u ? nominal_frame : 0u);
}
// The wavelength dimension belongs to the pixel/sample, independent of bounce.
float interface_wavelength(uint slot) {
    uint2 pixel;
    let sampler=slot_sampler(slot,pixel);
    let u=path_wavelength_sample(sampler);
    return visible_spectral_sampling()
        ? spectral_visible_wavelength(u)
        : REG_SPECTRAL_MIN_NM+REG_SPECTRAL_SPAN_NM*u;
}
// Until a path accepts glass its film contributions stay RGB. The unused
// response plane carries the scalar weight of the same sampled continuation.
bool deferred_spectrum() {
#ifdef VORK_NO_DEFERRED_SPECTRUM
    return false;
#else
    return (frame.camera_program.z&32u)!=0u && vork_path_wavelength<=0.;
#endif
}
float prefix_wavelength(uint slot) { return camera_value(slot,spectral_planes()+wavelength_or_illuminant_offset); }
uint prefix_plane() { return spectral_planes()+4u; }
float3 prefix_weight(uint slot) { return camera_vector(slot,prefix_plane()); }
void scale_prefix(uint slot,float3 factor) {
    store_camera_vector(slot,prefix_plane(),prefix_weight(slot)*factor);
}
float spectral_prefix_color(uint slot,float3 rgb) {
    return reflectance_at(rgb,camera_vector(slot,spectral_planes()));
}
float3 attenuate_path_prefix(uint slot,PathBoundary boundary,float distance) {
    if(deferred_spectrum() && boundary.attenuation.depth>0. && distance<REG_FP32_MAX) {
        let tint=spectral_prefix_color(slot,boundary.attenuation.color);
        scale_prefix(slot,transmission_attenuation(float3(tint),boundary.attenuation.depth,distance).x);
    }
    return boundary_attenuation(boundary,distance);
}
void enter_dispersive_interface(uint slot) {
    if ((frame.camera_program.z&32u)==0u || vork_path_wavelength>0.) return;
    let prefix=prefix_weight(slot);
    store_camera_value(slot,CameraPlane.Wavelength,prefix_wavelength(slot));
    restore_wavelength(slot);
    store_spectral_factors(slot);
    store_vector(PathColumn.ThroughputR,slot,prefix);
}
float3 film_response() { return vork_path_wavelength>0. ? spectral_factors(4u) : float3(1.); }
void restore_sensor(uint slot) {
    if (arrival_sensor()) {
        path_sensor_context.uv=float2(camera_value(slot,CameraPlane.FilmU),camera_value(slot,CameraPlane.FilmV));
        path_sensor_context.time=camera_value(slot,CameraPlane.Time);
    }
}
float3 arrival(uint slot,float distance) {
    if (!spectral_camera() && !arrival_sensor()) return float3(1.);
    restore_sensor(slot);
    return path_arrival(distance);
}
void advance_optics(uint slot,float3 world,float ior) {
    let distance=length(world-camera_vector(slot,CameraPlane.PhysicalOrigin));
    store_camera_value(slot,CameraPlane.OpticalLength,camera_value(slot,CameraPlane.OpticalLength)+distance*ior);
    store_camera_vector(slot,CameraPlane.PhysicalOrigin,world);
}
void store_vector(PathColumn first, uint slot, float3 value) {
    store_work_vector(path_pixels, column_address(first, 0u), slot, value);
}

float3 load_vector(PathColumn first, uint slot) {
    return load_work_vector(path_pixels, column_address(first, 0u), slot);
}

enum PathQueue : uint { PATH_PRIMARY_QUEUES }
void enqueue(PathQueue queue, PathColumn slots, uint slot) {
    uint base = 0u;
    uint count = WaveActiveCountBits(true);
    uint word = PATH_DISPATCH_WORDS * uint(queue);
    uint stage = path_settings.propagation.z;
    bool next_round = queue == PathQueue.Closest
        && stage != PATH_MARKER_ADMIT_CAMERA
        && stage != PATH_MARKER_CAMERA_BOUNDARY
        && stage != PATH_MARKER_ADMIT_CATCHER;
    if (next_round) {
        if (WaveIsFirstLane()) InterlockedAdd(path_pixels[next_header(word)], count, base);
    } else {
        if (WaveIsFirstLane()) reserve_queue(word, count, base);
    }
    uint offset = WaveReadLaneFirst(base) + queue_lane_offset();
    path_pixels[column_address(slots, offset)] = slot;
}

// Straight crossings keep the bounce count. Surface and phase continuations increment it.
bool camera_segment(uint slot) {
    return path_progress(slot)==0u;
}
RayDesc path_segment_ray(uint slot) {
    RayDesc ray;
    ray.Origin=load_vector(PathColumn.OriginX,slot);
    ray.Direction=load_vector(PathColumn.DirectionX,slot);
    ray.TMin=0.;
    ray.TMax=asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]);
    return ray;
}
// A reference is launched only for a full path that reached the receiver.
// Revisit its straight-through surfaces so both arms draw free-flight distances
// over the same camera intervals. Volume and light traversal keep their filters.
bool replay_camera_nulls(uint slot) {
    return catcher_pass() && has_media() &&
        (path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_camera_null)!=0u && camera_segment(slot);
}
// A launch covers columns from tile.x of every tile.w-th row from tile.y. A
// nonzero tile.z passes over every tile.z-th of those rows, from the first.
uint2 tile_pixel(uint2 local) {
    uint step = local.y;
    if (path_settings.tile.z > 1u) step += step / (path_settings.tile.z - 1u) + 1u;
    return uint2(path_settings.tile.x + local.x, path_settings.tile.y + step * path_settings.tile.w);
}
// Slots keep their initial pixel and sample plane until the batch drains.
uint4 path_depths(uint slot) {
    return load_work_depths(path_pixels,path_settings.propagation.y,slot);
}
uint path_progress(uint slot) {
    // Straight transmission spends transport depth but preserves the last
    // scattering vertex for MIS, camera visibility and path sampling.
    return path_depths(slot).x-(path_pixels[column_address(PathColumn.TransparentCount,slot)]>>16u);
}
void store_scatter_depths(uint slot,uint4 depths,uint event) {
    depths+=uint4(1u,uint(event==REG_RAY_DIFFUSE),uint(event==REG_RAY_SPECULAR),uint(event==REG_RAY_TRANSMISSION));
    store_work_depths(path_pixels,path_settings.propagation.y,slot,depths);
}
// A visibility connection forks the remaining path budgets before its
// source slot advances. Its solid crossings also spend total depth.
uint connection_crossings(uint slot) {
    let depths=path_depths(slot);
    let remaining=min(path_settings.bounces.x-min(path_settings.bounces.x,depths.x),
        path_settings.bounces.w-min(path_settings.bounces.w,depths.w));
    let transparent=path_pixels[column_address(PathColumn.TransparentCount,slot)]&0xffffu;
    return transparent|((solid_crossing_limit()-remaining)<<16u);
}
bool take_path_crossing(uint slot,bool solid,uint object) {
    let at=column_address(PathColumn.TransparentCount,slot);
    uint budget=connection_crossings(slot);
    if(!take_crossing(budget,solid,object)) return false;
    if(solid) store_scatter_depths(slot,path_depths(slot),REG_RAY_TRANSMISSION);
    path_pixels[at]+=solid ? 1u<<16u : 1u;
    return true;
}
// Admission follows tile order for locality. Store a global plane-major
// identity so later stages need neither window metadata nor tile division.
void decode_admission(uint id, out uint local, out uint plane) {
    if (path_settings.pool.y <= 1u) {
        local = id;
        plane = 0u;
        return;
    }
    uint pixels = path_settings.pool.x;
    if (direct_accumulate() || has_media()) {
        // Keep the rays of a scanline together across sample planes. A small
        // live pool can then reuse the same geometry and textures on refill.
        if (direct_accumulate()) pixels = film_window_pixels();
        uint batch_planes = path_pixels[PATH_STREAM_LIMIT] / pixels;
        uint tile_pixels = min(pixels, direct_accumulate() ? 32768u : path_image_size().x);
        uint full_tile_work = tile_pixels * batch_planes;
        uint tile = id / full_tile_work;
        uint tile_start = tile * tile_pixels;
        uint rem_pixels = min(tile_pixels, pixels - tile_start);
        uint in_tile = id - tile * full_tile_work;
        plane = path_settings.boundaries.z + in_tile / rem_pixels;
        local = (direct_accumulate() ? film_start() : 0u) + tile_start + (in_tile % rem_pixels);
    } else {
        plane = path_settings.boundaries.z + id / pixels;
        local = id % pixels;
    }
}
uint sample_plane(uint slot) {
    return path_settings.pool.y <= 1u ? 0u
        : path_settings.boundaries.z + slot_work_id(slot) / path_settings.pool.x;
}
// Resuming inside a batch regenerates the same light paths. Camera
// samples still start at the requested offset within the batch.
// Ordered guide subsets share one photon map across the logical interval.
uint photon_interval() { return path_settings.sampling.x; }
uint photon_pass_first_sample() {
    uint first = uint(frame.temporal.x);
    return first - first % photon_interval();
}
uint transport_end() {
    if (!direct_accumulate()) return uint(frame.temporal.y);
    return min(uint(frame.temporal.z), photon_pass_first_sample() + photon_interval());
}
uint path_plane_sample(uint plane) {
    uint first = photon_pass() ? photon_pass_first_sample() : uint(frame.temporal.x);
    return first + plane;
}
uint slot_sample(uint slot) { return path_plane_sample(sample_plane(slot)); }
uint2 slot_pixel(uint slot) {
    uint width = path_image_size().x;
    uint local = slot_work_id(slot);
    if (path_settings.pool.y > 1u) local %= path_settings.pool.x;
    return tile_pixel(uint2(local % width, local / width));
}
PathSampler slot_sampler(uint slot,out uint2 pixel) {
    pixel=slot_pixel(slot);
    return path_sampler(pixel,slot_sample(slot),uint(frame.temporal.y),exposure_seed());
}
void mark_invalid_pixel(uint address) {
    InterlockedOr(film_pixels[path_settings.matte.y+address/32u],1u<<(address%32u));
}
void record_light_drops(uint slot,uint dropped) {
    if(dropped!=0u && !nominal_controls() && !position_only()) {
        let pixel=slot_pixel(slot);
        let address=pixel.y*path_image_size().x+pixel.x;
        if(path_settings.pool.y>1u && (asuint(path_settings.adaptive.w)&PATH_ADAPTIVE)!=0u) {
            // The exposure can still skip this speculative sample.
            path_pixels[output_address(sample_plane(slot),address,1u+path_settings.environment.z)]+=dropped;
        } else {
            record_dropped_light_samples(shader_errors,dropped);
            mark_invalid_pixel(address);
        }
    }
}
void invalidate_continuation(uint slot) {
    path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_invalid;
    route_after_surface(slot,false,false);
}
// Sample planes outlive their slots until the frame graph consumes them
// in exposure order. They start immediately beyond the final round header.
void store_output(uint at, float4 value) {
    for (uint k=0u;k<4u;++k) path_pixels[at+k]=asuint(value[k]);
}
float4 load_output(uint at) {
    return asfloat(uint4(path_pixels[at],path_pixels[at+1],path_pixels[at+2],path_pixels[at+3]));
}
// The host clears each window before admission, including ordered guides.
// Rejected and invalid paths therefore contribute zero without a write.
// In units of 2^-149, 64 finite binary32 values need 283 magnitude bits.
// Each 24-bit mantissa touches at most two adjacent radix-2^25 digits.
// Even 64 maximal digits plus carry fit signed i32 (including -2^31).

uint digit_address(uint address, uint channel) {
    return path_settings.pool.z + (packed_direct_guides() ? 4u * film_capacity() : 0u)
        + channel * 12u * film_capacity() + address - film_start();
}
static const uint digit_mask = 0x1ffffffu;
void add_digit_sample(uint address, uint channel, float x) {
    uint bits = asuint(x);
    uint e = (bits >> 23u) & 255u;
    uint m = (bits & 0x7fffffu) | (e != 0u ? 0x800000u : 0u);
    if (m == 0u) return;
    uint shift = max(e, 1u) - 1u;
    uint at = digit_address(address, channel) + (shift / 25u) * film_capacity();
    uint lo = (m << (shift % 25u)) & digit_mask;
    uint hi = m >> (25u - shift % 25u);
    if (lo != 0u) InterlockedAdd(path_pixels[at], bits >> 31u != 0u ? 0u - lo : lo);
    if (hi != 0u) InterlockedAdd(path_pixels[at + film_capacity()], bits >> 31u != 0u ? 0u - hi : hi);
}
float resolve_digits(uint address, uint channel) {
    uint at = digit_address(address, channel);
    int d[12];
    int carry = 0;
    [unroll] for (uint i = 0u; i < 12u; ++i) {
        d[i] = asint(path_pixels[at + i * film_capacity()]) + carry;
        carry = d[i] >> 25;
        d[i] &= int(digit_mask);
    }
    // Carry out is the sign extension. Convert to magnitude and retain
    // the leading two digits plus a sticky bit for all lower positions.
    bool negative = carry < 0;
    uint sign = negative ? 0x80000000u : 0u;
    carry = 0;
    uint top = 0u, next = 0u, sticky = 0u, exponent = 0u;
    uint prev = 0u, lower = 0u;
    [unroll] for (uint j = 0u; j < 12u; ++j) {
        int v = (negative ? -d[j] : d[j]) + carry;
        carry = v >> 25;
        uint digit = uint(v) & digit_mask;
        if (digit != 0u) {
            top = digit;
            next = prev;
            sticky = lower;
            exponent = j * 25u;
        }
        lower |= prev;
        prev = digit;
    }
    if (exponent == 0u && top < 0x1000000u) return asfloat(sign | top);
    uint bit = uint(firstbithigh(top));
    uint biased = exponent + bit - 22u;
    // IEEE overflow, including a rounding carry out of the largest binade.
    if (biased >= 255u) return asfloat(sign | 0x7f800000u);
    // Extract the leading 24 bits and the guard bit, then round ties to even.
    uint head = (top << (24u - bit)) | (next >> (bit + 1u));
    sticky |= next & ((1u << (bit + 1u)) - 1u);
    uint rounded = (head >> 1u) + uint((head & 1u) != 0u && (sticky != 0u || (head & 2u) != 0u));
    return asfloat(sign | (((biased - 1u) << 23u) + rounded));
}
void publish_sample(uint3 dispatch_id) {
    uint2 pixel = dispatch_id.xy;
    uint2 size = path_image_size();
    uint slot = pixel.y * size.x + pixel.x;
    if (direct_accumulate()) {
        if (slot >= film_window_pixels()) return;
        slot += film_start();
        pixel = uint2(slot % size.x, slot / size.x);
        uint count = max(uint(frame.composite_optics.y), 1u);
        float4 value = 0., guide_albedo = 0., guide_normal = 0.;
        for (uint k = 0u; k < 3u + uint(frame.flags.z != 0.); ++k) value[k] = resolve_digits(slot, k);
        for (uint plane = 0u; plane < count; ++plane) {
            uint at = film_guide_address(plane, slot);
            if (path_settings.environment.w != 0u) {
                for (uint k = 0u; k < 4u; ++k) guide_albedo[k] += asfloat(path_pixels[at + k * film_capacity()]);
                for (uint k = 0u; k < 3u; ++k) guide_normal[k] += asfloat(path_pixels[at + (4u + k) * film_capacity()]);
            }
        }
        if (path_settings.environment.w != 0u) {
            if (uint(frame.temporal.x) > 0u) {
                guide_albedo += load_path_guide(slot, 0u);
                guide_normal += load_path_guide(slot, 1u);
            }
            store_path_guide(slot, 0u, guide_albedo);
            store_path_guide(slot, 1u, guide_normal);
        }
        if (frame.flags.z == 0.) value.w = max(frame.composite_optics.y, 1.);
        path_output[pixel] = value;
        if (packed_direct_guides()) {
            uint g_base = packed_address(slot);
            uint w0 = path_pixels[g_base + 0u];
            uint w1 = path_pixels[g_base + 1u];
            uint w2 = path_pixels[g_base + 2u];
            uint w3 = path_pixels[g_base + 3u];
            float cov = float(w1 >> 16u);
            float4 albedo = float4(
                float(w0 & 0xffffu) * (1. / 1022.),
                float(w0 >> 16u) * (1. / 1022.),
                float(w1 & 0xffffu) * (1. / 1022.),
                cov);
            float4 normal = float4(
                float(w2 & 0xffffu) * (2. / 1022.) - cov,
                float(w2 >> 16u) * (2. / 1022.) - cov,
                float(w3 & 0xffffu) * (2. / 1022.) - cov,
                0.);
            if (uint(frame.temporal.x) > 0u) {
                albedo += load_path_guide(slot, 0u);
                normal += load_path_guide(slot, 1u);
            }
            store_path_guide(slot, 0u, albedo);
            store_path_guide(slot, 1u, normal);
        }
        return;
    }
    bool adaptive = (asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) != 0u;
    uint sample = uint(frame.temporal.x) % path_settings.pool.y;
    uint at = output_address(sample,slot,0u);
    float4 value = load_output(at);
    uint index=uint(frame.temporal.x);
    PathMoment moment={};
    if(adaptive && !begin_path_sample(true,pixel,size.x,size.y,index,exposure_seed(),moment)) return;
    uint flags=asuint(value.w);
    value.w = has_media() ? asfloat(path_pixels[at + output_medium_coverage_offset()]) : float(flags&film_covered);
    if ((flags & (1u << uint(FilmBit.Holdout))) != 0u)
        value = float4(0., 0., 0., float(frame.flags.z == 0.));
    for (uint a=0u;a<path_settings.environment.z;++a)
        path_aovs[slot*path_settings.environment.z+a]=load_output(at+4u*(a+1u));
    uint gcount = light_group_count();
    if (gcount != 0u) {
        uint lg = at + output_light_group_offset();
        uint lg_base = slot * path_catcher_stride() + path_lg_offset();
        for (uint g = 0u; g < gcount; ++g)
            path_catcher[lg_base + g] = float4(
                asfloat(path_pixels[lg + 3u * g]),
                asfloat(path_pixels[lg + 3u * g + 1u]),
                asfloat(path_pixels[lg + 3u * g + 2u]),
                0.
            );
    }
    commit_film_sample(slot+sample*size.x*size.y,pixel,value,(flags&film_invalid)!=0u,has_authored_flight && (flags&film_stalled)!=0u);
    if(adaptive) {
        uint dropped=path_pixels[at+4u*(1u+path_settings.environment.z)];
        if(dropped!=0u) {
            record_dropped_light_samples(shader_errors,dropped);
            mark_invalid_pixel(slot);
        }
        value=finish_path_sample(slot,index,value,moment,exposure_seed());
    }
    path_output[pixel]=value;
}

// A fixed camera batch with no containment stage has a contiguous closest
// queue. Its first traversal can use the slot index directly.
bool dense_camera_queue() {
    return !stream_refill() && (asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) == 0u && path_settings.propagation.x == 0u && !catcher_pass();
}
// The caller clears the indirect width and sets height and depth to one.
enum FlightPlane : uint { PATH_FLIGHT_COLUMNS }
uint flight_word(uint slot,FlightPlane plane) {
    return path_settings.authored_flight.z+uint(plane)*path_settings.propagation.y+slot;
}
float3 flight_vector(uint slot,FlightPlane plane) {
    let base=flight_word(slot,plane);
    let stride=path_settings.propagation.y;
    return asfloat(uint3(path_pixels[base],path_pixels[base+stride],path_pixels[base+2u*stride]));
}
void store_flight_vector(uint slot,FlightPlane plane,float3 value) {
    for(uint i=0;i<3;i++) path_pixels[flight_word(slot,plane)+i*path_settings.propagation.y]=asuint(value[i]);
}
PathWorkAdmission work_admission_at(uint enqueue_header) {
    let features=uint(has_procedural_hits()) | (uint(tracks_optics())<<work_has_solids_shift) |
        (uint(has_media())<<work_has_medium_shift) | (uint((frame.medium.w&2u)!=0u)<<work_has_interior_shift);
    PathWorkAdmission admission={path_settings.propagation.y,enqueue_header,path_settings.queue_layout.z,path_settings.queue_layout.w-2u*path_settings.propagation.y,features};
    return admission;
}

bool initialize_camera_slot(uint slot, uint2 pixel, uint plane, bool reference, uint enqueue_header) {
    uint2 size = path_image_size();
#ifdef VORK_PHOTON_STAGE
    let camera_pass = !photon_pass();
#else
    const bool camera_pass = true;
#endif
    bool adaptive = (asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) != 0u;
    uint window_index = uint(frame.temporal.x) + plane;
#ifdef VORK_PHOTON_STAGE
    if(photon_pass() && slot>=photon_count()) return false;
#endif
    uint sample_end = transport_end();
    if (plane >= path_settings.pool.y || window_index >= sample_end) return false;
    // Admission follows the delivery window. Sampling and stochastic hit
    // tests must agree on the path identity when light paths are regenerated.
    uint index = path_plane_sample(plane);
    if (camera_pass && path_settings.pool.y > 1u && !direct_accumulate() && !nominal_controls()) {
        uint at = output_address(plane,pixel.y*size.x+pixel.x,0u);
        if(adaptive) path_pixels[at+4u*(1u+path_settings.environment.z)]=0u;
        for (uint row=0u; row<surface_pass_rows(); ++row)
            store_output(at + output_world_normal_offset() + 4u*row, float4(0.));
        for (uint a=0u;a<path_settings.environment.z;++a) store_output(at+4u*(a+1u),float4(0.));
        uint gcount = light_group_count();
        if (gcount != 0u) {
            uint lg = at + output_light_group_offset();
            for (uint w = 0u; w < 3u * gcount; ++w) path_pixels[lg + w] = 0u;
        }
    }
    if (camera_pass && path_settings.pool.y == 1u && adaptive && !reference && !nominal_controls()) {
        PathMoment moment;
        if (!begin_path_sample(true, pixel, size.x, size.y, index, exposure_seed(), moment)) return false;
    }
    if (path_settings.pool.y > 1u && adaptive && frame.temporal.x > 0.) {
        let m = path_moments[pixel.y*size.x+pixel.x];
        let cap = uint(frame.temporal.y);
        // Publication can reallocate at a doubling inside this batch. Trace
        // those speculative planes even when the previous budget is exhausted.
        uint next = path_pilot_count(cap);
        let doublings=next<cap ? uint(firstbithigh((cap-1u)/next))+1u : 0u;
        for(uint step=0u;;step++) {
            if(next>uint(frame.temporal.x) || next>=cap) break;
            if(loop_exhausted(step,doublings,REG_LOOP_SITE_PILOT_DOUBLING)) return false;
            next+=min(next,cap-next);
        }
        if (index < next && !path_selected(pixel, index, m, cap, exposure_seed())) return false;
    }
    // Requested but unwritten AOVs still return zero even when no hit evaluation is needed.
    if(camera_pass && !nominal_controls() && !catcher_pass() && path_settings.pool.y==1u) {
        uint addr = pixel.y*size.x+pixel.x;
        for(uint a=0u;a<path_settings.environment.z;++a)
            path_aovs[addr*path_settings.environment.z+a]=0.;
        uint surface = world_surface_scratch(addr);
        for (uint row=0u; row<surface_pass_rows(); ++row) path_catcher[surface + row].xyz = float3(0.);
        uint gcount = light_group_count();
        if (gcount != 0u) {
            uint lg_base = addr * path_catcher_stride() + path_lg_offset();
            for (uint g = 0u; g < gcount; ++g) path_catcher[lg_base + g] = float4(0.);
        }
        if (has_lighting_passes()) {
            uint lbase = layer_pixel_base(addr);
            for (uint b = 0u; b < 13u; ++b) path_catcher[lbase + b] = float4(0.);
        }
        if (has_variance_pass() && uint(frame.temporal.x) == 0u) {
            uint vbase = addr * path_catcher_stride() + path_variance_offset();
            path_catcher[vbase + 0u] = float4(0.);
            path_catcher[vbase + 1u] = float4(0.);
        }
        if (has_extra_guide_pass()) {
            uint ebase = extra_guide_pixel_base(addr);
            path_catcher[ebase + 0u] = float4(0.);
            path_catcher[ebase + 1u] = float4(0.);
            path_catcher[ebase + 2u] = float4(0.);
            if (uint(frame.temporal.x) == 0u) path_catcher[ebase + 3u] = float4(0.);
        }
        let cbase = crypto_sample_base();
        if (cbase != 0u) {
            film_pixels[cbase * (size.x * size.y) + addr] = 0u;
        }
    }
    if (camera_pass && writes_controls() && !catcher_pass()) {
        if ((path_settings.sampling.w&PATH_OUTPUT_DEPTH)!=0u) field_depth[pixel]=float2(1.);
        store_material_index(pixel, ~0u);
        if ((path_settings.sampling.w&PATH_OUTPUT_IDS)!=0u) field_ids[pixel]=0u;
        if ((path_settings.sampling.w&PATH_OUTPUT_NORMALS)!=0u) field_normals[pixel]=float4(0.);
        if ((path_settings.sampling.w&PATH_OUTPUT_MOTION)!=0u) store_path_motion(pixel,float4(0.));
    }
    if (camera_pass && first_outputs_requested() && !catcher_pass() && !packed_direct_guides()) {
        path_pixels[column_address(PathColumn.FirstAccepted,slot)]=0u;
        if (!nominal_controls() && path_settings.environment.w!=0u)
            store_sample_guides(slot,float4(0.,0.,0.,float(spectral_camera())),float3(0.));
    }
    let seed = exposure_seed();
    let sampler = path_sampler(pixel, index, uint(frame.temporal.y), seed);
    if (camera_pass && !reference && !nominal_controls() && world_surface_flags() != 0u)
        path_pixels[camera_surface_marker(slot)] = 0u;
    if (camera_pass && !reference && !nominal_controls() && index == 0u
        && (world_surface_flags() & PATH_PASS_POSITION) != 0u)
        store_world_position(pixel.y * size.x + pixel.x, float3(0.));
    PathCameraSampleRay ray;
    float3 initial_weight=float3(1.);
    uint photon_flags=0u;
#ifdef VORK_PHOTON_STAGE
    if(photon_pass()) {
        ray={};
        uint source_flags=0u;
        float smoothing;
        if (!photon_source(slot,ray.origin,ray.direction,initial_weight,source_flags,smoothing)) {
            path_pixels[column_address(PathColumn.RayEvent,slot)] = 0u;
            return false;
        }
        let record=photon_record_at(slot);
        path_blockers[record+REG_PHOTON_FLUX]=asuint(smoothing);
        if(smoothing>0.) photon_write3(record+REG_PHOTON_POSITION,ray.origin);
        photon_flags=source_flags;
        ray.observer=ray.origin;ray.maximum=REG_FP32_MAX;ray.weight=float3(1.);
    } else
#endif
    if(reference) {
        ray.origin=load_vector(PathColumn.CameraOriginX,slot);
        ray.direction=load_vector(PathColumn.CameraDirectionX,slot);
        ray.observer=load_vector(PathColumn.ObserverX,slot);
        ray.minimum=asfloat(path_pixels[column_address(PathColumn.CameraMin,slot)]);
        ray.maximum=asfloat(path_pixels[column_address(PathColumn.CameraMax,slot)]);
        restore_wavelength(slot);
    } else if (!path_camera_ray(pixel, sampler, ray,has_media(),position_only())) {
        path_pixels[column_address(PathColumn.RayEvent,slot)]=0u;
        return false;
    }
    let textured_camera=camera_pass && !position_only() && path_settings.matte.z==PATH_CAMERA_ENVIRONMENT_SAMPLE;
    let reference_plate=camera_pass && reference && has_authored_flight && path_settings.matte.z==PATH_CAMERA_ENVIRONMENT_PROPAGATED && frame.flags.z==0. && frame.environment.w!=0.;
    float3 raw_environment=0.;
    if ((!reference && textured_camera) || reference_plate) {
        PathCameraRay environment={};
        environment.origin=ray.observer;
        environment.direction=ray.direction;

#ifdef VORK_METAL
        environment=metal_path_call(path_settings.sampling.w>>PATH_CAMERA_ENVIRONMENT_SLOT_SHIFT,environment,vork_table_args);
#else
        CallShader(path_settings.sampling.w>>PATH_CAMERA_ENVIRONMENT_SLOT_SHIFT,environment);
#endif
        raw_environment=environment.weight;
        if(reference_plate) escaped_environment=raw_environment;
        else if(direct_accumulate()) store_camera_vector(slot, base_camera_planes(), raw_environment);
        else if(path_settings.pool.y>1u)
            store_output(output_address(plane,pixel.y*size.x+pixel.x,0u),float4(raw_environment,0.));
        else path_output[pixel]=float4(raw_environment,0.);
    }
    if (has_catcher_film()) {
        if(reference) {
            if(textured_camera) raw_environment=load_vector(PathColumn.RawEnvironmentR,slot);
        } else {
            store_vector(PathColumn.CameraOriginX,slot,ray.origin);
            store_vector(PathColumn.CameraDirectionX,slot,ray.direction);
            store_vector(PathColumn.ObserverX,slot,ray.observer);
            path_pixels[column_address(PathColumn.CameraMin,slot)]=asuint(ray.minimum);
            path_pixels[column_address(PathColumn.CameraMax,slot)]=asuint(ray.maximum);
            if(textured_camera) store_vector(PathColumn.RawEnvironmentR,slot,raw_environment);
            path_pixels[column_address(PathColumn.ForegroundCoverage,slot)]=0u;
        }
    }
    if (reference && (frame.camera_program.z&32u)!=0u) store_camera_value(slot,CameraPlane.Wavelength,0.);
    if (!reference && spectral_camera()) {
        store_camera_value(slot,CameraPlane.Wavelength,path_sensor_context.wavelength);
        if (vork_path_wavelength>0.) store_spectral_factors(slot);
    }
    if (!reference && authored_camera()) {
        store_camera_value(slot,CameraPlane.Scale,path_wavelength_scale);
        store_camera_vector(slot,CameraPlane.Observer,ray.observer);
        if (arrival_sensor()) {
            store_camera_value(slot,CameraPlane.FilmU,path_sensor_context.uv.x);
            store_camera_value(slot,CameraPlane.FilmV,path_sensor_context.uv.y);
            store_camera_value(slot,CameraPlane.Time,path_sensor_context.time);
            store_camera_value(slot,CameraPlane.OpticalLength,0.);
            store_camera_vector(slot,CameraPlane.PhysicalOrigin,ray.observer);
        }
    }
    if(reference && arrival_sensor()) {
        store_camera_value(slot,CameraPlane.OpticalLength,0.);
        store_camera_vector(slot,CameraPlane.PhysicalOrigin,ray.observer);
    }
    if(has_authored_flight) {
        store_flight_vector(slot,FlightPlane.Observer,ray.observer);
        path_pixels[flight_word(slot,FlightPlane.NearClip)]=asuint(ray.minimum);
        path_pixels[flight_word(slot,FlightPlane.FarClip)]=asuint(ray.maximum);
        path_pixels[flight_word(slot,FlightPlane.Bounce)]=~0u;
        ray.origin=ray.observer;
        ray.minimum=0.;
    }
    if (!reference && weighted_camera()) store_camera_vector(slot,weight_plane(),ray.weight);
    if((frame.camera_program.z&32u)!=0u) {
        var wavelength=interface_wavelength(slot);
#ifdef VORK_PHOTON_STAGE
        if (photon_caustics_enabled()) {
            // Sample the same strata in the eye and light queues, independently
            // selecting a stratum for each camera path.
            let stratum=photon_pass()
                ? (photon_spectral_bundled(slot)
                    ? photon_bundle_stratum(slot,photon_pass_index(),seed)
                    : photon_slot_stratum(slot,photon_pass_first_sample(),seed))
                : min(photon_wavelength_strata-1u,uint(path_wavelength_sample(sampler)*float(photon_wavelength_strata)));
            wavelength=photon_wavelength(stratum);
        }
#endif
        store_prefix_wavelength(slot,wavelength);
        let nm=wavelength*(authored_camera() ? camera_value(slot,CameraPlane.Scale) : 1.);
        store_camera_vector(slot,spectral_planes(),spectral_basis(nm));
        let spectral_weight=photon_pass() ? spectral_value(initial_weight,nm,true) : float3(1.);
        store_camera_vector(slot,prefix_plane(),spectral_weight);
    }
    // A caster hidden from the camera still receives light from the emitter.
    uint launch_event = photon_pass() ? (REG_RAY_TRANSMISSION | REG_RAY_SPECULAR) : REG_RAY_CAMERA;
    PathWorkItem work = {slot, ray.origin, ray.direction, max(0., ray.maximum - ray.minimum),
        initial_weight, screen_ray_hash(pixel, index, seed), launch_event, 0u, 0u, uint3(0u)};
    path_pixels[stream_vertex_word(slot)] = 0u;
    let replay=reference && has_media() ? path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_camera_null : 0u;
    let admission=work_admission_at(enqueue_header);
    admission.initialize(path_pixels,work,film_covered|replay|photon_flags,
        frame.flags.z>0. || (guides_enabled() && !nominal_controls()),ray.film_measure,!reference);
    // Before the first scatter the camera is the receiver. Null crossings
    // advance Origin but leave LastWorld at the eye, independent of near clipping.
    if(!photon_pass() && frame.shadow_links.w!=0u)
        store_vector(PathColumn.LastWorldX,slot,ray.observer);
    if(reference && frame.flags.z==0.) {
        restore_wavelength(slot);
        path_camera_pixel=pixel;
        let sky=frame.environment.w==0. ? path_spectrum(frame.background.rgb,true)
            : path_spectrum(path_environment_rgb(ray.direction,REG_RAY_CAMERA,0u,ray.observer,false,textured_camera,raw_environment),true);
        uint dropped=0u;
        let term=clamp_sample(sky*arrival(slot,REG_FP32_MAX),emitter_hit_limit(0u,scene_clamp_limits()),dropped);
        store_vector(PathColumn.CatcherBackgroundR,slot,film_radiance(slot,term));
    }
    // Subsequent transport stages still need the raw camera sample on escape.
    if(reference && textured_camera) path_output[pixel]=float4(raw_environment,0.);
    return true;
}

bool claim_stream_work(uint total_work, out uint work_id) {
    work_id = total_work;
    if (path_pixels[PATH_STREAM_CURSOR] >= total_work) return false;
    uint first = 0u;
    uint count = WaveActiveCountBits(true);
    if (WaveIsFirstLane()) InterlockedAdd(path_pixels[PATH_STREAM_CURSOR], count, first);
    work_id = WaveReadLaneFirst(first) + queue_lane_offset();
    return work_id < total_work;
}

void fill_stream_slot(uint slot, bool initial, uint initial_work_id, uint enqueue_header) {
    uint total_work = path_pixels[PATH_STREAM_LIMIT];
    uint2 size = path_image_size();
    bool live = false;
    for (uint attempt = 0u; attempt < 8u; ++attempt) {
        uint work_id = initial_work_id;
        if (attempt > 0u || !initial) {
            if (!claim_stream_work(total_work, work_id)) break;
        } else if (work_id >= total_work) {
            break;
        }
        uint local, plane;
        decode_admission(work_id, local, plane);
        path_pixels[work_id_word(slot)] = (plane - path_settings.boundaries.z) * path_settings.pool.x + local;
        uint2 pixel = tile_pixel(uint2(local % size.x, local / size.x));
        if (initialize_camera_slot(slot, pixel, plane, false, enqueue_header)) { live = true; break; }
    }
    if (live) {
        path_pixels[column_address(PathColumn.FilmFlags, slot)] |= film_slot_live;
        work_admission_at(enqueue_header).enqueue(path_pixels, slot, (path_settings.propagation.x & PATH_CAMERA_CONTAINMENT) != 0u);
    } else if (initial) {
        path_pixels[column_address(PathColumn.FilmFlags, slot)] = 0u;
    }
}

void start_camera(uint3 launch) {
    uint2 size = path_image_size();
    uint row_stride = photon_pass() ? max(size.x, 64u) : size.x;
    uint slot = launch.x + row_stride * launch.y + launch.z * path_settings.pool.x;
    uint2 pixel = photon_pass() ? uint2(slot % size.x, (slot / size.x) % size.y) : tile_pixel(launch.xy);
    uint plane = path_settings.boundaries.z + launch.z;
    if (dense_camera_queue() && all(launch == uint3(0u))) {
        uint first = uint(frame.temporal.x) + path_settings.boundaries.z;
        // Publish only the slots this launch initializes: its own planes
        // within the batch and the frame's remaining samples.
        uint planes = photon_pass() ? 1u : path_settings.pool.y - min(path_settings.boundaries.z, path_settings.pool.y);
        uint sample_end = transport_end();
        uint live = min(planes, sample_end - min(first, sample_end));
#ifdef VORK_PHOTON_STAGE
        if(photon_pass()) publish_regions(PATH_QUEUE_CLOSEST,photon_count()*live);
        else
#endif
        publish_regions(PATH_QUEUE_CLOSEST,path_settings.pool.x * live);
    }
    let enqueue_header = header(PATH_QUEUE_CLOSEST);
    if (initialize_camera_slot(slot, pixel, plane, false, enqueue_header) && !dense_camera_queue()) {
        work_admission_at(enqueue_header).enqueue(path_pixels,slot,(path_settings.propagation.x&PATH_CAMERA_CONTAINMENT)!=0u);
    }
}

void admit_camera(uint3 dispatch_id) {
    if (path_settings.propagation.z == PATH_MARKER_REFILL_CAMERA) {
        uint slot = dispatch_id.x;
        if (slot >= path_settings.propagation.y) return;
        if ((path_pixels[column_address(PathColumn.FilmFlags, slot)] & film_slot_live) != 0u) return;
        fill_stream_slot(slot, false, 0u, next_header(PATH_QUEUE_CLOSEST));
        return;
    }
    if (stream_refill() && (path_settings.sampling.z & PATH_PHOTON_PASS) == 0u) {
        uint init_x = min(1024u, path_settings.propagation.y);
        uint slot = dispatch_id.x + init_x * dispatch_id.y;
        if (slot >= path_settings.propagation.y) return;
        fill_stream_slot(slot, true, slot, header(PATH_QUEUE_CLOSEST));
        return;
    }
    start_camera(dispatch_id);
}
void admit_catcher_reference(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.CatcherSlots,dispatch_id.x)];
    uint2 pixel = slot_pixel(slot);
    let enqueue_header = header(PATH_QUEUE_CLOSEST);
    if (initialize_camera_slot(slot, pixel, 0u, true, enqueue_header)) {
        work_admission_at(enqueue_header).enqueue(path_pixels, slot, (path_settings.propagation.x & PATH_CAMERA_CONTAINMENT) != 0u);
    }
}



// Frames with participating media reserve these side columns.
uint medium_word_at(uint column,uint slot) {
    // The additional owner words sit between the optical and light records.
    let owners = uint((frame.medium.w&2u)!=0u && column<MediumColumn.LightPoints);
    return path_settings.queue_layout.w-(MediumColumn.Count+owners+2u-column)*path_settings.propagation.y+slot;
}
// Resolve visits each slot once, including vertices with both kinds of light.
static const uint medium_segment_bit=1u<<31u;
static const uint medium_scatter_bit=1u<<30u;
static const uint medium_direct_bit=1u<<29u;
static const uint medium_rgb_bit=1u<<28u;
static const uint medium_slot_mask=~(medium_rgb_bit|medium_segment_bit|medium_scatter_bit|medium_direct_bit);
void queue_medium(uint word,uint column,uint slot) {
    uint base=0u;
    let n=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(word,n,base);
    path_pixels[medium_word_at(column,WaveReadLaneFirst(base)+queue_lane_offset())]=slot;
}
bool has_world_medium() {
    return (frame.medium.w&1u)!=0u && material_words[frame.medium.x+2u]!=~0u;
}
// Bounds are in carrier-local space and widened at installation. The transformed
// direction is left unnormalized so that the endpoint remains in world metres.
bool crosses_medium(float3 origin,float3 direction,float maximum,out uint candidates) {
    candidates=~0u;
    if(!has_media() || maximum<=0.) return false;
    uint base=frame.medium.x;
    let world=has_world_medium();
    let count=material_words[base+1u];
    // Reuse conservative segment misses when exact traversal advances to the next
    // interval. Surface-owned volumes use the optical stack for membership.
    // Above 32 carriers each bit admits a bucket. A collision costs an
    // extra exact test but cannot suppress a participating carrier.
    let collect=(frame.medium.w&2u)==0u;
    // World haze always admits the ray, but a local carrier missed by this
    // segment can still be skipped on every subsequent interval.
    if(world && (count==0u || !collect)) return true;
    if(collect) candidates=0u;
    for(uint i=0u;i<count;++i) {
        let desc=base+material_words[base]+i*REG_MEDIUM_BOUND_WORDS;
        let root=base+material_words[desc+1u];
        let inverse=transpose(object_normal(material_words[desc]));
        let o=mul(float4(origin,1.),inverse).xyz;
        let d=mul(float4(direction,0.),inverse).xyz;
        float near=0.,far=maximum;
        for(uint axis=0u;axis<3u;++axis) {
            let lo=asfloat(material_words[root+axis]);
            let hi=asfloat(material_words[root+4u+axis]);
            if(d[axis]==0.) {
                if(o[axis]<lo || o[axis]>hi) {far=-1.;break;}
            } else {
                let a=(lo-o[axis])/d[axis]; let b=(hi-o[axis])/d[axis];
                near=max(near,min(a,b)*(1.-4.*REG_FP32_EPSILON));
                far=min(far,max(a,b)*(1.+4.*REG_FP32_EPSILON));
            }
        }
        if(far>=near) {
            if(!collect) return true;
            candidates|=1u<<(i&31u);
            if(candidates==~0u) return true;
        }
    }
    return world || (collect && candidates!=0u);
}
uint closest_slot(uint3 dispatch_id) {
    uint id=dispatch_id.x;
    if(path_settings.matte.w==0u && dense_camera_queue()) return id;
    return path_pixels[column_address(PathColumn.ClosestSlots,id)];
}
// A negative result requests the material evaluator with a point footprint.
float fixed_triangle_coverage(PathGeometry g,RayIntersection hit,uint r) {
    let record=material_records[r];
    if(material_blocks_connection(r) || (record.tag.x!=0u && record.extra.y>0. && !material_has_coverage_program(record))) return 1.;
    if(record.extra.y<=0. || (record.tag.x==0u && !material_alpha_attribute(r))) return ray_candidate_opacity<PathGeometry>(g,path_words,hit,r);
    return -1.;
}
#ifdef VORK_FILTERED_TRIANGLE_CLOSEST
StructuredBuffer<uint> coverage_table : register(t29);
float2x4 filtered_triangle_endpoint(RaytracingAccelerationStructure scene,float3 o,float3 d,float lo,float hi,uint mask,float2 pixel,float wavelength,StructuredBuffer<uint> table) {
    __intrinsic_asm "vork_filtered_intersect($0,$1,$2,$3,$4,$5,$6,$7,$8)";
}
#elif defined(VORK_NATIVE_CURVE_CLOSEST)
float2x4 native_triangle_endpoint(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask){ raytracing::intersector<raytracing::instancing,raytracing::triangle_data,raytracing::curve_data> intersector; intersector.assume_geometry_type(raytracing::geometry_type::all); intersector.assume_curve_basis(raytracing::curve_basis::bezier); intersector.assume_curve_type(raytracing::curve_type::flat); intersector.assume_curve_control_point_count(4); intersector.set_triangle_cull_mode(raytracing::triangle_cull_mode::back); intersector.force_opacity(raytracing::forced_opacity::opaque); auto hit=intersector.intersect(raytracing::ray(origin,direction,minimum,maximum),scene,mask); if(hit.type==raytracing::intersection_type::none) return float2x4(float4(-1,0,0,0),float4(0)); float2 uv=hit.type==raytracing::intersection_type::curve ? float2(-2.0f,hit.curve_parameter) : hit.triangle_barycentric_coord; return float2x4(float4(hit.distance,as_type<float>(hit.instance_id),as_type<float>(hit.user_instance_id),as_type<float>(hit.primitive_id)),float4(uv,0,0)); }($0,$1,$2,$3,$4,$5))";
}
#elif defined(VORK_NATIVE_TRIANGLE_CLOSEST)
#ifdef VORK_METAL
// Closest writes a queue record. Shading reconstructs its transform from the object.
float2x4 native_triangle_endpoint(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask){ raytracing::intersector<raytracing::instancing,raytracing::triangle_data> intersector; intersector.assume_geometry_type(raytracing::geometry_type::triangle); intersector.set_triangle_cull_mode(raytracing::triangle_cull_mode::back); intersector.force_opacity(raytracing::forced_opacity::opaque); auto hit=intersector.intersect(raytracing::ray(origin,direction,minimum,maximum),scene,mask); if(hit.type==raytracing::intersection_type::none) return float2x4(float4(-1,0,0,0),float4(0)); return float2x4(float4(hit.distance,as_type<float>(hit.instance_id),as_type<float>(hit.user_instance_id),as_type<float>(hit.primitive_id)),float4(hit.triangle_barycentric_coord,0,0)); }($0,$1,$2,$3,$4,$5))";
}
#else
float2x4 native_triangle_endpoint(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
    RayDesc ray={origin,minimum,direction,maximum};
    q.TraceRayInline(scene,RAY_FLAG_NONE,mask,ray);
    q.Proceed();
    if(q.CommittedStatus()==COMMITTED_NOTHING) return float2x4(float4(-1.,0.,0.,0.),float4(0.));
    return float2x4(float4(q.CommittedRayT(),asfloat(q.CommittedInstanceIndex()),asfloat(q.CommittedInstanceID()),asfloat(q.CommittedPrimitiveIndex())),float4(q.CommittedTriangleBarycentrics(),0.,0.));
}
#endif
#endif
// A camera path's point capture: its sample seed column and launch source.
struct ColumnPointSeed : IPointSeed {
    uint slot; uint2 source;
    __init(uint slot,uint2 source) {this.slot=slot;this.source=source;}
    uint seed(out uint2 launch) {launch=source;return path_pixels[column_address(PathColumn.SampleSeed,slot)];}
};
DielectricHit staged_closest_hit<P:IProgram,let fields:bool=false>(uint slot,uint event,RayDesc ray,uint2 source,float field_start=0.) {
    CandidateQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> query;
    query.TraceRayInline(path_scene, RAY_FLAG_CULL_BACK_FACING_TRIANGLES | (catcher_pass() ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE), event, ray);
    let g=PathGeometry(path_words,path_hit_buffers);
    let distance=ray.TMax-field_start;
    let field_origin=ray.Origin+field_start*ray.Direction;
    FieldRootCursor cursor={};
    DielectricHit closest={};
    float committed_distance=-1.;
    var crossings=curve_crossing_state();
    let seeds=ColumnPointSeed(slot,source);
    bool querying=true;
    let as_limit=ray_query_crossing_allowance();
    let field_extra=2u+field_visit_limit(g,path_settings.implicit.xy);
    let visit_limit=as_limit+min(field_extra,0xffffffffu-as_limit);
    var progress=ray_query_progress(visit_limit);
    for(uint trips=0u;;trips++) {
        if(ray_query_exhausted(trips,visit_limit,REG_LOOP_SITE_STAGED_CLOSEST,progress,querying)) {closest.t=-1.;return closest;}
        DielectricHit candidate={};
        if(querying) {
            if(crossings.pending<0. && !query.Proceed()) {
                committed_hit(query,g,ray.Origin,ray.Direction,crossings,closest);
                committed_distance=closest.t;
                if(!fields || path_settings.implicit.y==0u || distance<=0.) return closest;
                if(closest.t>=0.) closest.t-=field_start;
                querying=false;
                continue;
            }
            ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
            if(query.CandidateType()!=CANDIDATE_PROCEDURAL_PRIMITIVE) {
                if (query.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
                if (!catcher_keeps(query.CandidateInstanceID())) continue;
                let hit=RayIntersection(query.CandidateInstanceIndex(),query.CandidateInstanceID(),query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics());
                if(has_media() && (material_records[material_record(hit.instance_custom_data)].tag.z&REG_FLAG_MEDIUM_BOUNDARY)!=0u) continue;
                let owner=instance_has_solid_owner<PathGeometry>(g,hit.instance_index,path_settings.boundaries.xw);
                // Triangles always use the lightweight MeshCoverageCall path
                // rather than invoking full SurfaceCall while CandidateQuery
                // is live (avoids double hit reconstruction and a Blackwell
                // 595.112.07 Vulkan driver device-lost bug in stages 55/49).
                if(path_words[hit.instance_index*REG_RAY_SLOT_WORDS]==REG_RAY_NO_ALPHA) {
                    if(candidate_covers_side(hit.instance_custom_data,query.CandidateTriangleFrontFace(),owner))
                        query.CommitNonOpaqueTriangleHit();
                } else if(candidate_accepts<P,PathGeometry>(g,path_words,hit,query.CandidateTriangleFrontFace(),
                        query.CandidateWorldToObject3x4(),ray.Direction,float2(2.)/float2(path_image_size()),owner))
                    query.CommitNonOpaqueTriangleHit();
                continue;
            } else {
#ifdef VORK_TRIANGLE_GUIDES
                continue;
#else
                candidate.object=query.CandidateInstanceID();
                candidate.instance=query.CandidateInstanceIndex();
                candidate.primitive=query.CandidatePrimitiveIndex();
                candidate.world_to_object=query.CandidateWorldToObject3x4();
                if(!catcher_keeps(candidate.object)) continue;
                RayDesc clipped=ray;
                if(query.CommittedStatus()!=COMMITTED_NOTHING) clipped.TMax=query.CommittedRayT();
                if(!procedural_candidate(query,g,clipped,ray.Origin,ray.Direction,seeds,crossings,candidate)) continue;
#ifdef VORK_OPAQUE_PROCEDURAL
                commit_candidate(query,false,candidate,crossings);
                continue;
#else
                if(candidate.barycentrics.x==-2. && path_words[candidate.instance*REG_RAY_SLOT_WORDS]==REG_RAY_NO_ALPHA) {
                    commit_candidate(query,false,candidate,crossings);
                    continue;
                }
#endif
#endif
            }
        } else if(!next_field_root<PathGeometry>(g,closest,path_settings.implicit.xy,field_origin,ray.Direction,distance,event,~0u,cursor,candidate)) {
            if(closest.field) closest.t+=field_start;
            else closest.t=committed_distance;
            return closest;
        }
        float alpha;
        bool discarded;
        let point=dielectric_point<P,PathGeometry>(g,candidate,ray.Direction,float2(0.));
        path_candidate_coverage<P>(point,ray.Direction,alpha,discarded);
        if(querying) {
            if(!discarded && candidate_scalar_opacity(material_record(candidate.object),alpha)>0.)
                commit_candidate(query,false,candidate,crossings);
        } else {
            let accepted=!discarded && alpha>0.;
            finish_field_root(cursor,candidate.t,closest.t>=0. ? closest.t : distance,accepted);
            if(accepted) closest=candidate;
        }
    }
}
void advance_flight(uint unit,float3 origin,float3 direction,inout PropagationCall flight) {
#ifdef VORK_INLINE_FLIGHT
    flight.direction=direction;
    flight.status=authored_segment(path_settings.authored_flight.x,frame.scene.x,origin,flight.direction,
        flight.escaped,flight.previous_distance,flight.distance,flight.radiance);
#else
    flight.position=origin;
    flight.direction=direction;
    flight.time=frame.scene.x;
    flight.base=path_settings.authored_flight.x;
#ifdef VORK_METAL
    flight=metal_path_call(unit,flight,vork_table_args);
#else
    CallShader(unit,flight);
#endif
#endif
}
void next_flight_segment(RayDesc ray,float near_remaining,float3 weight,uint flight_rng,
    inout float pending,inout PropagationCycle cycle,inout PropagationCall flight) {
    if(pending>0.) {
        flight.distance=pending;
        flight.direction=ray.Direction;
        flight.radiance=float3(1.);
        pending=0.;
    } else if(!flight.escaped && cycle.repeats(ray.Origin,ray.Direction,flight.previous_distance,near_remaining,weight,flight_rng)) flight.status=2u;
    else {
        advance_flight(path_settings.authored_flight.y,ray.Origin,ray.Direction,flight);
    }
}
void remember_hit_segment(uint slot,PropagationCall flight,float3 origin,float distance) {
    path_pixels[flight_word(slot,FlightPlane.Bounce)]=path_progress(slot);
    path_pixels[flight_word(slot,FlightPlane.PreviousDistance)]=asuint(flight.previous_distance);
    path_pixels[flight_word(slot,FlightPlane.Escaped)]=uint(flight.escaped);
    path_pixels[flight_word(slot,FlightPlane.Pending)]=asuint(max(0.,flight.distance-distance));
    store_flight_vector(slot,FlightPlane.HitPoint,origin+flight.direction*distance);
}
void store_field_hit(uint slot,DielectricHit hit) {
    path_pixels[column_address(PathColumn.HitInstance,slot)]=hit.instance;
    path_pixels[column_address(PathColumn.HitObject,slot)]=hit.object;
    path_pixels[column_address(PathColumn.HitPrimitive,slot)]=~0u;
    path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(hit.t);
    path_pixels[column_address(PathColumn.HitU,slot)]=0u;
    path_pixels[column_address(PathColumn.HitV,slot)]=0u;
    uint at=field_record(slot);
    write_walk_vector(PATH_FIELD_HIT_LOCAL(at),hit.field_hit.local);
    write_walk_vector(at+PATH_FIELD_HIT_NORMAL,hit.field_hit.normal);
    write_walk_vector(at+PATH_FIELD_HIT_SHADING_NORMAL,hit.field_hit.shading_normal);
}
#ifdef VORK_INLINE_FLIGHT
// Most segments of a curved flight cross empty space. An opaque query with no
// candidate handling proves that cheaply; the material-aware traversal then runs
// only for a segment that meets geometry. It is conservative: any triangle, either
// face, any procedural box or any implicit field sends the segment to that traversal.
bool flight_segment_empty(RayDesc ray,uint event) {
    if(path_settings.implicit.y!=0u) return false;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> probe;
    probe.TraceRayInline(path_scene,RAY_FLAG_NONE,event,ray);
    return !probe.Proceed() && probe.CommittedStatus()==COMMITTED_NOTHING;
}
#endif
#ifdef VORK_TRIANGLE_FLIGHT
// The installed acceleration structure contains only triangles. Keep the
// query local to the segment, including its side and coverage decisions.
DielectricHit flight_triangle_hit<P:IProgram>(RayDesc ray,uint event,bool force_candidates) {
    RayQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> query;
    query.TraceRayInline(path_scene,force_candidates ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE,event,ray);
    let g=PathGeometry(path_words,path_hit_buffers);
    let candidate_limit=ray_query_candidate_allowance();
    var progress=ray_query_progress(candidate_limit);
    for(uint trips=0u;query.Proceed();trips++) {
        if(ray_query_exhausted(trips,candidate_limit,REG_LOOP_SITE_FLIGHT_TRIANGLE,progress)) {DielectricHit miss={};miss.t=-1.;return miss;}
        ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
        let object=query.CandidateInstanceID();
        if(!catcher_keeps(object)) continue;
        let instance=query.CandidateInstanceIndex();
        let owner=instance_has_solid_owner<PathGeometry>(g,instance,path_settings.boundaries.xw);
        if(!candidate_covers_side(object,query.CandidateTriangleFrontFace(),owner)) continue;
#ifndef VORK_FULL_FLIGHT_COVERAGE
        let candidate=RayIntersection(instance,object,query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics());
        if(!(candidate_coverage<P,PathGeometry>(g,path_words,candidate,query.CandidateWorldToObject3x4(),ray.Direction,2./float2(path_image_size()))>0.)) continue;
#endif
        query.CommitNonOpaqueTriangleHit();
    }
    DielectricHit hit={};
    hit.t=-1.;
    if(query.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
        hit.t=query.CommittedRayT();
        hit.instance=query.CommittedInstanceIndex();
        hit.object=query.CommittedInstanceID();
        hit.primitive=query.CommittedPrimitiveIndex();
        hit.barycentrics=query.CommittedTriangleBarycentrics();
        hit.world_to_object=query.CommittedWorldToObject3x4();
    }
    return hit;
}
#endif
uint clip_to_camera_emitter(uint slot,bool camera,inout RayDesc ray) {
    uint source=~0u;
    if(frame.shadow_links.w!=0u && camera) {
        let receiver=load_vector(PathColumn.LastWorldX,slot);
        let advanced=dot(ray.Origin-receiver,ray.Direction);
        let light=camera_local_emitter(receiver,ray.Direction,advanced+ray.TMin,advanced+ray.TMax,source);
        if(source!=~0u) ray.TMax=light.distance-advanced;
    }
    return source;
}
bool shared_lamp_hits() {
#ifdef VORK_SHARED_LAMP_HITS
    return true;
#else
    return false;
#endif
}
bool continuation_lamp(uint i,LightValues lamp) {
    let record=lights[i];
    let required=REG_LIGHT_RAY_SHADOWED|REG_LIGHT_RAY_SHADOWED_BY_ALL;
    return lamp.position.w>0. && !emitter_delta(lamp)
        && (record.shadow_offsets[REG_LIGHT_RAY_WORD]&required)==required
        && (record.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&REG_LIGHT_LINK_ALL)!=0u;
}
// The analytic tree is stored in preorder. A binary subtree with n leaves
// occupies 2*n-1 records, so missing its bounds skips it without a stack.
void collect_lamp_hits(uint slot,uint event,RayDesc ray,float blocker) {
    let world=load_vector(PathColumn.LastWorldX,slot);
    let maximum=blocker<0. ? ray.TMax : blocker+dot(ray.Origin-world,ray.Direction);
    let parallel=ray.Direction==float3(0.);
    let inverse=1./select(parallel,float3(1.),ray.Direction);
    let count=path_light_nodes[0].links.w;
    // Each lamp reached by this ray is clamped like any emitter a BSDF ray
    // reaches: on its own, at the limit after this continuation's roulette.
    // NEE clamps its one selected lamp the same way, so overlapping lamps
    // keep their separate contributions under either strategy.
    let limit=emitter_hit_limit(path_progress(slot)&255u,contribution_limits(slot));
    float3 light=0., throughput=0.;
    bool hit=false;
    uint dropped=0u;
    let nodes=2u*count-1u;
    uint index=0u;
    uint rng=0u;
    bool drawn=false;
    for(uint visits=0u;;visits++) {
        if(index>=nodes) break;
        if(loop_exhausted(visits,nodes,REG_LOOP_SITE_LAMP_HITS)) return;
        let node=path_light_nodes[index];
        if(!lamp_bounds_hit(world,inverse,parallel,node.lower_power.xyz,node.upper_infinite.xyz,maximum)) {
            index+=2u*node.links.w-1u;
            continue;
        }
        ++index;
        if(node.links.w!=1u) continue;
        var i=node.source.y;
        uint leaf=index-1u;
        // The members of a finite score run share their bounds and form one
        // subtree that this walk enters at the run's first lamp (lights/tree.rs).
        // One drawn member stands for the run, so coincident lamps cost one
        // evaluation instead of one each.
        float chosen=1.;
        let run_end=uint(lights[i].params.x);
        if(lights[i].position.w>0. && run_end>i+1u) {
            let members=run_end-i;
            uint root=index-1u;
            for(uint depth=0u;path_light_nodes[root].links.w<members;depth++) {
                if(loop_exhausted(depth,REG_LIGHT_TREE_MAX_DEPTH,REG_LOOP_SITE_LAMP_RUN_ROOT)
                    || loop_invalid_index(path_light_nodes[root].links.z,nodes,REG_LOOP_SITE_LAMP_RUN_ROOT)) return;
                root=path_light_nodes[root].links.z;
            }
            if(path_light_nodes[root].links.w!=members) {loop_report(REG_LOOP_SITE_LAMP_RUN_ROOT);return;}
            index=root+2u*members-1u;
            if(!drawn) rng=pixel_hash(path_pixels[column_address(PathColumn.Rng,slot)]^REG_SAMPLING_STREAM_LAMP_RUN);
            drawn=true;
            // A uniform rank from its own 32-bit word. The f32 power prefix can
            // give a weak member after a bright one no interval of its own, so
            // a draw by power would leave it no support. Words below
            // 2^32 mod members are redrawn: every residue then keeps exactly
            // 2^32 div members words, and every member probability 1/members
            // (lamp_run_rank in lights/distribution.rs mirrors this).
            let rejected=(0u-members)%members;
            for(uint draws=0u;;draws++) {
                if(loop_exhausted(draws,REG_LAMP_RUN_RANK_DRAWS,REG_LOOP_SITE_LAMP_RUN_RANK)) return;
                rng=pixel_hash(rng+REG_PIXEL_HASH_STREAM_STEP);
                if(rng>=rejected) break;
            }
            let offset=rng%members;
            i+=offset;
            // The run has consecutive active ranks. Replay the selected lamp's
            // tree probability independently of the cursor that skipped the run.
            if(surface_lamp_tree(count)) leaf=path_light_nodes[node.source.z+offset].source.w;
            chosen=1./float(members);
        }
        if((lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&event)==0u) continue;
        let lamp=light_values<Unspecialized>(i);
        if(!continuation_lamp(i,lamp)) continue;
        let end=emitter_eval_li<Unspecialized>(lamp,world,ray.Direction);
        if(end.pdf<=0. || end.distance>=maximum || !any(end.radiance>0.)) continue;
        // Most diffuse rays miss every lamp. Only accepted hits need the
        // scatter record and the competing sampling densities.
        // Linked selection never replays, so every active lamp is eligible.
        LampMixture mixture={asfloat(path_pixels[lamp_replay_word(slot,LampReplayPlane.Total)]),count};
        let normal=asfloat(uint3(path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalX)],
            path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalY)],path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalZ)]));
        let pdf=asfloat(path_pixels[column_address(PathColumn.PreviousPdf,slot)]);
        let proposal=emitter_proposal(lamp,world,limit<=0.);
        let density=emitter_proposal_pdf(end.pdf,proposal);
        let guide=SurfaceLightTreeGuide(world,float4(normal,0.));
        let mass=surface_lamp_tree(count) ? light_tree_probability<SurfaceLightTreeGuide>(path_light_nodes,leaf,guide,.01)
            : mixture.member_mass(i,world,guide.receiver,replay_lamp_lobes(slot));
        let value=path_spectrum(end.radiance,true)*(pdf>0. ? mis_power(pdf,mass*density) : 1.);
        if(!hit) throughput=load_vector(PathColumn.ThroughputR,slot);
        hit=true;
        // Each member keeps its own clamp; the draw divides the clamped value.
        let c = clamp_sample(throughput*value,limit,dropped)/chosen;
        light+=c;
        add_light_group_radiance(slot, light_group_for_light(i), c);
        add_direct_or_hit_layer(slot, LAYER_BUCKET_EMISSION, c);
    }
    if(hit) {
        store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+light);
        record_light_drops(slot,dropped);
    }
}
#ifdef VORK_METAL_CURVES
struct CurveLaunch {
    uint object;
    uint strand;
    float3 world;
};
CurveLaunch curve_launch(uint slot) {
    CurveLaunch launch={};
    launch.object=~0u;
    let cg=PathGeometry(path_words,path_hit_buffers);
    uint rec;
    if(curve_geometry_record<PathGeometry>(cg,path_pixels[column_address(PathColumn.HitInstance,slot)],rec)) {
        launch.object=path_pixels[column_address(PathColumn.HitObject,slot)];
        launch.strand=curve_span<PathGeometry>(cg,rec,path_pixels[column_address(PathColumn.HitPrimitive,slot)]).strand;
        launch.world=load_vector(PathColumn.PointWorldX,slot);
    }
    return launch;
}
// Once a scattering vertex ends camera visibility, the observer and clip
// interval are dead. Keep the secondary leg's launch in those five words.
// The ordinary hit columns belong to the most recent crossing.
void save_curve_launch(uint slot,CurveLaunch launch) {
    path_pixels[flight_word(slot,FlightPlane.NearClip)]=launch.object;
    if(launch.object!=~0u) {
        path_pixels[flight_word(slot,FlightPlane.FarClip)]=launch.strand;
        store_flight_vector(slot,FlightPlane.Observer,launch.world);
    }
}
CurveLaunch resume_curve_launch(uint slot) {
    CurveLaunch launch={};
    launch.object=path_pixels[flight_word(slot,FlightPlane.NearClip)];
    if(launch.object!=~0u) {
        launch.strand=path_pixels[flight_word(slot,FlightPlane.FarClip)];
        launch.world=flight_vector(slot,FlightPlane.Observer);
    }
    return launch;
}
bool is_metal_curve_self_hit(CurveLaunch launch, DielectricHit hit, float3 hit_world, float3 dir, float3x4 inverse, out float3 origin_error) {
    origin_error=float3(0.);
    if(hit.object!=launch.object) return false;
    let cg=PathGeometry(path_words,path_hit_buffers);
    uint rec;
    if(!curve_geometry_record<PathGeometry>(cg,hit.instance,rec)) return false;
    let span=curve_span<PathGeometry>(cg,rec,hit.primitive);
    if(span.strand!=launch.strand) return false;
    origin_error=surface_position_error(launch.object,launch.world);
    return curve_local_self_hit_world<PathGeometry>(cg,rec,hit.primitive,hit.barycentrics.y,span,
        inverse,launch.world,origin_error,hit_world,dir);
}
#endif
void store_world_position(uint address, float3 position) {
    let size = path_image_size();
    let plane = (path_pass_flags() >> 16u) + 3u * surface_pass_rows() - 2u * uint((path_pass_flags() & PATH_PASS_MIST) != 0u);
    for (uint c=0u; c<3u; ++c) film_pixels[(plane+c)*size.x*size.y + address] = asuint(position[c]);
}
void closest_hit<P:IProgram,let propagated:bool>(uint3 dispatch_id) {
    uint slot=closest_slot(dispatch_id);
    if(replay_camera_nulls(slot)) catcher_without_cg=false;
    uint event = ray_permissions(slot);
    if (event == 0u) {
        if (stream_refill()) path_pixels[column_address(PathColumn.FilmFlags, slot)] &= ~film_slot_live;
        return;
    }
    let camera=!photon_pass() && camera_segment(slot);
    let film_flags=column_address(PathColumn.FilmFlags,slot);
    path_pixels[stream_vertex_word(slot)] += 1u;
    if(frame.shadow_links.w!=0u || has_media())
        path_pixels[film_flags]&=~(film_analytic_emitter|uint(EndpointKind.Geometry));
    restore_wavelength(slot);
    var ray=path_segment_ray(slot);
    PropagationCall flight={};
    PropagationCycle cycle={};
    var maximum=ray.TMax;
    float pending=0.;
    float travelled=0.;
    if(propagated && path_pixels[flight_word(slot,FlightPlane.Bounce)]==path_progress(slot)) {
        flight.previous_distance=asfloat(path_pixels[flight_word(slot,FlightPlane.PreviousDistance)]);
        flight.escaped=path_pixels[flight_word(slot,FlightPlane.Escaped)]!=0u;
        travelled=length(ray.Origin-flight_vector(slot,FlightPlane.HitPoint));
        pending=max(0.,asfloat(path_pixels[flight_word(slot,FlightPlane.Pending)])-travelled);
    }
#ifdef VORK_METAL_CURVES
    CurveLaunch launch={};
    launch.object=~0u;
    let from_curve=(path_pixels[film_flags]&film_curve_origin)!=0u;
    if(from_curve) path_pixels[film_flags]&=~film_curve_origin;
    if(propagated && !camera && pending>0.) launch=resume_curve_launch(slot);
    else if(from_curve) launch=curve_launch(slot);
#endif
    float near_clip=0.;
    // A null transmission changes the geometry mask while the camera still owns the ray.
    if(propagated && camera) {
        near_clip=asfloat(path_pixels[flight_word(slot,FlightPlane.NearClip)]);
        maximum=asfloat(path_pixels[flight_word(slot,FlightPlane.FarClip)]);
    }
#ifdef VORK_PATH_MEDIA
    SegmentLights visits={};
    visits.rng=pixel_hash(path_pixels[column_address(PathColumn.Rng,slot)]^0x72fe009du);
#endif
#ifdef VORK_INLINE_FLIGHT
    float3 weight=load_vector(PathColumn.ThroughputR,slot);
    let flight_rng=path_pixels[column_address(PathColumn.Rng,slot)];
#endif
    for(uint steps=0u;;steps++) {
        if(loop_exhausted(steps,REG_FLIGHT_DISPATCH_STEPS,REG_LOOP_SITE_CLOSEST_FLIGHT)) {route_after_surface(slot,false,false);return;}
#ifdef VORK_METAL_CURVES
    // Even an empty segment consumed by the fast path ends this launch.
    if(steps!=0u) launch.object=~0u;
#endif
    bool visible=true;
    if(propagated) {
#ifndef VORK_INLINE_FLIGHT
        let weight=load_vector(PathColumn.ThroughputR,slot);
        let flight_rng=path_pixels[column_address(PathColumn.Rng,slot)];
#endif
        // A repeated chord can become visible as the near clip advances.
        // After it opens, a shrinking far clip can only remove endpoints.
        let near_remaining=max(0.,near_clip-travelled);
        next_flight_segment(ray,near_remaining,weight,flight_rng,pending,cycle,flight);
        if(flight.status!=0u) {
#ifdef VORK_INLINE_FLIGHT
            store_vector(PathColumn.ThroughputR,slot,weight);
#endif
            if(flight.status==3u) path_boundary_error(REG_PATH_PROPAGATION_ERROR,1u);
            if(flight.status==2u) path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_stalled;
#ifdef VORK_PATH_MEDIA
            flush_segment_light(slot,visits);
#endif
            route_after_surface(slot,false,false);
            return;
        }
        if(!nominal_controls()) {
            if(deferred_spectrum()) scale_prefix(slot,flight.radiance);
#ifdef VORK_INLINE_FLIGHT
            weight*=flight.radiance;
#else
            store_vector(PathColumn.ThroughputR,slot,weight*flight.radiance);
#endif
        }
        if(camera && frame.shadow_links.w!=0u && any(ray.Direction!=flight.direction))
            store_vector(PathColumn.LastWorldX,slot,ray.Origin);
        ray.Direction=flight.direction;
        ray.TMax=flight.distance;
        if(camera) {
            let far=min(ray.TMax,maximum-travelled);
            visible=near_remaining<=far;
            ray.TMax=max(0.,far);
            // Keep the segment's existing medium/optical start when visibility is empty.
            ray.TMin=min(ray.TMax,near_remaining);
        }
#ifndef VORK_INLINE_FLIGHT
        store_vector(PathColumn.OriginX,slot,ray.Origin);
        store_vector(PathColumn.DirectionX,slot,ray.Direction);
#endif
    }
#ifdef VORK_PATH_MEDIA
    let medium_ray=ray;
#endif
    if(propagated && visible && ray.TMax<REG_FP32_MAX) ray.TMax=asfloat(asuint(ray.TMax)+1u);
    var light_source=~0u;
    if(visible) light_source=clip_to_camera_emitter(slot,camera,ray);
#if defined(VORK_INLINE_FLIGHT) && !defined(VORK_PATH_MEDIA) && !defined(VORK_TRIANGLE_FLIGHT)
    // Without tracked optics, the miss branch below only moves a finite segment's
    // origin. Do that here for a proven-empty segment that meets no camera-visible
    // emitter; the full loop body costs about as much as the traversal it would skip.
    if(light_source==~0u && flight.distance<REG_FP32_MAX && !tracks_optics() && !arrival_sensor() && (!visible || flight_segment_empty(ray,event))) {
        travelled+=flight.distance;
        ray.Origin+=ray.Direction*flight.distance;
        continue;
    }
#endif
    DielectricHit hit={};
    hit.t=-1.;
    if(visible) {
#if defined(VORK_NATIVE_TRIANGLE_CLOSEST)
#ifdef VORK_FILTERED_TRIANGLE_CLOSEST
    let endpoint=filtered_triangle_endpoint(path_scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,event,2./float2(path_image_size()),vork_path_wavelength,coverage_table);
    hit.t=endpoint[0].x;
    hit.instance=asuint(endpoint[0].y);
    hit.object=asuint(endpoint[0].z);
    hit.primitive=asuint(endpoint[0].w);
    hit.barycentrics=endpoint[1].xy;
#elif defined(VORK_NATIVE_CURVE_CLOSEST) && defined(VORK_METAL_CURVES)
    float skipped_t=0.;
    var trace_ray=ray;
    for(uint pass=0u;pass<5u;++pass) {
        let endpoint=native_triangle_endpoint(path_scene,trace_ray.Origin,trace_ray.Direction,trace_ray.TMin,trace_ray.TMax,event);
        hit.t=endpoint[0].x;
        hit.instance=asuint(endpoint[0].y);
        hit.object=asuint(endpoint[0].z);
        hit.primitive=asuint(endpoint[0].w);
        hit.barycentrics=endpoint[1].xy;
        if(launch.object==~0u || pass==4u || hit.t<0. || hit.barycentrics.x!=-2.) break;
        let hit_world=trace_ray.Origin+trace_ray.Direction*hit.t;
        float3 origin_error;
        if(!is_metal_curve_self_hit(launch,hit,hit_world,trace_ray.Direction,(float3x4)object_normal(hit.object),origin_error))
            break;
        let next_origin=surface_ray_origin(hit_world,origin_error,trace_ray.Direction,trace_ray.Direction);
        let delta_t=max(dot(next_origin-trace_ray.Origin,trace_ray.Direction),0.);
        skipped_t+=delta_t;
        trace_ray.Origin=next_origin;
        trace_ray.TMin=max(0.,trace_ray.TMin-delta_t);
        if(trace_ray.TMax<REG_FP32_MAX) {
            trace_ray.TMax=max(0.,trace_ray.TMax-delta_t);
            if(trace_ray.TMax<=trace_ray.TMin) { hit.t=-1.; break; }
        }
    }
    if(hit.t>=0.) {
        if(hit.barycentrics.x<0.) hit.gaussian_point=trace_ray.Origin+trace_ray.Direction*hit.t;
        hit.t+=skipped_t;
    }
#else
    let endpoint=native_triangle_endpoint(path_scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,event);
    hit.t=endpoint[0].x;
    hit.instance=asuint(endpoint[0].y);
    hit.object=asuint(endpoint[0].z);
    hit.primitive=asuint(endpoint[0].w);
    hit.barycentrics=endpoint[1].xy;
#ifdef VORK_NATIVE_CURVE_CLOSEST
    if(hit.t>=0. && hit.barycentrics.x<0.) hit.gaussian_point=ray.Origin+ray.Direction*hit.t;
#endif
#endif
#elif defined(VORK_TRIANGLE_FLIGHT)
    // The installed scene has only triangles. One traversal supplies both
    // the empty-segment test and the endpoint, without a field-root cursor.
    hit=flight_triangle_hit<P>(ray,event,catcher_pass());
#else
#ifdef VORK_METAL_CURVES
    float skipped_t=0.;
    var trace_ray=ray;
    let proc_source=has_procedural_hits() ? gaussian_source(slot) : uint2(~0u);
    for(uint pass=0u;pass<5u;++pass) {
        hit=staged_closest_hit<P,propagated>(slot,event,trace_ray,proc_source,trace_ray.TMin);
        if(launch.object==~0u || pass==4u || hit.t<0. || hit.field || hit.barycentrics.x!=-2.) break;
        let hit_world=trace_ray.Origin+trace_ray.Direction*hit.t;
        float3 origin_error;
        if(!is_metal_curve_self_hit(launch,hit,hit_world,trace_ray.Direction,hit.world_to_object,origin_error))
            break;
        let next_origin=surface_ray_origin(hit_world,origin_error,trace_ray.Direction,trace_ray.Direction);
        let delta_t=max(dot(next_origin-trace_ray.Origin,trace_ray.Direction),0.);
        skipped_t+=delta_t;
        trace_ray.Origin=next_origin;
        trace_ray.TMin=max(0.,trace_ray.TMin-delta_t);
        if(trace_ray.TMax<REG_FP32_MAX) {
            trace_ray.TMax=max(0.,trace_ray.TMax-delta_t);
            if(trace_ray.TMax<=trace_ray.TMin) { hit.t=-1.; break; }
        }
    }
    if(hit.t>=0.) hit.t+=skipped_t;
#else
    hit=staged_closest_hit<P,propagated>(slot,event,ray,has_procedural_hits() ? gaussian_source(slot) : uint2(~0u),ray.TMin);
#endif
#endif
    }
    if(!propagated && shared_lamp_hits() && (path_pixels[column_address(PathColumn.RayEvent,slot)]&lamp_replay_event)!=0u) {
        collect_lamp_hits(slot,event,ray,hit.t);
        path_pixels[column_address(PathColumn.RayEvent,slot)]=event;
    }
#ifdef VORK_INLINE_FLIGHT
    if(hit.t>=0. || hit.field || light_source!=~0u || flight.distance==REG_FP32_MAX) {
        store_vector(PathColumn.ThroughputR,slot,weight);
        store_vector(PathColumn.OriginX,slot,ray.Origin);
        store_vector(PathColumn.DirectionX,slot,ray.Direction);
    }
#endif
    if(tracks_optics()) path_pixels[column_address(PathColumn.Interface,slot)]=0u;
    let field_distance=hit.field ? hit.t : -1.;
    if(hit.field) store_field_hit(slot,hit);
    else if(hit.t>=0.) {
        path_pixels[column_address(PathColumn.HitInstance,slot)]=hit.instance;
        path_pixels[column_address(PathColumn.HitObject,slot)]=hit.object;
        path_pixels[column_address(PathColumn.HitPrimitive,slot)]=hit.primitive;
        path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(hit.t);
#if !defined(VORK_NO_PROCEDURAL_HITS) || defined(VORK_NATIVE_CURVES)
        if(hit.barycentrics.x<0.) store_vector(PathColumn.PointWorldX,slot,hit.gaussian_point);
#endif
        path_pixels[column_address(PathColumn.HitU,slot)]=asuint(hit.barycentrics.x);
        path_pixels[column_address(PathColumn.HitV,slot)]=asuint(hit.barycentrics.y);
    }
    let kind=hit.field || hit.t>=0. ? EndpointKind.Geometry : light_source!=~0u ? EndpointKind.Analytic : EndpointKind.Open;
    if(kind==EndpointKind.Analytic) {
        path_pixels[film_flags]|=film_analytic_emitter;
        path_pixels[column_address(PathColumn.HitPrimitive,slot)]=light_source;
        path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(ray.TMax);
    } else if(!propagated && has_media() && kind==EndpointKind.Geometry)
        path_pixels[film_flags]|=uint(EndpointKind.Geometry);
#ifdef VORK_PATH_MEDIA
    // As in integrate_medium, nominal controls trace geometric endpoints.
    // A phase sample would replace the camera ray and its clip interval.
    if(propagated && !nominal_controls()) {
        let endpoint=kind==EndpointKind.Geometry ? hit.t : kind==EndpointKind.Analytic ? ray.TMax : flight.distance;
        if(chord_medium_leg<P>(slot,dispatch_id.x,medium_ray,endpoint,kind,visits)) {
            // A scattering event ends beauty traversal before the normal
            // hit checkpoint. Coverage still owns the unscattered camera leg.
            if(camera && (path_pixels[film_flags]&film_pending_camera_data)!=0u) {
                remember_hit_segment(slot,flight,ray.Origin,endpoint);
                path_pixels[flight_word(slot,FlightPlane.NearClip)]=asuint(max(0.,near_clip-travelled-endpoint));
                path_pixels[flight_word(slot,FlightPlane.FarClip)]=asuint(max(0.,maximum-travelled-endpoint));
                path_pixels[column_address(PathColumn.OutputLobe,slot)]=asuint(maximum-travelled);
                if(kind==EndpointKind.Open) path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(-1.);
            }
            flush_segment_light(slot,visits);
            return;
        }
        if(kind!=EndpointKind.Open || flight.distance==REG_FP32_MAX) {
            flush_segment_light(slot,visits);
        }
    }
#endif
#ifdef VORK_METAL_CURVES
    if(propagated && !camera && hit.t>=0.) save_curve_launch(slot,launch);
#endif
    if(propagated && camera && hit.t>=0.) {
        // Null continuations resume with the unused part of each clip distance.
        path_pixels[flight_word(slot,FlightPlane.NearClip)]=asuint(max(0.,near_clip-(travelled+hit.t)));
        path_pixels[flight_word(slot,FlightPlane.FarClip)]=asuint(max(0.,maximum-(travelled+hit.t)));
    }
    if(field_distance>=0.) {
        remember_hit_segment(slot,flight,ray.Origin,field_distance);
        route_medium_endpoint(slot,path_pixels[column_address(PathColumn.HitInstance,slot)],path_pixels[column_address(PathColumn.HitObject,slot)]);
        return;
    }
    if (hit.t<0.) {
        if ((path_settings.sampling.z & PATH_PHOTON_PASS) != 0u) {
            if (tracks_optics() && path_pixels[column_address(PathColumn.OpticalCount,slot)] != 0u)
                enqueue(PathQueue.Finish, PathColumn.FinishSlots, slot);
            return;
        }
        if(kind==EndpointKind.Analytic) {
            if(propagated || (path_settings.implicit.y==0u && !has_media()))
                enqueue(PathQueue.Miss, PathColumn.MissSlots, slot);
            return;
        }
        if(propagated && flight.distance<REG_FP32_MAX) {
            let next=ray.Origin+ray.Direction*flight.distance;
            float ior=1.;
            if(tracks_optics()) {
                let state=occupancy(slot);
                if(nominal_controls() || !has_media() || asfloat(path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)])>=0.)
#ifdef VORK_INLINE_FLIGHT
                    weight*=attenuate_path_prefix(slot,state.current(),max(0.,flight.distance-ray.TMin));
#else
                    store_vector(PathColumn.ThroughputR,slot,load_vector(PathColumn.ThroughputR,slot)*attenuate_path_prefix(slot,state.current(),max(0.,flight.distance-ray.TMin)));
#endif
                ior=state.ior();
            }
            if(arrival_sensor()) advance_optics(slot,next,ior);
            travelled+=flight.distance;
            ray.Origin=next;
            continue;
        }
        if(!propagated && (path_settings.implicit.y!=0u || has_media())) path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(-1.);
        else enqueue(PathQueue.Miss, PathColumn.MissSlots, slot);
        return;
    }
    if(propagated) remember_hit_segment(slot,flight,ray.Origin,hit.t);
    if(!propagated && path_settings.implicit.y!=0u) return;
    if(propagated || !has_media()) route_medium_endpoint(slot,hit.instance,hit.object);
    return;
    }
}
void merge_field_crossings<P:IProgram>(uint3 dispatch_id) {
    uint slot=closest_slot(dispatch_id);
    if(path_pixels[column_address(PathColumn.RayEvent,slot)]==0u) return;
    restore_wavelength(slot);
    DielectricHit hit={};
    hit.t=asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
    let film_flags=column_address(PathColumn.FilmFlags,slot);
    let emitter=(path_pixels[film_flags]&film_analytic_emitter)!=0u;
    let maximum=emitter ? hit.t : asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]);
    if(emitter) hit.t=-1.;
    if (hit.t>=0.) {
        hit.instance=path_pixels[column_address(PathColumn.HitInstance,slot)];
        hit.object=path_pixels[column_address(PathColumn.HitObject,slot)];
    }
    let g=PathGeometry(path_words,path_hit_buffers);
    if(replay_camera_nulls(slot)) catcher_without_cg=false;
    hit=merge_field_hits<P,PathGeometry>(g,hit,path_settings.implicit.xy,load_vector(PathColumn.OriginX,slot),
        load_vector(PathColumn.DirectionX,slot),maximum,
        ray_permissions(slot));
    if(hit.field) {
        path_pixels[film_flags]=(path_pixels[film_flags]&~film_analytic_emitter)|uint(EndpointKind.Geometry);
        store_field_hit(slot,hit);
    }
    if(has_media()) return;
    if(hit.t<0.) enqueue(PathQueue.Miss,PathColumn.MissSlots,slot);
    else route_medium_endpoint(slot,hit.instance,hit.object);
}
// Post-hit pre-shade roulette for bounce-2 opaque hits. Runs after closest_hit
// so sky misses, analytic lamp hits, emissive surfaces, cutouts, and solid glass
// remain untouched; scales throughput and survival_word for exact physical-clamp
// unbiasedness. Uses vertex (REG_PATH_ROULETTE_EARLY_BOUNCE - 1), which is
// disjoint from survive_surface_scatter (starts at bounce = REG_PATH_ROULETTE_START - 1).
bool survive_opaque_hit(uint slot, uint object, uint flags) {
    if (!early_surface_gate() || (path_settings.sampling.z & PATH_PHOTON_PASS) != 0u) return true;
    if (path_progress(slot) != REG_PATH_ROULETTE_EARLY_BOUNCE) return true;
    if ((flags & (REG_FLAG_DARK_SOURCE | REG_FLAG_OPAQUE_BLOCKER | REG_FLAG_VERTEX_ALPHA | REG_FLAG_LIT_HOOK | REG_FLAG_NULL_CONNECTION))
        != (REG_FLAG_DARK_SOURCE | REG_FLAG_OPAQUE_BLOCKER)) return true;
    if ((objects[object].metadata.y & (REG_OBJECT_HOLDOUT | REG_OBJECT_CATCHER)) != 0u) return true;
    if (first_outputs_requested() && !first_accepted(slot)) return true;
    if (has_procedural_hits() && asfloat(path_pixels[column_address(PathColumn.HitU, slot)]) < 0.) return true;
    let throughput = load_vector(PathColumn.ThroughputR, slot);
    let camera_ior = tracks_optics() ? asfloat(path_pixels[column_address(PathColumn.CameraIor, slot)]) : 1.;
    let energy = path_survival_weight(deferred_spectrum() ? max(throughput, prefix_weight(slot)) : throughput, 1. / camera_ior);
    let keep = clamp(REG_PATH_ROULETTE_EARLY_SCALE * sqrt(max(0., energy)), REG_PATH_ROULETTE_EARLY_MIN, 1.);
    if (keep >= 1.) return true;
    uint2 pixel;
    var sampler = slot_sampler(slot, pixel);
    sampler.vertex = REG_PATH_ROULETTE_EARLY_BOUNCE - 1u;
    if (path_roulette(sampler) > keep) {
        enqueue(PathQueue.Finish, PathColumn.FinishSlots, slot);
        return false;
    }
    store_vector(PathColumn.ThroughputR, slot, throughput / keep);
    if (deferred_spectrum()) scale_prefix(slot, 1. / keep);
    let word = survival_word(slot);
    path_pixels[word] = asuint(asfloat(path_pixels[word]) / keep);
    return true;
}
bool terminate_opaque_photon(uint slot,uint flags) {
    let keep=path_progress(slot)==0u ? REG_FLAG_CAUSTIC_CASTER : (REG_FLAG_CAUSTIC_CASTER|REG_FLAG_PHOTON_RECEIVER);
    if((flags&(keep|REG_FLAG_OPAQUE_BLOCKER|REG_FLAG_VERTEX_ALPHA))!=REG_FLAG_OPAQUE_BLOCKER) return false;
    if(tracks_optics() && path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u)
        enqueue(PathQueue.Finish,PathColumn.FinishSlots,slot);
    return true;
}
void route_medium_endpoint(uint slot,uint instance,uint object) {
    let g=PathGeometry(path_words,path_hit_buffers);
    if(has_procedural_hits()) {
        uint2 source=uint2(~0u);
        if(asfloat(path_pixels[column_address(PathColumn.HitU,slot)])<0.) {
            source=gaussian_launch_source(g,instance,path_pixels[column_address(PathColumn.HitPrimitive,slot)],object);
        }
        set_gaussian_source(slot,source);
    }
    // Camera boundary admission consumes its list before the first intersection.
    // Reuse those slots for opaque endpoints until this round's shading completes.
    uint flags=material_records[material_record(object)].tag.z;
    // In a photon light pass, bounce 0 can only refract through a caustic caster,
    // and later bounces only interact with caustic casters or matte receivers.
    // Proven opaque non-participating hits terminate here without preparing
    // authored surface shaders or entering Surface.
    if (photon_pass() && terminate_opaque_photon(slot,flags)) return;
    if ((flags&(REG_FLAG_NO_SURFACE_SCATTER|REG_FLAG_VERTEX_ALPHA))==REG_FLAG_NO_SURFACE_SCATTER
        && !tracks_optics() && !arrival_sensor() && !spectral_camera() && !has_catcher_film()
        && (objects[object].metadata.y&REG_OBJECT_HOLDOUT)==0u) {
        append_boundary(PATH_QUEUE_OPAQUE_ENDPOINT,PathColumn.CameraBoundarySlots,slot);
        return;
    }
    if (tracks_optics() && (path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u ||
        (instance_solid<PathGeometry>(g,instance,path_settings.boundaries.xw)!=0xffffffffu &&
         (material_records[material_record(object)].tag.z&REG_FLAG_NO_SOLID_BOUNDARY)==0u)))
        append_boundary(PATH_QUEUE_BOUNDARY,PathColumn.BoundarySlots,slot);
    else if (survive_opaque_hit(slot, object, flags)) publish_surface(slot,object);
}
uint effective_surface_bucket(uint slot,uint object) {
    let record=material_records[material_record(object)];
    if(record.tag.x!=0u && (record.tag.z&REG_FLAG_CONSTANT_SURFACE)!=0u) {
        let world=load_vector(PathColumn.OriginX,slot)+load_vector(PathColumn.DirectionX,slot)*asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
        if(!all(abs(world)<=PATH_SURFACE_PROOF_POSITION_LIMIT)) return 0u;
    }
    return decode_surface_bucket(record.extra.w);
}
uint region_stride(uint buckets) { return PATH_REGION_TABLES*buckets; }
void publish_surface(uint slot,uint object) {
    uint buckets=uint(path_settings.clamp.z);
    if(buckets==0u) {
        enqueue(PathQueue.Surface,PathColumn.SurfaceSlots,slot);
        return;
    }
    uint size=max(PATH_REGION_BUCKET_MIN_SIZE,PATH_REGION_TABLES*buckets);
    uint region=slot/size;
    uint bucket=effective_surface_bucket(slot,object);
    uint address=region_counts()+region_stride(buckets)*region+bucket;
    uint count=WaveActiveCountBits(true);
    if (uniform_queue_address(address)) {
        if (WaveIsFirstLane()) InterlockedAdd(path_pixels[address], count);
    } else InterlockedAdd(path_pixels[address],1u);
    uint authored_buckets=path_settings.interiors.y;
    uint prefix_count=authored_buckets>0u
        ? (path_settings.propagation.y+size-1u)/size+authored_buckets
        : WaveActiveMax(region)+1u;
    if (WaveIsFirstLane()) publish_regions(PATH_QUEUE_REGION_PREFIX, prefix_count);
    bool pack_bucket = path_settings.propagation.y <= (1u << 20u) && buckets < (1u << 12u);
    enqueue(PathQueue.Surface, PathColumn.UnsortedSlots, pack_bucket ? (slot | (bucket << 20u)) : slot);
}

void weight_miss_arrivals(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.MissSlots,dispatch_id.x)];
    restore_wavelength(slot);
    var distance=REG_FP32_MAX;
    if(arrival_sensor() && (path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_analytic_emitter)!=0u) {
        let origin=load_vector(PathColumn.OriginX,slot);
        let direction=load_vector(PathColumn.DirectionX,slot);
        let endpoint=origin+direction*asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
        distance=camera_value(slot,CameraPlane.OpticalLength)+length(endpoint-camera_vector(slot,CameraPlane.PhysicalOrigin))*occupancy(slot).ior();
    }
    store_vector(PathColumn.ThroughputR,slot,load_vector(PathColumn.ThroughputR,slot)*arrival(slot,distance));
}
void shade_miss(uint3 dispatch_id) {
    uint slot = path_pixels[column_address(PathColumn.MissSlots, dispatch_id.x)];
    restore_wavelength(slot);
    let events=path_pixels[column_address(PathColumn.RayEvent,slot)];
    uint event=events & ray_permission_mask;
    uint groups = path_pixels[column_address(PathColumn.LightGroups, slot)];
    float3 direction = load_vector(PathColumn.DirectionX, slot);
    uint width=path_image_size().x;
    path_camera_pixel=slot_pixel(slot);
    if (path_settings.pool.y>1u) path_environment_plane = sample_plane(slot);
    // Opacity cutouts preserve the incoming event. Straight glass owns the film
    // sample too, but reaches the World with transmission visibility.
    bool primary = event == REG_RAY_CAMERA;
    let emitter=(path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_analytic_emitter)!=0u;
    if (position_only()) {
        route_after_surface(slot,false,false);
        return;
    }
    if (nominal_controls()) {
        if (emitter) {
            let origin=load_vector(PathColumn.OriginX,slot);
            write_camera_depth(slot,origin+direction*asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]));
        }
        route_after_surface(slot,false,false);
        return;
    }
    float alpha = primary && frame.flags.z > 0. && !emitter ? 0. : 1.;
    float3 sky = float3(0.);
    bool volume = last_scatter_event(events) == REG_RAY_VOLUME && has_media();
    var throughput=load_vector(PathColumn.ThroughputR,slot);
    if(emitter) {
        let source=path_pixels[column_address(PathColumn.HitPrimitive,slot)];
        let origin=load_vector(PathColumn.LastWorldX,slot);
        // Replay the selected endpoint. A new unbounded ray would find the clipped entry.
        let advanced=dot(load_vector(PathColumn.OriginX,slot)-origin,direction);
        let distance=advanced+asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
        sky=path_spectrum(local_emitter_radiance<Unspecialized>(
            specialized_light<Unspecialized>(lights[source]),origin,direction,distance,material_words),true);
        if(!has_media() && tracks_optics())
            throughput*=occupancy(slot).attenuation(asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]));
    } else if (alpha > 0.) {
#ifdef VORK_STAGED_PROPAGATION
        if(primary && path_settings.matte.z==PATH_CAMERA_ENVIRONMENT_PROPAGATED) {
            PathCameraRay environment={};
            environment.origin=flight_vector(slot,FlightPlane.Observer);
            environment.direction=direction;
#ifdef VORK_METAL
            environment=metal_path_call(0u,environment,vork_table_args);
#else
            CallShader(0u,environment);
#endif
            escaped_environment=environment.weight;
        }
#endif
        // After a medium scatter the stored environment weight holds each component's links.
        let replay_env = primary && direct_accumulate() && path_settings.matte.z == PATH_CAMERA_ENVIRONMENT_SAMPLE;
        let replayed_env = replay_env ? camera_vector(slot, base_camera_planes()) : float3(0.);
        sky = primary && frame.environment.w == 0. ? path_spectrum(frame.background.rgb, true)
            : path_spectrum(path_environment_rgb(direction, event, groups,
                authored_camera() ? camera_vector(slot,CameraPlane.Observer) : frame.eye.xyz,
                volume, replay_env, replayed_env), true);
    }
    float pdf = abs(asfloat(path_pixels[column_address(PathColumn.PreviousPdf, slot)]));
    if (volume) {
        for (uint i=0u;i<3u;++i) sky[i]*=asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+i,slot)]);
    }
    float mis = pdf>0. && has_authored_flight ? mis_power(pdf,1./(4.*REG_PI)) : ((environment_strategy() || volume) && pdf>0. ? mis_power(pdf,environment_density(direction)) : 1.);
    if ((path_settings.sampling.z & PATH_THIN_SHEET_RECORDS) != 0u && !primary && !emitter && !volume && !has_authored_flight && environment_strategy() && pdf > 0.) {
        let env_h2 = thin_sheet_env_h2(slot);
        if (env_h2 > 0.) {
            mis = thin_sheet_mis3(pdf, environment_density(direction), env_h2);
        }
    }
    float limit = emitter_hit_limit(path_progress(slot) & 255u,contribution_limits(slot));
    uint dropped = 0u;

    float3 term;
    if (emitter) {
        record_spec_hit_distance(slot, asfloat(path_pixels[column_address(PathColumn.HitDistance, slot)]));
        term = clamp_sample(throughput * sky * mis, limit, dropped);
        add_light_group_radiance(slot, light_group_for_light(path_pixels[column_address(PathColumn.HitPrimitive,slot)]), term);
        add_direct_or_hit_layer(slot, LAYER_BUCKET_EMISSION, term);
    } else if (alpha > 0. && light_group_count() != 0u) {
        clear_spec_hit_wait(slot);
        let clamped = clamp_sample_result(throughput * sky * mis, limit, dropped);
        term = clamped.value;
        if (clamped.valid) {
            if (primary && frame.environment.w != 0.) {
                let obs = authored_camera() ? camera_vector(slot, CameraPlane.Observer) : frame.eye.xyz;
                var env_only = path_spectrum(path_environment_rgb_only(direction, event, groups, obs, volume), true);
                if (volume) {
                    for (uint i = 0u; i < 3u; ++i) env_only[i] *= asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight + i, slot)]);
                }
                add_light_group_radiance(slot, light_group_env(), throughput * env_only * mis * clamped.scale);
                for (uint li = 0u; li < uint(frame_light_count(frame)); ++li) {
                    let l = specialized_light<Unspecialized>(lights[li]);
                    if (l.position.w != 0. || (lights[li].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD] & REG_RAY_CAMERA) == 0u) continue;
                    var dl = path_spectrum(emitter_eval_li<Unspecialized>(l, float3(0.), direction).radiance, true);
                    if (volume) {
                        for (uint i = 0u; i < 3u; ++i) dl[i] *= asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight + i, slot)]);
                    }
                    if (any(dl != float3(0.))) {
                        add_light_group_radiance(slot, light_group_for_light(li), throughput * dl * mis * clamped.scale);
                    }
                }
            } else {
                add_light_group_radiance(slot, light_group_env(), term);
            }
        }
        add_direct_or_hit_layer(slot, LAYER_BUCKET_ENVIRONMENT, term);
    } else {
        clear_spec_hit_wait(slot);
        term = clamp_sample(throughput * sky * mis, limit, dropped);
        if (alpha > 0.) {
            add_direct_or_hit_layer(slot, LAYER_BUCKET_ENVIRONMENT, term);
        } else if (has_lighting_passes() && primary) {
            let hidden_sky = path_environment(direction, event, groups, authored_camera() ? camera_vector(slot, CameraPlane.Observer) : frame.eye.xyz, volume);
            uint env_dropped = 0u;
            let env_term = clamp_sample(throughput * hidden_sky * mis, limit, env_dropped);
            add_layer_radiance(slot, LAYER_BUCKET_ENVIRONMENT, env_term);
        }
    }
    record_light_drops(slot,dropped);
    store_vector(PathColumn.RadianceR, slot, load_vector(PathColumn.RadianceR, slot) + term);
    if(alpha==0.) {
        uint at=column_address(PathColumn.FilmFlags,slot);
        path_pixels[at]=(path_pixels[at]&~film_covered) | (has_media() ? film_medium_escape : 0u);
    }
    route_after_surface(slot,false,false);
}

float film_measure(uint slot) {
    return has_media() ? asfloat(path_pixels[medium_word_at(MediumColumn.FilmMeasure,slot)]) : 1.;
}
float3 film_radiance(uint slot,float3 light) {
    let weight=weighted_camera() ? camera_vector(slot,weight_plane()) : float3(1.);
    return light*weight*frame.radiance.w*film_measure(slot);
}

// Commit this camera sample once, after its last contributing path finishes.
bool commit_film_sample(uint slot,uint2 pixel,inout float4 value,bool invalid,bool stalled) {
    uint address=pixel.y*path_image_size().x+pixel.x;
    if(path_settings.pool.y==1u && first_outputs_requested()) {
        if((path_pixels[column_address(PathColumn.FilmFlags,slot)]&(1u<<uint(FilmBit.Holdout)))!=0u)
            value=float4(0.,0.,0.,float(frame.flags.z==0.));
    }
    if(nominal_controls()) return true;
    bool guides = path_settings.environment.w != 0u;
    float measure = path_settings.pool.y > 1u ? 1. : film_measure(slot);
    if (path_settings.pool.y>1u) value.rgb*=frame.radiance.w;
    else value.rgb=film_radiance(slot,value.rgb);
    if(frame.flags.z>0.) value.w*=measure;
    float4 albedo=0.,normal=0.;
    if(guides) {
        bool batched=path_settings.pool.y>1u;
        uint at=0u;
        if(batched) at=output_address(uint(frame.temporal.x)%path_settings.pool.y,address,0u)+output_guide_offset();
        for(uint k=0u;k<4u;++k) albedo[k]=asfloat(path_pixels[batched ? at+k : optional_word(slot,k)]);
        for(uint k=0u;k<3u;++k) {
            uint word=PATH_GUIDE_ALBEDO_PLANES+k;
            normal[k]=asfloat(path_pixels[batched ? at+word : optional_word(slot,word)]);
        }
        albedo*=measure; normal*=measure;
        invalid=invalid || !all(isfinite(albedo)) || !all(isfinite(normal));
    }
#ifdef VORK_TEST_POISON_PATH_SAMPLE
    // Publication sees the absolute sample index, including in batched frames.
    poison_path_sample(address, uint(frame.temporal.x), value);
#endif
    invalid=invalid || !all(isfinite(value));
    uint channels=path_settings.environment.z;
    for(uint a=0u;a<channels;++a) {
        if(has_media()) path_aovs[address*channels+a]*=measure;
        invalid=invalid || !all(isfinite(path_aovs[address*channels+a]));
    }
    uint gcount = light_group_count();
    if (gcount != 0u) {
        uint lg_base = address * path_catcher_stride() + path_lg_offset();
        float3 lg_scale = ((path_settings.pool.y == 1u && weighted_camera()) ? camera_vector(slot, weight_plane()) : float3(1.)) * frame.radiance.w * measure;
        for (uint g = 0u; g < gcount; ++g) {
            float3 v = path_catcher[lg_base + g].rgb * lg_scale;
            invalid = invalid || !all(isfinite(v));
            path_catcher[lg_base + g].rgb = v;
        }
    }
    if (has_lighting_passes()) {
        float3 sample_scale = ((path_settings.pool.y == 1u && weighted_camera()) ? camera_vector(slot, weight_plane()) : float3(1.)) * frame.radiance.w * measure;
        uint lbase = layer_pixel_base(address);
        for (uint b = 0u; b < LAYER_BUCKET_COUNT; ++b) {
            float3 v = path_catcher[lbase + b].rgb * sample_scale;
            invalid = invalid || !all(isfinite(v));
            path_catcher[lbase + b].rgb = v;
        }
    }
    if (has_extra_guide_pass()) {
        uint ebase = extra_guide_pixel_base(address);
        float4 eb0 = path_catcher[ebase + 0u] * measure;
        float4 eb1 = path_catcher[ebase + 1u] * measure;
        float3 eb2 = path_catcher[ebase + 2u].xyz * measure;
        invalid = invalid || !all(isfinite(eb0)) || !all(isfinite(eb1)) || !all(isfinite(eb2));
        path_catcher[ebase + 0u] = eb0;
        path_catcher[ebase + 1u] = eb1;
        path_catcher[ebase + 2u].xyz = eb2;
    }
    if(invalid || (has_authored_flight && stalled)) {
#ifdef VORK_STAGED_PROPAGATION
        if(stalled) {
            record_medium_discarded_radiance(value.rgb);
            add_counter64(shader_errors,REG_TERMINATED_MEDIUM_PATHS_WORD,1u);
        }
#endif
        value=0.; albedo=0.; normal=0.;
        for(uint a=0u;a<channels;++a) path_aovs[address*channels+a]=0.;
        if (gcount != 0u) {
            uint lg_base = address * path_catcher_stride() + path_lg_offset();
            for (uint g = 0u; g < gcount; ++g) path_catcher[lg_base + g] = float4(0.);
        }
        if (has_lighting_passes()) {
            uint lbase = layer_pixel_base(address);
            for (uint b = 0u; b < LAYER_BUCKET_COUNT; ++b) path_catcher[lbase + b].rgb = float3(0.);
        }
        if (has_extra_guide_pass()) {
            uint ebase = extra_guide_pixel_base(address);
            path_catcher[ebase + 0u] = float4(0.);
            path_catcher[ebase + 1u] = float4(0.);
            path_catcher[ebase + 2u] = float4(0.);
        }
#ifdef VORK_STAGED_PROPAGATION
        if(invalid)
#endif
        add_counter64(shader_errors,REG_DROPPED_PATH_SAMPLES_WORD,1u);
        mark_invalid_pixel(address);
    }
    uint count = path_image_size().x * path_image_size().y;
    bool first = uint(frame.temporal.x) == 0u;
    bool last = frame.temporal.x + 1. >= frame.temporal.y;
#ifndef VORK_NO_SURFACE_PASSES
    // Skipped adaptive samples never commit. Publish each admitted count before
    // finish_path_sample increments the moment, including the last admitted draw.
    if (path_settings.surface_tables.y != 0u) {
        bool adaptive = (asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) != 0u;
        if (adaptive || last) {
            uint admitted = uint(frame.temporal.y);
            if (adaptive) admitted = first ? 1u : 1u + path_moments[address].count;
            film_pixels[path_settings.surface_tables.y * count + address] = asuint(float(admitted) / frame.temporal.y);
        }
    }
#endif
    uint surface = world_surface_scratch(address);
    uint plane = path_pass_flags() >> 16u;
    if (surface_pass_rows() != 0u) {
        let index = uint(frame.temporal.x);
        let batched = path_settings.pool.y > 1u;
        let start = world_normal_row(index % path_settings.pool.y, address);
        float weight = 1. / float(index + 1u);
        if (!first && (asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) != 0u)
            weight = path_sample_weight(pixel, index, path_moments[address], uint(frame.temporal.y), exposure_seed());

        // The fog proposal can give one camera sample more than unit mass.
        // Average controls with normalized weights, including misses. The
        // first scratch row's spare component retains mean mass across draws.
        float mass = measure;
        float control_weight = weight;
        if (has_media()) {
            if (batched) mass = asfloat(path_pixels[start+3u]);
            let prior = first ? 0. : path_catcher[surface].w * (1.-weight);
            let current = mass * weight;
            let sum = prior + current;
            path_catcher[surface].w = sum;
            control_weight = sum > 0. ? current / sum : weight;
        }
        let flags = path_pass_flags();
        let lobe_start = countbits(flags & (PATH_PASS_WORLD_NORMAL | PATH_PASS_UV));
        for (uint row=0u; row<surface_pass_rows(); ++row) {
            let n = batched ? load_output(start + 4u*row).xyz : path_catcher[surface + row].xyz;
            let mist = (flags & PATH_PASS_MIST) != 0u && row+1u == surface_pass_rows();
            // Lobe factors retain the same unnormalized measure as radiance.
            let lobe = (flags & PATH_PASS_LOBE_COLORS) != 0u && row >= lobe_start && row < lobe_start+3u;
            for (uint c = 0u; c < (mist ? 1u : 3u); ++c) {
                let at = (plane + 3u*row + c) * count + address;
                let v = mist ? 1.-n[c] : (lobe ? n[c]*mass : n[c]);
                film_pixels[at] = asuint(first ? v : lerp(asfloat(film_pixels[at]), v, lobe ? weight : control_weight));
            }
        }
    }
    if (gcount != 0u) {
        uint plane_base = path_settings.light_groups.y;
        uint lg_base = address * path_catcher_stride() + path_lg_offset();
        for (uint g = 0u; g < gcount; ++g) {
            float3 v = path_catcher[lg_base + g].rgb;
            for (uint c = 0u; c < 3u; ++c) {
                uint at = (plane_base + g * 3u + c) * count + address;
                float total = first ? v[c] : (asfloat(film_pixels[at]) + v[c]);
                film_pixels[at] = asuint(last ? total / frame.temporal.y : total);
            }
        }
    }
    if (has_lighting_passes()) {
        uint plane_base = lighting_plane_base();
        uint lbase = layer_pixel_base(address);
        for (uint b = 0u; b < LAYER_BUCKET_COUNT; ++b) {
            float3 v = path_catcher[lbase + b].rgb;
            for (uint c = 0u; c < 3u; ++c) {
                uint at = (plane_base + b * 3u + c) * count + address;
                float total = first ? v[c] : (asfloat(film_pixels[at]) + v[c]);
                film_pixels[at] = asuint(last ? total / frame.temporal.y : total);
            }
        }
    }
    if (has_variance_pass()) {
        uint vbase = address * path_catcher_stride() + path_variance_offset();
        float3 x = value.rgb;
        if (first) {
            path_catcher[vbase + 0u] = float4(x, 1.);
            path_catcher[vbase + 1u] = float4(0.);
        } else {
            float4 prev = path_catcher[vbase + 0u];
            float n = prev.w + 1.;
            float3 delta = x - prev.rgb;
            float3 mean = prev.rgb + delta / n;
            float3 delta2 = x - mean;
            float3 m2 = path_catcher[vbase + 1u].rgb + delta * delta2;
            path_catcher[vbase + 0u] = float4(mean, n);
            path_catcher[vbase + 1u] = float4(m2, 0.);
        }
        if (last) {
            float n = path_catcher[vbase + 0u].w;
            float3 var_mean = n > 1. ? max(float3(0.), path_catcher[vbase + 1u].rgb / (n * (n - 1.))) : float3(0.);
            uint pbase = variance_plane_base();
            for (uint c = 0u; c < 3u; ++c) {
                film_pixels[(pbase + c) * count + address] = asuint(var_mean[c]);
            }
        }
    }
    if (has_extra_guide_pass()) {
        uint ebase = extra_guide_pixel_base(address);
        uint pbase = extra_guides_plane_base();
        float4 eb0 = path_catcher[ebase + 0u];
        float4 eb1 = path_catcher[ebase + 1u];
        float4 eb2_full = path_catcher[ebase + 2u];
        float3 eb2 = eb2_full.xyz;
        uint eflags = asuint(eb2_full.w);
        float4 weights = path_catcher[ebase + 3u];
        float rough_cov = eb2.z;
        float spec_flag = eb2.y;
        float bounce_cov = eb0.w;
        weights.x = first ? rough_cov : (weights.x + rough_cov);
        weights.y = first ? spec_flag : (weights.y + spec_flag);
        weights.z = first ? bounce_cov : (weights.z + bounce_cov);
        path_catcher[ebase + 3u] = weights;
        float sample_scale_m = (invalid || (has_authored_flight && stalled)) ? 0. : measure;
        float vals[12] = {
            eb1.w,
            eb2.x,
            eb0.x, eb0.y, eb0.z,
            eb1.x, eb1.y, eb1.z,
            float(path_depths(slot).x) * sample_scale_m,
            float((eflags >> 3u) & 1u) * sample_scale_m,
            float((eflags >> 4u) & 1u) * sample_scale_m,
            float((eflags >> 5u) & 1u) * sample_scale_m,
        };
        float norms[12] = {
            weights.x,
            weights.y,
            weights.z, weights.z, weights.z,
            weights.z, weights.z, weights.z,
            frame.temporal.y,
            frame.temporal.y,
            frame.temporal.y,
            frame.temporal.y,
        };
        for (uint k = 0u; k < 12u; ++k) {
            uint at = (pbase + k) * count + address;
            float total = first ? vals[k] : (asfloat(film_pixels[at]) + vals[k]);
            float out_val = last ? (norms[k] > 0. ? total / norms[k] : 0.) : total;
            film_pixels[at] = asuint(out_val);
        }
    }
    if(guides) {
        if(uint(frame.temporal.x)>0u) {
            let index=uint(frame.temporal.x);
            let prev_albedo = load_path_guide(address, 0u);
            let prev_normal = load_path_guide(address, 1u);
            if ((asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) != 0u) {
                let weight=path_sample_weight(pixel,index,path_moments[address],uint(frame.temporal.y),exposure_seed());
                let correction=float(index+1u)*weight-1.;
                albedo+=(albedo-prev_albedo/float(index))*correction;
                normal.xyz+=(normal.xyz-prev_normal.xyz/float(index))*correction;
            }
            albedo+=prev_albedo;
            normal+=prev_normal;
        }
        store_path_guide(address, 0u, albedo);
        store_path_guide(address, 1u, normal);
        if (has_denoise_guide_pass() && last) {
            float cov = albedo.w;
            float3 res_albedo = cov > 0. ? albedo.rgb / cov : float3(0.);
            float3 res_normal = cov > 0. ? normal.xyz / cov : float3(0.);
            uint pbase = denoise_guides_plane_base();
            for (uint c = 0u; c < 3u; ++c) {
                film_pixels[(pbase + c) * count + address] = asuint(res_albedo[c]);
                film_pixels[(pbase + 3u + c) * count + address] = asuint(res_normal[c]);
            }
        }
    }
    return !invalid && (!has_authored_flight || !stalled);
}

float4 update_adaptive_film(uint2 pixel, uint width, float4 value) {
    uint address = pixel.y * width + pixel.x;
    uint index = uint(frame.temporal.x);
    PathMoment moment = {};
    if (index > 0u) moment = path_moments[address];
    return finish_path_sample(address, index, value, moment, exposure_seed());
}

void publish_camera_result(uint slot) {
    if (position_only()) return;
    uint width = path_image_size().x;
    uint2 pixel = slot_pixel(slot);
    if(nominal_controls()) {
        float4 unused=0.;
        commit_film_sample(slot,pixel,unused,false,false);
        return;
    }
    if ((world_surface_flags() & PATH_PASS_AO) != 0u && path_pixels[camera_surface_marker(slot)] != 0u)
        store_surface_sample(slot, slot_pixel_address(slot), surface_pass_rows()-1u-uint((path_pass_flags() & PATH_PASS_MIST) != 0u), read_term(slot, lighting_term_count()));
    restore_wavelength(slot);
    let radiance=load_vector(PathColumn.RadianceR,slot);
    let flags=path_pixels[column_address(PathColumn.FilmFlags,slot)];
    float coverage=float(flags&film_covered);
    if(has_media()) {
        if((flags&film_medium_escape)!=0u) {
            float3 transmitted;
            for(uint k=0u;k<3u;k++) transmitted[k]=asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]);
            coverage=1.-dot(transmitted,float3(1./3.));
        }
    }
    float4 value=float4(radiance,coverage);
    if (direct_accumulate()) {
        if (weighted_camera()) value.rgb *= camera_vector(slot, weight_plane());
        value.rgb *= frame.radiance.w;
        uint address = pixel.y * width + pixel.x;
        bool invalid = (flags & film_invalid) != 0u || (has_authored_flight && (flags & film_stalled) != 0u);
        float4 albedo = 0., normal = 0.;
        bool guides = path_settings.environment.w != 0u;
        if (guides) {
            for (uint k = 0u; k < 4u; ++k) albedo[k] = asfloat(path_pixels[optional_word(slot, k)]);
            for (uint k = 0u; k < 3u; ++k) normal[k] = asfloat(path_pixels[optional_word(slot, PATH_GUIDE_ALBEDO_PLANES + k)]);
            invalid = invalid || !all(isfinite(albedo)) || !all(isfinite(normal));
        }
#ifdef VORK_TEST_POISON_PATH_SAMPLE
        poison_path_sample(address, slot_sample(slot), value);
#endif
        invalid = invalid || !all(isfinite(value));
        if (invalid) {
            add_counter64(shader_errors, REG_DROPPED_PATH_SAMPLES_WORD, 1u);
            mark_invalid_pixel(address);
            return;
        }
        uint channels = 3u + uint(frame.flags.z != 0.);
        for (uint k = 0u; k < channels; ++k) add_digit_sample(address, k, value[k]);
        if (guides) {
            uint at = film_guide_address(sample_plane(slot), address);
            for (uint k = 0u; k < 4u; ++k) path_pixels[at + k * film_capacity()] = asuint(albedo[k]);
            for (uint k = 0u; k < 3u; ++k) path_pixels[at + (4u + k) * film_capacity()] = asuint(normal[k]);
        }
    } else if (path_settings.pool.y>1u) {
        // A later spatial tile reuses the slot before exposure-order publication.
        float measure = film_measure(slot);
        float3 weight = (weighted_camera() ? camera_vector(slot, weight_plane()) : float3(1.)) * measure;
        if (weighted_camera() || measure != 1.) value.rgb *= weight;
        uint address = pixel.y * width + pixel.x;
        uint at = output_address(sample_plane(slot), address, 0u);
        uint out_flags = flags & 0xffffu;
        if (has_media()) {
            if (surface_pass_rows() != 0u)
                path_pixels[at + output_world_normal_offset() + 3u] = asuint(measure);
            float cov = coverage * (frame.flags.z > 0. ? measure : 1.);
            path_pixels[at + output_medium_coverage_offset()] = asuint(cov);
            if (measure != 1.) {
                for (uint a = 0u; a < path_settings.environment.z; ++a)
                    store_output(at + 4u * (a + 1u), load_output(at + 4u * (a + 1u)) * measure);
            }
        }
        if (path_settings.environment.w != 0u) {
            // A spatial tile can reuse this slot before its sample reaches the film.
            for (uint k = 0u; k < PATH_GUIDE_PLANES; ++k) {
                float gval = asfloat(path_pixels[optional_word(slot, k)]) * measure;
                path_pixels[at + output_guide_offset() + k] = asuint(gval);
            }
        }
        uint gcount = light_group_count();
        if (gcount != 0u && (weighted_camera() || measure != 1.)) {
            uint lg = at + output_light_group_offset();
            for (uint g = 0u; g < gcount; ++g)
                for (uint c = 0u; c < 3u; ++c)
                    path_pixels[lg + 3u * g + c] = asuint(asfloat(path_pixels[lg + 3u * g + c]) * weight[c]);
        }
        // Publication decodes the film flags after adaptive admission.
        value.w = asfloat(out_flags);
        store_output(at, value);
    } else {
        if (!has_catcher_film()) {
            commit_film_sample(slot,pixel,value,(flags&film_invalid)!=0u,has_authored_flight && (flags&film_stalled)!=0u);
            if ((asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) != 0u)
                value = update_adaptive_film(pixel, width, value);
        }
        path_output[pixel]=value;
    }
}

void finish_opaque(uint3 dispatch_id) {
    uint slot = path_pixels[column_address(PathColumn.FinishSlots, dispatch_id.x)];
    if (stream_refill() && !(has_catcher_film() && !catcher_pass() && path_pixels[column_address(PathColumn.FirstAccepted, slot)] == 2u)) {
        path_pixels[column_address(PathColumn.FilmFlags, slot)] &= ~film_slot_live;
    }
    var state=occupancy(slot);
    if(state.count!=0u) {
        state.clear();
        store_occupancy(slot,state);
    }
    if(photon_pass()) return;
    publish_camera_result(slot);
}

// A connection owns its result until its parent resumes after visibility.
// Pane scenes have neither authored flight nor participating media. Their ray
// records start directly after the optional tail, before the first round header.
uint pane_record(uint slot) { return path_settings.queue_layout.w+PATH_PANE_WORDS*slot; }
uint thin_sheet_record(uint slot) {
    uint pane_offset = (path_settings.sampling.z & PATH_PANE_RECORDS) != 0u
        ? PATH_PANE_WORDS * path_settings.propagation.y : 0u;
    return path_settings.queue_layout.w + pane_offset + PATH_THIN_SHEET_WORDS * slot;
}
float thin_sheet_mis3(float own, float a, float b) {
    let scale = max(own, max(a, b));
    if (!(scale > 0.)) return 0.;
    let x = own / scale;
    let y = a / scale;
    let z = b / scale;
    return (x * x) / (x * x + y * y + z * z);
}
float thin_sheet_env_h2(uint slot) {
    return asfloat(path_pixels[thin_sheet_record(slot) + 9u]);
}
uint connection_term_count() { return path_settings.propagation.w; }
uint lighting_term_count() { return connection_term_count() - uint((world_surface_flags() & PATH_PASS_AO) != 0u); }
uint segment_light_term() { return lighting_term_count()-REG_PATH_ANALYTIC_TERMS; }
uint connection_mask(uint first,uint count) { return ((1u<<count)-1u)<<first; }
#define connection_first_vertex_shift 31u
#define connection_first_vertex 0x80000000u
#define connection_secondary_shift 16u
#define connection_secondary_mask 15u
static const uint surface_connection_mask=(1u<<REG_PATH_SURFACE_TERMS)-1u;
static const uint surface_flight_bit_offset=REG_PATH_SURFACE_TERMS+1u;
// Physical flight is shared by timing and Beer attenuation. Visibility owns
// its displaced ray endpoints independently.
struct OutgoingSegment {
    uint owner;
    float distance;
    DielectricSegment medium() { return owner!=0u ? read_segment(owner) : path_segment(path_air()); }
    float arrival_length(float prefix) {
        return distance<REG_FP32_MAX ? prefix+distance*medium().ior : REG_FP32_MAX;
    }
};
// Thickness measurement borrows the random-walk record until Surface.
#define slab_thickness(base) base
#define slab_chord 1u
#define slab_light_axis 2u
#define slab_exit_distance 5u
#define slab_response 6u
#define slab_exit_point 9u
#define slab_light 12u
#define slab_probability 13u
struct OpaqueConnection {
    float3 origin;
    float3 direction;
    float maximum;
    uint mask;
    uint caster_groups;
    float3 value;
    OutgoingSegment segment;
};
bool first_outputs_requested() { return (path_settings.sampling.z&PATH_FIRST_OUTPUTS)!=0u; }
uint connection_base() {
    return work_column(PathColumn.FinishSlots,path_settings.propagation.y,0u)+(1u+PATH_PROCEDURAL_PLANES*uint(has_procedural_hits()))*path_settings.propagation.y;
}
// All surface terms of one result group leave the same vertex. This pair is
// published once with that group and retired with its RGB results.
uint result_gaussian_source(uint slot) {
    return connection_base()-PATH_GAUSSIAN_SOURCE_PLANES*path_settings.propagation.y+PATH_GAUSSIAN_SOURCE_PLANES*slot;
}
void set_gaussian_source(uint slot,uint2 source) {
    let at=result_gaussian_source(slot);
    path_pixels[at]=source.x;
    path_pixels[at+1u]=source.y;
}
uint2 gaussian_source(uint slot) {
    let at=result_gaussian_source(slot);
    return uint2(path_pixels[at],path_pixels[at+1u]);
}
static const uint volume_connection_mask=1u<<30u;
uint2 connection_gaussian_source(uint slot,uint kind) {
    return (kind&volume_connection_mask)!=0u ? uint2(~0u) : gaussian_source(slot);
}
// A negative length marks a term whose flight evaluated the sensor at the emitter.
static const float detected_flight_length=-1.;
static const uint detected_emission_bit=1u<<30u;
uint medium_length_plane(uint term) {
    if(term>=segment_light_term()) return uint(CameraPlane.SegmentLightLength)+term-segment_light_term();
    if(term<REG_PATH_ENVIRONMENT_BASE) return uint(CameraPlane.LightLength)+term-REG_PATH_ANALYTIC_BASE;
    return term==REG_PATH_MEDIUM_MESH_TERM ? uint(CameraPlane.MeshLength) : uint(CameraPlane.FieldLength);
}
// A connection stores its physical RGB row. Group neighbouring slots so
// Resolve finds the terms for the same wave close together.
uint result_id(uint slot,uint term) {
    uint first=slot&~31u;
    uint width=min(32u,path_settings.propagation.y-first);
    return first*connection_term_count()+term*width+(slot-first);
}
uint result_block(uint id) {
    uint terms=connection_term_count();
    return terms==8u ? (id>>8u)*32u : (id/(32u*terms))*32u;
}
uint result_slot(uint id) {
    uint first=result_block(id);
    uint width=min(32u,path_settings.propagation.y-first);
    return first+(width==32u ? (id&31u) : (id-first*connection_term_count())%width);
}
bool is_ao_result(uint slot, uint destination) {
    return (world_surface_flags() & PATH_PASS_AO) != 0u && destination == result_id(slot, lighting_term_count());
}
uint result_address(uint slot,uint term) { return connection_base()+result_id(slot,term)*PATH_RESULT_WORDS; }
void save_term(uint id, float3 value) {
    uint destination=connection_base()+id*PATH_RESULT_WORDS;
    for (uint i = 0u; i < 3u; ++i) path_pixels[destination + i] = asuint(value[i]);
}
// Each field spans the compact connection queue.
uint connection_record(uint id) {
    return connection_base()+path_settings.queue_layout.x*PATH_RESULT_WORDS+id;
}
uint connection_word(uint record,uint field) {
    return record+field*path_settings.queue_layout.x;
}
static const uint connection_origin_word=PATH_CONNECTION_ORIGIN;
static const uint connection_direction_word=PATH_CONNECTION_DIRECTION;
static const uint connection_value_word=PATH_CONNECTION_VALUE;
static const uint connection_distance_word=PATH_CONNECTION_DISTANCE;
static const uint connection_flags_word=PATH_CONNECTION_FLAGS;
float3 connection_vector(uint record,uint field) {
    return asfloat(uint3(path_pixels[connection_word(record,field)],path_pixels[connection_word(record,field+1u)],path_pixels[connection_word(record,field+2u)]));
}
void store_connection_vector(uint record,uint field,float3 value) {
    for(uint i=0u;i<3u;++i) path_pixels[connection_word(record,field+i)]=asuint(value[i]);
}
float connection_distance(uint record) {
    return asfloat(path_pixels[connection_word(record,connection_distance_word)]);
}
uint connection_flags(uint record) {
    return path_pixels[connection_word(record,connection_flags_word)];
}
#define blocker_more_shift 31u
#define blocker_more_bit 0x80000000u
#define blocker_opacity_mask 0x7fffffffu
static const uint flight_emission=0x100u,flight_light=0x200u;
static const uint world_receiver_connection_bit=1u<<26u;
static const uint curve_origin_connection_bit=1u<<27u;
static const uint linked_casters_bit=1u<<29u;
// A deferred path can enter glass while its earlier RGB visibility ray is pending.
static const uint rgb_connection_bit=1u<<28u;
void restore_incident_wavelength(uint slot,bool rgb) {
    restore_wavelength(slot);
    if(rgb) {
        vork_path_wavelength=0.;
        path_sensor_context.wavelength=0.;
    }
}
void restore_connection_wavelength(uint record,uint slot) {
    restore_incident_wavelength(slot,(connection_flags(record)&rgb_connection_bit)!=0u);
}
// An analytic light's connection, shadowed or not: the rays visible_shadow governs.
bool light_shadow_connection(uint record) {
    let kind=connection_flags(record)&(ray_permission_mask|flight_light|flight_emission);
    return kind==REG_RAY_SHADOW || kind==0u;
}
uint connection_groups(uint record) {
    if((connection_flags(record)&linked_casters_bit)==0u) return ~0u;
    return path_pixels[connection_word(record,PATH_CONNECTION_CASTER_GROUPS_OR_SOURCE)];
}
uint shadow_seed(uint vertex_seed,uint term) {
    return pixel_hash(vertex_seed ^ pixel_hash(term) ^ REG_SAMPLING_STREAM_SHADOW_ALPHA);
}
uint blocker_word(uint id, uint field) {
    return field * path_settings.queue_layout.x + id;
}
uint queue_connection(uint slot, uint term, OpaqueConnection c, bool receiver=false) {
    uint count = WaveActiveCountBits(true);
    uint first = 0u;
    if (WaveIsFirstLane()) reserve_queue(PATH_QUEUE_CONNECTION, count, first);
    uint index = WaveReadLaneFirst(first) + queue_lane_offset();
    uint record = connection_record(index);
    for (uint i = 0; i < 3; ++i) {
        path_pixels[connection_word(record,connection_origin_word+i)] = asuint(c.origin[i]);
        path_pixels[connection_word(record,connection_direction_word+i)] = asuint(c.direction[i]);
        path_pixels[connection_word(record,connection_value_word+i)] = asuint(c.value[i]);
    }
    path_pixels[connection_word(record,connection_distance_word)] = asuint(c.maximum);
    bool linked=(c.mask&ray_permission_mask)==REG_RAY_SHADOW && c.caster_groups!=~0u;
    path_pixels[connection_word(record,connection_flags_word)] = c.mask | (linked ? linked_casters_bit : 0u);
    if(linked || has_authored_flight) path_pixels[connection_word(record,PATH_CONNECTION_CASTER_GROUPS_OR_SOURCE)] = c.caster_groups;
    uint owner=result_id(slot,term);
    path_pixels[connection_word(record,PATH_CONNECTION_RESULT)] = owner;
    // Fork a stream from the path identity at this vertex. A later
    // continuation can change both RNG and transparent depth.
    bool can_shade=has_authored_flight || (c.mask&ray_permission_mask)!=0u && ((path_settings.sampling.z&PATH_SHADE_BLOCKERS)!=0u || path_settings.implicit.y!=0u);
    if(can_shade || has_media()) {
        uint seed=path_pixels[column_address(PathColumn.Rng,slot)];
        path_pixels[connection_word(record,PATH_CONNECTION_SEED)] = ((c.mask>>connection_secondary_shift)&connection_secondary_mask)!=0u ? seed : shadow_seed(seed,term);
    }
    if(can_shade) path_blockers[blocker_word(index, PATH_BLOCKER_TRANSPARENT_DEPTH)] = receiver ? 0u : connection_crossings(slot);
    bool shadow_skip_ior=has_shadow_skip_solids()
        && ((c.mask&(ray_permission_mask|flight_light|flight_emission))==REG_RAY_SHADOW
            || (c.mask&(ray_permission_mask|flight_light|flight_emission))==0u);
    if((tracks_optics() || (frame.medium.w&2u)!=0u) && (can_shade || (frame.medium.w&2u)!=0u || c.segment.owner!=0u || shadow_skip_ior))
        path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)]=c.segment.owner;
    if((c.segment.owner!=0u || shadow_skip_ior) && (!has_authored_flight || (c.mask&(flight_emission|flight_light))==0u)) {
        path_blockers[blocker_word(index, PATH_BLOCKER_DISTANCE)]=asuint(c.segment.distance); // Free until Shadow Trace.
        uint n=WaveActiveCountBits(true), base=0u;
        if(WaveIsFirstLane()) reserve_queue(PATH_QUEUE_ATTENUATE, n, base);
        path_pixels[shadow_slots()+WaveReadLaneFirst(base)+queue_lane_offset()]=index;
    }
    return record;
}
// The final connection slot is private to AO. Its visibility never enters the beauty sum.
void queue_ao_visibility(uint slot, uint object, float3 world, float3 normal, float3 direction) {
    let distance = 10.;
    let origin = surface_ray_origin(world, surface_position_error(object, world), normal, direction);
    OpaqueConnection connection = { origin, direction, distance, REG_RAY_SHADOW, ~0u,
        float3(1.), outgoing_segment(slot, normal, direction, distance) };
    queue_connection(slot, lighting_term_count(), connection);
}
// Compact the connections with unresolved blockers for shadow shading.
uint shadow_slots() {
    uint buckets=uint(path_settings.clamp.z);
    if(buckets==0u) return region_counts();
    uint size=max(PATH_REGION_BUCKET_MIN_SIZE,PATH_REGION_TABLES*buckets);
    return region_counts()+region_stride(buckets)*((path_settings.propagation.y+size-1u)/size);
}
void load_connection_ray(uint record,out RayDesc ray,out float3 value) {
    ray.Origin=connection_vector(record,connection_origin_word);
    ray.Direction=connection_vector(record,connection_direction_word);
    value=connection_vector(record,connection_value_word);
    ray.TMin=0.; ray.TMax=connection_distance(record);
}

struct ShadowBlocker {
    float distance;
    RayIntersection hit;
    float opacity;
};
bool blocker_before(ShadowBlocker a,ShadowBlocker b) {
    if(a.distance!=b.distance) return a.distance<b.distance;
    if(a.hit.instance_index!=b.hit.instance_index) return a.hit.instance_index<b.hit.instance_index;
    return a.hit.primitive_index<b.hit.primitive_index;
}

// The first batch may contain just the cached hit. Each later nonfinal
// batch consumes four ordered blockers. Divide before adding the installed
// field visits and AS allowance so even a full u32 field budget fits.
uint shadow_batch_limit() {
    let fields=field_visit_limit(PathGeometry(path_words,path_hit_buffers),path_settings.implicit.xy);
    return 2u+fields/4u+ray_query_crossing_allowance()/4u;
}

void retain_blocker<let N:int>(ShadowBlocker blocker,inout ShadowBlocker batch[N],inout uint count,inout bool more) {
    uint at=count;
    if(count==N) {
        more=true;
        if(!blocker_before(blocker,batch[N-1])) return;
        at=N-1;
    } else ++count;
    for(uint moves=0u;;moves++) {
        if(at==0u) break;
        if(loop_exhausted(moves,uint(N),REG_LOOP_SITE_BLOCKER_INSERT)) return;
        if(!blocker_before(blocker,batch[at-1u])) break;
        batch[at]=batch[at-1u];
        --at;
    }
    batch[at]=blocker;
}

bool collect_field_blockers<P:IProgram,let N:int,let defer_procedural:bool=false>(RayDesc ray,uint mask,uint groups,
    bool resuming,ShadowBlocker cursor,inout ShadowBlocker batch[N],inout uint count,inout bool more) {
    let g=PathGeometry(path_words,path_hit_buffers);
    for(uint i=0u;i<path_settings.implicit.y;i++) {
        let at=path_settings.implicit.x+3u*i;
        uint object=g.word(at+1u), descriptor=g.word(at+2u);
        if(!catcher_keeps(object) || collapsed_endpoint(objects[object].model) ||
           (objects[object].metadata.y&mask)==0u ||
           (mask==REG_RAY_SHADOW && groups!=~0u && !links_intersect(objects[object].metadata.x,groups))) continue;
        float minimum=ray.TMin;
        let limit=field_root_limit(g,descriptor);
        for(uint crossing=0u;;crossing++) {
            if(minimum>=ray.TMax) break;
            let root=field_intersection<PathGeometry>(g,descriptor,object,ray.Origin,ray.Direction,minimum,ray.TMax);
            if(!root.found) break;
            if(loop_exhausted(crossing,limit,REG_LOOP_SITE_BLOCKER_FIELD)) return false;
            let hit=RayIntersection(g.word(at),object,~0u,float2(asfloat(descriptor),minimum));
            ShadowBlocker blocker={root.t,hit,0.};
            minimum=root.t+REG_FP32_GAMMA7*max(1.,abs(root.t));
            if(resuming && !blocker_before(cursor,blocker)) continue;
            if(defer_procedural) {
                blocker.opacity=-1.;
                retain_blocker<N>(blocker,batch,count,more);
                continue;
            }
            let surface=field_surface<Unspecialized,P>(object,root,ray.Direction,float2(0.),Lobe(0u,0.));
            if(surface.s.discarded) continue;
            blocker.opacity=saturate(surface.s.closure.geometry_opacity);
            // Main counts every admitted field crossing on analytic connections.
            if(blocker.opacity<=0. && mask!=REG_RAY_SHADOW) continue;
            if(blocker.opacity>=1. && (material_records[material_record(object)].tag.z&REG_FLAG_NULL_CONNECTION)==0u) return false;
            retain_blocker<N>(blocker,batch,count,more);
        }
    }
    return true;
}

// Keep the nearest N unresolved hits after the cursor. Reusing the original
// origin and including the cursor distance preserves coincident triangles.
#ifdef VORK_NATIVE_TRIANGLE_SHADOW
#ifdef VORK_METAL
#ifdef VORK_NATIVE_CURVE_SHADOW
bool native_shadow_ray_nocull(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure s,float3 o,float3 d,float lo,float hi,uint m){ raytracing::intersector<raytracing::instancing,raytracing::triangle_data,raytracing::curve_data> i; i.assume_geometry_type(raytracing::geometry_type::all); i.assume_curve_basis(raytracing::curve_basis::bezier); i.assume_curve_type(raytracing::curve_type::flat); i.assume_curve_control_point_count(4); i.force_opacity(raytracing::forced_opacity::opaque); i.accept_any_intersection(true); return i.intersect(raytracing::ray(o,d,lo,hi),s,m).type==raytracing::intersection_type::none; }($0,$1,$2,$3,$4,$5))";
}
bool native_shadow_ray_cull(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure s,float3 o,float3 d,float lo,float hi,uint m){ raytracing::intersector<raytracing::instancing,raytracing::triangle_data,raytracing::curve_data> i; i.assume_geometry_type(raytracing::geometry_type::all); i.assume_curve_basis(raytracing::curve_basis::bezier); i.assume_curve_type(raytracing::curve_type::flat); i.assume_curve_control_point_count(4); i.set_triangle_cull_mode(raytracing::triangle_cull_mode::back); i.force_opacity(raytracing::forced_opacity::opaque); i.accept_any_intersection(true); return i.intersect(raytracing::ray(o,d,lo,hi),s,m).type==raytracing::intersection_type::none; }($0,$1,$2,$3,$4,$5))";
}
uint4 native_shadow_hit_nocull(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure s,float3 o,float3 d,float lo,float hi,uint m){ raytracing::intersector<raytracing::instancing,raytracing::triangle_data,raytracing::curve_data> i; i.assume_geometry_type(raytracing::geometry_type::all); i.assume_curve_basis(raytracing::curve_basis::bezier); i.assume_curve_type(raytracing::curve_type::flat); i.assume_curve_control_point_count(4); i.force_opacity(raytracing::forced_opacity::opaque); i.accept_any_intersection(true); auto h=i.intersect(raytracing::ray(o,d,lo,hi),s,m); if(h.type==raytracing::intersection_type::none) return uint4(0u,~0u,0u,0u); return uint4(h.type==raytracing::intersection_type::curve ? 2u : 1u,h.user_instance_id,h.instance_id,h.primitive_id); }($0,$1,$2,$3,$4,$5))";
}
uint4 native_shadow_hit_cull(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure s,float3 o,float3 d,float lo,float hi,uint m){ raytracing::intersector<raytracing::instancing,raytracing::triangle_data,raytracing::curve_data> i; i.assume_geometry_type(raytracing::geometry_type::all); i.assume_curve_basis(raytracing::curve_basis::bezier); i.assume_curve_type(raytracing::curve_type::flat); i.assume_curve_control_point_count(4); i.set_triangle_cull_mode(raytracing::triangle_cull_mode::back); i.force_opacity(raytracing::forced_opacity::opaque); i.accept_any_intersection(true); auto h=i.intersect(raytracing::ray(o,d,lo,hi),s,m); if(h.type==raytracing::intersection_type::none) return uint4(0u,~0u,0u,0u); return uint4(h.type==raytracing::intersection_type::curve ? 2u : 1u,h.user_instance_id,h.instance_id,h.primitive_id); }($0,$1,$2,$3,$4,$5))";
}
#else
bool native_shadow_ray_nocull(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure s,float3 o,float3 d,float lo,float hi,uint m){ raytracing::intersector<raytracing::instancing,raytracing::triangle_data> i; i.assume_geometry_type(raytracing::geometry_type::triangle); i.force_opacity(raytracing::forced_opacity::opaque); i.accept_any_intersection(true); return i.intersect(raytracing::ray(o,d,lo,hi),s,m).type==raytracing::intersection_type::none; }($0,$1,$2,$3,$4,$5))";
}
bool native_shadow_ray_cull(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure s,float3 o,float3 d,float lo,float hi,uint m){ raytracing::intersector<raytracing::instancing,raytracing::triangle_data> i; i.assume_geometry_type(raytracing::geometry_type::triangle); i.set_triangle_cull_mode(raytracing::triangle_cull_mode::back); i.force_opacity(raytracing::forced_opacity::opaque); i.accept_any_intersection(true); return i.intersect(raytracing::ray(o,d,lo,hi),s,m).type==raytracing::intersection_type::none; }($0,$1,$2,$3,$4,$5))";
}
#endif
bool native_shadow_clear(RaytracingAccelerationStructure scene,RayDesc ray,uint mask) {
    return mask!=REG_RAY_SHADOW
        ? native_shadow_ray_cull(scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,mask)
        : native_shadow_ray_nocull(scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,mask);
}
#else
bool native_shadow_clear(RaytracingAccelerationStructure scene,RayDesc ray,uint mask) {
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene,mask!=REG_RAY_SHADOW ? RAY_FLAG_CULL_BACK_FACING_TRIANGLES : RAY_FLAG_NONE,mask,ray);
    q.Proceed();
    return q.CommittedStatus()==COMMITTED_NOTHING;
}
#endif
#endif

#ifdef VORK_METAL
// An arbitrary triangle or curve suffices to prove occlusion. A filtered or
// bounding-box hit is inconclusive: restart the full collector over the original interval.
uint3 shadow_probe(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure s,float3 o,float3 d,float lo,float hi,uint m) { raytracing::intersector<raytracing::instancing,raytracing::triangle_data> i; i.assume_geometry_type(raytracing::geometry_type::triangle); i.force_opacity(raytracing::forced_opacity::opaque); i.accept_any_intersection(true); auto h=i.intersect(raytracing::ray(o,d,lo,hi),s,m); if(h.type==raytracing::intersection_type::none) return uint3(~0u); return uint3(h.user_instance_id,h.instance_id,uint(h.triangle_front_facing)); }($0,$1,$2,$3,$4,$5))";
}
#ifdef VORK_METAL_CURVES
uint4 shadow_probe_curves(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure s,float3 o,float3 d,float lo,float hi,uint m) { raytracing::intersection_query<raytracing::instancing,raytracing::triangle_data,raytracing::curve_data> q; raytracing::intersection_params p; p.assume_geometry_type(raytracing::geometry_type::all); p.assume_curve_basis(raytracing::curve_basis::bezier); p.assume_curve_type(raytracing::curve_type::flat); p.assume_curve_control_point_count(4); p.force_opacity(raytracing::forced_opacity::opaque); p.accept_any_intersection(true); q.reset(raytracing::ray(o,d,lo,hi),s,m,p); if(q.next()) return uint4(0u,0u,0u,4u); auto t=q.get_committed_intersection_type(); if(t==raytracing::intersection_type::none) return uint4(~0u); return uint4(q.get_committed_user_instance_id(),q.get_committed_instance_id(),q.get_committed_primitive_id(),t==raytracing::intersection_type::curve ? 2u : uint(q.is_committed_triangle_front_facing())); }($0,$1,$2,$3,$4,$5))";
}
bool connection_curve_same_strand(PathGeometry g, uint record, uint hit_object, uint hit_instance, uint hit_primitive,
        out uint rec, out CurveSpan span, out uint slot) {
    rec = 0u;
    span = {};
    slot = result_slot(path_pixels[connection_word(record, PATH_CONNECTION_RESULT)]);
    if (hit_object != path_pixels[column_address(PathColumn.HitObject, slot)]) return false;
    uint prev_instance = path_pixels[column_address(PathColumn.HitInstance, slot)];
    uint prev_primitive = path_pixels[column_address(PathColumn.HitPrimitive, slot)];
    uint rec0;
    if (!curve_geometry_record<PathGeometry>(g, prev_instance, rec0)
        || !curve_geometry_record<PathGeometry>(g, hit_instance, rec))
        return false;
    span = curve_span<PathGeometry>(g, rec, hit_primitive);
    return span.strand == curve_span<PathGeometry>(g, rec0, prev_primitive).strand;
}
#endif
bool probe_blocks_connection(uint3 probe,uint mask,uint groups) {
    if(probe.x==~0u || (probe.z&4u)!=0u) return false;
    let material=material_record(probe.x);
    if(!material_blocks_connection(material) || (material_records[material].tag.z&REG_FLAG_MEDIUM_BOUNDARY)!=0u ||
        !catcher_keeps(probe.x)) return false;
    if(mask==REG_RAY_SHADOW) {
        return groups==~0u || links_intersect(objects[probe.x].metadata.x,groups);
    }
    if((probe.z&2u)!=0u) return true;
    let g=PathGeometry(path_words,path_hit_buffers);
    return candidate_covers_side(probe.x,(probe.z&1u)!=0u,
        instance_has_solid_owner<PathGeometry>(g,probe.y,path_settings.boundaries.xw));
}
#endif

// A connection's point capture: its result slot's seed and Gaussian source.
struct ConnectionPointSeed : IPointSeed {
    uint record;
    __init(uint record) {this.record=record;}
    uint seed(out uint2 source) {
        let slot=result_slot(path_pixels[connection_word(record,PATH_CONNECTION_RESULT)]);
        source=connection_gaussian_source(slot,connection_flags(record));
        return path_pixels[column_address(PathColumn.SampleSeed,slot)];
    }
};
bool collect_blockers<P:IProgram,let N:int,let defer_procedural:bool=false,let opaque_only:bool=false>(RayDesc ray,uint mask,uint groups,uint record,
    bool resuming,ShadowBlocker cursor,inout ShadowBlocker batch[N],inout uint count,inout bool more,inout float3 value) {
    let g=PathGeometry(path_words,path_hit_buffers);
#ifdef VORK_METAL_CURVES
    bool curve_origin=(connection_flags(record) & curve_origin_connection_bit) != 0u;
#endif
#if defined(VORK_METAL) && !defined(VORK_AUDIT_COVERAGE)
    if(!resuming && !opaque_only) {
        if(!has_procedural_hits()) {
            let probe=shadow_probe(path_scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,mask);
            if(probe.x==~0u) return true;
            if(probe_blocks_connection(probe,mask,groups)) return false;
        }
#ifdef VORK_METAL_CURVES
        else {
            let probe=shadow_probe_curves(path_scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,mask);
            if(probe.x==~0u) return true;
            if(probe_blocks_connection(uint3(probe.x,probe.y,probe.w),mask,groups)) {
                uint rec, slot;
                CurveSpan span;
                if(!curve_origin || (probe.w&2u)==0u
                    || !connection_curve_same_strand(g,record,probe.x,probe.y,probe.z,rec,span,slot))
                    return false;
            }
        }
#endif
    }
#endif
#ifdef VORK_SPLIT_SHADOW
    RayQuery<RAY_FLAG_CULL_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(path_scene,RAY_FLAG_CULL_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES,mask,ray);
    let crossing_limit=ray_query_crossing_allowance();
    var progress=ray_query_progress(crossing_limit);
    for(uint trips=0u;q.Proceed();trips++) {
        if(ray_query_exhausted(trips,crossing_limit,REG_LOOP_SITE_PATH_BLOCKERS,progress)) return false;
        ray_query_observe(progress,trips,q.CandidateInstanceIndex(),q.CandidatePrimitiveIndex());
        bool point=false;
        DielectricHit c={};
        c.instance=q.CandidateInstanceIndex();c.object=q.CandidateInstanceID();c.primitive=q.CandidatePrimitiveIndex();
        c.barycentrics=q.CandidateTriangleBarycentrics();
        c.t=q.CandidateTriangleRayT();
#else
    CandidateQuery<RAY_FLAG_FORCE_NON_OPAQUE> q;
    let cull=opaque_only && mask!=REG_RAY_SHADOW ? RAY_FLAG_CULL_BACK_FACING_TRIANGLES : RAY_FLAG_NONE;
    q.TraceRayInline(path_scene,RAY_FLAG_FORCE_NON_OPAQUE | cull,mask,ray);
    var crossings=curve_crossing_state();
    let seeds=ConnectionPointSeed(record);
    let crossing_limit=ray_query_crossing_allowance();
    var progress=ray_query_progress(crossing_limit);
    for(uint trips=0u;crossings.pending>=0. || q.Proceed();trips++) {
        if(ray_query_exhausted(trips,crossing_limit,REG_LOOP_SITE_PATH_BLOCKERS,progress)) return false;
        ray_query_observe(progress,trips,q.CandidateInstanceIndex(),q.CandidatePrimitiveIndex());
        bool point=q.CandidateType()==CANDIDATE_PROCEDURAL_PRIMITIVE;
        DielectricHit c={};
        c.instance=q.CandidateInstanceIndex();c.object=q.CandidateInstanceID();c.primitive=q.CandidatePrimitiveIndex();
#ifdef VORK_METAL_CURVES
        if(curve_origin && point && q.candidate_curve()) {
            uint rec, slot;
            CurveSpan span;
            if(connection_curve_same_strand(g,record,c.object,c.instance,c.primitive,rec,span,slot)) {
                let origin_world=load_vector(PathColumn.PointWorldX,slot);
                let origin_error=surface_position_error(c.object,origin_world);
                let parameter=q.candidate_parameter();
                let depth=ribbon_distance(g,rec,q,parameter,ray);
                if(curve_local_self_hit_world<PathGeometry>(g,rec,c.primitive,parameter,span,
                    q.CandidateWorldToObject3x4(),origin_world,origin_error,ray.Origin+depth*ray.Direction,ray.Direction))
                    continue;
            }
        }
#endif
        // Metal has already intersected this opaque primitive inside the ray.
        // Reconstructed shading depth is only needed to classify a local hit.
        if(opaque_only) return false;
        if(point) {
            if(!procedural_candidate(q,g,ray,ray.Origin,ray.Direction,seeds,crossings,c,true)) continue;
        } else {
            c.barycentrics=q.CandidateTriangleBarycentrics();
            c.t=q.CandidateTriangleRayT();
        }
#endif
#ifdef VORK_NATIVE_CURVES
        let curve=point && c.barycentrics.x==-2.;
#endif
        let t=c.t;
        let primitive=c.primitive;
        let hit=RayIntersection(c.instance,c.object,primitive,c.barycentrics);
        ShadowBlocker blocker={t,hit,0.};
        if (resuming && !blocker_before(cursor,blocker)) continue;
        uint object=hit.instance_custom_data;
        if (!catcher_keeps(object)) continue;
        if (mask==REG_RAY_SHADOW) {
            if (groups!=~0u && !links_intersect(objects[object].metadata.x,groups)) continue;
            if (!point && !connection_owns_hit<PathGeometry>(g,hit,q.CandidateWorldToObject3x4(),ray.Direction)) continue;
        } else {
            let owner=instance_has_solid_owner<PathGeometry>(g,hit.instance_index,path_settings.boundaries.xw);
            if (!point && !candidate_covers_side(object,q.CandidateTriangleFrontFace(),owner)) continue;
        }
        let material=material_record(object);
        let mat=material_records[material];
        if((mat.tag.z&REG_FLAG_MEDIUM_BOUNDARY)!=0u) continue;
        if (material_blocks_connection(material)) return false;
        // Analytic coverage with no null response has no ordered shading
        // work. It neither draws from the connection stream nor spends a crossing.
        bool coverage_only=mask==REG_RAY_SHADOW && (mat.tag.z&REG_FLAG_NULL_CONNECTION)==0u;
        if(defer_procedural && point) {
            blocker.opacity=-1.;
            retain_blocker<N>(blocker,batch,count,more);
            continue;
        }
#ifdef VORK_SPLIT_SHADOW
        // Authored null-connection hits (e.g. Blend glass) are shaded in
        // apply_blocker, where surface_at already returns the exact root
        // opacity; skip a duplicate evaluation inside collect_blockers.
        if((mat.tag.z&REG_FLAG_NULL_CONNECTION)!=0u && mat.tag.x!=0u && mat.extra.y>0.
            && material_has_coverage_program(mat)) {
            blocker.opacity=-1.;
            retain_blocker<N>(blocker,batch,count,more);
            continue;
        }
#endif
        if(resuming && coverage_only) continue;
        float opacity;
#if !defined(VORK_OPAQUE_PROCEDURAL) && !defined(VORK_SPLIT_SHADOW)
        if(!defer_procedural && point) {
            let inverse=q.CandidateWorldToObject3x4();
            let world=ray.Origin+t*ray.Direction;
            HitTriangle triangle;
            float2 bary=float2(0.);
#ifdef VORK_NATIVE_CURVES
            if(curve) {
                let local=mul(inverse,float4(world,1.));
                triangle=curve_surface_plane<PathGeometry>(g,hit.instance_index,object,primitive,c.barycentrics.y,local,ray.Direction,inverse,bary);
            } else
#endif
            triangle=gaussian_triangle<PathGeometry>(g,hit.instance_index,primitive,object,inverse,world);
#ifdef VORK_NATIVE_CURVES
            // With no authored coverage entry the program covers the whole
            // strand. Only sidedness can discard this interface.
            if (curve && mat.tag.x!=0u && (mat.tag.z&REG_FLAG_CONSTANT_SURFACE)==0u
                && !material_has_coverage_program(mat)) {
                opacity=material_covers_side<Unspecialized>(object,dot(hit_face(triangle),ray.Direction)<0.) ? 1. : 0.;
            } else
#endif
            {
                // Gather geometry first so both procedural shapes use one material dispatch.
                let h=triangle_surface<Unspecialized,P>(triangle,primitive,bary,ray.Direction,float2(0.),Lobe(0u,0.));
                opacity=h.s.discarded ? 0. : saturate(h.s.closure.geometry_opacity);
            }
        } else
#endif
        opacity=candidate_coverage<P,PathGeometry>(g,path_words,hit,q.CandidateWorldToObject3x4(),ray.Direction,float2(2.)/float2(path_image_size()));
        if (opacity<=0.) continue;
        if (opacity>=1. && (mat.tag.z&REG_FLAG_NULL_CONNECTION)==0u) return false;
        if(coverage_only) {
            value*=1.-opacity;
            continue;
        }
        blocker.opacity=opacity;
        retain_blocker<N>(blocker,batch,count,more);
    }
    return true;
}
void store_first_blocker(uint id,ShadowBlocker blocker,bool more) {
    let hit=blocker.hit;
    path_blockers[blocker_word(id,PATH_BLOCKER_DISTANCE)]=asuint(blocker.distance);
    path_blockers[blocker_word(id,PATH_BLOCKER_INSTANCE)]=hit.instance_index;
    path_blockers[blocker_word(id,PATH_BLOCKER_OBJECT)]=hit.instance_custom_data;
    path_blockers[blocker_word(id,PATH_BLOCKER_PRIMITIVE)]=hit.primitive_index;
    path_blockers[blocker_word(id,PATH_BLOCKER_BARYCENTRICS)]=asuint(hit.barycentrics.x);
    path_blockers[blocker_word(id,PATH_BLOCKER_BARYCENTRICS_1)]=asuint(hit.barycentrics.y);
    // Coverage is nonnegative. Its sign bit carries the continuation flag.
    path_blockers[blocker_word(id,PATH_BLOCKER_OPACITY_AND_MORE)]=asuint(blocker.opacity)|(more ? blocker_more_bit : 0u);
}

ShadowBlocker first_blocker(uint id,uint flags) {
    let hit=RayIntersection(path_blockers[blocker_word(id,PATH_BLOCKER_INSTANCE)],path_blockers[blocker_word(id,PATH_BLOCKER_OBJECT)],path_blockers[blocker_word(id,PATH_BLOCKER_PRIMITIVE)],
        asfloat(uint2(path_blockers[blocker_word(id,PATH_BLOCKER_BARYCENTRICS)],path_blockers[blocker_word(id,PATH_BLOCKER_BARYCENTRICS_1)])));
    ShadowBlocker blocker={asfloat(path_blockers[blocker_word(id,PATH_BLOCKER_DISTANCE)]),hit,asfloat(flags&blocker_opacity_mask)};
    return blocker;
}

void trace_field_blockers<P:IProgram>(uint3 dispatch_id) {
    uint id=dispatch_id.x, record=connection_record(id);
    uint mask=connection_flags(record)&ray_permission_mask;
    path_blockers[blocker_word(id,PATH_BLOCKER_INSTANCE)]=~0u;
    RayDesc ray; float3 value;
    load_connection_ray(record,ray,value);
    if(mask==0u || !any(value!=float3(0.))) return;
    if(spectral_camera()) restore_connection_wavelength(record,result_slot(path_pixels[connection_word(record,PATH_CONNECTION_RESULT)]));
    ShadowBlocker first[1]; uint count=0u; bool more=false;
    if(!collect_field_blockers<P,1>(ray,mask,connection_groups(record),false,ShadowBlocker(),first,count,more)) {
        store_connection_vector(record,connection_value_word,float3(0.));
        return;
    }
    if(count!=0u) store_first_blocker(id,first[0],more);
}

#ifdef VORK_METAL_CURVES
bool advance_metal_curve_connection(uint slot, inout RayDesc ray) {
    let cg = PathGeometry(path_words, path_hit_buffers);
    uint prev_object = path_pixels[column_address(PathColumn.HitObject, slot)];
    uint prev_instance = path_pixels[column_address(PathColumn.HitInstance, slot)];
    uint prev_primitive = path_pixels[column_address(PathColumn.HitPrimitive, slot)];
    uint rec;
    if (!curve_geometry_record<PathGeometry>(cg, prev_instance, rec)) return true;
    uint origin_strand = curve_span<PathGeometry>(cg, rec, prev_primitive).strand;
    float3 origin_world = load_vector(PathColumn.PointWorldX, slot);
    float3 origin_error = surface_position_error(prev_object, origin_world);
    float3 new_origin = curve_strand_origin(path_scene, cg, prev_object, origin_strand, origin_world, origin_error, ray.Direction, ray.Direction);
    float delta_t = max(dot(new_origin - ray.Origin, ray.Direction), 0.);
    ray.Origin = new_origin;
    if (ray.TMax < REG_FP32_MAX) {
        ray.TMax = max(0., ray.TMax - delta_t);
        if (ray.TMax <= ray.TMin) return false;
    }
    return true;
}
#endif

void shadow_trace<P:IProgram>(uint3 dispatch_id) {

    uint id=dispatch_id.x, record=connection_record(id);
    RayDesc ray; float3 value;
#if !defined(VORK_NATIVE_TRIANGLE_SHADOW) && !defined(VORK_SPLIT_SHADOW)
    if(spectral_camera()) restore_connection_wavelength(record,result_slot(path_pixels[connection_word(record,PATH_CONNECTION_RESULT)]));
#endif
    load_connection_ray(record,ray,value);
    uint destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    if(!any(value!=float3(0.))) { save_term(destination,float3(0.)); return; }
    uint cflags=connection_flags(record);
    uint mask=cflags&ray_permission_mask;
#ifdef VORK_NATIVE_TRIANGLE_SHADOW
    bool visible=true;
    if(mask!=0u) {
#if defined(VORK_NATIVE_CURVE_SHADOW) && defined(VORK_METAL_CURVES)
        if((cflags & curve_origin_connection_bit) != 0u) {
            uint4 hit=mask!=REG_RAY_SHADOW
                ? native_shadow_hit_cull(path_scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,mask)
                : native_shadow_hit_nocull(path_scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,mask);
            uint rec,slot;
            CurveSpan span;
            visible=hit.x==0u;
            if(hit.x==2u && connection_curve_same_strand(PathGeometry(path_words,path_hit_buffers),
                record,hit.y,hit.z,hit.w,rec,span,slot)) {
                if(ray.TMax==REG_FP32_MAX) {
                    advance_metal_curve_connection(slot,ray);
                    visible=native_shadow_clear(path_scene,ray,mask);
                } else {
                    // Check the original interval so a local crossing cannot hide a blocker.
                    ShadowBlocker batch[1];
                    uint count=0u;
                    bool more=false;
                    visible=collect_blockers<P,1,false,true>(ray,mask,connection_groups(record),record,false,
                        ShadowBlocker(),batch,count,more,value);
                }
            }
        } else
#endif
        {
            visible = native_shadow_clear(path_scene,ray,mask);
        }
    }
    save_term(destination,visible ? value : float3(0.));
    return;
#elif defined(VORK_SPLIT_SHADOW)
    if(mask==0u) { save_term(destination,value); return; }
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(path_scene,mask!=REG_RAY_SHADOW ? RAY_FLAG_CULL_BACK_FACING_TRIANGLES : RAY_FLAG_NONE,mask,ray);
#ifdef VORK_OPAQUE_PROCEDURAL
    let g=PathGeometry(path_words,path_hit_buffers);
#endif
    let crossing_limit=ray_query_crossing_allowance();
    var progress=ray_query_progress(crossing_limit);
    bool saw_non_opaque=false;
    for(uint trips=0u;q.Proceed();trips++) {
        if(ray_query_exhausted(trips,crossing_limit,REG_LOOP_SITE_PATH_BLOCKERS,progress)) {
            q.Abort();
            save_term(destination,float3(0.));
            return;
        }
        ray_query_observe(progress,trips,q.CandidateInstanceIndex(),q.CandidatePrimitiveIndex());
#ifdef VORK_OPAQUE_PROCEDURAL
        if(q.CandidateType()==CANDIDATE_PROCEDURAL_PRIMITIVE) {
            uint curve_rec;
            if(curve_geometry_record<PathGeometry>(g,q.CandidateInstanceIndex(),curve_rec)) {
                let object_ray=candidate_object_ray(q);
                if(!curve_procedural_any_hit<PathGeometry>(g,curve_rec,q.CandidatePrimitiveIndex(),
                    object_ray.origin,object_ray.direction,ray.TMin,ray.TMax)) continue;
                q.Abort();
                save_term(destination,float3(0.));
                return;
            }
            continue;
        }
#endif
        saw_non_opaque=true;
    }
    if(q.CommittedStatus()!=COMMITTED_NOTHING) { save_term(destination,float3(0.)); return; }
    if(!saw_non_opaque) { save_term(destination,value); return; }
    save_term(destination,float3(0.));
#else
    uint count=0u; bool more=false;
    ShadowBlocker first[1];
    if(path_settings.implicit.y!=0u) {
        let flags=path_blockers[blocker_word(id,PATH_BLOCKER_OPACITY_AND_MORE)];
        if(path_blockers[blocker_word(id,PATH_BLOCKER_INSTANCE)]!=~0u) { first[0]=first_blocker(id,flags); count=1u; more=(flags>>blocker_more_shift)!=0u; }
    }
    let initial_value=value;
    bool visible=mask==0u || collect_blockers<P,1>(ray,mask,connection_groups(record),record,false,ShadowBlocker(),first,count,more,value);
    // Only unresolved blockers need the zero fallback while Shadow Shade runs.
    save_term(destination,visible && count==0u ? value : float3(0.));
    if(!visible || count==0u) return;
    if(any(value!=initial_value)) store_connection_vector(record,connection_value_word,value);
    store_first_blocker(id,first[0],more);
#endif
    uint base=0u,live=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(PATH_QUEUE_SHADOW_SHADE,live,base);
    path_pixels[shadow_slots()+WaveReadLaneFirst(base)+queue_lane_offset()]=id;
}

bool apply_blocker<P:IProgram,let defer_procedural:bool=false>(ShadowBlocker blocker,uint record,uint mask,float3 dir,
    inout uint rng,inout uint transparent,inout float3 value) {
    let g=PathGeometry(path_words,path_hit_buffers);
    let hit=blocker.hit;
    uint object=hit.instance_custom_data;
    float opacity=blocker.opacity;
    float3 sheet=float3(0.);
    let null_connection=(material_records[material_record(object)].tag.z&REG_FLAG_NULL_CONNECTION)!=0u;
    bool solid_sheet=false;
#ifdef VORK_SPLIT_SHADOW
    bool defer_null=null_connection && opacity<0.;
#else
    bool defer_null=false;
#endif
    bool coverage=defer_procedural && opacity<0.;
    if (coverage || null_connection) {
        bool analytic_field=hit.primitive_index==~0u && mask==REG_RAY_SHADOW;
        HitSurface h;
#ifndef VORK_NO_IMPLICIT
        if(hit.primitive_index==~0u) {
            let root=field_intersection<PathGeometry>(g,asuint(hit.barycentrics.x),object,connection_vector(record,connection_origin_word),dir,
                hit.barycentrics.y,connection_distance(record));
            h=field_point(object,root,dir,float2(0.),P.gradient_material(object));
        } else
#endif
        {
            let inverse=(float3x4)object_normal(object);
            HitTriangle triangle;
            var bary=hit.barycentrics;
            var pixel=float2(2.)/float2(path_image_size());
#ifdef VORK_SPLIT_SHADOW
            triangle=hit_triangle<PathGeometry>(g,hit.instance_index,hit.primitive_index,object,inverse);
#else
#ifdef VORK_NATIVE_CURVES
            if(bary.x == -2.) {
                let world=connection_vector(record,connection_origin_word)+dir*blocker.distance;
                let local=mul(inverse,float4(world,1.));
                triangle=curve_surface_plane<PathGeometry>(g,hit.instance_index,object,hit.primitive_index,bary.y,local,dir,inverse,bary);
                pixel=float2(0.);
            } else
#endif
            if(gaussian_geometry<PathGeometry>(g,hit.instance_index)) {
                let world=connection_vector(record,connection_origin_word)+dir*blocker.distance;
                triangle=gaussian_triangle<PathGeometry>(g,hit.instance_index,hit.primitive_index,object,inverse,world);
                bary=float2(0.);
                pixel=float2(0.);
            } else {
                triangle=hit_triangle<PathGeometry>(g,hit.instance_index,hit.primitive_index,object,inverse);
            }
#endif
            h=triangle_point(triangle,hit.primitive_index,bary,dir,pixel,P.gradient_material(triangle.object));
            h.k.material_filter=float3(0.);
        }
        if(!h.entering) h.face=-h.face;
        if(defer_null && !analytic_field) {
            uint next_rng=rng;
            Lobe lobe=Lobe(LOBE_PICK,path_random(next_rng));
            h.s=surface_at<Unspecialized,P>(h.v,h.entering,-dir,h.k,lobe);
#ifdef VORK_NO_FILM
            h.s.closure.thin_film_weight=0.;
#endif
            if(h.s.discarded) return true;
            opacity=candidate_scalar_opacity(material_record(object),h.s.closure.geometry_opacity);
            if(opacity<=0.) return true;
            rng=next_rng;
        } else {
        for(uint phase=0u;;phase++) {
            if(loop_exhausted(phase,REG_PATH_TWO_PHASE_STEPS,REG_LOOP_SITE_BLOCKER_PHASE)) return false;
            Lobe lobe=Lobe(0u,0.);
            if(!coverage && !analytic_field) lobe=Lobe(LOBE_PICK,path_random(rng));
            h.s=surface_at<Unspecialized,P>(h.v,h.entering,-dir,h.k,lobe);
#ifdef VORK_NO_FILM
            h.s.closure.thin_film_weight=0.;
#endif
            if(!coverage) break;
            if(h.s.discarded) return true;
            opacity=saturate(h.s.closure.geometry_opacity);
            if(opacity<=0. && !analytic_field) return true;
            if(!null_connection) {
                if(mask==REG_RAY_SHADOW && !analytic_field) {value*=1.-opacity;return any(value>float3(0.));}
                break;
            }
            coverage=false;
            if(analytic_field) break;
        }
        }
        let destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
        if(null_connection && !is_ao_result(result_slot(destination),destination)) {
            bool fibre=(connection_flags(record)&0x80000000u)!=0u;
            if(fibre && !h.s.closure.geometry_thin_walled && h.s.closure.transmission_weight>0.) return false;
            solid_sheet=!h.s.closure.geometry_thin_walled;
            uint seg_owner=(tracks_optics() || (frame.medium.w&2u)!=0u) ? path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)] : 0u;
            sheet=fibre || h.s.is_hair ? float3(0.) : transport_null_transmittance<Unspecialized>(h.s.closure,-dir,OutgoingSegment(seg_owner,0.).medium(),h.s.geometric,h.face,objects[h.v.object].material_index)*h.s.weight;
        }
    }
    sheet=path_spectrum(sheet);
    if (mask==REG_RAY_SHADOW) {
        value*=1.-opacity+opacity*sheet;
        if ((hit.primitive_index==~0u || any(sheet>float3(0.))) && any(value>float3(0.)) && !take_crossing(transparent,solid_sheet && any(sheet>float3(0.)),object)) return false;
    } else {
        bool covered=opacity>=1. || path_random(rng)<opacity;
        if (covered) value*=sheet;
        if (any(value>float3(0.)) && !take_crossing(transparent,covered && solid_sheet,object)) return false;
    }
    return any(value>float3(0.));
}
bool trace_flight_blockers<P:IProgram>(RayDesc ray,uint record,uint mask,uint groups,inout uint rng,inout uint transparent,inout float3 gain) {
    store_connection_vector(record,connection_origin_word,ray.Origin);
    store_connection_vector(record,connection_direction_word,ray.Direction);
    path_pixels[connection_word(record,connection_distance_word)]=asuint(ray.TMax);
    ShadowBlocker cursor={};
    bool resuming=false;
    let batch_limit=shadow_batch_limit();
    for(uint batches=0u;;batches++) {
        if(loop_exhausted(batches,batch_limit,REG_LOOP_SITE_FLIGHT_BLOCKER_BATCH)) return false;
        ShadowBlocker batch[4];
        uint count=0u;
        bool more=false;
#ifndef VORK_NO_IMPLICIT
        if(!collect_field_blockers<P,4,true>(ray,mask,groups,resuming,cursor,batch,count,more)) return false;
#endif
        if(!collect_blockers<P,4,true>(ray,mask,groups,record,resuming,cursor,batch,count,more,gain)) return false;
        for(uint k=0u;k<count;k++) {
            cursor=batch[k];
            if(!apply_blocker<P,true>(cursor,record,mask,ray.Direction,rng,transparent,gain)) return false;
        }
        if(!more) break;
        resuming=true;
    }
    return true;
}
#ifdef VORK_STAGED_FLIGHT
// An emission connection needs the same material bank for candidate coverage,
// its sampled endpoint, and indexed emission lobes. Select the request before
// evaluation so gathering another root or lobe adds no driver resume program.
enum EmissionStep { Segment, Hardware, Fields, Endpoint, Lobe, Arrival }
float3 staged_emission<P:IProgram>(float3 origin,float3 direction,uint event,uint groups,uint transparent,
    DielectricSegment optical,float optical_length,inout uint rng,uint2 launch_point) {
    let g=PathGeometry(path_words,path_hit_buffers);
    let footprint=2./float2(path_image_size());
    var step=EmissionStep.Segment;
    PropagationCycle cycle={};
    bool escaped=false;
    float previous_distance=0.,pending=0.;
    var crossings=curve_crossing_state();
    float3 throughput=float3(1.),radiance=float3(0.);
    CandidateQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> query;
    DielectricHit hit={};
    FieldRootCursor cursor={};
    uint lobe_index=0u,lobe_count=0u;
    float3 emitted=float3(0.),arrival_weight=float3(0.);
    float3 next_origin=float3(0.);
    float next_pending=0.;
    bool solid_sheet=false;
    for(uint steps=0u;;steps++) {
        if(loop_exhausted(steps,REG_FLIGHT_EMISSION_WORK,REG_LOOP_SITE_EMISSION_FLIGHT)) return float3(0.);
        if(step==EmissionStep.Segment) {
            if(pending<=0.) {
                if(!escaped && flight_repeats(cycle,origin,direction,previous_distance,float(transparent),throughput,rng)) return radiance;
                float3 transfer;
                if(!propagation_segment(origin,direction,escaped,previous_distance,pending,transfer)) return radiance;
                throughput*=transfer;
            }
            let ray=path_ray(origin,direction,pending);
#ifdef VORK_INLINE_FLIGHT
            // The Endpoint step's miss, in place for a proven-empty finite segment.
            if(pending<REG_FP32_MAX && flight_segment_empty(ray,event)) {
                throughput*=straight_participating_transmittance(origin,direction,pending,rng,optical.object)*segment_attenuation(optical,pending);
                if(!any(throughput>float3(0.))) return radiance;
                origin+=direction*pending;optical_length+=pending*optical.ior;
                pending=0.;
                continue;
            }
#endif
            uint flags=catcher_enabled ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE;
#ifdef VORK_PATH_MEDIA
            flags|=RAY_FLAG_FORCE_NON_OPAQUE;
#endif
            query.TraceRayInline(path_scene,flags | RAY_FLAG_CULL_BACK_FACING_TRIANGLES,event,ray);
            crossings.pending=-1.;
            cursor.index=0u;cursor.minimum=0.;
            hit={};hit.t=-1.;
            step=EmissionStep.Hardware;
        }
        DielectricHit request=hit;
        Lobe lobe=Lobe(0u,0.);
        float2 pixel=float2(0.);
        bool triangle=false;
        if(step==EmissionStep.Hardware) {
            if(crossings.pending<0. && !query.Proceed()) {
                committed_hit(query,g,origin,direction,crossings,hit);
#if defined(VORK_TRIANGLE_FLIGHT) || defined(VORK_NO_IMPLICIT)
                step=EmissionStep.Endpoint;
#else
                step=EmissionStep.Fields;
#endif
                continue;
            }
            request.object=query.CandidateInstanceID();
            if(!catcher_keeps(request.object)) continue;
            request.instance=query.CandidateInstanceIndex();request.primitive=query.CandidatePrimitiveIndex();
            request.world_to_object=query.CandidateWorldToObject3x4();
            if(query.CandidateType()==CANDIDATE_PROCEDURAL_PRIMITIVE) {
#if defined(VORK_TRIANGLE_FLIGHT) || defined(VORK_NO_PROCEDURAL_HITS)
                continue;
#else
                RayDesc clipped=path_ray(origin,direction,pending);
                if(query.CommittedStatus()!=COMMITTED_NOTHING) clipped.TMax=query.CommittedRayT();
                let seeds=FixedPointSeed(gaussian_sample_identity,launch_point);
                if(!procedural_candidate(query,g,clipped,origin,direction,seeds,crossings,request)) continue;
#endif
            } else {
                if(query.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
                triangle=true;
                let owner=instance_has_solid_owner<PathGeometry>(g,request.instance,path_settings.boundaries.xw);
                if(!candidate_covers_side(request.object,query.CandidateTriangleFrontFace(),owner)) continue;
                let r=material_record(request.object);
                let record=material_records[r];
#ifdef VORK_PATH_MEDIA
                if((record.tag.z&REG_FLAG_MEDIUM_BOUNDARY)!=0u) continue;
#endif
                request.barycentrics=query.CandidateTriangleBarycentrics();
                let coverage=fixed_triangle_coverage(g,RayIntersection(request.instance,request.object,request.primitive,request.barycentrics),r);
                if(coverage>=0.) {
                    if(coverage>0.) query.CommitNonOpaqueTriangleHit();
                    continue;
                }
                pixel=footprint;
            }
        }
#if !defined(VORK_TRIANGLE_FLIGHT) && !defined(VORK_NO_IMPLICIT)
        else if(step==EmissionStep.Fields) {
            if(!next_field_root<PathGeometry>(g,hit,path_settings.implicit.xy,origin,direction,pending,event,~0u,cursor,request)) {
                step=EmissionStep.Endpoint;continue;
            }
        }
#endif
        else if(step==EmissionStep.Endpoint) {
            let stop=hit.t<0. ? pending : hit.t;
            throughput*=straight_participating_transmittance(origin,direction,stop,rng,optical.object)*segment_attenuation(optical,stop);
            if(!any(throughput>float3(0.))) return radiance;
            if(hit.t<0.) {
                if(pending==REG_FP32_MAX) {
                    arrival_weight=throughput;emitted=path_environment(direction,event,groups);
                    optical_length=REG_FP32_MAX;step=EmissionStep.Arrival;
                } else {
                    origin+=direction*pending;optical_length+=pending*optical.ior;
                    pending=0.;step=EmissionStep.Segment;
                }
                continue;
            }
            optical_length+=hit.t*optical.ior;
            lobe=Lobe(LOBE_PICK,path_random(rng));pixel=footprint;
        } else if(step==EmissionStep.Lobe) {
            lobe=Lobe(lobe_index,0.);pixel=footprint;
        } else {
            radiance+=arrival_weight*emitted*path_arrival(optical_length);
            if(hit.t<0. || !any(throughput>float3(0.)) || !take_crossing(transparent,solid_sheet,hit.object)) return radiance;
            origin=next_origin;pending=next_pending;step=EmissionStep.Segment;
            continue;
        }
        let previous_scale=material_texture_scale;
        if(triangle) material_texture_scale=0.;
#ifdef VORK_TRIANGLE_FLIGHT
        let h=hit_surface<Unspecialized,P,PathGeometry>(g,request.instance,request.primitive,request.object,
            request.world_to_object,request.barycentrics,direction,pixel,lobe);
#else
        let h=dielectric_surface<Unspecialized,P,PathGeometry>(g,request,direction,pixel,lobe);
#endif
        material_texture_scale=previous_scale;
        if(step==EmissionStep.Hardware) {
            if((triangle || !h.s.discarded) && candidate_scalar_opacity(material_record(request.object),h.s.closure.geometry_opacity)>0.)
                commit_candidate(query,triangle,request,crossings);
        }
#if !defined(VORK_TRIANGLE_FLIGHT) && !defined(VORK_NO_IMPLICIT)
        else if(step==EmissionStep.Fields) {
            let accepted=!h.s.discarded && h.s.closure.geometry_opacity>0.;
            finish_field_root(cursor,request.t,hit.t>=0. ? hit.t : pending,accepted);
            if(accepted) hit=request;
        }
#endif
        else if(step==EmissionStep.Endpoint) {
            let c=prepare_for_wavelength(RgbClosure(h.s.closure)).value;
            launch_point=!hit.field && hit.barycentrics.x<0.
                ? gaussian_launch_source(g,hit.instance,hit.primitive,hit.object) : uint2(~0u);
            next_origin=origin_offset(hit.object,h.v.world,h.face,direction);
            next_pending=max(0.,pending-hit.t-length(next_origin-h.v.world));
            if(c.geometry_opacity<1. && path_random(rng)>=c.geometry_opacity) {
                if(!take_crossing(transparent,false,hit.object)) return radiance;
                origin=next_origin;pending=next_pending;step=EmissionStep.Segment;
                continue;
            }
            solid_sheet=!c.geometry_thin_walled;
            arrival_weight=throughput;
            throughput*=h.s.is_hair ? float3(0.) : transport_null_transmittance<Unspecialized>(c,-direction,optical,h.s.geometric,h.face,objects[h.v.object].material_index)*h.s.weight;
            let record=material_records[material_record(hit.object)];
            emitted=float3(0.);lobe_index=0u;
            let dark=(record.tag.z&REG_FLAG_GLTF_UNLIT)==0u && ((record.tag.z&REG_FLAG_NO_PROGRAM_EMISSION)!=0u ||
                (record.tag.x!=0u && material_words[record.tag.w-1u]==~0u));
            step=!dark && material_covers_side<Unspecialized>(h.v,h.entering) ? EmissionStep.Lobe : EmissionStep.Arrival;
        } else {
            if(lobe_index==0u) lobe_count=h.s.discarded || h.s.is_hair ? 0u : h.s.lobes;
            if(lobe_count!=0u)
                emitted+=surface_emission(h.s.closure,layers<Unspecialized,false>(h.s.closure,h.s.view))*h.s.weight;
            if(++lobe_index>=lobe_count) {emitted=path_spectrum(emitted,true);step=EmissionStep.Arrival;}
        }
    }
}
// Sample launch solid angle, then follow the same authored segments as beauty.
// Its PDF stays in launch coordinates: no inverse bending map or endpoint
// Jacobian is assumed. Small emitters can have high variance.
// Finite analytic lights keep their own shadow links and shadow-enable flag.
// Evaluate their shape along the authored path; no straight endpoint PDF is used.
float3 segment_analytic<P:IProgram>(uint record,float3 origin,float3 direction,uint light,uint transparent,
    DielectricSegment optical,float optical_length,inout uint rng) {
    var l=light_values<Unspecialized>(light);
    let smoothing=l.falloff.x;l.falloff.x=0.;
    var travelled=0.;var straight_origin=origin;var straight_distance=0.;
    let flags=lights[light].shadow_offsets[REG_LIGHT_RAY_WORD];
    let shadowed=(flags&REG_LIGHT_RAY_SHADOWED)!=0u;
    let groups=(flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u ? ~0u : lights[light].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
    var escaped=false;var previous_distance=0.;var throughput=float3(1.);
    PropagationCycle cycle={};
    for(uint steps=0u;;steps++) {
        if(loop_exhausted(steps,REG_FLIGHT_DISPATCH_STEPS,REG_LOOP_SITE_ANALYTIC_FLIGHT)) return float3(0.);
        if(!escaped && flight_repeats(cycle,origin,direction,previous_distance,0.,throughput,rng)) return float3(0.);
        float limit;float3 transfer;
        let incoming_direction=direction;
        if(!propagation_segment(origin,direction,escaped,previous_distance,limit,transfer)) return float3(0.);
        throughput*=transfer;
        var distance=limit;float3 radiance;
        if(any(incoming_direction!=direction)) {straight_origin=origin;straight_distance=0.;}
        let explicit_geometry=l.falloff.y!=0.;
        let start=explicit_geometry ? straight_distance : 0.;
        var endpoint_distance=limit+start;
        let found=emitter_segment_hit<Unspecialized>(l,explicit_geometry ? straight_origin : origin,direction,endpoint_distance,radiance)
            && endpoint_distance>=start;
        if(found) {
            distance=endpoint_distance-start;
            radiance*=emitter_distance_window(smoothing,travelled+distance);
        }
        throughput*=straight_participating_transmittance(origin,direction,distance,rng,optical.object,true)*segment_attenuation(optical,distance);
        if(!any(throughput>float3(0.))) return float3(0.);
        if(shadowed && !trace_flight_blockers<P>(path_ray(origin,direction,distance),record,REG_RAY_SHADOW,groups,rng,transparent,throughput)) return float3(0.);
        if(found) return throughput*path_spectrum(radiance,true)*connection_arrival(optical_length,distance,optical.ior);
        if(limit==REG_FP32_MAX || !any(throughput>float3(0.))) return float3(0.);
        origin+=direction*limit;optical_length+=limit*optical.ior;travelled+=limit;straight_distance+=limit;
    }
}
#endif
void propagated_light<P:IProgram,let analytic:bool>(uint3 dispatch_id) {
    uint id=dispatch_id.x;
#ifdef VORK_PATH_MEDIA
    medium_dispatch_index=id;
#endif
    uint record=connection_record(id);
    uint destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    uint slot=result_slot(destination);
    restore_connection_wavelength(record,slot);
    RayDesc ray;
    float3 value;
    load_connection_ray(record,ray,value);
#ifdef VORK_STAGED_FLIGHT
    let kind=connection_flags(record);
    if((kind&(analytic ? flight_light : flight_emission))==0u) return;
#ifdef VORK_METAL_CURVES
    if((kind & curve_origin_connection_bit) != 0u) {
        advance_metal_curve_connection(slot, ray);
    }
#endif
    let source=path_pixels[connection_word(record,PATH_CONNECTION_CASTER_GROUPS_OR_SOURCE)];
    let at=(tracks_optics() || (frame.medium.w&2u)!=0u) ? path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)] : 0u;
    let optical=OutgoingSegment(at,0.).medium();
    let transparent=path_blockers[blocker_word(id,PATH_BLOCKER_TRANSPARENT_DEPTH)];
    var rng=path_pixels[connection_word(record,PATH_CONNECTION_SEED)];
    float optical_length=0.;
    if(arrival_sensor()) {
        path_sensor_context.uv=float2(camera_value(slot,CameraPlane.FilmU),camera_value(slot,CameraPlane.FilmV));
        path_sensor_context.time=camera_value(slot,CameraPlane.Time);
        optical_length=(kind&volume_connection_mask)!=0u && destination>=result_id(slot,segment_light_term())
            ? camera_value(slot,CameraPlane.SegmentProposalLength) : camera_value(slot,CameraPlane.OpticalLength);
    }
    float3 emitted;
    if(analytic) emitted=segment_analytic<P>(record,ray.Origin,ray.Direction,source,transparent,optical,optical_length,rng);
    else {
        uint2 point=uint2(~0u);
#ifndef VORK_NO_PROCEDURAL_HITS
        if(has_procedural_hits()) {
            gaussian_sample_identity=path_pixels[column_address(PathColumn.SampleSeed,slot)];
            point=connection_gaussian_source(slot,kind);
        }
#endif
        emitted=staged_emission<P>(ray.Origin,ray.Direction,kind&ray_permission_mask,source,transparent,optical,optical_length,rng,point);
    }
    if(transport_stalled) InterlockedOr(path_pixels[column_address(PathColumn.FilmFlags,slot)],film_stalled);
    save_term(destination,value*emitted);
#endif
}
void propagated_shadow<P:IProgram>(uint3 dispatch_id) {
    uint id=dispatch_id.x;
#ifdef VORK_PATH_MEDIA
    medium_dispatch_index=id;
#endif
    uint record=connection_record(id);
    uint destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    uint slot=result_slot(destination);
    restore_connection_wavelength(record,slot);
    RayDesc ray;
    float3 value;
    load_connection_ray(record,ray,value);
    if((connection_flags(record)&(flight_light|flight_emission))!=0u) return;
#ifdef VORK_METAL_CURVES
    if((connection_flags(record) & curve_origin_connection_bit) != 0u) {
        path_pixels[connection_word(record,connection_flags_word)] &= ~curve_origin_connection_bit;
        if(!advance_metal_curve_connection(slot, ray)) {
            save_term(destination,value);
            return;
        }
    }
#endif
    let ao=is_ao_result(slot,destination);
    let launch_direction=ray.Direction;
    let distance=ray.TMax;
    let endpoint=ray.Origin+distance*ray.Direction;
    let mask=connection_flags(record)&ray_permission_mask;
    let groups=connection_groups(record);
    uint rng=path_pixels[connection_word(record,PATH_CONNECTION_SEED)];
    uint transparent=path_blockers[blocker_word(id,PATH_BLOCKER_TRANSPARENT_DEPTH)];
    float remaining=distance;
    float3 gain=float3(1.);
    PropagationCall flight={};
    PropagationCycle cycle={};
    save_term(destination,float3(0.));
    for(uint steps=0u;;steps++) {
        if(loop_exhausted(steps,REG_FLIGHT_DISPATCH_STEPS,REG_LOOP_SITE_PROPAGATED_SHADOW)) return;
        if(!flight.escaped && cycle.repeats(ray.Origin,ray.Direction,flight.previous_distance,remaining,gain,0u)) flight.status=2u;
        else advance_flight(path_settings.authored_flight.y,ray.Origin,ray.Direction,flight);
        if(flight.status!=0u) {
            if(flight.status==3u) path_boundary_error(REG_PATH_PROPAGATION_ERROR,1u);
            if(flight.status==2u && !ao) InterlockedOr(path_pixels[column_address(PathColumn.FilmFlags,slot)],film_stalled);
            return;
        }
        ray.Direction=flight.direction;
        ray.TMax=min(flight.distance,remaining);
        if(!ao) gain*=flight.radiance;
#ifdef VORK_PATH_MEDIA
        if(!ao) {
            uint seg_owner=(tracks_optics() || (frame.medium.w&2u)!=0u) ? path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)] : 0u;
            gain*=straight_participating_transmittance(ray.Origin,ray.Direction,ray.TMax,rng,OutgoingSegment(seg_owner,0.).medium().object,light_shadow_connection(record));
        }
#endif
        if((connection_flags(record)&world_receiver_connection_bit)!=0u && tracks_optics()) {
            let owner=path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)];
            gain*=segment_attenuation(OutgoingSegment(owner,0.).medium(),ray.TMax);
        }
        if(mask!=0u && !trace_flight_blockers<P>(ray,record,mask,groups,rng,transparent,gain)) return;
        if(!any(gain>float3(0.))) return;
        ray.Origin+=ray.Direction*ray.TMax;
        remaining-=ray.TMax;
        if(remaining<=0. || ray.TMax==REG_FP32_MAX) {
            let reached=distance==REG_FP32_MAX ? length(ray.Direction-launch_direction)<=REG_FP32_GAMMA7
                : length(ray.Origin-endpoint)<=REG_FP32_GAMMA7*max(1.,distance);
            if((connection_flags(record)&world_receiver_connection_bit)!=0u) {
                let world=reflection_fallback(ray.Direction,0.,frame,env_specular,env_sampler);
                save_term(destination,value*gain*world);
            } else if(ao || reached) save_term(destination,value*gain);
            return;
        }
    }
}
float3 shade_blocker_chain_batch<P:IProgram>(uint id,uint record,RayDesc ray,uint mask,uint2 rng,float3 primary,float3 secondary,bool grouped,
    ShadowBlocker batch[4],uint count,bool more) {
    uint2 transparent=uint2(path_blockers[blocker_word(id,PATH_BLOCKER_TRANSPARENT_DEPTH)]);
    float3 values[2]={primary,secondary};
    uint active=grouped ? 3u : 1u;
    ShadowBlocker cursor=batch[0];
    let batch_limit=shadow_batch_limit();
    for(uint batches=0u;;batches++) {
        if(loop_exhausted(batches,batch_limit,REG_LOOP_SITE_SHADE_BLOCKER_BATCH)) return float3(0.);
        for(uint i=0u;i<count;++i) {
            cursor=batch[i];
            // Share the ordered traversal. Each surviving lobe keeps its own
            // material pick, coverage draws and crossing budget at this hit.
            uint remaining=active;
            while(remaining!=0u) {
                uint k=uint(firstbitlow(remaining));
                remaining&=remaining-1u;
                if(!apply_blocker<P>(cursor,record,mask,ray.Direction,rng[k],transparent[k],values[k])) {
                    values[k]=float3(0.);
                    active&=~(1u<<k);
                }
            }
            if(active==0u) return float3(0.);
        }
        if(!more) break;
        // Keep the original interval and advance only the ordered hit key.
        count=0u; more=false;
#ifndef VORK_NO_IMPLICIT
        if(!collect_field_blockers<P,4>(ray,mask,connection_groups(record),true,cursor,batch,count,more)) return float3(0.);
#endif
        if(!collect_blockers<P,4>(ray,mask,connection_groups(record),record,true,cursor,batch,count,more,values[0])) return float3(0.);
    }
    return values[0]+values[1];
}
void shade_shadow<P:IProgram>(uint3 dispatch_id) {
    uint id=path_pixels[shadow_slots()+dispatch_id.x];
    uint record=connection_record(id);
    uint destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    uint slot=result_slot(destination);
    if(spectral_camera()) restore_connection_wavelength(record,slot);
    RayDesc ray; float3 value;
    load_connection_ray(record,ray,value);
    uint flags=connection_flags(record);
    uint mask=flags&ray_permission_mask;
#ifdef VORK_SPLIT_SHADOW
    ShadowBlocker batch[4];
    uint count=0u; bool more=false;
    if(!collect_blockers<P,4>(ray,mask,connection_groups(record),record,false,ShadowBlocker(),batch,count,more,value)) return;
    if(count==0u) { save_term(destination,value); return; }
#else
    uint blocker_flags=path_blockers[blocker_word(id,PATH_BLOCKER_OPACITY_AND_MORE)];
    ShadowBlocker batch[4];
    batch[0]=first_blocker(id,blocker_flags);
    uint count=1u;
    bool more=(blocker_flags>>blocker_more_shift)!=0u;
#endif
    uint secondary=(flags>>connection_secondary_shift)&connection_secondary_mask;
    uint seed=path_pixels[connection_word(record,PATH_CONNECTION_SEED)];
    // Only a connection with unresolved fractional visibility needs to recover
    // both lobes. The unpublished result row holds the secondary RGB fraction.
    float3 secondary_value=0.;
    if(secondary!=0u) {
        uint at=result_address(slot,secondary);
        secondary_value=value*asfloat(uint3(path_pixels[at],path_pixels[at+1u],path_pixels[at+2u]));
        value-=secondary_value;
    }
    uint primary=secondary<5u ? 2u : (secondary<8u ? 5u : 8u);
    uint2 rng=uint2(seed,0u);
    if(secondary!=0u) rng=uint2(shadow_seed(seed,primary),shadow_seed(seed,secondary));
    save_term(destination,shade_blocker_chain_batch<P>(id,record,ray,mask,rng,value,secondary_value,secondary!=0u,batch,count,more));
}

import surface;
import variant;
import dielectric_scene;
import hit;
import ray_coverage;
import implicit_scene;
import catcher;
import vork_ray_alpha;
import light_connection;
import light_tree;
import dielectric_interface;
import vork_shadow_visibility;
import bsdf;
import openpbr_core;
import emitter;
import emitter_mesh;
import environment_proposal;
import material;
import closure;

uint region_counts() { return connection_base() + path_settings.queue_layout.x * PATH_RESULT_AND_CONNECTION_WORDS; }
// Keep the original receiver stride when no installed lit hook reads direction.
uint lit_contribution_terms() { return path_settings.receiver.x; }
uint open_lighting_address(uint slot) { return path_settings.queue_layout.z+(lit_receiver_words+3u*lit_contribution_terms())*slot; }
uint strided_reset_count(uint first,uint end,uint width) {
    return first<end ? 1u+(end-1u-first)/width : 0u;
}

void reset_all(uint3 dispatch_id,uint dispatch_width) {
    uint id=dispatch_id.x;
    if (path_settings.propagation.z == PATH_MARKER_RESET_ROUND) {
        uint base = header(0u);
        uint total_words = round_words * (((asuint(path_settings.adaptive.w) & PATH_REFLECTING_LIT) != 0u) ? 2u : 1u);
        let words = strided_reset_count(id, total_words, dispatch_width);
        for (uint step = 0u; step < words; ++step) {
            uint w = id + step * dispatch_width;
            uint local = w >= round_words ? w - round_words : w;
            bool dimension = PATH_ROUND_DIMENSION(local);
            path_pixels[base + w] = dimension ? 1u : 0u;
        }
        if (id == 0u && stream_refill() && (path_settings.sampling.z & PATH_PHOTON_PASS) == 0u && !catcher_pass()) {
            uint next_active = path_pixels[next_header(PATH_QUEUE_CLOSEST)];
            if ((path_settings.propagation.x & PATH_CAMERA_CONTAINMENT) != 0u) {
                next_active += path_pixels[next_header(PATH_QUEUE_CAMERA_BOUNDARY)];
            }
            // Finished catchers stay live until reference replay. Count the
            // union conservatively (active catchers may appear in both sets)
            // so every refill still has at least 3/4 of the pool available.
            uint pinned = has_catcher_film() ? path_pixels[PATH_CATCHER_DISPATCH] : 0u;
            bool refill = path_pixels[PATH_STREAM_CURSOR] < path_pixels[PATH_STREAM_LIMIT]
                && next_active + pinned <= (path_settings.propagation.y >> 2u);
            path_pixels[PATH_STREAM_REFILL_DISPATCH] = refill ? path_settings.propagation.y : 0u;
            path_pixels[PATH_STREAM_REFILL_DISPATCH + 1u] = 1u;
            path_pixels[PATH_STREAM_REFILL_DISPATCH + 2u] = 1u;
        }
        return;
    }
#ifdef VORK_PHOTON_STAGE
    if (photon_caustics_enabled()) {
        if(photon_pass()) {
            if(id==0u) {
                photon_build_sources();
                photon_build_casters();
            }
            photon_reset_meta(id,dispatch_width);
            let base=photon_base();
            let trips=strided_reset_count(id,2u*photon_buckets,dispatch_width);
            for(uint step=0u;step<trips;++step) path_blockers[base+id+step*dispatch_width]=0u;
            let slot_trips=strided_reset_count(id,photon_count(),dispatch_width);
            for(uint step=0u;step<slot_trips;++step) {
                let slot=id+step*dispatch_width;
                path_blockers[photon_record_at(slot)+REG_PHOTON_NEXT]=0u;
            }
        } else if(path_settings.propagation.z == PATH_MARKER_FINALIZE_PHOTONS) {
            photon_finalize(id,dispatch_width);
            return;
        }
    }
#endif
    if (id==0u) {
        // Compare the two ends of the layout using the same addressing
        // functions as the producers. Camera storage spans the whole install.
        uint slots=path_settings.propagation.y;
        uint camera_planes=(path_settings.sampling.z>>PATH_CAMERA_PLANES_SHIFT)&255u;
        uint hair=(path_settings.sampling.z>>PATH_PHYSICAL_HAIR_SHIFT)&1u;
        uint guides=path_settings.environment.w;
        uint current_camera = base_camera_planes() + uint(world_surface_flags() != 0u)
            + 3u * uint(direct_accumulate() && path_settings.matte.z == PATH_CAMERA_ENVIRONMENT_SAMPLE);
        uint optional_start=camera_planes+guides==0u ? survival_word(0u)
            : optional_word(0u,camera_planes+guides-1u);
        uint tail_start=(first_outputs_requested() && !packed_direct_guides()) ? column_address(PathColumn.FirstAccepted,0u)
            : has_catcher_film() ? column_address(PathColumn.CatcherSlots,0u)
            : has_media() ? medium_word_at(0u,0u)
            : stream_vertex_word(0u);
        uint forward=fibre_record(hair*slots);
        uint carriers=has_media() ? material_words[frame.medium.x+1u] : 0u;
        uint overflow_words=carriers==0u ? 0u : (carriers-1u)>>5u;
        uint phase_planes=4u*(max(carriers,1u)-1u);
        uint header_end=header((path_settings.pool.w+1u)*round_words);
        uint used=header_end;
        if(direct_accumulate()) {
            used=film_guide_address(path_settings.pool.y, film_start());
        } else if(path_settings.pool.y>1u) {
            // One past the resident samples includes every optional film row.
            used=output_address(path_settings.pool.y,0u,0u);
        }
        let check_used = !photon_pass() && used!=path_settings.queue_layout.y;
        if(current_camera>camera_planes || forward!=optional_start || tail_start!=open_lighting_address(((path_settings.sampling.z>>PATH_OPEN_LIGHTING_SHIFT)&1u)*slots)
            || path_settings.queue_layout.w+(has_authored_flight ? (PATH_FLIGHT_PLANES+PATH_FLIGHT_MEDIUM_EXTRA*uint(has_media()))*slots : (((path_settings.sampling.z&PATH_PANE_RECORDS)!=0u ? PATH_PANE_WORDS : 0u)+((path_settings.sampling.z&PATH_THIN_SHEET_RECORDS)!=0u ? PATH_THIN_SHEET_WORDS : 0u))*slots)+overflow_words*path_settings.queue_layout.x+(3u*((carriers+31u)>>5u)+phase_planes)*slots!=header(PATH_QUEUE_CLOSEST)
            || result_id(slots-1u,connection_term_count()-1u)+1u!=path_settings.queue_layout.x
            || header_end!=path_settings.pool.z || check_used)
            InterlockedMax(shader_errors[0],REG_PATH_LAYOUT_INVALID);
        path_pixels[41]=0u;
        if (stream_refill() && (path_settings.sampling.z & PATH_PHOTON_PASS) == 0u && !catcher_pass()) {
            uint first_sample = uint(frame.temporal.x) + path_settings.boundaries.z;
            uint planes = photon_pass() ? 1u : path_settings.pool.y - min(path_settings.boundaries.z, path_settings.pool.y);
            uint sample_end = transport_end();
            uint live_planes = path_settings.pool.y > 1u
                ? min(planes, sample_end - min(first_sample, sample_end))
                : 1u;
            uint total_work = (direct_accumulate() ? film_window_pixels() : path_settings.pool.x) * live_planes;
            path_pixels[PATH_STREAM_LIMIT] = total_work;
            path_pixels[PATH_STREAM_CURSOR] = min(slots, total_work);
            path_pixels[PATH_STREAM_REFILL_DISPATCH] = 0u;
            path_pixels[PATH_STREAM_REFILL_DISPATCH + 1u] = 1u;
            path_pixels[PATH_STREAM_REFILL_DISPATCH + 2u] = 1u;
        }
        if(has_catcher_film() && !catcher_pass()) {
            path_pixels[PATH_CATCHER_DISPATCH]=0u; path_pixels[PATH_CATCHER_DISPATCH_Y]=1u; path_pixels[PATH_CATCHER_DISPATCH_Z]=1u;
        }
    }
    let rounds=strided_reset_count(id,path_settings.pool.w+1u,dispatch_width);
    for (uint step=0u;step<rounds;++step) {
        uint r=id+step*dispatch_width;
        uint base = header(r * round_words);
        for (uint w=0u; w<round_words; ++w) {
            bool dimension=PATH_ROUND_DIMENSION(w);
            path_pixels[base+w]=dimension ? 1u : 0u;
        }
    }
    uint buckets=uint(path_settings.clamp.z);
    if(buckets>0u) {
        uint size=max(PATH_REGION_BUCKET_MIN_SIZE,PATH_REGION_TABLES*buckets);
        uint regions=(path_settings.propagation.y+size-1u)/size;
        uint stride=region_stride(buckets);
        // Scatter reads offsets only for occupied buckets, after prefix_regions wrote them.
        let counts=strided_reset_count(id,buckets*regions,dispatch_width);
        for (uint step=0u;step<counts;++step) {
            uint n=id+step*dispatch_width;
            path_pixels[region_counts()+(n/buckets)*stride+(n%buckets)]=0u;
        }
    }
}
void prefix_regions(uint3 dispatch_id) {
    uint buckets=uint(path_settings.clamp.z);
    uint authored_buckets=path_settings.interiors.y;
    uint size=max(PATH_REGION_BUCKET_MIN_SIZE,PATH_REGION_TABLES*buckets);
    uint regions=(path_settings.propagation.y+size-1u)/size;
    uint stride=region_stride(buckets);
    uint surface_count=path_pixels[header(PATH_QUEUE_SURFACE)];
    // Pack AuthoredSlots bucket-major across regions only when sparse enough that
    // per-region buckets underfill warps and the transfer working set fits in L2;
    // dense rounds stay region-major so mode 58 and mode 0 share linear L2 locality.
    bool bucket_major=authored_buckets>1u && regions>1u
        && surface_count<=131072u
        && surface_count<regions*authored_buckets*48u;
    uint id=dispatch_id.x;
    if (id<regions) {
        uint base=region_counts()+id*stride;
        uint authored=0u;
        for (uint k=0u;k<authored_buckets;++k) authored+=path_pixels[base+k];
        uint total=authored;
        for (uint k=authored_buckets;k<buckets;++k) total+=path_pixels[base+k];
        if (total==0u) return;
        uint start;
        uint general=0u;
        bool split=path_settings.tile.z!=0u;
        if(split) {
            uint simple=0u;
            for(uint k=path_settings.tile.x;k<authored_buckets;++k) simple+=path_pixels[base+k];
            for(uint k=path_settings.tile.y;k<buckets;++k) simple+=path_pixels[base+k];
            InterlockedAdd(path_pixels[header(PATH_QUEUE_BASE_SURFACE)],simple,start);
            InterlockedAdd(path_pixels[header(PATH_QUEUE_GENERAL_SURFACE)],total-simple,general);
            general=surface_count-general-(total-simple);
        } else InterlockedAdd(path_pixels[header(PATH_QUEUE_REGION_SCATTER_COUNT)],total,start);
        uint authored_start=0u;
        if (!bucket_major && authored>0u) {
            reserve_authored_queue(PATH_QUEUE_AUTHORED_SURFACE,authored,authored_start);
        }
        for (uint k=0u;k<buckets;++k) {
            uint count=path_pixels[base+k];
            if(count==0u) continue;
            bool complex=split && k<(k<authored_buckets ? path_settings.tile.x : path_settings.tile.y);
            path_pixels[base+PATH_REGION_SCATTER_TABLE*buckets+k]=complex ? general : start;
            if(complex) general+=count;
            else start+=count;
            if (!bucket_major && k<authored_buckets) {
                path_pixels[base+PATH_REGION_AUTHORED_TABLE*buckets+k]=authored_start;
                authored_start+=count;
            }
        }
        return;
    }
    if (!bucket_major) return;
    uint k=id-regions;
    if (k>=authored_buckets) return;
    uint total=0u;
    for (uint r=0u;r<regions;++r) total+=path_pixels[region_counts()+r*stride+k];
    if (total==0u) return;
    uint authored_start;
    reserve_authored_queue(PATH_QUEUE_AUTHORED_SURFACE,total,authored_start);
    for (uint r=0u;r<regions;++r) {
        uint base=region_counts()+r*stride;
        uint count=path_pixels[base+k];
        if(count==0u) continue;
        path_pixels[base+PATH_REGION_AUTHORED_TABLE*buckets+k]=authored_start;
        authored_start+=count;
    }
}
#ifdef VORK_REGION_PREFIX_GROUP
groupshared uint prefix_scan_scratch[PATH_BUILTIN_SURFACE_WIDTH];
groupshared uint prefix_region_shared[3];
uint prefix_group_exclusive_scan(uint lane, uint value, out uint group_total) {
    prefix_scan_scratch[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint offset = 1u; offset < PATH_BUILTIN_SURFACE_WIDTH; offset <<= 1u) {
        uint add = lane >= offset ? prefix_scan_scratch[lane - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        prefix_scan_scratch[lane] += add;
        GroupMemoryBarrierWithGroupSync();
    }
    group_total = prefix_scan_scratch[PATH_BUILTIN_SURFACE_WIDTH - 1u];
    uint inclusive = prefix_scan_scratch[lane];
    GroupMemoryBarrierWithGroupSync();
    return inclusive - value;
}
void prefix_regions_group(uint id, uint lane) {
    uint buckets = uint(path_settings.clamp.z);
    uint authored_buckets = path_settings.interiors.y;
    uint size = max(PATH_REGION_BUCKET_MIN_SIZE, PATH_REGION_TABLES * buckets);
    uint regions = (path_settings.propagation.y + size - 1u) / size;
    uint stride = region_stride(buckets);
    uint surface_count = path_pixels[header(PATH_QUEUE_SURFACE)];
    bool bucket_major = authored_buckets > 1u && regions > 1u
        && surface_count <= 131072u
        && surface_count < regions * authored_buckets * 48u;
    if (id < regions) {
        uint base = region_counts() + id * stride;
        if (buckets <= PATH_BUILTIN_SURFACE_WIDTH) {
            uint count = lane < buckets ? path_pixels[base + lane] : 0u;
            uint total;
            uint excl = prefix_group_exclusive_scan(lane, count, total);
            if (total == 0u) return;
            if (authored_buckets > 0u && authored_buckets < buckets && lane == authored_buckets) {
                prefix_region_shared[2] = excl;
            }
            GroupMemoryBarrierWithGroupSync();
            if (lane == 0u) {
                uint start = 0u;
                InterlockedAdd(path_pixels[header(PATH_QUEUE_REGION_SCATTER_COUNT)], total, start);
                prefix_region_shared[0] = start;
                uint authored_count = authored_buckets == 0u ? 0u
                    : (authored_buckets >= buckets ? total : prefix_region_shared[2]);
                uint authored_start = 0u;
                if (!bucket_major && authored_count > 0u) {
                    reserve_authored_queue(PATH_QUEUE_AUTHORED_SURFACE, authored_count, authored_start);
                }
                prefix_region_shared[1] = authored_start;
            }
            GroupMemoryBarrierWithGroupSync();
            if (lane < buckets && count != 0u) {
                path_pixels[base + PATH_REGION_SCATTER_TABLE * buckets + lane] = prefix_region_shared[0] + excl;
                if (!bucket_major && lane < authored_buckets) {
                    path_pixels[base + PATH_REGION_AUTHORED_TABLE * buckets + lane] = prefix_region_shared[1] + excl;
                }
            }
            return;
        }
        uint local_authored = 0u;
        uint local_total = 0u;
        uint chunks = (buckets + PATH_BUILTIN_SURFACE_WIDTH - 1u) / PATH_BUILTIN_SURFACE_WIDTH;
        for (uint step = 0u; step < chunks; ++step) {
            uint k = step * PATH_BUILTIN_SURFACE_WIDTH + lane;
            if (k < buckets) {
                uint c = path_pixels[base + k];
                local_total += c;
                if (k < authored_buckets) local_authored += c;
            }
        }
        uint total, authored;
        prefix_group_exclusive_scan(lane, local_total, total);
        if (total == 0u) return;
        prefix_group_exclusive_scan(lane, local_authored, authored);
        if (lane == 0u) {
            uint start = 0u;
            InterlockedAdd(path_pixels[header(PATH_QUEUE_REGION_SCATTER_COUNT)], total, start);
            prefix_region_shared[0] = start;
            uint authored_start = 0u;
            if (!bucket_major && authored > 0u) {
                reserve_authored_queue(PATH_QUEUE_AUTHORED_SURFACE, authored, authored_start);
            }
            prefix_region_shared[1] = authored_start;
        }
        GroupMemoryBarrierWithGroupSync();
        uint running = 0u;
        uint start_base = prefix_region_shared[0];
        uint authored_base = prefix_region_shared[1];
        for (uint step = 0u; step < chunks; ++step) {
            uint k = step * PATH_BUILTIN_SURFACE_WIDTH + lane;
            uint count = k < buckets ? path_pixels[base + k] : 0u;
            uint chunk_total;
            uint excl = prefix_group_exclusive_scan(lane, count, chunk_total);
            if (k < buckets && count != 0u) {
                path_pixels[base + PATH_REGION_SCATTER_TABLE * buckets + k] = start_base + running + excl;
                if (!bucket_major && k < authored_buckets) {
                    path_pixels[base + PATH_REGION_AUTHORED_TABLE * buckets + k] = authored_base + running + excl;
                }
            }
            running += chunk_total;
        }
        return;
    }
    if (!bucket_major) return;
    uint k = id - regions;
    if (k >= authored_buckets) return;
    uint local_total = 0u;
    uint region_chunks = (regions + PATH_BUILTIN_SURFACE_WIDTH - 1u) / PATH_BUILTIN_SURFACE_WIDTH;
    for (uint step = 0u; step < region_chunks; ++step) {
        uint r = step * PATH_BUILTIN_SURFACE_WIDTH + lane;
        if (r < regions) local_total += path_pixels[region_counts() + r * stride + k];
    }
    uint total;
    prefix_group_exclusive_scan(lane, local_total, total);
    if (total == 0u) return;
    if (lane == 0u) {
        uint authored_start = 0u;
        reserve_authored_queue(PATH_QUEUE_AUTHORED_SURFACE, total, authored_start);
        prefix_region_shared[1] = authored_start;
    }
    GroupMemoryBarrierWithGroupSync();
    uint running = 0u;
    uint authored_base = prefix_region_shared[1];
    for (uint step = 0u; step < region_chunks; ++step) {
        uint r = step * PATH_BUILTIN_SURFACE_WIDTH + lane;
        uint count = r < regions ? path_pixels[region_counts() + r * stride + k] : 0u;
        uint chunk_total;
        uint excl = prefix_group_exclusive_scan(lane, count, chunk_total);
        if (r < regions && count != 0u) {
            path_pixels[region_counts() + r * stride + PATH_REGION_AUTHORED_TABLE * buckets + k] = authored_base + running + excl;
        }
        running += chunk_total;
    }
}
#endif
void scatter_material_ids(uint3 dispatch_id) {
    uint entry=path_pixels[column_address(PathColumn.UnsortedSlots,dispatch_id.x)];
    uint buckets=uint(path_settings.clamp.z);
    uint authored_buckets=path_settings.interiors.y;
    bool pack_bucket = path_settings.propagation.y <= (1u << 20u) && buckets < (1u << 12u);
    uint slot = pack_bucket ? (entry & 0xfffffu) : entry;
    uint region=slot/max(PATH_REGION_BUCKET_MIN_SIZE,PATH_REGION_TABLES*buckets);
    uint bucket = pack_bucket
        ? (entry >> 20u)
        : effective_surface_bucket(slot, path_pixels[column_address(PathColumn.HitObject,slot)]);
    uint region_base=region_counts()+region_stride(buckets)*region;
    uint counts_addr=region_base+bucket;
    uint rem=0u;
    uint live=WaveActiveCountBits(true);
    uint local_idx;
    if (uniform_queue_address(counts_addr)) {
        if (WaveIsFirstLane()) InterlockedAdd(path_pixels[counts_addr],0u-live,rem);
        local_idx=WaveReadLaneFirst(rem)-live+queue_lane_offset();
    } else {
        InterlockedAdd(path_pixels[counts_addr],0xffffffffu,rem);
        local_idx=rem-1u;
    }
    uint offset=path_pixels[region_base+PATH_REGION_SCATTER_TABLE*buckets+bucket]+local_idx;
    path_pixels[column_address(PathColumn.SurfaceSlots,offset)]=slot;
    if (bucket<authored_buckets) {
        uint authored_offset=path_pixels[region_base+PATH_REGION_AUTHORED_TABLE*buckets+bucket]+local_idx;
        path_pixels[column_address(PathColumn.AuthoredSlots,authored_offset)]=slot;
        path_pixels[column_address(PathColumn.AuthoredIndex,slot)]=authored_offset;
    }
}
uint proposal(uint slot, uint term, ScatterPoint h, float3 error, float3 direction,
              float distance, uint mask, uint groups, float3 value, bool shadowed, bool through_slab=false) {
    if (!any(value != float3(0.))) return 0u;
    let segment=outgoing_segment(slot,h.smooth_normal,direction,distance);
    if (arrival_sensor() && term<REG_PATH_ENVIRONMENT_BASE) {
        let length=segment.arrival_length(camera_value(slot,CameraPlane.OpticalLength));
        store_camera_value(slot,uint(CameraPlane.LightLength)+term-REG_PATH_ANALYTIC_BASE,length);
    }
    if (!has_authored_flight && !has_media() && !shadowed && segment.owner==0u && !(has_shadow_skip_solids() && term<REG_PATH_ENVIRONMENT_BASE)) { save_term(result_id(slot, term), value); return 1u<<term; }
    OpaqueConnection connection;
    connection.origin = through_slab
        ? walk_vector(walk_record(slot)+slab_exit_point)
        : path_origin(h,h.world,error,direction);
    float4 ray = surface_ray_connection(connection.origin, h.world, direction, distance);
    connection.direction = ray.xyz;
    connection.maximum = ray.w;
    uint curve_bit=0u;
#ifdef VORK_METAL_CURVES
    if (!through_slab && objects[h.object].padding.x == ~0u) curve_bit=curve_origin_connection_bit;
#endif
    connection.mask = shadowed ? (mask | curve_bit) : 0u;
    connection.segment=segment;
    connection.caster_groups = groups;
    connection.value = value;
    queue_connection(slot, term, connection);
    return 1u<<term;
}
uint queue_light_flight(uint slot,uint term,ScatterPoint h,float3 error,float3 direction,uint kind,uint source,float3 value) {
    if(!any(value>float3(0.))) return 0u;
#ifdef VORK_METAL_CURVES
    if (objects[h.object].padding.x == ~0u) kind |= curve_origin_connection_bit;
#endif
    OpaqueConnection c={path_origin(h,h.world,error,direction),direction,REG_FP32_MAX,kind,source,value,outgoing_segment(slot,h.smooth_normal,direction,REG_FP32_MAX)};
    queue_connection(slot,term,c);
    // These terms evaluate sensor response at the reached source.
    return (1u|(1u<<surface_flight_bit_offset))<<term;
}
uint proposal(uint slot, uint term, HitSurface h, float3 error, float3 direction,
              float distance, uint mask, uint groups, float3 value, bool shadowed, bool through_slab=false) {
    if (!any(value != float3(0.))) return 0u;
    let segment=outgoing_segment(slot,h.s.geometric,direction,distance);
    if (arrival_sensor() && term<REG_PATH_ENVIRONMENT_BASE) {
        let length=segment.arrival_length(camera_value(slot,CameraPlane.OpticalLength));
        store_camera_value(slot,uint(CameraPlane.LightLength)+term-REG_PATH_ANALYTIC_BASE,length);
    }
    if (!has_authored_flight && !has_media() && !shadowed && segment.owner==0u && !(has_shadow_skip_solids() && term<REG_PATH_ENVIRONMENT_BASE)) { save_term(result_id(slot, term), value); return 1u<<term; }
    OpaqueConnection connection;
    connection.origin = through_slab
        ? walk_vector(walk_record(slot)+slab_exit_point)
        : path_origin(h,h.v.world,error,direction);
    float4 ray = surface_ray_connection(connection.origin, h.v.world, direction, distance);
    connection.direction = ray.xyz;
    connection.maximum = ray.w;
    uint curve_bit=0u;
#ifdef VORK_METAL_CURVES
    if (!through_slab && objects[h.v.object].padding.x == ~0u) curve_bit=curve_origin_connection_bit;
#endif
    connection.mask = shadowed ? ((h.s.is_hair && mask!=REG_RAY_SHADOW ? mask|0x80000000u : mask) | curve_bit) : 0u;
    connection.segment=segment;
    connection.caster_groups = groups;
    connection.value = value;
    queue_connection(slot, term, connection);
    return 1u<<term;
}

uint queue_light_flight(uint slot,uint term,HitSurface h,float3 error,float3 direction,uint kind,uint source,float3 value) {
    if(!any(value>float3(0.))) return 0u;
#ifdef VORK_METAL_CURVES
    if (objects[h.v.object].padding.x == ~0u) kind |= curve_origin_connection_bit;
#endif
    OpaqueConnection c={path_origin(h,h.v.world,error,direction),direction,REG_FP32_MAX,kind,source,value,outgoing_segment(slot,h.s.geometric,direction,REG_FP32_MAX)};
    queue_connection(slot,term,c);
    // These terms evaluate sensor response at the reached source.
    return (1u|(1u<<surface_flight_bit_offset))<<term;
}
float3 constant_radiance(uint material) {
    return path_spectrum(material_constant_color(material,MATERIAL_EMISSION_COLOR_WORD)
        *material_value(material,MATERIAL_EMISSION_LUMINANCE_WORD),true);
}

// One request per sampled source. All receiver events share its radiance and coverage.
uint source_record(uint id) {
    return walk_end()+PATH_SAMPLED_SOURCE_WORDS*id;
}
uint source_end() {
    return walk_end()+((path_settings.sampling.z&PATH_SAMPLED_SOURCES)!=0u ? PATH_SAMPLED_SOURCE_WORDS*path_settings.propagation.y : 0u);
}
uint field_record(uint slot) { return source_end() + PATH_FIELD_HIT_WORDS*slot; }
[noinline]
void sampled_mesh_emission_table_finish<P:IProgram = NoPrograms>(uint at) {
    DielectricHit hit={};
    hit.instance=path_pixels[PATH_SAMPLED_SOURCE_INSTANCE(at)];
    hit.object=path_pixels[at+PATH_SAMPLED_SOURCE_OBJECT];
    hit.primitive=path_pixels[at+PATH_SAMPLED_SOURCE_PRIMITIVE];
    hit.barycentrics=asfloat(uint2(path_pixels[at+PATH_SAMPLED_SOURCE_BARYCENTRICS],path_pixels[at+PATH_SAMPLED_SOURCE_BARYCENTRICS_1]));
    let axis=walk_vector(at+PATH_SAMPLED_SOURCE_AXIS);
    hit.world_to_object=(float3x4)object_normal(hit.object);
    let geometry=PathGeometry(path_words,path_hit_buffers);
    let point=hit_emitter<PathGeometry>(geometry,hit.instance,hit.primitive,hit.object,hit.world_to_object,hit.barycentrics);
#ifndef VORK_NO_PROCEDURAL_HITS
    if(point_surface_kind(hit_geometry_kind(geometry,instance_hit_record(geometry,hit.instance)))) {
        hit.barycentrics=float2(-1.,0.);
        hit.gaussian_point=point.point;
    }
#endif
    float3 face=point.face,emitted=float3(0.);
    if(!sampled_mesh_emission<Unspecialized,P>(hit,axis,point.face,face,emitted)) emitted=float3(0.);
    for(uint k=0u;k<3u;++k) {
        uint record=path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS+k];
        if(record==0u) continue;
        var radiance=emitted;
        if(any(radiance>float3(0.))) {
            let endpoint=origin_offset(hit.object,point.point,face,-axis);
            let ray=finite_ray_segment(connection_vector(record,connection_origin_word),endpoint);
            bool fibre_connection=(connection_flags(record)&0x80000000u)!=0u;
            if(ray.w>0. && (!fibre_connection || dot(ray.xyz,axis)>0.)) {
                store_connection_vector(record,connection_direction_word,ray.xyz);
                path_pixels[connection_word(record,connection_distance_word)]=asuint(ray.w);
            } else radiance=float3(0.);
        }
        store_connection_vector(record,connection_value_word,connection_vector(record,connection_value_word)*radiance);
    }
}
void shade_sampled_source<P:IProgram>(uint3 dispatch_id) {
    // Counter 20 is available because exit sorting has no separate item counter.
    uint at=source_record(dispatch_id.x);
    if (spectral_camera()) {
        uint record = max(path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS],max(path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS_1],path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS_2]));
        uint destination = path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
        restore_connection_wavelength(record,result_slot(destination));
    }
    uint instance=path_pixels[PATH_SAMPLED_SOURCE_INSTANCE(at)];
    uint object=path_pixels[at+PATH_SAMPLED_SOURCE_OBJECT];
    uint primitive=path_pixels[at+PATH_SAMPLED_SOURCE_PRIMITIVE];
    let bary=asfloat(uint2(path_pixels[at+PATH_SAMPLED_SOURCE_BARYCENTRICS],path_pixels[at+PATH_SAMPLED_SOURCE_BARYCENTRICS_1]));
    let axis=walk_vector(at+PATH_SAMPLED_SOURCE_AXIS);
    set_material_texture_sample_count(path_sample_count());
    float4 answer;
    uint tag=material_records[material_record(object)].tag.x;
    var coords=float3(bary,0.);
    var source_instance=instance;
#ifndef VORK_NO_PROCEDURAL_HITS
    let geometry=PathGeometry(path_words,path_hit_buffers);
    let point_kind=hit_geometry_kind(geometry,instance_hit_record(geometry,instance));
    if(point_surface_kind(point_kind)) {
        let inverse=(float3x4)object_normal(object);
        let point=hit_emitter<PathGeometry>(geometry,instance,primitive,object,inverse,bary);
        coords=mul(inverse,float4(point.point,1.));
        source_instance=callable_instance(instance,point_kind);
    }
#endif
    if(!P.mesh_request(tag,source_instance,primitive,object,coords,axis,float2(0.),float3x3(0.),true,answer)) {
        sampled_mesh_emission_table_finish(at);
        return;
    }
    let emitted=path_spectrum(answer.xyz,true)*answer.w;
    for(uint k=0u;k<3u;++k) {
        uint record=path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS+k];
        if(record==0u) continue;
        store_connection_vector(record,connection_value_word,connection_vector(record,connection_value_word)*emitted);
    }
}
#ifdef VORK_NO_LOCAL_SURFACE_SOURCES
// With no lamp, emitting mesh, field or authored flight only the separate
// environment draw remains. This compile-time class keeps the local-source
// proposals out of Surface's register budget.
static const uint first_surface_family=4u;
#else
static const uint first_surface_family=0u;
#endif
bool surface_lamp_tree(uint count) {
    return count>PATH_FLAT_LAMP_CAPACITY_UINT;
}
// Transmissive interfaces admit incident light on either side of the face.
float lamp_incidence(float4 receiver,float3 direction) {
    if(all(receiver.xyz==float3(0.))) return 1.;
    let cosine=dot(receiver.xyz,direction);
    return max(.1,receiver.w>0. ? abs(cosine) : cosine);
}
#ifdef VORK_FACE_IMAGES
float lamp_power_record(Light l) { return lamp_profile_guide(l,max(dot(l.radiance.rgb,REG_LUMINANCE),0.)); }
#else
float lamp_power_record(Light l) { return max(dot(l.radiance.rgb,REG_LUMINANCE),0.); }
#endif
float lamp_score_record(Light l,float3 world,float power,float4 receiver,FamilyLobes lobes) {
    // The lamp center approximates its extent. Keep grazing and straddling
    // emitters in the guided proposal. A zero normal disables projection.

    let directional=any(lobes.weights.yz>0.);
    if(l.position.w==0.) {
        let axis=normalize(-l.direction.xyz);
        return power*lamp_incidence(receiver,axis)*(directional ? lobes.response(axis,0.) : 1.);
    }
    let delta=world-l.position.xyz;
    let squared=max(dot(delta,delta),1e-12);
    let direction=delta*rsqrt(squared);
    if(l.position.w==3.) {
        let facing=dot(l.direction.xyz,delta);
        let area=l.direction.w;
        if(facing<=0. || area<=0.) return 0.;
#ifndef VORK_NO_AREA_SPREAD
        if(l.emitter_v.w!=0.) {
            if(!spread_reaches(spread_frame(specialized_light<Unspecialized>(l),world))) return 0.;
        }
#endif
        if(directional) power*=lobes.response(-direction,area/(REG_PI*squared));
        // Each quadrant lies in the emitter plane, so the numerator of
        // its emission cosine is the same signed distance for all four.
        // For a distant emitter its angular radius bounds the variation.
        if(squared>64.*l.params.y*l.params.y)
            return power*lamp_incidence(receiver,-direction)*facing*rsqrt(squared)/(REG_PI*squared);
        let qu=.25*l.emitter_u.xyz;
        let qv=.25*l.emitter_v.xyz;
        let min_d2=area/(8.*REG_PI);
        let has_normal=any(receiver.xyz!=float3(0.));
        let rd=dot(receiver.xyz,delta);
        let ru=dot(receiver.xyz,qu);
        let rv=dot(receiver.xyz,qv);
        float sum=0.;
        [unroll] for(uint quadrant=0u;quadrant<4u;++quadrant) {
            let su=(quadrant&1u)!=0u ? 1. : -1.;
            let sv=(quadrant&2u)!=0u ? 1. : -1.;
            let ray=delta-(su*qu+sv*qv);
            let d2=max(dot(ray,ray),1e-12);
            let inv=rsqrt(d2);
            float inc=1.;
            if(has_normal) {
                let cosine=-(rd-(su*ru+sv*rv))*inv;
                inc=max(.1,receiver.w>0. ? abs(cosine) : cosine);
            }
            sum+=inc*inv/max(d2,min_d2);
        }
        return (power*facing/(4.*REG_PI))*sum;
    }
    power*=lamp_incidence(receiver,-direction);
    if(directional) power*=lobes.response(-direction,l.params.y*l.params.y/squared);
    let cone=l.position.w==2. ? float(dot(direction,l.direction.xyz)>=l.direction.w) : 1.;
    return power*cone/(4.*REG_PI*max(squared,l.params.y*l.params.y));
}
float lamp_score(uint i,float3 world,float power,float4 receiver,FamilyLobes lobes) {
    return lamp_score_record(lights[i],world,power,receiver,lobes);
}
// Each child supplies a near and a far estimate. Normalize each pair
// independently so that an overlapping near bound cannot erase the far guide.
struct SurfaceLightTreeGuide : ILightTreeImportance {
    float3 world;
    float4 receiver;
    __init(float3 world,float4 receiver) { this.world=world;this.receiver=receiver; }
    float2 bounds(LightTreeNode node) {
        let power=node.lower_power.w;
        if(node.links.w==1u) return float2(lamp_score(node.source.y,world,power,receiver,(FamilyLobes)0));
        if(light_tree_infinite(node)) return float2(power);
        let lo=node.lower_power.xyz-world;let hi=node.upper_infinite.xyz-world;
        let near=max(max(lo,-hi),float3(0.));
        let far=max(abs(lo),abs(hi));
        let distances=max(float2(dot(near,near),dot(far,far)),float2(REG_LIGHT_TREE_MIN_DISTANCE_SQUARED));
        let projected_lo=dot(min(receiver.xyz*lo,receiver.xyz*hi),float3(1.));
        let projected_hi=dot(max(receiver.xyz*lo,receiver.xyz*hi),float3(1.));
        let projected=receiver.w>0. ? float2(max(-projected_lo,projected_hi),max(projected_lo,-projected_hi))
            : float2(projected_hi,projected_lo);
        let incidence=any(receiver.xyz!=0.) ? clamp(projected*rsqrt(distances),.1,1.) : float2(1.);
        // A spotlight subtree stores the axis of its enclosing cone. Test the
        // whole receiver-facing box against it before assigning upper mass.
        if(node.source.x!=0u) {
            let axis=lights[node.source.x-1u].direction.xyz;
            let cosine=asfloat(node.source.y);
            let center=.5*(lo+hi);
            let radius=length(.5*(hi-lo));
            let axial=dot(-center,axis);
            let radial=length(center+axial*axis);
            if(radial*cosine-axial*sqrt(max(0.,1.-cosine*cosine))>radius) return float2(0.);
        }
        return (power/(4.*REG_PI))*incidence/distances;
    }
    float branch(LightTreeNode a, LightTreeNode b) {
        let x=bounds(a);let y=bounds(b);
        let fallback=saturate(float(a.links.w)/float(a.links.w+b.links.w));
        let high=light_tree_branch_ratio(x.x,y.x,fallback);
        let low=light_tree_branch_ratio(x.y,y.y,high);
        return .5*(high+low);
    }
};
#ifdef VORK_FACE_IMAGES
float lamp_power(uint i) { return lamp_power_record(lights[i]); }
#else
float lamp_power(uint i) { return max(dot(lights[i].radiance.rgb,REG_LUMINANCE),0.); }
#endif
// A run's guided score. A lone lamp uses its own power, so its run score is
// exactly the score LampMixture.member_mass evaluates for it.
float run_score(uint i,uint members,float3 world,float4 receiver,FamilyLobes lobes) {
    return lamp_score(i,world,members>1u ? lights[i].params.w : lamp_power(i),receiver,lobes);
}
// The receiver's lamp choice mixes a uniform floor over the eligible lamps
// with a 99% share guided by receiver score. Lamp sampling and lamp-hit replay
// both take a chosen lamp's selection mass from member_mass, so the two MIS
// strategies weigh each lamp with the same density.
struct LampMixture {
    float total; // summed run scores, zero for a uniform choice
    uint eligible;
    float uniform_mass() { return (total>0. ? .01 : 1.)/float(eligible); }
    float guided_mass(float score) { return total>0. ? .99*(score/total) : 0.; }
    float member_mass(uint i,float3 world,float4 receiver,FamilyLobes lobes) {
        return uniform_mass()+guided_mass(lamp_score(i,world,lamp_power(i),receiver,lobes));
    }
};
// Only the nonlinear clamp needs an unrestricted-tree reference. Without
// clamping, weight the connection and its roulette by the actual draw.
float lamp_connection_probability(uint slot,uint leaf,float3 world,float sampled,bool clamped) {
    float probability=sampled;
    if(clamped) probability=light_tree_probability(path_light_nodes,leaf,world);
    path_pixels[column_address(PathColumn.LampLikelihood,slot)]=asuint(clamped ? probability/sampled : 1.);
    return probability;
}
VORK_SURFACE_OUTLINE
uint receiver_lamp(uint slot,float2 u,float3 world,float4 receiver,FamilyLobes lobes,bool guided,uint groups,out float probability,out float sampled_probability,bool replay,bool clamped,out float family_score) {
    let count=path_light_nodes[0].links.w;
    sampled_probability=0.;
    family_score=0.;
    bool linked=count>1u && path_light_nodes[0].source.z!=0u;
    if((!guided && !linked) || count<=1u) {
        path_pixels[column_address(PathColumn.LampLikelihood,slot)]=asuint(1.);
        let picked=pick_light(u,world,probability);
        if(count==1u && probability>0.) {
            let lamp=lights[picked];
            let contrib=lamp.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
            if((contrib&REG_RAY_DIFFUSE)!=0u && light_receives(contrib,lamp.shadow_offsets[REG_LIGHT_LINK_WORD],groups))
                family_score=lamp_score_record(lamp,world,lamp_power_record(lamp),receiver,lobes);
        }
        return picked;
    }
    if(guided && !linked && surface_lamp_tree(count)) {
        let guide=SurfaceLightTreeGuide(world,receiver);
        let pick=light_tree_pick<SurfaceLightTreeGuide>(path_light_nodes,2u*count-1u,guide,u,.01);
        if(pick.leaf==~0u) { probability=0.;return 0u; }
        let root=path_light_nodes[0];
        if(root.upper_infinite.w==0.) {
            let leaf=path_light_nodes[root.source.w];
            if(leaf.lower_power.w>0.)
                family_score=(lamp_power(leaf.source.y)/leaf.lower_power.w)*guide.bounds(root).y;
        }
        sampled_probability=pick.probability;
        probability=lamp_connection_probability(slot,pick.leaf,world,pick.probability,clamped);
        if(replay) {
            path_pixels[lamp_replay_word(slot,LampReplayPlane.Total)]=0u;
            path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalX)]=asuint(receiver.x);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalY)]=asuint(receiver.y);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalZ)]=asuint(receiver.z);
        }
        return pick.identity;
    }
    uint installed=uint(frame_light_count(frame));
    // The lamp class is a runtime choice, uniform across the dispatch, so it
    // never multiplies the Surface recipes. A plan of at most sixteen installed
    // lamps keeps a flat CDF; a larger one scans equal-geometry runs, or
    // walks the tree above when more than sixteen are active and unlinked.
    bool flat=installed<=PATH_FLAT_LAMP_CAPACITY_UINT;
    uint eligible=0u;
    float total=0.;
    // A flat plan fits in sixteen entries even when animated lights are dark.
    // Keep the CDF in installed order. The active mask maps a lamp to its
    // leaf rank; the eligible mask also removes links rejected by this receiver.
    float prefix[PATH_FLAT_LAMP_CAPACITY];
    uint active_mask=0u,eligible_mask=0u;
    if(flat) {
        for(uint i=0u;i<PATH_FLAT_LAMP_CAPACITY_UINT;++i) {
            if(i>=installed) break;
            let lamp=lights[i];
            if(any(lamp.radiance.rgb!=float3(0.))) {
                active_mask|=1u<<i;
                if(!linked || light_receives(lamp.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD],lamp.shadow_offsets[REG_LIGHT_LINK_WORD],groups)) {
                    eligible_mask|=1u<<i;
                    if(guided) total+=lamp_score_record(lamp,world,lamp_power_record(lamp),receiver,lobes);
                }
            }
            prefix[i]=total;
        }
        eligible=countbits(eligible_mask);
    } else {
        uint group_index=0u;
        for(uint visits=0u;;visits++) {
            if(group_index>=installed) break;
            let i=group_index;
            let next_group=uint(lights[i].params.x);
            if(loop_exhausted(visits,installed,REG_LOOP_SITE_LAMP_COUNT) ||
                ((next_group<=i || next_group>installed) && loop_exhausted(installed,installed,REG_LOOP_SITE_LAMP_COUNT))) {probability=0.;return 0u;}
            group_index=next_group;
            let group=lights[i];
            if(linked && (all(group.radiance.rgb==float3(0.)) || !light_receives(group.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD],group.shadow_offsets[REG_LIGHT_LINK_WORD],groups))) continue;
            eligible+=uint(group.params.x)-i;
            float score=guided ? run_score(i,next_group-i,world,receiver,lobes) : 0.;
            total+=score;
        }
        if(!linked) eligible=count;
    }
    if(eligible==0u) { probability=0.; return 0u; }
    LampMixture mixture={total>0. && isfinite(total) ? total : 0.,eligible};
    family_score=mixture.total;
    if(replay) {
        path_pixels[lamp_replay_word(slot,LampReplayPlane.SpecularWeight)]=asuint(lobes.weights.y);
        if(lobes.weights.y>0.) {
            path_pixels[lamp_replay_word(slot,LampReplayPlane.DiffuseWeight)]=asuint(lobes.weights.x);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.Roughness)]=asuint(lobes.roughness);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedX)]=asuint(lobes.reflected.x);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedY)]=asuint(lobes.reflected.y);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedZ)]=asuint(lobes.reflected.z);
        }
        path_pixels[lamp_replay_word(slot,LampReplayPlane.Total)]=asuint(mixture.total);
        path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalX)]=asuint(receiver.x);
        path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalY)]=asuint(receiver.y);
        path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalZ)]=asuint(receiver.z);
    }
    float uniform_mass=mixture.uniform_mass();
    if(flat) {
        uint picked=0u;
        [unroll] for(uint step=PATH_FLAT_LAMP_SEARCH_STEP;step>0u;step>>=1u) {
            uint end=picked+step;
            if(end<installed) {
                let eligible_before=countbits(eligible_mask&((1u<<end)-1u));
                let cumulative=mixture.guided_mass(prefix[end-1u])+float(eligible_before)*uniform_mass;
                if(u.x>=cumulative) picked=end;
            }
        }
        // At the top of the CDF the sum can round just below one.
        if((eligible_mask&(1u<<picked))==0u) picked=uint(firstbithigh(eligible_mask));
        let rank=countbits(active_mask&((1u<<picked)-1u));
        let picked_score=guided ? max(prefix[picked]-(picked>0u ? prefix[picked-1u] : 0.),0.) : 0.;
        sampled_probability=uniform_mass+mixture.guided_mass(picked_score);
        probability=lamp_connection_probability(slot,path_light_nodes[rank].source.w,world,sampled_probability,clamped);
        return picked;
    }
    float roll=u.x;
    uint rank=0u;
    uint pick_index=0u;
    for(uint visits=0u;;visits++) {
        if(pick_index>=installed) break;
        let i=pick_index;
        let next_group=uint(lights[i].params.x);
        if(loop_exhausted(visits,installed,REG_LOOP_SITE_LAMP_PICK) ||
            ((next_group<=i || next_group>installed) && loop_exhausted(installed,installed,REG_LOOP_SITE_LAMP_PICK))) {probability=0.;return 0u;}
        pick_index=next_group;
        let group=lights[i];
        let end=next_group;
        if(all(group.radiance.rgb==float3(0.))) { continue; }
        uint members=end-i;
        if(linked && !light_receives(group.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD],group.shadow_offsets[REG_LIGHT_LINK_WORD],groups)) {
            rank+=members;
            continue;
        }
        eligible-=members;
        float score=run_score(i,members,world,receiver,lobes);
        float guided_mass=mixture.guided_mass(score);
        float sampled=guided_mass+float(members)*uniform_mass;
        if(roll<sampled || eligible==0u) {
            uint picked=i;
            if(members>1u) {
                // In a run the geometric factor cancels. The cumulative
                // power and member count give the original mixture CDF.
                uint hi=end-1u;
                for(uint comparisons=0u;;comparisons++) {
                    if(!(picked<hi)) break;
                    if(loop_exhausted(comparisons,REG_U32_SEARCH_STEPS,REG_LOOP_SITE_LAMP_SEARCH)) {probability=0.;return 0u;}
                    uint mid=picked+(hi-picked)/2u;
                    float fraction=group.params.w>0. ? lights[mid].params.z/group.params.w : 0.;
                    if(roll<guided_mass*fraction+float(mid-i+1u)*uniform_mass) hi=mid;
                    else picked=mid+1u;
                }
                // A run shares its score geometry, so this is the picked
                // member's interval of the CDF above.
                sampled=mixture.member_mass(picked,world,receiver,lobes);
            }
            // A lone lamp's interval already equals member_mass bit for bit.
            // The clamp reference is the lamp's probability in the unrestricted tree; a light link never changes it.
            let leaf=path_light_nodes[rank+(picked-i)].source.w;
            sampled_probability=sampled;
            probability=lamp_connection_probability(slot,leaf,world,sampled,clamped);
            return picked;
        }
        roll-=sampled;
        rank+=members;
    }
    probability=0.;
    return 0u;
}
uint receiver_lamp(uint slot,float2 u,float3 world,float3 normal,bool guided,uint groups,out float probability) {
    float sampled,family_score;
    return receiver_lamp(slot,u,world,float4(normal,0.),(FamilyLobes)0,guided,groups,probability,sampled,false,true,family_score);
}
struct MeshProposal {
    EmitterTriangle source;
    float3 axis, origin, endpoint, ray_direction, power;
    uint visible;
    float maximum, distance, density, likelihood, roulette;
    bool constant_source;
};
VORK_SURFACE_OUTLINE
bool prepare_mesh_proposal(float3 world,PathSampler sampler,out MeshProposal mesh,bool guided=false,float other_score=0.) {
    mesh={};
    let base=mesh_emitters();
    if(path_words[base]==0u) return false;
    let geometry=PathGeometry(path_words,path_hit_buffers);
    if(path_emitter_weights[1]<=0.) return false;
    var u=path_triangle_sample(sampler);
    float family_keep=1.;
    if(other_score>0. && isfinite(other_score)) {
        let count=mesh_top_count<PathGeometry>(geometry,base);
        if(count==0u) return false;
        let leaves=emitter_mesh_leaves(count);
        let stride=2u*leaves;
        let c1=float3(path_emitter_weights[stride+1u],path_emitter_weights[2u*stride+1u],path_emitter_weights[3u*stride+1u])-world;
        var score=float(leaves)*(path_emitter_weights[5u*stride+1u]/max(max(dot(c1,c1),path_emitter_weights[4u*stride+1u]/(2.*REG_PI)),1e-12));
        if(isfinite(score) && score<.05*(score+other_score)) {
            if(leaves>=2u) {
                let c2=float3(path_emitter_weights[stride+2u],path_emitter_weights[2u*stride+2u],path_emitter_weights[3u*stride+2u])-world;
                let c3=float3(path_emitter_weights[stride+3u],path_emitter_weights[2u*stride+3u],path_emitter_weights[3u*stride+3u])-world;
                let s2=path_emitter_weights[5u*stride+2u]/max(max(dot(c2,c2),path_emitter_weights[4u*stride+2u]/(2.*REG_PI)),1e-12);
                let s3=path_emitter_weights[5u*stride+3u]/max(max(dot(c3,c3),path_emitter_weights[4u*stride+3u]/(2.*REG_PI)),1e-12);
                score=max(score,float(leaves>>1u)*(s2+s3));
            }
            let total=score+other_score;
            if(isfinite(total) && score<.05*total) {
                let keep=clamp(score/(.05*total),.01,1.);
                if(u.w>=keep) return false;
                u.w=min(u.w/keep,asfloat(0x3f7fffffu));
                family_keep=keep;
            }
        }
    }
    float2 square;
    var selected=mesh_select<PathGeometry>(geometry,base,u.xyz,path_point_primitive_bits(sampler),path_emitter_weights,guided,world,square);
    mesh.roulette=u.w;
    let probability=guided ? selected.unguided_probability : selected.probability;
    mesh.likelihood=(guided ? probability/selected.probability : 1.)/family_keep;
    if (!catcher_keeps(selected.object)) return false;
    let inverse=(float3x4)object_normal(selected.object);
    let record=instance_hit_record(geometry,selected.instance);
    HitEmitterGeometry point;
    float omega=0.;
    if(point_surface_kind(hit_geometry_kind(geometry,record))) {
        selected.barycentrics=emitter_area_barycentrics(square);
        point=hit_emitter<PathGeometry>(geometry,selected.instance,selected.primitive,selected.object,inverse,selected.barycentrics);
    } else {
        point=emitter_triangle_sample<PathGeometry>(
            geometry,selected.instance,selected.primitive,selected.object,
            inverse,world,square,true,selected.barycentrics,omega);
    }
    let delta=point.point-world;
    float distance=length(delta);
    if (distance<=0.) return false;
    let axis=delta/distance;
    float pdf=omega>0. ? probability/omega : probability*emitter_mesh_pdf<PathGeometry>(geometry,base,selected.instance,point.area,world,point.point,point.face);
    if (pdf<=0.) return false;
    uint material=material_record(selected.object);
    uint flags=material_records[material].tag.z;
    bool constant_source=(flags & REG_FLAG_CONSTANT_PROGRAM_EMISSION)!=0u;
    bool front=dot(point.face,axis)<0.;
    if (!material_covers_side<Unspecialized>(selected.object,front)) return false;
    if ((flags & (front ? REG_FLAG_NO_FRONT_EMISSION : REG_FLAG_NO_BACK_EMISSION)) != 0u) return false;
    let offset_face=front ? point.face : -point.face;
    float3 emitted=constant_source ? constant_radiance(material)*material_constant_alpha(material) : float3(1.);
    if (!any(emitted>float3(0.))) return false;
    uint visible=objects[selected.object].metadata.y;
    let start=world;
    let end=origin_offset(selected.object,point.point,offset_face,-axis);
    let segment=finite_ray_segment(start,end);
    if (segment.w<=0.) return false;
    mesh.source=selected;
    mesh.axis=axis; mesh.origin=start; mesh.endpoint=end; mesh.ray_direction=segment.xyz;
    mesh.distance=distance; mesh.maximum=segment.w; mesh.density=pdf; mesh.power=emitted; mesh.visible=visible;
    mesh.constant_source=constant_source;
    return true;
}
void publish_source(EmitterTriangle hit,float3 axis,uint3 records) {
    uint first=0u, count=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(PATH_QUEUE_SAMPLED_SOURCE, count, first);
    uint at=source_record(WaveReadLaneFirst(first)+queue_lane_offset());
    path_pixels[PATH_SAMPLED_SOURCE_INSTANCE(at)]=hit.instance; path_pixels[at+PATH_SAMPLED_SOURCE_OBJECT]=hit.object; path_pixels[at+PATH_SAMPLED_SOURCE_PRIMITIVE]=hit.primitive;
    path_pixels[at+PATH_SAMPLED_SOURCE_BARYCENTRICS]=asuint(hit.barycentrics.x); path_pixels[at+PATH_SAMPLED_SOURCE_BARYCENTRICS_1]=asuint(hit.barycentrics.y);
    write_walk_vector(at+PATH_SAMPLED_SOURCE_AXIS,axis);
    for(uint k=0u;k<3u;++k) path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS+k]=records[k];
}
float3 light_roulette(float3 value, inout uint rng) {
    float threshold=path_settings.adaptive.z*frame.params.z;
    let importance=max(value.x,max(value.y,value.z));
    if (threshold>0. && importance<threshold) {
        return analytic_light_roulette(value,importance,threshold,path_random(rng));
    }
    return value;
}
// Make one decision for the whole mesh proposal because Resolve clamps the
// sum of its visible events. Its likelihood is applied after that clamp.
float mesh_connection_keep(MeshProposal mesh, float3 importance) {
    let threshold=path_settings.adaptive.z*frame.params.z;
    // Keep nonfinite samples on the existing visibility and diagnostic path.
    if (!mesh.constant_source || !all(importance<threshold)) return 1.;
    let strength=max(importance.x,max(importance.y,importance.z));
    if (strength==0.) return 1.;

    // Round up to a probability represented exactly by the sampler's bins.
    // The floor also bounds the surviving samples' amplification.
    let keep=max(1.,ceil(strength/threshold*4096.))*(1./4096.);
    return mesh.roulette<keep ? keep : 0.;
}
uint sampled_field_record(uint slot) {
    return field_record(path_settings.implicit.y!=0u ? path_settings.propagation.y : 0u)+PATH_FIELD_SOURCE_WORDS*slot;
}
// Curves and fibres intersect their tessellated triangles. Procedural hits
// instead retain the accepted world point and derive their face from the splat.
float3 receiver_point(DielectricHit hit,float3 direction,out float3 face) {
    if(hit.field) {
        face=hit.field_hit.normal;
        return field_varying(hit.object,hit.field_hit).world;
    }
    let geometry=PathGeometry(path_words,path_hit_buffers);
#ifdef VORK_NATIVE_CURVES
    if(hit.barycentrics.x == -2.) {
        float2 weights;
        face=hit_face(dielectric_curve<PathGeometry>(geometry,hit,direction,weights));
        return hit.gaussian_point;
    }
#endif
#ifndef VORK_NO_PROCEDURAL_HITS
    if(hit.barycentrics.x<0.) {
        let splat=gaussian_triangle<PathGeometry>(geometry,hit.instance,hit.primitive,hit.object,
            hit.world_to_object,hit.gaussian_point);
        face=hit_face(splat);
        return hit.gaussian_point;
    }
#endif
    let triangle=hit_triangle<PathGeometry>(geometry,hit.instance,hit.primitive,hit.object,hit.world_to_object);
    face=hit_face(triangle);
    return hit_point(triangle,finite_barycentrics(hit.barycentrics));
}
// The field connection record carries either a surface endpoint or an
// interior volume point. A zero face identifies the latter. When both
// families exist, compensate their uniform selection independently of MIS.
#if defined(VORK_PATH_MEDIA) && VORK_PATH_HETEROGENEOUS
PathSourceSample volume_source(float3 world,PathSampler sampler,MediumInstance instance,
    VolumeEmissionProposal proposal,uint count,float family_weight) {
    PathSourceSample result={};
    let object=instance.object;
    let model=object_model(object);
    let u=path_sample_group(sampler,0xc0000001u+2u*sampler.vertex);
    float3 cells;
    let density=proposal.sample(u.x,u.yzw,emission_cell_volume(proposal.grid_cells,(float3x3)model),cells);
    if(density<=0.) return result;
    let local=2.*cells/float3(proposal.grid_cells)-1.;
    result.point=mul(float4(local,1.),model).xyz;
    let delta=result.point-world;
    result.distance=length(delta);
    if(result.distance<=0.) return result;
    result.direction=delta/result.distance;
    let chord=emission_chord(local,mul(float4(result.direction,0.),instance.context.inverse).xyz,result.distance);
    result.pdf=density*result.distance*result.distance*chord/float(count);
    if(result.pdf<=0.) return result;
    result.emitted=path_spectrum(path_medium_coefficients(instance.program,result.point,instance.context).emission,true)*chord*family_weight;
    result.found=true;
    result.object=object;
    return result;
}
#endif
PathSourceSample field_or_volume_source<P:IProgram>(float3 world,float3 error,float3 face,PathSampler sampler) {
    float field_weight=1.;
#if defined(VORK_PATH_MEDIA) && VORK_PATH_HETEROGENEOUS
    if(has_volume_sources()) {
        let count=volume_domain_count();
        let choose=path_sample_group(sampler,0xc0000000u+2u*sampler.vertex);
        let carrier=min(uint(choose.y*float(count)),count-1u);
        let header=emission_header(carrier);
        if(header!=0u && medium_word(header)!=0u) {
            let instance=volume_instance_binding(carrier,true);
            let object=instance.object;
            if(catcher_keeps(object) && (objects[object].metadata.y&REG_RAY_VOLUME)!=0u && !collapsed_endpoint(objects[object].model)) {
                let has_field=path_settings.implicit.w!=0u;
                if(!has_field || choose.x>=.5)
                    return volume_source(world,sampler,instance,volume_emission_proposal(header),count,has_field ? 2. : 1.);
                field_weight=2.;
            }
        }
    }
#endif
    // With no luminous mass in this generation, replay the original field
    // sample exactly. The family coin only applies to an eligible carrier.
    var result=implicit_source<Unspecialized,P>(world,error,face,sampler);
    result.emitted*=field_weight;
    return result;
}
// This fixed stage runs only for scenes with an emitting grid. It proposes
// one source for all receiver lobes, before Surface evaluates their responses.
void sample_field_source<P:IProgram>(uint3 dispatch_id) {
    let slots=path_settings.propagation.z==PATH_MARKER_WALK_EXIT_SOURCES ? PathColumn.CameraBoundarySlots : PathColumn.SurfaceSlots;
    uint slot=path_pixels[column_address(slots,dispatch_id.x)];
    restore_wavelength(slot);
    uint width=path_image_size().x;
    uint2 pixel=slot_pixel(slot);
    path_camera_pixel=pixel;
    set_material_texture_sample_count(path_sample_count());
    let hit=load_hit(slot);
    float3 face;
    let world=receiver_point(hit,load_vector(PathColumn.DirectionX,slot),face);
    if(dot(face,load_vector(PathColumn.DirectionX,slot))>=0.) face=-face;
    let source=field_or_volume_source<P>(world,surface_position_error(hit.object,world),face,work_surface_sampler(slot));
    uint at=sampled_field_record(slot);
    path_pixels[PATH_FIELD_SOURCE_OBJECT(at)]=source.found ? source.object : ~0u;
    if(!source.found) return;
    write_walk_vector(at+PATH_FIELD_SOURCE_DIRECTION,source.direction);
    write_walk_vector(at+PATH_FIELD_SOURCE_POINT,source.point);
    write_walk_vector(at+PATH_FIELD_SOURCE_FACE,source.face);
    write_walk_vector(at+PATH_FIELD_SOURCE_EMISSION,source.emitted);
    path_pixels[at+PATH_FIELD_SOURCE_PDF]=asuint(source.pdf);
}
#ifdef VORK_INLINE_FIRST_GUIDES
static bool prepare_first_guides=false;
#endif
static float camera_guide_visibility=1.;
void capture_guide_visibility(uint slot,HitSurface h,bool camera_hit) {
    // Named taps read invocation-local attribute state. Sample while this
    // receiver owns it, before direct lighting queries another point.
    camera_guide_visibility=1.;
    if(!nominal_controls() && !catcher_pass()) {
        bool need=false;
#ifdef VORK_INLINE_FIRST_GUIDES
        if(camera_hit && guides_enabled() && !first_accepted(slot)) need=true;
#endif
#ifndef VORK_NO_PATH_AOV_PASSES
        if(extra_guides_enabled() && !bounce_guide_recorded_at(extra_guide_pixel_base(slot_pixel_address(slot)))) need=true;
#endif
        if(need) {
            let r=material_record(h.v.object);
            if(material_records[r].tag.x==0u &&
                (material_byte<Unspecialized>(r,MATERIAL_OCCLUSION)&REG_MATERIAL_TAP_INDEX_MASK)!=0u)
                camera_guide_visibility=first_hit_visibility<Unspecialized>(h);
        }
    }
}
void publish_first_outputs(uint slot,ScatterPoint h,Closure c,float3 direction,float lobe_sample,bool camera_hit) {
#ifdef VORK_INLINE_FIRST_GUIDES
    if (packed_direct_guides()) {
        if (camera_hit) {
            let flags_at = column_address(PathColumn.FilmFlags, slot);
            let film = path_pixels[flags_at];
            if ((film & film_first_accepted) == 0u) {
                path_pixels[flags_at] = film | film_first_accepted;
                write_world_surface(slot,h.object,h.world,h.face,c,-direction,h.uv,h.surface_weight);
                prepare_first_guides = true;
            }
        }
        return;
    }
#endif
    if (camera_hit && !catcher_pass() && first_outputs_requested() && !first_accepted(slot)) {
        if ((path_pixels[column_address(PathColumn.FilmFlags,slot)] & film_scattered_camera) == 0u)
            write_world_surface(slot,h.object,h.world,h.face,c,-direction,h.uv,h.surface_weight);
        mark_first_accepted(slot);
#ifdef VORK_INLINE_FIRST_GUIDES
        if(vork_path_wavelength<=0. && (material_records[material_record(h.object)].tag.x==0u || path_settings.environment.z==0u)) {
            let film=path_pixels[column_address(PathColumn.FilmFlags,slot)];
            path_pixels[column_address(PathColumn.FilmFlags,slot)]=film|film_inline_first_outputs;
            if((film&film_scattered_camera)==0u) prepare_first_guides=true;
            if(has_catcher_film() || ((film&film_scattered_camera)==0u && crypto_sample_base()!=0u))
                append_boundary(PATH_QUEUE_FIRST_OUTPUT,PathColumn.OutputSlots,slot);
        } else {
            store_vector(PathColumn.OutputDirX,slot,direction);
            path_pixels[column_address(PathColumn.OutputLobe,slot)]=asuint(lobe_sample);
            append_boundary(PATH_QUEUE_FIRST_OUTPUT,PathColumn.OutputSlots,slot);
        }
#else
        store_vector(PathColumn.OutputDirX,slot,direction);
        path_pixels[column_address(PathColumn.OutputLobe,slot)]=asuint(lobe_sample);
        append_boundary(PATH_QUEUE_FIRST_OUTPUT,PathColumn.OutputSlots,slot);
#endif
    }
}
void publish_first_outputs(uint slot,HitSurface h,float3 direction,float lobe_sample,bool camera_hit) {
#ifdef VORK_INLINE_FIRST_GUIDES
    if (packed_direct_guides()) {
        if (camera_hit) {
            let flags_at = column_address(PathColumn.FilmFlags, slot);
            let film = path_pixels[flags_at];
            if ((film & film_first_accepted) == 0u) {
                path_pixels[flags_at] = film | film_first_accepted;
                write_world_surface(slot,h,-direction);
                prepare_first_guides = true;
            }
        }
        return;
    }
#endif
    if (camera_hit && !catcher_pass() && first_outputs_requested() && !first_accepted(slot)) {
        if ((path_pixels[column_address(PathColumn.FilmFlags,slot)] & film_scattered_camera) == 0u)
            write_world_surface(slot,h,-direction);
        mark_first_accepted(slot);
#ifdef VORK_INLINE_FIRST_GUIDES
        if(vork_path_wavelength<=0. && (material_records[material_record(h.v.object)].tag.x==0u || path_settings.environment.z==0u || path_settings.material_aovs.y!=0u)) {
            // Built-ins and AOV-free authored hits write no program AOVs.
            // Spectral hits fall through to FIRST_OUTPUTS_STAGE so guides stay RGB
            // without retaining a second 64-float Closure live across Surface scatter.
            let film=path_pixels[column_address(PathColumn.FilmFlags,slot)];
            path_pixels[column_address(PathColumn.FilmFlags,slot)]=film|film_inline_first_outputs;
            if((film&film_scattered_camera)==0u) prepare_first_guides=true;
            if(has_catcher_film() || ((film&film_scattered_camera)==0u && crypto_sample_base()!=0u))
                append_boundary(PATH_QUEUE_FIRST_OUTPUT,PathColumn.OutputSlots,slot);
        } else {
            store_vector(PathColumn.OutputDirX,slot,direction);
            path_pixels[column_address(PathColumn.OutputLobe,slot)]=asuint(lobe_sample);
            append_boundary(PATH_QUEUE_FIRST_OUTPUT,PathColumn.OutputSlots,slot);
        }
#else
        store_vector(PathColumn.OutputDirX,slot,direction);
        path_pixels[column_address(PathColumn.OutputLobe,slot)]=asuint(lobe_sample);
        append_boundary(PATH_QUEUE_FIRST_OUTPUT,PathColumn.OutputSlots,slot);
#endif
    }
}
void finish_direct_guides(uint slot,HitSurface h,float3 albedo) {
#ifdef VORK_INLINE_FIRST_GUIDES
    if(!prepare_first_guides) return;
    prepare_first_guides=false;
    let flags=objects[h.v.object].metadata.y;
    let holdout=(flags&REG_OBJECT_HOLDOUT)!=0u;
    if(!nominal_controls() && guides_enabled() && !holdout) {
        let film=path_pixels[column_address(PathColumn.FilmFlags,slot)];
        let catcher=(flags&REG_OBJECT_CATCHER)!=0u && (!has_media() || (film&film_receiver_segment)!=0u);
        let color_view=base_color_lighting() || (frame.integrator.w&REG_INTEGRATOR_STUDIO_CLAY)!=0u;
        var guide_albedo=float4(0.);
        var guide_normal=float4(0.);
        if(!catcher) {
            let t=camera_medium_transmittance(slot);
            guide_albedo=float4(clamp(albedo*h.s.weight,float3(0.),float3(1.))*t,1.);
            guide_normal=float4((color_view ? h.s.normal : h.s.closure.geometry_normal)*dot(t,float3(1./3.)),0.);
        }
        add_sample_guides(slot,guide_albedo,guide_normal.xyz);
    }
#endif
}
VORK_SURFACE_OUTLINE
void finish_first_guides(uint slot,HitSurface h,float3 direction,
    float3 precomputed_albedo=float3(-1.),bool has_metal_compensation=false,float3 precomputed_metal=float3(0.),
    float3 precomputed_diffuse=float3(-1.)) {
#ifdef VORK_INLINE_FIRST_GUIDES
    if(!prepare_first_guides) return;
    prepare_first_guides=false;
    let flags=objects[h.v.object].metadata.y;
    let holdout=(flags&REG_OBJECT_HOLDOUT)!=0u;
    let film=path_pixels[column_address(PathColumn.FilmFlags,slot)];
    let catcher=(flags&REG_OBJECT_CATCHER)!=0u && (!has_media() || (film&film_receiver_segment)!=0u);
    write_surface_guides(slot,h,direction,h.s.weight,true,camera_guide_visibility,holdout,catcher,
        precomputed_albedo,has_metal_compensation,precomputed_metal,precomputed_diffuse);
#endif
}
PathSampler surface_sampler(uint2 pixel,uint index_in_exposure,uint vertex) {
    let seed = exposure_seed();
    var sampler = path_sampler(pixel,index_in_exposure,uint(frame.temporal.y),seed);
    sampler.vertex = vertex;
    return sampler;
}
PathSampler work_surface_sampler(uint slot) {
    uint2 pixel;
    var sampler=slot_sampler(slot,pixel);
    sampler.vertex=slot_vertex(slot);
    return sampler;
}
float slab_exit(DielectricHit hit,float4 pose,float3 world,float3 direction) {
    if(hit.barycentrics.x<0.) {
        return point_sphere_exit(pose,mul(hit.world_to_object,float4(world,1.)),
            mul((float3x3)hit.world_to_object,direction),REG_FP32_MAX);
    }
    return subsurface_exit(path_scene,hit.object,world,direction);
}
bool slab_material(uint object) {
    return decode_slab_material(material_records[material_record(object)].extra.w);
}
// Thickness and random walks are mutually exclusive. Store the two geometric
// distances in the existing subsurface arena until Surface consumes them.
void measure_slab(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.SurfaceSlots,dispatch_id.x)];
    let object=path_pixels[column_address(PathColumn.HitObject,slot)];
    let at=walk_record(slot);
    if(!slab_material(object)) {
        // Surface consumes a negative thickness as a miss and clears its deferred exit.
        path_pixels[slab_thickness(at)]=asuint(-1.);
        return;
    }
    let hit=load_hit(slot);
    var pose=float4(0.);
    if(hit.field) {path_pixels[slab_thickness(at)]=asuint(-1.);return;}
    if(hit.barycentrics.x<0.) {
        let geometry=PathGeometry(path_words,path_hit_buffers);
        let record=instance_hit_record(geometry,hit.instance);
        if(hit_geometry_kind(geometry,record)!=REG_HIT_KIND_SPHERE) {
            path_pixels[slab_thickness(at)]=asuint(-1.);return;
        }
        pose=point_pose(geometry,record,hit.primitive);
    }
    let direction=load_vector(PathColumn.DirectionX,slot);
    float3 face;
    let world=receiver_point(hit,direction,face);
    let inward=dot(face,direction)<0. ? -face : face;
    let thickness=slab_exit(hit,pose,world,inward);
    float chord=-1.;
    float3 light_axis=float3(0.);
    if (thickness>=0. && path_light_nodes[0].links.w>0u) {
        let u=path_light(work_surface_sampler(slot));
        float probability;
        let light=receiver_lamp(slot,u.zw,world,float3(0.),false,objects[hit.object].metadata.x,probability);
        // Preserve the proposal that owns this chord, including a front-side miss.
        path_pixels[at+slab_light]=light;
        path_pixels[at+slab_probability]=asuint(probability);
        let visible=lights[light].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
        if (probability>0. && (visible&REG_RAY_DIFFUSE)!=0u) {
            float distance;
            let lamp=light_values<Unspecialized>(light);
            float3 axis;
#ifndef VORK_NO_AREA_SPREAD
            if(lamp.position.w==3. && lamp.emitter_v.w!=0.) {
                let source=emitter_sample_li<Unspecialized>(lamp,light,world,u.xy);
                axis=source.direction;
                distance=source.distance;
            } else
#endif
            { axis=emitter_direction(lamp,world,u.xy,distance); }
            if (dot(inward,axis)>0.) {
                let exit_distance=slab_exit(hit,pose,world,axis);
                if (exit_distance>=0. && exit_distance<distance) {
                    chord=exit_distance;
                    light_axis=axis;
                    write_walk_vector(walk_record(slot)+slab_exit_point,origin_offset(hit.object,world+axis*chord,axis,axis));
                }
            }
        }
    }
    path_pixels[slab_thickness(at)]=asuint(thickness);
    path_pixels[at+slab_chord]=asuint(chord);
    write_walk_vector(at+slab_light_axis,light_axis);
}
void measure_surface_optics(uint3 dispatch_id) {
    if(!arrival_sensor()) return;
    let slots=path_settings.propagation.z==PATH_MARKER_WALK_EXIT_OPTICS ? PathColumn.CameraBoundarySlots : PathColumn.SurfaceSlots;
    uint slot=path_pixels[column_address(slots,dispatch_id.x)];
    bool exit_surface=path_settings.propagation.z==PATH_MARKER_WALK_EXIT_OPTICS;
    if(!exit_surface) {
        path_pixels[camera_word(slot,CameraPlane.EmissionBounce)]=0u;
        if(tracks_optics() && path_pixels[column_address(PathColumn.Interface,slot)]!=0u) return;
    }
    let hit=load_hit(slot);
    float3 face;
    let world=receiver_point(hit,load_vector(PathColumn.DirectionX,slot),face);
    if(exit_surface) store_camera_vector(slot,CameraPlane.PhysicalOrigin,world);
    else advance_optics(slot,world,1.);
}
// Keep slab transport off the ordinary Surface register path.
[noinline]
float3 apply_measured_slab(uint slot, bool exit_surface, Closure c, float3 original_subsurface_color, float original_ior, float3 geometric, float3 view, out bool measured_lamp) {
    let at=walk_record(slot);
    let thickness=asfloat(path_pixels[slab_thickness(at)]);
    var exit_distance=-1.;
    measured_lamp=!exit_surface && thickness>=0. && thickness_active(c);
    if (measured_lamp) {
        var original=c;
        original.subsurface_color=original_subsurface_color;
        c.subsurface_color=subsurface_slab(c,thickness).reflection;
        exit_distance=asfloat(path_pixels[at+slab_chord]);
        if (exit_distance>=0.) {
            let axis=walk_vector(at+slab_light_axis);
            let coat=c.coat_weight>0. ? c.coat_weight*coat_directional_albedo<Unspecialized>(c,view) : 0.;
            let layer=layers<Unspecialized,false>(c,view,coat);
            let response=subsurface_transmission(original,geometric,view,axis,thickness,original_ior)
                *(-dot(geometric,axis)/REG_PI)*layer.throughput*layer.crossing;
            write_walk_vector(at+slab_response,response);
        }
    }
    path_pixels[at+slab_exit_distance]=asuint(exit_distance);
    return c.subsurface_color;
}
VORK_SURFACE_OUTLINE
float emitter_hit_mis(uint slot,DielectricHit hit,float3 world,float3 face) {
    // A negative PDF marks a fibre continuation. Hair proposes triangles
    // and the environment, so a field hit has no competing light proposal.
    let signed_pdf=asfloat(path_pixels[column_address(PathColumn.PreviousPdf,slot)]);
    let pdf=hit.field ? max(signed_pdf,0.) : abs(signed_pdf);
    return pdf>0. ? mis_power(pdf,has_authored_flight ? 1./(4.*REG_PI) : mesh_pdf<Unspecialized>(hit,load_vector(PathColumn.LastWorldX,slot),world,face,true)) : 1.;
}

// Opaque, single-lobe endpoints only emit. They need neither material sorting
// nor a BSDF sample, and use the same hit and emission definitions as Surface.
void shade_opaque_endpoint<P:IProgram>(uint3 dispatch_id) {
    if(REG_SURFACE_CENSUS_ENABLED!=0u) add_counter64(shader_errors,REG_SURFACE_ENDPOINT_WORD,1u);
    let slot=path_pixels[column_address(PathColumn.CameraBoundarySlots,dispatch_id.x)];
    path_camera_pixel=slot_pixel(slot);
    set_material_texture_sample_count(path_sample_count());
    let hit=load_hit(slot);
    let direction=load_vector(PathColumn.DirectionX,slot);
    let h=path_hit<Unspecialized,P>(hit,direction,0.);
    if (nominal_controls()) {
        write_path_controls(slot,hit,h.v.world,h.s.closure.geometry_normal);
        enqueue(PathQueue.Finish,PathColumn.FinishSlots,slot);
        return;
    }
    if(material_covers_side<Unspecialized>(h.v,h.entering) && !h.s.discarded) {
        let c=h.s.closure;
        let emitted=surface_emission(c,layers<Unspecialized,false>(c,h.s.view))*h.s.weight;
        let mis=emitter_hit_mis(slot,hit,h.v.world,h.face);
        let limit=emitter_hit_limit(path_progress(slot) & 255u,contribution_limits(slot));
        uint dropped=0u;
        let value=load_vector(PathColumn.ThroughputR,slot)*emitted*mis;
        let contrib = clamp_sample(value,limit,dropped);
        store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+contrib);
        add_light_group_radiance(slot, light_group_for_object(hit.object), contrib);
        add_direct_or_hit_layer(slot, LAYER_BUCKET_EMISSION, contrib);
        record_light_drops(slot,dropped);
    }
    let camera_hit = camera_segment(slot);
    if (extra_guides_enabled()) {
        uint ebase = extra_guide_pixel_base(slot_pixel_address(slot));
        record_spec_hit_distance_at(ebase, hit.t);
        if (camera_hit) record_primary_roughness_at(ebase, h);
        record_bounce_guide_values_at(ebase, float3(0.), h.s.closure.geometry_normal);
    }
    if (position_only()) {
        if (camera_hit) write_world_surface(slot,h,-direction);
        enqueue(PathQueue.Finish,PathColumn.FinishSlots,slot);
        return;
    }
    publish_first_outputs(slot,h,direction,0.,camera_hit);
    finish_direct_guides(slot,h,float3(0.));
    enqueue(PathQueue.Finish,PathColumn.FinishSlots,slot);
}

uint group_surface_events(uint slot,uint first_term,inout float3 diffuse_value,float3 other_value,
                          uint other_event,out uint extra) {
    uint events=uint(any(diffuse_value!=0.)) | (uint(any(other_value!=0.))<<other_event);
    extra=0u;
    if((path_settings.sampling.z&PATH_SHARED_EVENTS)!=0u && events>1u && (events&1u)!=0u) {
        let total=diffuse_value+other_value;
        if((path_settings.sampling.z&PATH_SHADE_BLOCKERS)!=0u) {
            uint term=first_term+other_event;
            save_term(result_id(slot,term),other_value/select(total!=0.,total,float3(1.)));
            extra=term<<connection_secondary_shift;
        }
        diffuse_value=total;
        events=1u;
    }
    return events;
}

// Comparable family contributions are stratified. Only collapse the draws when
// one guide accounts for almost all of the predicted incident illumination.
[noinline]
uint surface_family_draw(uint enabled,SurfaceLightTreeGuide guide,FamilyLobes lobes,inout uint rng,out float probability) {
    probability=1.;
    if(countbits(enabled)<2u || (enabled&8u)!=0u) return enabled;
    float3 scores=0.;
    if(first_surface_family==0u && (enabled&1u)!=0u) {
        let root=path_light_nodes[0];
        let leaf=path_light_nodes[root.source.w];
        if(leaf.lower_power.w<=0.) return enabled;
        let scale=lamp_power(leaf.source.y)/leaf.lower_power.w;
        let bounds=guide.bounds(root);
        // When the receiver is inside a large cluster its near-distance
        // bound can be arbitrarily loose. Retain the independent draws.
        if(bounds.x>4.*bounds.y) return enabled;
        scores.x=scale*.5*(bounds.x+bounds.y)*lobes.analytic_response(root,guide.world);
    }
    if((enabled&2u)!=0u) scores.y=REG_PI*max(0.,dot(frame.environment_mean.rgb,REG_LUMINANCE));
    if((enabled&4u)!=0u) scores.z=mesh_family_score(PathGeometry(path_words,path_hit_buffers),mesh_emitters(),path_emitter_weights,guide.world,guide.receiver,lobes);
    let total=dot(scores,float3(1.));
    if(!isfinite(total) || total<=0. || max(scores.x,max(scores.y,scores.z))<.95*total) return enabled;
    // Bound the likelihood correction even for an inaccurate geometric guide.
    let uniform=.25/float(countbits(enabled));
    var roll=path_random(rng);
    for(uint family=0u;family<3u;family++) {
        let bit=1u<<family;
        if((enabled&bit)==0u) continue;
        enabled^=bit;
        probability=uniform+.75*(scores[family]/total);
        if(roll<probability || enabled==0u) return bit;
        roll-=probability;
    }
    return 0u;
}

// Evaluate each eligible event with a constant mask before publishing its direction.
VORK_SURFACE_OUTLINE
uint surface_environment(uint slot, ScatterPoint h, float3 error, Closure c, float3 view,
                         float3 geometric, TransportPreparation prepared, PathSampler sampler,
                         uint groups, uint continuation, uint event_count
#ifdef VORK_THIN_ROUGH_SURFACE
                         , bool is_rough_thin, uint prev_depth, float p_chain,
                         bool thin_sheet_receiver, float family_probability,
                         inout uint ts_req
#endif
                         ) {
    let visible=frame.environment_links.x;
    if (!light_receives(visible,frame.environment_links.y,groups)) return 0u;
    float density;
    let axis=environment_direction(path_environment(sampler),density);
    if (density<=0.) return 0u;
#ifdef VORK_THIN_ROUGH_SURFACE
    if (thin_sheet_receiver) {
        let ts_at = thin_sheet_record(slot);
        write_walk_vector(ts_at + 43u, axis);
        path_pixels[ts_at + 46u] = asuint(density);
        path_pixels[ts_at + 47u] = asuint(1. / family_probability);
        ts_req |= TS_REQ_P_ENV;
    }
#endif
    uint terms=0u;
    float3 diffuse_value=0.,other_value=0.;
    uint other_event=1u;
    bool sampled=false;
    float3 radiance=float3(0.);
    [ForceUnroll] for (uint k=0u;k<REG_PATH_EVENT_TERMS;++k) {
        uint event=k==0u ? REG_RAY_DIFFUSE : (k==1u ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION);
        if (k>=event_count || (visible&event)==0u ||
            !path_event_hemisphere(c,event,axis,geometric,prepared.smooth_normal)) continue;
        float competing=0.;
        let response=transport_eval_and_pdf_mask(c,view,axis,event,prepared,(continuation&event)!=0u,competing);
        if (!any(response!=float3(0.))) continue;
        if (!sampled) {
            radiance=path_environment(axis,event,groups);
            sampled=true;
        }
        let mis = mis_power(density,competing);
#ifdef VORK_THIN_ROUGH_SURFACE
        if (event == REG_RAY_TRANSMISSION && is_rough_thin && prev_depth > 0u && p_chain > 0.) {
            let ts_at = thin_sheet_record(slot);
            write_walk_vector(ts_at + 46u, axis);
            path_pixels[ts_at + 49u] = asuint(competing);
            path_pixels[ts_at + 50u] = asuint(mis);
            ts_req |= TS_REQ_Q_ENV_NEE;
        }
#endif
        let value=radiance*response*mis/density;
        if(k==0u) diffuse_value=value;
        else { other_value=value; other_event=k; }
    }
    uint extra;
    uint events=group_surface_events(slot,REG_PATH_ENVIRONMENT_BASE,diffuse_value,other_value,other_event,extra);
    while(events!=0u) {
        uint k=uint(firstbitlow(events));
        events&=events-1u;
        uint event=(k==0u ? REG_RAY_DIFFUSE : (k==1u ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION))|extra;
        terms|=proposal(slot,REG_PATH_ENVIRONMENT_BASE+k,h,error,axis,REG_FP32_MAX,event,~0u,k==0u ? diffuse_value : other_value,true);
    }
    return terms;
}

// Each catcher pixel has one exposure in flight. The published ratio is
// reconstructed from its accumulated sums at the end of every exposure.
uint foreground_word(uint2 pixel,uint channel) {
    let size=path_image_size();
    return (path_settings.matte.x+channel)*size.x*size.y+pixel.y*size.x+pixel.x;
}
float3 catcher_foreground(uint2 pixel) {
    return asfloat(uint3(film_pixels[foreground_word(pixel,0u)],film_pixels[foreground_word(pixel,1u)],film_pixels[foreground_word(pixel,2u)]));
}
void store_catcher_foreground(uint2 pixel,float3 value) {
    for(uint c=0u;c<3u;++c) film_pixels[foreground_word(pixel,c)]=asuint(value[c]);
}

bool rejected_cutout(Closure c,PathSampler sampler) {
    return c.geometry_opacity<1. && path_opacity(sampler)>=c.geometry_opacity;
}
VORK_SURFACE_OUTLINE
BsdfSample sample_surface_event(Closure c,float3 view,float3 random,float3 normal,float3 geometric,out TransportPreparation prepared) {
    let face=dot(normal,view)>0. ? normal : geometric;
    prepared=transport_prepare<Unspecialized>(c,view,true,normal,face);
    return transport_sample(c,view,random,prepared);
}
VORK_SURFACE_OUTLINE
BsdfSample sample_surface_event(Closure c,float3 view,float3 random,float3 normal,float3 geometric,out TransportPreparation prepared,out bool continuous) {
    let face=dot(normal,view)>0. ? normal : geometric;
    prepared=transport_prepare<Unspecialized>(c,view,true,normal,face);
    continuous=false;
    return transport_sample(c,view,random,prepared);
}
bool survive_surface_scatter(uint slot,uint bounce,float3 normal,float3 direction,PathSampler sampler,inout float3 weight) {
    // The outgoing weight is the incoming weight of the next vertex. Decide
    // before launching its ray. Null events bypass this function.
    bool early=early_surface_gate();
    if(bounce+uint(early)<REG_PATH_ROULETTE_START) return true;
    let segment=outgoing_segment(slot,normal,direction,0.);
    let ior=segment.medium().ior;
    let camera_ior=tracks_optics() ? asfloat(path_pixels[column_address(PathColumn.CameraIor,slot)]) : 1.;
    // The surface bounce budget bounds lossless chains. Give dimmer returns
    // square-root survival and allow unit-weight transmission to continue.
    let energy=path_survival_weight(deferred_spectrum() ? max(weight,prefix_weight(slot)) : weight,ior/camera_ior);
    let keep=clamp(sqrt(max(0.,energy)),REG_PATH_ROULETTE_MIN,1.);
    if(early) sampler.vertex=bounce;
    if(path_roulette(sampler)>keep) return false;
    if(early) {
        let word=survival_word(slot);
        path_pixels[word]=asuint(asfloat(path_pixels[word])/keep);
    }
    weight/=keep;
    if(deferred_spectrum()) scale_prefix(slot,1./keep);
    return true;
}
// Every transparent continuation keeps its incident direction, so it starts
// on the incident ray (pass_through_origin). `strand` crossings leave beyond
// the strand.
RayDesc transparent_ray(ScatterPoint h,float3 direction,float distance,float maximum,bool strand,float3 extra_error=float3(0.)) {
    let world=h.world;
    let error=surface_position_error(h.object,world)+extra_error;
    RayDesc ray;
    ray.Origin=pass_through_origin(h,world,error,direction,strand);
    ray.Direction=direction;
    ray.TMin=0.;
    ray.TMax=max(0.,maximum-distance-dot(ray.Origin-world,direction));
    return ray;
}
RayDesc transparent_ray(HitSurface h,float3 direction,float distance,float maximum,bool strand,float3 extra_error=float3(0.)) {
    let world=h.v.world;
    let error=surface_position_error(h.v.object,world)+extra_error;
    RayDesc ray;
    ray.Origin=pass_through_origin(h,world,error,direction,strand);
    ray.Direction=direction;
    ray.TMin=0.;
    ray.TMax=max(0.,maximum-distance-dot(ray.Origin-world,direction));
    return ray;
}
// Evaluate the sampled surface once and decide whether it supplies camera outputs.
bool accepts_sampled_endpoint(Closure c,float incident_ior,uint incident_owner,uint material,float3 view,float3 random,float3 normal,float3 geometric,
    float3 throughput,out BsdfSample sample,out TransportPreparation prepared,out float3 next,out bool continuous) {
#ifdef VORK_BASE_SURFACE
    c.coat_weight=0.; c.fuzz_weight=0.; c.thin_film_weight=0.;
    c.transmission_weight=0.; c.subsurface_weight=0.;
#elif defined(VORK_NO_FILM) && !defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
    // Share one sampler for plain dielectric and metallic hits, including
    // authored materials. Keep the rest of Surface and its callable bank shared.
    if (c.coat_weight==0. && c.fuzz_weight==0. && c.thin_film_weight==0.
            && c.transmission_weight==0. && c.subsurface_weight==0.) {
        c.coat_weight=0.; c.fuzz_weight=0.; c.thin_film_weight=0.;
        c.transmission_weight=0.; c.subsurface_weight=0.;
        sample=sample_surface_event(c,view,random,normal,geometric,prepared,continuous);
    } else
#endif
    sample=sample_surface_event(c,view,random,normal,geometric,prepared,continuous);
    next=throughput*sample.weight;
    return !transport_null_event(c,incident_ior,sample,material,incident_owner);
}
// Evaluate the sampled event under the spectral closure, keeping the PDF
// and discrete selection probabilities of the RGB proposal that generated it.
VORK_SURFACE_OUTLINE
float spectral_surface_weight(uint slot,Closure c,float3 view,float3 normal,float3 face,
    BsdfSample sample) {
    if(sample.event==0u) return 0.;
    let monochrome=sampled_reflectance(c,camera_vector(slot,spectral_planes()));
    // Evaluate generated colours (including film interference) at the same
    // wavelength as the authored reflectances, under the original proposal.
    let previous=vork_path_wavelength;
    if(c.thin_film_weight>0.) vork_path_wavelength=prefix_wavelength(slot)*path_wavelength_scale;
    let prepared=transport_prepare<Unspecialized>(monochrome,view,true,normal,face);
    var response=float3(0.);
    if(sample.mass>0.) response=transport_delta_weight(monochrome,view,sample,prepared);
    else if(sample.pdf>0.)
        response=transport_eval_mask(monochrome,view,sample.direction,sample.event,prepared)/sample.pdf;
    vork_path_wavelength=previous;
    return response.x;
}
bool live_null_throughput(float3 throughput) {
    return all(isfinite(throughput)) && any(throughput>float3(0.));
}
struct GuideClosureOriginals {
    float roughness;
    float ior;
#ifndef VORK_UNIT_IOR
    float optical_ior;
#endif
    float3 subsurface_color;
#ifndef VORK_NO_FILM
    float film_ior;
    float film_thickness;
#endif
};
GuideClosureOriginals capture_guide_closure_originals(Closure c) {
    GuideClosureOriginals orig;
    orig.roughness=c.specular_roughness;
    orig.ior=c.specular_ior;
#ifndef VORK_UNIT_IOR
    orig.optical_ior=c.optical_ior;
#endif
    orig.subsurface_color=c.subsurface_color;
#ifndef VORK_NO_FILM
    orig.film_ior=c.thin_film_ior;
    orig.film_thickness=c.thin_film_thickness;
#endif
    return orig;
}
Closure restore_guide_closure(Closure c, GuideClosureOriginals orig) {
    c.specular_roughness=orig.roughness;
    c.specular_ior=orig.ior;
#ifndef VORK_UNIT_IOR
    c.optical_ior=orig.optical_ior;
#endif
    c.subsurface_color=orig.subsurface_color;
#ifndef VORK_NO_FILM
    c.thin_film_ior=orig.film_ior;
    c.thin_film_thickness=orig.film_thickness;
#endif
    return c;
}
// Shared pure random-walk exit closure and entry probability used by both
// SURFACE_STAGE (scatter_surface) and PHOTON_GATHER_STAGE (shade_photon_gather)
// so walk-exit and entry-Russian-roulette decisions stay identical across stages.
Closure walk_exit_closure(float3 exit_normal) {
    var c = Closure();
    c.base_color = float3(1.);
    c.base_weight = 1.;
    c.specular_weight = 0.;
    c.specular_ior = 1.;
    c.specular_color = float3(1.);
    c.specular_roughness = .5;
    c.geometry_opacity = 1.;
    c.coat_ior = 1.5;
    c.geometry_normal = exit_normal;
    c.geometry_coat_normal = exit_normal;
    c.subsurface_weight = 0.;
    c.transmission_weight = 0.;
    c.fuzz_weight = 0.;
    c.coat_weight = 0.;
    return c;
}
bool random_walk_eligible(bool entering, bool solid_boundary, Closure c) {
    return (asuint(path_settings.adaptive.w) & PATH_RANDOM_WALK) != 0u
        && (entering || !solid_boundary)
        && c.base_weight > 0.
        && thickness_active(c);
}
float random_walk_entry_probability(Closure c, float3 view, out float amount) {
    amount = c.base_weight * c.subsurface_weight * (1. - c.base_metalness) * (1. - c.transmission_weight);
    let reflection = lerp(fresnel(max(dot(c.geometry_normal, view), 0.), dielectric_ior(c))
        * max(dot(c.specular_color, REG_LUMINANCE), 0.), c.specular_weight, c.base_metalness);
    let coat = c.coat_weight * fresnel(max(dot(c.geometry_coat_normal, view), 0.), c.coat_ior);
    let local = c.base_weight * dot(c.base_color, REG_LUMINANCE) * (1. - c.subsurface_weight) * (1. - c.base_metalness) * (1. - c.transmission_weight)
        + reflection + coat + c.fuzz_weight + c.transmission_weight;
    return amount / (amount + local);
}
// Keep camera outputs (including motion reconstruction) in one epilogue.
// A stopped camera ray still owns its hit until that epilogue queues Finish.
struct CameraEndpoint {
    bool stopped;
    float3 world;
    float3 normal;
};
// Boundary preparation can prove a match without evaluating the shading
// normal. On refusal, let the surface stage resolve it at the unadvanced hit.
bool admit_null_surface(uint slot,uint object,bool solid,bool live,uint boundary_index) {
    if(live && take_path_crossing(slot,solid,object)) return true;
    if(nominal_controls()) {
        if(boundary_index!=0u) {
            BoundaryDecision(PreparedBoundary.Refused,false).store(interface_at(boundary_index));
            path_pixels[column_address(PathColumn.Interface,slot)]=boundary_index;
            publish_surface(slot,object);
        }
        return false;
    }
    route_after_surface(slot,false,false);
    return false;
}
void continue_null_surface(uint slot, ScatterPoint h, float3 direction, bool live, float3 shading_normal, inout CameraEndpoint endpoint) {
    clear_fibre_pdf(slot);
    if(!admit_null_surface(slot,h.object,!h.thin_walled,live,0u)) {
        if(nominal_controls()) endpoint=CameraEndpoint(true,h.world,shading_normal);
        return;
    }
    let hit_t=asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
    let ray=transparent_ray(h,direction,hit_t,asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]),true);
    store_vector(PathColumn.OriginX,slot,ray.Origin);
    path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(ray.TMax);
    let at=column_address(PathColumn.RayEvent,slot);
    path_pixels[at]=REG_RAY_TRANSMISSION | (last_scatter_event(path_pixels[at])<<ray_event_shift);
    route_after_surface(slot,true,true);
}

VORK_SURFACE_OUTLINE
void scatter_surface(uint slot, ScatterPoint h,
        float3 view, bool entering, float lobe_sample, Closure c, GuideClosureOriginals orig,
        PathSampler sampler, uint bounce, uint flags, uint published,
        float incident_ior, uint incident_owner, float transmitted_ior, bool solid_boundary, float connection_limit,
        float3 throughput, bool camera_receiver, float3 prefix, float weight, bool lit_hook, inout CameraEndpoint endpoint) {
    let object=h.object;
    let geometric=h.face;
    let index_in_exposure=sampler.index;
    bool resumed_lit=path_settings.propagation.z==PATH_MARKER_RESUME_LIT;
    bool exit_surface=path_settings.propagation.z==PATH_MARKER_WALK_EXIT;
    let world=h.world;
    let groups=objects[object].metadata.x;
    uint rng=path_pixels[column_address(PathColumn.Rng,slot)];
    let initial_rng=rng;
#ifdef VORK_BASE_SURFACE
    c.coat_weight=0.; c.coat_color=float3(0.); c.coat_roughness=0.; c.coat_roughness_anisotropy=0.; c.coat_ior=1.; c.coat_darkening=0.;
    c.geometry_coat_normal=float3(0.); c.geometry_coat_tangent=float3(0.);
    c.fuzz_weight=0.; c.fuzz_color=float3(0.); c.fuzz_roughness=0.;
    c.transmission_weight=0.; c.transmission_color=float3(0.); c.transmission_depth=0.;
    c.subsurface_weight=0.; c.subsurface_color=float3(0.);
    c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.;
    c.geometry_thin_walled=false;
#endif
    bool entering_walk=false;
    if (exit_surface) {
        let exit_normal=c.geometry_normal;
        c=walk_exit_closure(exit_normal);
        h.thin_walled=false;
        view=geometric;
    }
#ifndef VORK_BASE_SURFACE
    else
        if (!lit_hook && random_walk_eligible(entering, solid_boundary, c)) {
            float amount;
            let probability=random_walk_entry_probability(c, view, amount);
            if (probability==1. || path_subsurface_entry(sampler)<probability) {
                path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
                let tl=transport_layers<Unspecialized>(c,view,-1.);
                let tl_scale=c.coat_weight>0. ? tl.coat_energy*tl.darkening*coat_absorption(c.coat_color,c.coat_weight,tl.coat_path+coat_mean_path(c.coat_ior)) : float3(1.);
                let reflected=c.specular_color*dielectric_albedo(max(dot(c.geometry_normal,view),0.),c.specular_roughness,dielectric_ior(c));
                let entry_weight=amount*tl_scale*tl.throughput*(float3(1.)-reflected)/probability;
                store_vector(PathColumn.TermR,slot,float3(0.));
                if(deferred_spectrum()) {
                    let entry=sampled_reflectance(c,camera_vector(slot,spectral_planes()));
                    let cl=transport_layers<Unspecialized>(entry,view,-1.);
                    let cl_scale=entry.coat_weight>0. ? cl.coat_energy*cl.darkening*coat_absorption(entry.coat_color,entry.coat_weight,cl.coat_path+coat_mean_path(entry.coat_ior)) : float3(1.);
                    let albedo=dielectric_albedo(max(dot(entry.geometry_normal,view),0.),entry.specular_roughness,dielectric_ior(entry));
                    scale_prefix(slot,weight*amount*cl_scale*cl.throughput*(1.-entry.specular_color*albedo)/probability);
                }
                store_vector(PathColumn.ThroughputR,slot,throughput*entry_weight);
                entering_walk=true;
            } else {
                if(deferred_spectrum()) scale_prefix(slot,1./(1.-probability));
                throughput/=1.-probability;
                c.subsurface_color=float3(0.);
            }
        }
#endif
    bool measured_lamp=false;
#ifndef VORK_BASE_SURFACE
    if (!entering_walk && !lit_hook && (frame.integrator.w&REG_INTEGRATOR_SUBSURFACE_THICKNESS)!=0u) {
#ifdef VORK_UNIT_IOR
        let orig_ior=orig.ior;
#else
        let orig_ior=orig.optical_ior>0. ? orig.optical_ior : modulated_ior(orig.ior,optical_ior_weight(c));
#endif
        c.subsurface_color=apply_measured_slab(slot,exit_surface,c,orig.subsurface_color,orig_ior,geometric,view,measured_lamp);
    }
#endif
    BsdfSample sample={};
    bool null_event=false;
    uint mask=0u;
    bool replay_lamps=false;
#ifdef VORK_THIN_ROUGH_SURFACE
    bool is_rough_thin=false;
    uint prev_state=0u, prev_depth=0u;
    float p_chain=0.;
    uint sheet_events_p=0u, k2_events_p=0u, env_q1_cont_events=0u, env_q2_cont_events=0u;
    bool thin_sheet_receiver=false;
    float3 probe_origin_p=float3(0.);
    uint ts_req=0u;
#endif
    TransportPreparation prepared={};
    bool continuous_sample=false;
    bool only_null=false;
    uint families=0u;
#ifdef VORK_BASE_SURFACE
    static const uint event_count=2u;
#else
    uint event_count=c.transmission_weight>0. && c.base_metalness<1. ? REG_PATH_EVENT_TERMS : 2u;
#endif
    let propagated=has_authored_flight;
    let guided=resumed_lit || exit_surface || (flags&REG_FLAG_LIT_HOOK)==0u;
    bool forward_lamps=false;
    uint forward_mask=0u;
    FamilyLobes lobes={};
    bool environment_enabled=false;
    float family_probability=1.;
    float analytic_family_score=0.;
#ifndef VORK_NO_PATH_AOV_PASSES
    uint conn_lg_analytic=LIGHT_GROUP_NONE, conn_lg_mesh=LIGHT_GROUP_NONE, conn_lg_field=LIGHT_GROUP_NONE;
#endif
    uint photon_skip_events=0u;
    bool photon_merge_sample=false;
    float photon_eye_weight=0.;
#ifdef VORK_PANE_CONNECTION
    bool pane_owned=false, pane_receiver=false;
    uint pane_events=0u;
#endif
    let face=dot(h.smooth_normal,view)>0. ? h.smooth_normal : geometric;
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
    if (!entering_walk && !lit_hook) {
        prepared=transport_prepare<Unspecialized>(c,view,true,h.smooth_normal,face);
        sample=transport_sample<false>(c,view,path_scatter(sampler).xyz,prepared,continuous_sample);
        if (continuous_sample) sample=transport_continuous_weight(c,view,sample,prepared);
        null_event=transport_null_event(c,incident_ior,sample,material_record(object),incident_owner);
    }
#else
    if (!entering_walk && !lit_hook) {
        float3 unused_next;
        null_event=!accepts_sampled_endpoint(c,incident_ior,incident_owner,material_record(object),view,path_scatter(sampler).xyz,h.smooth_normal,geometric,throughput,sample,prepared,unused_next,continuous_sample);
    }
#endif
    if (nominal_controls() || position_only()) {
        if (null_event && !position_only()) {
            path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
            continue_null_surface(slot,h,-view,true,c.geometry_normal,endpoint);
        } else {
            if (position_only()) write_world_surface(slot,object,h.world,h.face,c,view,h.uv,h.surface_weight);
            endpoint=CameraEndpoint(true,h.world,c.geometry_normal);
        }
        return;
    }
            let direction_finite=all(isfinite(sample.direction)) && all(isfinite(sample.weight)) && isfinite(sample.pdf);
            if (null_event && direction_finite && world_surface_flags() != 0u && bounce == 0u
                && (path_pixels[column_address(PathColumn.FilmFlags,slot)] & film_scattered_camera) == 0u)
                write_world_surface(slot, object, world, h.face, c, view, h.uv, h.surface_weight, false, float3(0.), true);
            let do_first_outputs=entering_walk || lit_hook || (!exit_surface && !null_event && direction_finite);
            if (do_first_outputs) {
                publish_first_outputs(slot,h,c,-view,lobe_sample,bounce==0u);
            }
            bool need_first_guides_eval=false;
            bool need_first_guides_catcher=false;
#ifdef VORK_INLINE_FIRST_GUIDES
            if (do_first_outputs && prepare_first_guides) {
                prepare_first_guides=false;
                if (!nominal_controls() && guides_enabled()) {
                    let obj_flags=objects[object].metadata.y;
                    if ((obj_flags&REG_OBJECT_HOLDOUT)==0u) {
                        let film=path_pixels[column_address(PathColumn.FilmFlags,slot)];
                        let catcher=(obj_flags&REG_OBJECT_CATCHER)!=0u && (!has_media() || (film&film_receiver_segment)!=0u);
                        need_first_guides_catcher=catcher;
                        need_first_guides_eval=!catcher;
                    }
                }
            }
#endif
            // Guard extra-guide updates once, share the pixel base address, and share a
            // single first_hit_guides_closure<Unspecialized> call site with inline first
            // guides so NVIDIA Blackwell 595.112.07 libnvidia-gpucomp does not crash
            // (SIGILL/SIGSEGV) when inlining multiple guide evaluators into scatter_surface.
            bool need_bounce_guide=false;
#ifndef VORK_NO_PATH_AOV_PASSES
            uint ebase=0u;
            if (!lit_hook && extra_guides_enabled()) {
                ebase = extra_guide_pixel_base(slot_pixel_address(slot));
                if (entering_walk || (!null_event && !exit_surface && !resumed_lit)) {
                    record_spec_hit_distance_at(ebase, asfloat(path_pixels[column_address(PathColumn.HitDistance, slot)]));
                }
                let eff_r = effective_closure_roughness_with(c, orig.roughness);
                if (camera_segment(slot)) record_primary_roughness_value_at(ebase, eff_r);
                if (!bounce_guide_recorded_at(ebase)) {
                    bool smooth_spec = !entering_walk && !null_event
                        && (sample.event == REG_RAY_SPECULAR || sample.event == REG_RAY_TRANSMISSION)
                        && eff_r < EXTRA_BOUNCE_ROUGH_THRESHOLD
                        && any(sample.weight > float3(0.)) && sample.pdf > 0.;
                    need_bounce_guide = !smooth_spec;
                }
            }
#endif
            if (need_first_guides_catcher) {
                add_sample_guides(slot, float4(0.), float3(0.));
            }
            if (need_first_guides_eval || need_bounce_guide) {
                let guide_c=restore_guide_closure(c,orig);
                let reuse_prepared=!entering_walk && !lit_hook && vork_path_wavelength<=0. && !solid_boundary && incident_ior==1.
                    && c.specular_roughness==orig.roughness
                    && all(prepared.interface_normal==guide_c.geometry_normal) && !measured_lamp;
                let reuse_diffuse=reuse_prepared && all(c.subsurface_color==orig.subsurface_color);
                float4 ga=0., gn=0.;
                first_hit_guides_closure<Unspecialized>(guide_c, -view, h.surface_normal,
                    need_bounce_guide ? 1. : h.surface_weight,
                    camera_guide_visibility, ga, gn,
                    reuse_prepared ? prepared.directional_albedo : float3(-1.),
                    reuse_prepared, prepared.metal_compensation,
                    reuse_diffuse ? prepared.diffuse : float3(-1.));
                if (need_first_guides_eval) {
                    let first_albedo = need_bounce_guide
                        ? float4(clamp(ga.rgb * h.surface_weight, float3(0.), float3(1.)), 1.)
                        : ga;
                    let t=camera_medium_transmittance(slot);
                    add_sample_guides(slot, float4(first_albedo.rgb*t, first_albedo.w), gn.xyz*dot(t, float3(1./3.)));
                }
#ifndef VORK_NO_PATH_AOV_PASSES
                if (need_bounce_guide) {
                    float3 tint = bounce > 0u ? throughput : float3((!entering_walk && exit_surface) ? 1. : weight);
                    record_bounce_guide_values_at(ebase, tint * ga.rgb, gn.xyz);
                }
#endif
            }
            if (lit_hook) {
#ifdef VORK_THIN_ROUGH_SURFACE
                path_pixels[thin_sheet_record(slot) + 8u] = 0u;
                path_pixels[thin_sheet_record(slot) + 9u] = 0u;
#endif
                path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
                // Keep the incoming ray until the hook consumes the shadow answers.
                // Its direct terms belong to the receiver, not the accumulated picture.
                store_vector(PathColumn.TermR,slot,float3(0.));
                if(arrival_sensor()) path_pixels[column_address(PathColumn.FilmFlags,slot)]|=1u<<uint(FilmBit.PendingLitArrival);
                append_boundary(PATH_QUEUE_LIT_RECEIVER,PathColumn.BoundarySlots,slot);
                return;
            }
            if (entering_walk) {
#ifdef VORK_THIN_ROUGH_SURFACE
                path_pixels[thin_sheet_record(slot) + 8u] = 0u;
                path_pixels[thin_sheet_record(slot) + 9u] = 0u;
#endif
                if (arrival_sensor()) store_camera_value(slot,CameraPlane.PhysicalOrigin,transmitted_ior);
                let entry_ratio=transmitted_ior/incident_ior;
                queue_walk(slot,world,geometric,c,entering ? entry_ratio : -entry_ratio);
                return;
            }
            // Release guide-only and walk-only state before the lighting loop so
            // dead closure/hit/preparation fields do not stay live across NEE.
            h.surface_weight=0.;
            h.surface_normal=float3(0.);
            prepared.directional_albedo=float3(0.);
            c.emission_luminance=0.;
            c.emission_color=float3(0.);
            c.subsurface_radius=0.;
            c.subsurface_radius_scale=float3(0.);
            c.subsurface_scatter_anisotropy=0.;
            c.transmission_dispersion_abbe_number=0.;
#ifdef VORK_NO_FILM
            c.thin_film_weight=0.;
            c.thin_film_thickness=0.;
            c.thin_film_ior=0.;
#endif
            {
            let depths=path_depths(slot);
            uint diffuse=depths.y, glossy=depths.z, transmission=depths.w;
            if (photon_caustics_enabled() && !null_event) {
                let flags_at=column_address(PathColumn.FilmFlags,slot);
                let prev_flags=path_pixels[flags_at];
                let chain=prev_flags&(photon_receiver_chain|photon_glass_chain|photon_reflect_chain);
                uint index=tracks_optics() ? path_pixels[column_address(PathColumn.Interface,slot)] : 0u;
                let solid=index!=0u && path_pixels[interface_at(index)+13u]!=0u;
                let dielectric_caster=photon_dielectric(solid,c) && (path_settings.limits.w&PATH_REFRACTIVE_CAUSTICS)!=0u;
                let dielectric_reflect=dielectric_caster && c.specular_roughness<=photon_reflective_max_roughness
                    && (path_settings.limits.w&PATH_REFLECTIVE_CAUSTICS)!=0u;
                let reflect_caster=photon_reflective_caster(material_records[material_record(object)].tag.z,c)
                    || dielectric_reflect;
                uint ownership=0u;
                uint eye_w_bits=0u;
                if(photon_receiver(c) && (sample.event&photon_receiver_events(c))!=0u && sample.mass==0.
                    && dot(h.smooth_normal,view)>0. && dot(geometric,sample.direction)>0.
                    && (sample.event!=REG_RAY_DIFFUSE || dot(c.geometry_normal,sample.direction)>0.)) {
                    ownership=photon_receiver_chain;
                    if (sample.event==REG_RAY_SPECULAR) {
                        eye_w_bits=photon_glossy_pt_quant(c,prepared.interface_normal,view,sample.direction)<<photon_eye_weight_shift;
                    }
                } else if(chain!=0u && dielectric_caster && sample.event==REG_RAY_TRANSMISSION && !null_event) {
                    ownership=photon_glass_chain;
                    eye_w_bits=prev_flags&photon_eye_weight_mask;
                } else if(chain!=0u && reflect_caster && sample.event==REG_RAY_SPECULAR && !null_event) {
                    ownership=photon_reflect_chain;
                    eye_w_bits=prev_flags&photon_eye_weight_mask;
                } else if(chain!=0u && dielectric_caster && sample.event==REG_RAY_SPECULAR
                    && (path_settings.limits.w&PATH_REFLECTIVE_CAUSTICS)!=0u && !null_event) {
                    ownership=photon_glass_chain;
                    eye_w_bits=prev_flags&photon_eye_weight_mask;
                }
                path_pixels[flags_at]=(prev_flags&~(photon_receiver_chain|photon_glass_chain|photon_reflect_chain|photon_eye_weight_mask))|ownership|eye_w_bits;
                if (chain!=0u) {
                    photon_skip_events=(dielectric_caster ? REG_RAY_TRANSMISSION : 0u) | (reflect_caster ? REG_RAY_SPECULAR : 0u);
                    photon_eye_weight=photon_eye_weight_from_flags(prev_flags);
                }
                photon_merge_sample=(ownership==photon_glass_chain && sample.event==REG_RAY_TRANSMISSION)
                    || (ownership==photon_reflect_chain && sample.event==REG_RAY_SPECULAR);
            }
#ifdef VORK_NO_DEFERRED_SPECTRUM
            sample.mass=0.;
#endif
            mask = continuation_mask(depths.x,diffuse,glossy,transmission);
#ifdef VORK_THIN_ROUGH_SURFACE
            is_rough_thin = !null_event && is_rough_thin_closure(c);
            prev_state = bounce == 0u ? 0u : path_pixels[thin_sheet_record(slot) + 8u];
            prev_depth = prev_state & 3u;
            let prev_pdf = prev_depth > 0u ? asfloat(path_pixels[thin_sheet_record(slot) + 6u]) : 0.;
            p_chain = prev_depth == 1u ? prev_pdf
                : (prev_depth == 2u ? prev_pdf * abs(asfloat(path_pixels[column_address(PathColumn.PreviousPdf, slot)])) : 0.);
            sheet_events_p = mask & (REG_RAY_DIFFUSE | REG_RAY_SPECULAR);
            thin_sheet_receiver =
                !is_rough_thin && c.transmission_weight == 0. && !(c.geometry_thin_walled && c.subsurface_weight > 0.)
                && !has_authored_flight && !null_event
                && !exit_surface && !resumed_lit && !measured_lamp
                && !arrival_sensor() && !has_catcher_film() && !has_media()
                && (!tracks_optics() || path_pixels[column_address(PathColumn.OpticalCount, slot)] == 0u)
                && incident_ior == 1. && incident_owner == ~0u
                && bounce < path_settings.bounces.x && sheet_events_p != 0u;
            probe_origin_p = thin_sheet_receiver ? surface_ray_origin(world, surface_position_error(object,world), geometric, geometric) : float3(0.);
            let refractive_ok = (path_settings.limits.w & PATH_REFRACTIVE_CAUSTICS) != 0u;
            k2_events_p = 0u;
            if (thin_sheet_receiver && bounce + 1u < path_settings.bounces.x && transmission < path_settings.bounces.w) {
                if ((sheet_events_p & REG_RAY_DIFFUSE) != 0u && refractive_ok) k2_events_p |= REG_RAY_DIFFUSE;
                if ((sheet_events_p & REG_RAY_SPECULAR) != 0u && (diffuse == 0u || refractive_ok)) k2_events_p |= REG_RAY_SPECULAR;
            }
            env_q1_cont_events = k2_events_p;
            env_q2_cont_events = (k2_events_p != 0u && bounce + 2u < path_settings.bounces.x && transmission + 1u < path_settings.bounces.w) ? k2_events_p : 0u;
#endif
            // A pure null sheet has no finite-direction BSDF. Preserve the analytic
            // light pick and its roulette RNG step, which belong to this path.
            only_null=null_event && c.geometry_thin_walled && dielectric_ior(c)==1. && c.specular_roughness==0.
                && c.base_weight==0. && c.base_metalness==0. && c.specular_weight==0.
                && c.coat_weight==0. && c.fuzz_weight==0. && c.subsurface_weight==0. && c.thin_film_weight==0.;
            // Sample each enabled family once. The receiver evaluates the same event
            // response for each selected direction, independent of the source family.
            forward_lamps=first_surface_family==0u && guided && mask!=0u && shared_lamp_hits() && !measured_lamp && !exit_surface && !resumed_lit
                && path_light_nodes[0].source.z==0u && !null_event && c.geometry_opacity==1. && c.transmission_weight==0.
                && c.subsurface_weight==0. && path_light_nodes[0].links.w>1u;
            c.geometry_opacity=0.;
            // The diffuse term conditions both strategies on the selected lamp.
            // Specular continuations can find a bright reflection on any lamp.
            forward_mask=mask&REG_RAY_SPECULAR;
            // Replay judges a lamp hit by the continuation's own blocker. An NEE
            // connection aims from its origin at the lamp point, so the two share a
            // visibility segment only where the origin leaves this point by rounding
            // alone. Directions with a smooth-surface offset keep the selected lamp's
            // connected continuation term and its matching NEE weight.
            replay_lamps=forward_lamps && (forward_mask&sample.event)!=0u && path_origin_on_ray(h,sample.direction);
#ifndef VORK_NO_LOCAL_SURFACE_SOURCES
            families=(first_surface_family==0u && path_light_nodes[0].links.w>0u ? 1u : 0u)
                | (path_words[mesh_emitters()]>0u ? 4u : 0u)
#ifndef VORK_NO_FIELD_SOURCE
                | (path_settings.implicit.w>0u || has_volume_sources() ? 8u : 0u)
#endif
                ;
            if(propagated) families=(families&1u)|2u;
            if (only_null) families &= 1u;
#endif
#ifdef VORK_PANE_CONNECTION
            let pane_flags_at=column_address(PathColumn.FilmFlags,slot);
            let pane_entry=1u<<uint(FilmBit.PaneEntry);
            let pane_exit=1u<<uint(FilmBit.PaneExit);
            let pane_flags=path_pixels[pane_flags_at];
            let pane_crossed=sample.event==REG_RAY_TRANSMISSION && !continuous_sample && sample.pdf==0. && !null_event;
            pane_owned=(pane_flags&pane_exit)!=0u && pane_crossed && !entering;
            path_pixels[pane_flags_at]=(pane_flags&~(pane_entry|pane_exit)) |
                ((pane_flags&pane_entry)!=0u && pane_crossed && entering ? pane_exit : 0u);
            // A connection spends a receiver event and two dielectric transmissions.
            pane_events=mask&(REG_RAY_DIFFUSE|REG_RAY_SPECULAR);
            if((path_settings.limits.w&PATH_REFRACTIVE_CAUSTICS)==0u) {
                pane_events&=~REG_RAY_DIFFUSE;
                if(diffuse>0u) pane_events=0u;
            }
            pane_receiver=pane_events!=0u && depths.x+3u<=path_settings.bounces.x &&
                transmission+2u<=path_settings.bounces.w && tracks_optics() && !measured_lamp && !arrival_sensor() && !has_catcher_film() &&
                !exit_surface && !resumed_lit && c.transmission_weight==0. &&
                path_pixels[column_address(PathColumn.OpticalCount,slot)]==0u;
#endif
            }
            environment_enabled=!propagated && !only_null && environment_strategy();
            // A broad diffuse lobe gives both families stable per-draw contributions.
            // Dropping either stratum introduces between-family variance even when
            // its mean is much smaller. Collapse only directional-dominated receivers.
            // An environment-only receiver has no proposal to score. The BSDF has
            // already normalized the diffuse, reflective and transmissive energies.
#ifndef VORK_NO_LOCAL_SURFACE_SOURCES
            if(first_surface_family!=4u && families!=0u && prepared.probabilities.y+prepared.probabilities.z>prepared.probabilities.x) {
                let mixed_families=countbits(families)+uint(environment_enabled)>1u;
                let combine=mixed_families && c.transmission_weight==0. && !propagated && !only_null
#ifdef VORK_THIN_ROUGH_SURFACE
                    && !thin_sheet_receiver
#endif
                    && !forward_lamps && guided && !measured_lamp && !exit_surface && !resumed_lit
                    && !arrival_sensor() && !has_catcher_film() && (published&surface_connection_mask)==0u;
                let root=path_light_nodes[0];
                let score_runs=first_surface_family==0u && root.links.w>1u && (!surface_lamp_tree(root.links.w) || root.source.z!=0u);
                if(combine || score_runs) {
                    let normal=prepared.interface_normal;
                    let transmitted=prepared.probabilities.z==0. ? float3(0.) : (c.geometry_thin_walled ? -view
                        : refract(-view,normal,incident_ior/max(transmitted_ior,1e-6)));
                    FamilyLobes computed={reflect(-view,normal),transmitted,c.specular_roughness,prepared.probabilities};
                    lobes=computed;
                }
                if(combine) {
                    let guide=SurfaceLightTreeGuide(world,float4(face,0.));
                    let enabled=families|(environment_enabled ? 2u : 0u);
                    let selected=surface_family_draw(enabled,guide,lobes,rng,family_probability);
                    environment_enabled=(selected&2u)!=0u;
                    families=selected&~2u;
                }
            }
            if (environment_enabled) families |= 2u;
#if (defined(VORK_SURFACE_FAMILY_COUNT) && defined(VORK_NO_FILM) && !defined(VORK_PATH_SURFACE_SLANG_OUTLINE)) || (defined(VORK_NO_FIELD_SOURCE) && defined(VORK_NO_FILM)) || defined(VORK_BASE_SURFACE)
    // Keep no-film 3-family and base-surface receivers unrolled so each light
    // family drops the other families' live state; thin-film and general
    // field-source receivers share one loop body to bound driver compile time.
#ifdef VORK_SURFACE_FAMILY_COUNT
    static const uint family_limit=VORK_SURFACE_FAMILY_COUNT;
#elif defined(VORK_NO_FIELD_SOURCE)
    static const uint family_limit=3u;
#else
    static const uint family_limit=4u;
#endif
    [ForceUnroll] for(uint family=first_surface_family;family<family_limit;++family) {
        if((families&(1u<<family))==0u) continue;
#else
#ifdef VORK_NO_FIELD_SOURCE
    static const uint family_limit=3u;
#else
    static const uint family_limit=4u;
#endif
    [loop]
    for(uint family=first_surface_family;family<family_limit;++family) {
        if((families>>family)==0u) break;
        if((families&(1u<<family))==0u) continue;
#endif
            MeshProposal mesh={};
            float3 axis=float3(0.),power=float3(1.);
            uint visible=~0u,casters=~0u,light_index=0u;
            float density=0.,distance=REG_FP32_MAX,probability=1.;
            EmitterProposal analytic_proposal={};
            float forward_mass=0.;
            bool forward_light=false;
            bool shadowed=true;
            bool env_sampled=false;
            bool analytic_delta=false;
#ifdef VORK_THIN_ROUGH_SURFACE
            float3 light_endpoint=float3(0.);
            bool light_delta=false;
#endif
            if (family==0u) {
                let u=path_light(sampler);
                if (measured_lamp) {
                    // receiver_lamp stored the likelihood when it drew the chord lamp.
                    let at=walk_record(slot);
                    light_index=path_pixels[at+slab_light];
                    probability=asfloat(path_pixels[at+slab_probability]);
                } else {
                    let normal=float4(face,float(c.transmission_weight>0.));
                    light_index=receiver_lamp(slot,u.zw,world,normal,lobes,guided,groups,probability,forward_mass,replay_lamps,connection_limit>0. || propagated || arrival_sensor(),analytic_family_score);
                }
                visible=lights[light_index].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
                if(probability<=0. || !light_receives(visible,lights[light_index].shadow_offsets[REG_LIGHT_LINK_WORD],groups)) continue;
#ifndef VORK_NO_PATH_AOV_PASSES
                if (light_group_count() != 0u) conn_lg_analytic = light_group_for_light(light_index);
#endif
                let lamp=light_values<Unspecialized>(light_index);
                if(!forward_lamps || !continuation_lamp(light_index,lamp)) forward_mass=0.;
                // Changing proposals changes the expectation of a clamped contribution.
                // Chord and flight proposals also have their own directional replay.
                analytic_proposal=emitter_proposal(lamp,world,connection_limit<=0. && !measured_lamp && !propagated);
                let source=emitter_sample_li<Unspecialized>(lamp,light_index,world,u.xy,index_in_exposure,analytic_proposal);
                if(propagated && !source.delta) {
                    let error=surface_position_error(object,world);
                    let light=light_values<Unspecialized>(light_index);
                    if(!null_event && any(sample.weight>float3(0.)) && (visible&sample.event)!=0u &&
                        path_event_hemisphere(c,sample.event,sample.direction,geometric,h.smooth_normal)) {
                        let mis=sample.pdf>0. ? mis_power(sample.pdf,segment_light_pdf<Unspecialized>(light,world,sample.direction)) : 1.;
                        published|=queue_light_flight(slot,REG_PATH_ANALYTIC_CONTINUATION_TERM,h,error,sample.direction,flight_light,light_index,sample.weight*(mis/probability));
                    }
                    float launch_pdf;
                    let launch=segment_light_direction<Unspecialized>(light,world,source.direction,source.pdf,rng,launch_pdf);
                    if(launch_pdf>0.) {
                        float3 diffuse,glossy,transmitted;
                        let response=analytic_mis_response(c,view,launch,geometric,visible,launch_pdf,prepared,diffuse,glossy,transmitted);
#ifndef VORK_NO_PATH_AOV_PASSES
                        if (has_lighting_passes()) store_analytic_response(slot,response,diffuse,glossy,transmitted);
#endif
                        published|=queue_light_flight(slot,REG_PATH_ANALYTIC_SOURCE_TERM,h,error,launch,flight_light,light_index,response/(probability*launch_pdf));
                    }
                    continue;
                }
                axis=source.direction;distance=source.distance;density=source.pdf;
                analytic_delta=source.delta;
                forward_light=forward_mass>0. && path_origin_on_ray(h,axis);
                power=path_spectrum(source.delta ? source.radiance : (density>0. ? source.radiance/density : float3(0.)),true);
                let flags=lights[light_index].shadow_offsets[REG_LIGHT_RAY_WORD];
                casters=(flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u ? ~0u : lights[light_index].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
                shadowed=(flags&REG_LIGHT_RAY_SHADOWED)!=0u;
#ifdef VORK_THIN_ROUGH_SURFACE
                light_endpoint=source.endpoint;
                light_delta=source.delta;
                if (thin_sheet_receiver && shadowed) {
                    let ts_at = thin_sheet_record(slot);
                    write_walk_vector(ts_at + 28u, axis);
                    path_pixels[ts_at + 31u] = asuint(distance);
                    write_walk_vector(ts_at + 32u, source.endpoint);
                    path_pixels[ts_at + 35u] = asuint(density);
                    write_walk_vector(ts_at + 36u, power);
                    path_pixels[ts_at + 39u] = asuint(probability);
                    path_pixels[ts_at + 40u] = light_index | (uint(source.delta) << 31u);
                    let likelihood = asfloat(path_pixels[column_address(PathColumn.LampLikelihood, slot)]);
                    path_pixels[ts_at + 41u] = asuint(likelihood / family_probability);
#ifndef VORK_NO_PATH_AOV_PASSES
                    path_pixels[ts_at + 42u] = conn_lg_analytic;
#else
                    path_pixels[ts_at + 42u] = LIGHT_GROUP_NONE;
#endif
                    ts_req |= TS_REQ_P_ANALYTIC;
                }
#endif
#ifdef VORK_PANE_CONNECTION
                if(pane_receiver && pane_sun(light_index)) {
                    float3 pane_diffuse, pane_glossy, pane_transmission;
                    let response=analytic_mis_response(c,view,axis,geometric,pane_events,0.,prepared,
                        pane_diffuse,pane_glossy,pane_transmission);
                    if(any(response>0.)) {
#ifndef VORK_NO_PATH_AOV_PASSES
                        if (has_lighting_passes()) {
                            // The pane and the ordinary lamp connection coexist. Keep
                            // the pane split in the unused alpha lanes of the three
                            // analytic scratch rows. Pane receivers only reflect.
                            let base = layer_pixel_base(slot_pixel_address(slot));
                            // Preserve exact zero diffuse even with reciprocal approximation.
                            let share = select(pane_diffuse == float3(0.), float3(1.),
                                pane_glossy / select(response != float3(0.), response, float3(1.)));
                            for (uint k=0u; k<3u; ++k) path_catcher[base+10u+k].w = share[k];
                        }
#endif
                        let at=pane_record(slot);
                        write_walk_vector(at+6u,path_origin(h,world,surface_position_error(object,world),axis));
                        write_walk_vector(at+9u,axis);
                        write_walk_vector(at+12u,throughput*response*power*film_response()/probability);
                        path_pixels[at+15u]=asuint(connection_limit);
                        let likelihood=asfloat(path_pixels[column_address(PathColumn.LampLikelihood,slot)]);
                        path_pixels[at+16u]=asuint(likelihood/family_probability);
                        path_pixels[at+17u]|=2u;
                    }
                }
#endif
            } else if (family==1u) {
                if (propagated) {
                    axis=segment_direction(path_environment(sampler));
                    density=1./(4.*REG_PI);
                } else {
                    visible=frame.environment_links.x;
                    if (!light_receives(visible,frame.environment_links.y,groups)) continue;
                    axis=environment_direction(path_environment(sampler),density);
                    if (density<=0.) continue;
                    power=float3(0.);
#ifdef VORK_THIN_ROUGH_SURFACE
                    if (thin_sheet_receiver) {
                        let ts_at = thin_sheet_record(slot);
                        write_walk_vector(ts_at + 43u, axis);
                        path_pixels[ts_at + 46u] = asuint(density);
                        path_pixels[ts_at + 47u] = asuint(1. / family_probability);
                        ts_req |= TS_REQ_P_ENV;
                    }
#endif
                }
#ifndef VORK_NO_FIELD_SOURCE
            } else if (family==3u) {
                uint at=sampled_field_record(slot);
                uint fobject=path_pixels[PATH_FIELD_SOURCE_OBJECT(at)];
                if(fobject==~0u) continue;
#ifndef VORK_NO_PATH_AOV_PASSES
                if (light_group_count() != 0u) conn_lg_field = light_group_for_object(fobject);
#endif
                axis=walk_vector(at+PATH_FIELD_SOURCE_DIRECTION);
                power=walk_vector(at+PATH_FIELD_SOURCE_EMISSION);
                density=asfloat(path_pixels[at+PATH_FIELD_SOURCE_PDF]);
                let source_face=walk_vector(at+PATH_FIELD_SOURCE_FACE);
                let interior=all(source_face==float3(0.));
                visible=interior ? ~0u : objects[fobject].metadata.y;
                mesh.origin=path_surface_origin(h,world,surface_position_error(object,world),axis);
                let endpoint=walk_vector(at+PATH_FIELD_SOURCE_POINT);
                mesh.distance=finite_distance(world,endpoint);
                let field_segment=finite_ray_segment(mesh.origin,interior ? endpoint : origin_offset(fobject,endpoint,source_face,-axis));
                if(field_segment.w<=0.) continue;
                mesh.ray_direction=field_segment.xyz;
                mesh.maximum=field_segment.w;
#endif
            } else {
                float other_score=0.;
                if(!propagated && !only_null && !arrival_sensor() && !has_catcher_film() && light_group_count()==0u && family_probability==1.
                    && c.transmission_weight==0. && (prepared.probabilities.x>=.5 || c.specular_roughness>=.2)) {
                    other_score=analytic_family_score;
                    if(environment_enabled && (frame.environment_links.x&REG_RAY_DIFFUSE)!=0u
                        && light_receives(frame.environment_links.x,frame.environment_links.y,groups))
                        other_score+=REG_PI*max(0.,dot(frame.environment_mean.rgb,REG_LUMINANCE));
                }
                if(!prepare_mesh_proposal(world,sampler,mesh,guided,other_score)) continue;
#ifndef VORK_NO_PATH_AOV_PASSES
                if (light_group_count() != 0u) conn_lg_mesh = light_group_for_object(mesh.source.object);
#endif
                let end=mesh.endpoint;
                mesh.origin=path_surface_origin(h,world,surface_position_error(object,world),mesh.axis);
                let mesh_segment=finite_ray_segment(mesh.origin,end);
                if(mesh_segment.w<=0.) continue;
                mesh.ray_direction=mesh_segment.xyz;
                mesh.maximum=mesh_segment.w;
                axis=mesh.axis; density=mesh.density; visible=mesh.visible; power=mesh.power;
                mesh.axis=float3(0.); mesh.density=0.; mesh.visible=0u; mesh.power=float3(0.); mesh.endpoint=float3(0.);
            }
            OutgoingSegment segment={};
            if(family>=2u) {
                segment=outgoing_segment(slot,h.smooth_normal,axis,mesh.distance);
                if(arrival_sensor()) {
                    store_camera_value(slot,family==2u ? CameraPlane.MeshLength : CameraPlane.FieldLength,
                        segment.arrival_length(camera_value(slot,CameraPlane.OpticalLength)));
                }
            }
            float3 analytic=float3(0.);
#ifndef VORK_NO_PATH_AOV_PASSES
            float3 analytic_d=float3(0.);
            float3 analytic_g=float3(0.);
            float3 analytic_t=float3(0.);
#endif
            uint3 records=uint3(0u);
            float3 diffuse_value=0.,other_value=0.;
            uint other_event=1u;
            // A constant event mask lets each response discard the other events' BSDF work.
            if(!only_null)
            [ForceUnroll]
            for(uint k=0u;k<REG_PATH_EVENT_TERMS;++k) {
                uint event=k==0u ? REG_RAY_DIFFUSE : (k==1u ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION);
                if(k>=event_count || (visible&event)==0u) continue;
                float photon_nee_scale=1.;
                if((photon_skip_events&event)!=0u
                    && ((family==0u && photon_lamp(light_index))
                        || (family==2u && mesh.constant_source && photon_mesh_emitters_active()
                            && photon_compact_mesh_emitter(mesh.source.object, frame.photon_aperture)))) {
                    if((family==0u && analytic_delta) || photon_eye_weight<=0.) continue;
                    photon_nee_scale=photon_eye_weight;
                }
                if(propagated && family==1u) {
                    if(!segment_event_hemisphere(c,event,axis,geometric)) continue;
                } else if(!path_event_hemisphere(c,event,axis,geometric,prepared.smooth_normal)) continue;
                float p=0.;
                let need_pdf=(family==0u || (mask&event)!=0u) && density>0.;
                let response=transport_eval_and_pdf_mask(c,view,axis,event,prepared,need_pdf,p);
                if(!any(response!=float3(0.))) continue;
                bool forward_event=forward_light && (forward_mask&event)!=0u;
                float mis=density>0. ? mis_power(forward_event ? forward_mass*density : density,p) : 1.;
#ifdef VORK_THIN_ROUGH_SURFACE
                if (event == REG_RAY_TRANSMISSION && is_rough_thin && prev_depth > 0u && p_chain > 0. && !propagated) {
                    let ts_at = thin_sheet_record(slot);
                    if (family == 0u && shadowed && !any(analytic != float3(0.))) {
                        write_walk_vector(ts_at + 30u, axis);
                        path_pixels[ts_at + 33u] = asuint(distance);
                        write_walk_vector(ts_at + 34u, light_endpoint);
                        path_pixels[ts_at + 37u] = light_index | (uint(light_delta) << 31u);
                        path_pixels[ts_at + 38u] = asuint(p);
                        path_pixels[ts_at + 39u] = asuint(mis);
                        ts_req |= TS_REQ_Q_ANALYTIC_NEE;
                    } else if (family == 1u) {
                        write_walk_vector(ts_at + 46u, axis);
                        path_pixels[ts_at + 49u] = asuint(p);
                        path_pixels[ts_at + 50u] = asuint(mis);
                        ts_req |= TS_REQ_Q_ENV_NEE;
                    }
                }
#endif
#ifndef VORK_NO_LOCAL_SURFACE_SOURCES
                if(family==0u) {
                    let contrib_r = response*(mis*photon_nee_scale);
                    analytic+=contrib_r;
#ifndef VORK_NO_PATH_AOV_PASSES
                    if (has_lighting_passes()) {
                        if (event == REG_RAY_DIFFUSE) analytic_d += contrib_r;
                        else if (event == REG_RAY_SPECULAR) analytic_g += contrib_r;
                        else analytic_t += contrib_r;
                    }
#endif
                }
                else
#endif
                if(family==1u && propagated) published|=queue_light_flight(slot,REG_PATH_ENVIRONMENT_BASE+k,h,surface_position_error(object,world),axis,flight_emission|event,groups,response*mis/density);
                else if(family==1u) {
                    if(!env_sampled) {
                        power=path_environment(axis,event,groups);
                        env_sampled=true;
                    }
                    let value=power*response*mis/density;
                    if(k==0u) diffuse_value=value;
                    else { other_value=value; other_event=k; }
                } else {
                    if(!any(response>float3(0.))) continue;
                    let value=power*response*(mis*photon_nee_scale)/density;
                    if(k==0u) diffuse_value=value;
                    // Reflection and transmission occupy opposite smooth hemispheres.
                    else { other_value=value; other_event=k; }
                }
            }
            if(family==1u && !propagated) {
                uint extra;
                uint events=group_surface_events(slot,REG_PATH_ENVIRONMENT_BASE,diffuse_value,other_value,other_event,extra);
                while(events!=0u) {
                    uint k=uint(firstbitlow(events));
                    events&=events-1u;
                    uint event=(k==0u ? REG_RAY_DIFFUSE : (k==1u ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION))|extra;
                    published|=proposal(slot,REG_PATH_ENVIRONMENT_BASE+k,h,surface_position_error(object,world),axis,REG_FP32_MAX,event,~0u,k==0u ? diffuse_value : other_value,true);
                }
            }
            if(family>=2u) {
                if (family==2u) {
                    let keep=mesh_connection_keep(mesh,abs(diffuse_value)+abs(other_value));
                    if (keep==0.) continue;
                    path_pixels[column_address(PathColumn.MeshLikelihood,slot)]=asuint(mesh.likelihood/keep);
                }
                uint first_term=family==2u ? REG_PATH_MESH_BASE : REG_PATH_FIELD_BASE;
                uint extra;
                uint events=group_surface_events(slot,first_term,diffuse_value,other_value,other_event,extra);
                while(events!=0u) {
                    uint k=uint(firstbitlow(events));
                    events&=events-1u;
                    uint event=(k==0u ? REG_RAY_DIFFUSE : (k==1u ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION))|extra;
#ifdef VORK_METAL_CURVES
                    if (objects[object].padding.x == ~0u) event |= curve_origin_connection_bit;
#endif
                    let value=k==0u ? diffuse_value : other_value;
                    uint term=first_term+k;
                    OpaqueConnection connection={mesh.origin,mesh.ray_direction,mesh.maximum,event,~0u,value,segment};
                    published|=1u<<term;
                    records[k]=queue_connection(slot,term,connection);
                }
            }
            if(family==0u) {
                float exit_distance=-1.;
                if ((frame.integrator.w&REG_INTEGRATOR_SUBSURFACE_THICKNESS)!=0u) {
                    let at=walk_record(slot);
                    exit_distance=asfloat(path_pixels[at+slab_exit_distance]);
                    if (exit_distance>=0.) {
                        let slab = walk_vector(at+slab_response);
                        analytic+=slab;
#ifndef VORK_NO_PATH_AOV_PASSES
                        if (has_lighting_passes()) analytic_d += slab;
#endif
                    }
                }
#ifndef VORK_NO_PATH_AOV_PASSES
                if (has_lighting_passes()) {
                    store_analytic_response(slot,analytic,analytic_d,analytic_g,analytic_t);
                }
#endif
                let error=surface_position_error(object,world);
                published|=proposal(slot,REG_PATH_ANALYTIC_SOURCE_TERM,h,error,axis,distance,REG_RAY_SHADOW,casters,light_roulette(analytic*power/probability,rng),shadowed,exit_distance>=0.);
                if((forward_mass==0. || !replay_lamps) && !propagated && !null_event && (visible&sample.event)!=0u && path_event_hemisphere(c,sample.event,sample.direction,geometric,h.smooth_normal)) {
                    let end=emitter_eval_proposal_li<Unspecialized>(light_values<Unspecialized>(light_index),world,sample.direction,analytic_proposal);
                    let merged_light=photon_merge_sample && photon_lamp(light_index);
                    let cont_scale=merged_light ? photon_eye_weight : 1.;
                    if(end.pdf>0. && any(end.radiance>0.) && cont_scale>0.) {
#ifdef VORK_PANE_CONNECTION
                        if(pane_owned && pane_sun(light_index)) continue;
#endif
                        float w=sample.pdf>0. ? mis_power(sample.pdf,end.pdf) : 1.;
#ifdef VORK_THIN_ROUGH_SURFACE
                        if (sample.event == REG_RAY_TRANSMISSION && sample.pdf > 0. && is_rough_thin && prev_depth > 0u && p_chain > 0. && shadowed) {
                            let ts_at = thin_sheet_record(slot);
                            path_pixels[ts_at + 40u] = asuint(end.distance);
                            path_pixels[ts_at + 41u] = asuint(w);
                            write_walk_vector(ts_at + 42u, sample.direction);
                            path_pixels[ts_at + 45u] = asuint(sample.pdf);
                            path_pixels[ts_at + 51u] = light_index;
                            ts_req |= TS_REQ_Q_ANALYTIC_CNT;
                        }
#endif
                        published|=proposal(slot,REG_PATH_ANALYTIC_CONTINUATION_TERM,h,error,sample.direction,end.distance,REG_RAY_SHADOW,casters,light_roulette(sample.weight*path_spectrum(end.radiance,true)*(w*cont_scale/probability),rng),shadowed);
                    }
                }
                lobes=FamilyLobes();
            } else if(family==2u && !mesh.constant_source && any(records!=uint3(0u))) publish_source(mesh.source,axis,records);
        }
#endif
#ifdef VORK_PANE_CONNECTION
        // Replay the BSDF direction independently of which lamp NEE picked.
        // An overlapping area emitter keeps its ordinary continuation contribution.
        if(pane_receiver && (pane_events&sample.event)!=0u &&
           sample.pdf>0. && path_event_hemisphere(c,sample.event,sample.direction,geometric,prepared.smooth_normal) &&
           pane_disk_hit(world,sample.direction)) {
            let at=pane_record(slot);
            write_walk_vector(at,path_origin(h,world,surface_position_error(object,world),sample.direction));
            write_walk_vector(at+3u,sample.direction);
            path_pixels[at+17u]|=1u;
        }
#endif
#ifdef VORK_NO_LOCAL_SURFACE_SOURCES
        if (environment_enabled)
            published|=surface_environment(slot,h,surface_position_error(object,world),c,view,geometric,prepared,sampler,groups,mask,event_count
#ifdef VORK_THIN_ROUGH_SURFACE
                ,is_rough_thin,prev_depth,p_chain,thin_sheet_receiver,family_probability,ts_req
#endif
            );
#endif
        if ((published&surface_connection_mask)!=0u || arrival_sensor())
            store_vector(PathColumn.TermR,slot,throughput/family_probability);
        if ((published&surface_connection_mask)!=0u)
            path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]=asuint(connection_limit/family_probability);
        if (rng!=initial_rng) path_pixels[column_address(PathColumn.Rng,slot)]=rng;
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
#ifndef VORK_NO_PATH_AOV_PASSES
        if (light_group_count() != 0u) {
            path_pixels[column_address(PathColumn.ConnectionGroups,slot)] =
                pack_lg(conn_lg_analytic) | (pack_lg(conn_lg_mesh) << 10u) | (pack_lg(conn_lg_field) << 20u);
        }
        if (has_lighting_passes()) {
            snapshot_layer_vertex_at(slot_pixel_address(slot), layer_class_for_event(sample.event), 0u, 0u);
        }
#endif
#ifndef VORK_NO_DEFERRED_SPECTRUM
        // Evaluate deferred spectral weighting in the outlined helper rather than
        // wrapping scatter_surface in a 2-pass outer loop, which is both larger/slower
        // to compile and trips an NVIDIA 620.70.06 NVVM SIGSEGV on no-local NoFilm variants.
        if(deferred_spectrum() && !(null_event && has_media() && has_catcher_film() && camera_segment(slot) &&
            catcher_pass() && (objects[object].metadata.y&REG_OBJECT_CATCHER)==0u)) {
            scale_prefix(slot,(exit_surface ? 1. : weight)*spectral_surface_weight(slot,c,view,h.smooth_normal,face,sample));
        }
#endif
    let sample_finite=all(isfinite(sample.weight)) && all(isfinite(sample.direction)) && isfinite(sample.pdf);
    if(!sample_finite) {
        invalidate_continuation(slot); return;
    }
    var next=throughput*sample.weight;
    bool crossed=sample.event==REG_RAY_TRANSMISSION &&
        (null_event||path_event_hemisphere(c,sample.event,sample.direction,geometric,h.smooth_normal));
    if (null_event) {
        if(has_media() && has_catcher_film() && camera_segment(slot) &&
            (objects[object].metadata.y&REG_OBJECT_CATCHER)==0u) {
            if(catcher_pass()) next=load_vector(PathColumn.ThroughputR,slot); // Replay the cut in the ray without the CG sheet's attenuation.
            else path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_camera_null;
        }
        if(camera_receiver) {
            store_vector(PathColumn.RadianceR,slot,prefix+load_vector(PathColumn.RadianceR,slot));
            path_pixels[column_address(PathColumn.FilmFlags,slot)]&=~film_receiver_segment;
        }
        if(!all(isfinite(next))) { invalidate_continuation(slot); return; }
        let survives=live_null_throughput(next) || (deferred_spectrum() && any(prefix_weight(slot)>float3(0.)));
        store_vector(PathColumn.ThroughputR,slot,next);
        continue_null_surface(slot,h,-view,survives,c.geometry_normal,endpoint);
        return;
    }
    bool live=bounce<path_settings.bounces.x && (mask&sample.event)!=0u &&
        path_event_hemisphere(c,sample.event,sample.direction,geometric,h.smooth_normal);
    if(live && !all(isfinite(next))) { invalidate_continuation(slot); return; }
    live=live && (any(next>float3(0.)) || (deferred_spectrum() && any(prefix_weight(slot)>float3(0.))));
    if(live) live=survive_surface_scatter(slot,bounce,h.smooth_normal,sample.direction,sampler,next);
#ifdef VORK_THIN_ROUGH_SURFACE
    {
        let ts_at = thin_sheet_record(slot);
        if ((ts_req & (TS_REQ_P_ANALYTIC | TS_REQ_P_ENV)) != 0u) {
            write_walk_vector(ts_at, probe_origin_p);
            write_walk_vector(ts_at + 3u, world);
            write_walk_vector(ts_at + 18u, view);
            path_pixels[ts_at + 21u] = object;
            path_pixels[ts_at + 22u] = sheet_events_p | (k2_events_p << 8u) | (env_q1_cont_events << 16u) | (env_q2_cont_events << 24u);
            path_pixels[ts_at + 23u] = pixel_hash(rng ^ 0x51a7e2c1u ^ (bounce * 0x9e3779b9u));
            write_walk_vector(ts_at + 24u, throughput * film_response());
            path_pixels[ts_at + 27u] = asuint(connection_limit);
            thin_sheet_pack_receiver(ts_at, c, h.smooth_normal, geometric);
            path_pixels[ts_at + 9u] = 0u;
            if (live && sample.pdf > 0. && (sample.event & sheet_events_p) != 0u) {
                path_pixels[ts_at + 6u] = asuint(sample.pdf);
                path_pixels[ts_at + 7u] = groups;
                path_pixels[ts_at + 8u] = 1u | (sample.event << 2u) | ((k2_events_p & sample.event) != 0u ? (1u << 12u) : 0u);
            } else {
                path_pixels[ts_at + 8u] = 0u;
            }
            path_pixels[ts_at + 17u] = ts_req;
        } else if (is_rough_thin && prev_depth > 0u) {
            if (live && p_chain > 0. && sample.event == REG_RAY_TRANSMISSION && sample.pdf > 0.
                && environment_strategy() && !has_authored_flight
                && light_receives(frame.environment_links.x, frame.environment_links.y, groups)
                && (frame.environment_links.x & REG_RAY_TRANSMISSION) != 0u) {
                write_walk_vector(ts_at + 42u, sample.direction);
                path_pixels[ts_at + 45u] = asuint(sample.pdf);
                ts_req |= TS_REQ_Q_ENV_CNT;
            }
            let error=surface_position_error(object,world);
            uint next_st = 0u;
            if (live && prev_depth == 1u && sample.event == REG_RAY_TRANSMISSION && sample.pdf > 0. && (prev_state & (1u << 12u)) != 0u) {
                write_walk_vector(ts_at + 27u, surface_ray_origin(world, error, geometric, -geometric));
                path_pixels[ts_at + 26u] = asuint(specular_alpha(c.specular_roughness));
                next_st = (prev_state & ~3u) | 2u;
            }
            if (ts_req != 0u) {
                path_pixels[ts_at + 18u] = next_st;
                path_pixels[ts_at + 19u] = asuint(p_chain);
                write_walk_vector(ts_at + 20u, world);
                write_walk_vector(ts_at + 23u, -view);
                path_pixels[ts_at + 17u] = ts_req | TS_REQ_Q_ADVANCE;
            } else {
                path_pixels[ts_at + 9u] = 0u;
                if ((next_st & 3u) == 2u) {
                    write_walk_vector(ts_at + 10u, surface_ray_origin(world, error, geometric, -geometric));
                    path_pixels[ts_at + 13u] = asuint(specular_alpha(c.specular_roughness));
                    write_walk_vector(ts_at + 14u, world);
                }
                path_pixels[ts_at + 8u] = next_st;
            }
        } else {
            path_pixels[ts_at + 9u] = 0u;
            if (live && thin_sheet_receiver && sample.pdf > 0. && (sample.event & sheet_events_p) != 0u) {
                write_walk_vector(ts_at, probe_origin_p);
                write_walk_vector(ts_at + 3u, world);
                path_pixels[ts_at + 6u] = asuint(sample.pdf);
                path_pixels[ts_at + 7u] = groups;
                path_pixels[ts_at + 8u] = 1u | (sample.event << 2u) | ((k2_events_p & sample.event) != 0u ? (1u << 12u) : 0u);
            } else {
                path_pixels[ts_at + 8u] = 0u;
            }
        }
    }
#endif
#ifndef VORK_NO_PATH_AOV_PASSES
    if (live && extra_guides_enabled()) {
        uint ebase = extra_guide_pixel_base(slot_pixel_address(slot));
        if (camera_segment(slot) && (sample.event == REG_RAY_SPECULAR || sample.event == REG_RAY_TRANSMISSION)) {
            set_spec_hit_wait_at(ebase);
        }
        let post_depths = path_depths(slot);
        float eff_r_c = effective_closure_roughness(c);
        bool caustic_link = (post_depths.y > 0u && (sample.event == REG_RAY_TRANSMISSION || (sample.event == REG_RAY_SPECULAR && eff_r_c < EXTRA_BOUNCE_ROUGH_THRESHOLD)))
            || (post_depths.w > 0u && sample.event == REG_RAY_DIFFUSE);
        if (caustic_link) set_extra_guide_flag_at(ebase, 8u);
    }
#endif
    if (!live) { route_after_surface(slot,false,false); return; }
#ifndef VORK_NO_PATH_AOV_PASSES
    advance_layer_scatter(slot, layer_class_for_event(sample.event));
#endif
    store_scatter_depths(slot,path_depths(slot),sample.event);
    path_pixels[column_address(PathColumn.LightGroups,slot)]=groups;
    path_pixels[column_address(PathColumn.PreviousPdf,slot)]=asuint(sample.pdf);
    path_pixels[column_address(PathColumn.RayEvent,slot)]=sample.event | (replay_lamps ? lamp_replay_event : 0u);
    path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(REG_FP32_MAX);
    if (replay_lamps || has_media() || path_words[mesh_emitters()]>0u || path_settings.implicit.y>0u)
        store_vector(PathColumn.LastWorldX,slot,world);
    store_vector(PathColumn.ThroughputR,slot,next);
    store_vector(PathColumn.DirectionX,slot,sample.direction);
    store_vector(PathColumn.OriginX,slot,path_origin(h,world,surface_position_error(object,world),sample.direction));
    route_after_surface(slot,true,crossed);
}

#ifdef VORK_AUTHORED_SURFACE_STAGE
// Thin callable caller: only the hit context is built before calling the
// authored material unit, and only slot/index/flags remain live across the call.
void prepare_authored_surface<P:IProgram>(uint3 dispatch_id) {
    bool exit_surface=path_settings.propagation.z==PATH_MARKER_WALK_EXIT_AUTHORED;
    uint authored_idx=dispatch_id.x;
    uint slot=path_pixels[column_address(PathColumn.AuthoredSlots,authored_idx)];
    restore_wavelength(slot);
    uint2 pixel;
    var sampler=slot_sampler(slot,pixel);
    sampler.vertex=slot_vertex(slot);
    path_camera_pixel=pixel;
    if (path_settings.pool.y>1u) path_environment_plane=sample_plane(slot);
    set_material_texture_sample_count(path_sample_count());
    let hit=load_hit(slot);
    let direction=load_vector(PathColumn.DirectionX,slot);
    float lobe_sample=exit_surface && path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]==0u ? 0. :
        path_scatter(sampler).w;
    let record=material_records[material_record(hit.object)];
    uint program_slot=record.tag.x;
    if (program_slot==0u) return;
    uint width,height; path_output.GetDimensions(width,height);
    let pixel_size=float2(2./float(width),2./float(height));
    // Forward only the SurfaceCall bank fields; authored callables reconstruct
    // attributes and differentials from triangle_id + bary_pixel themselves.
    // Skipping unused attributes, tangents, shadow_offset, and ray-differential
    // projections avoids loading 160+ unused vertex bytes per authored hit.
    let h=dielectric_point<P,PathGeometry,false,false>(PathGeometry(path_words,path_hit_buffers),hit,direction,hit.field ? pixel_size : float2(0.));
    let geometric=surface_geometric(h.v,h.entering);
#if VORK_ATTRIBUTES > 0
    SurfaceCall data={};
#else
    SurfaceCall data;
#endif
    data.bank[0]=asfloat(uint4(h.k.triangle_id,h.v.object,asuint(vork_path_wavelength)));
    data.bank[1]=float4(h.k.bary_pixel.xy,pixel_size);
    data.bank[2]=float4(-h.k.incoming,material_texture_scale);
    [ForceUnroll] for(uint i=0;i<3;i++) data.bank[3+i]=float4(h.k.normal_matrix[i],h.v.rest[i]);
    data.bank[6]=float4(geometric,0.);
    data.bank[7]=float4(h.k.material_filter,0.);
    data.bank[8]=float4(h.v.world,float(h.entering));
    data.request=uint4(record.tag.w,LOBE_PICK,asuint(lobe_sample),0u);
    uint post_flags=(uint(hit.field)<<1u)
        | uint(!exit_surface && (record.tag.z&(REG_FLAG_DARK_SOURCE|REG_FLAG_CONSTANT_PROGRAM_EMISSION|(h.entering ? REG_FLAG_NO_FRONT_EMISSION : REG_FLAG_NO_BACK_EMISSION)))==0u && material_covers_side<Unspecialized>(h.v,h.entering));
    Programs.call_surface(program_slot-1u,data);
    uint stride=path_settings.propagation.y;
    uint kind=data.request.x & 3u;
    uint lobes=kind==2u ? data.request.z : 1u;
    if (kind==3u) {
        path_surface_transfer[authored_idx]=data.request;
        path_surface_transfer[stride+authored_idx]=asuint(data.bank[0]);
        path_surface_transfer[2u*stride+authored_idx]=asuint(data.bank[1]);
        path_surface_transfer[3u*stride+authored_idx]=asuint(data.bank[2]);
    } else {
        float4 packed[PATH_CLOSURE_VEC4S];
        [ForceUnroll] for(uint i=0u;i<PATH_CLOSURE_VEC4S;++i) packed[i]=data.bank[i];
        canonicalize_dead_closure_lobes(packed);
        uint mask=0u;
        [ForceUnroll] for(uint i=0u;i<PATH_CLOSURE_VEC4S;++i) {
            uint4 row=asuint(packed[i]);
            if (any(row!=PATH_CLOSURE_DEFAULT_U4[i])) {
                mask|=1u<<i;
                path_surface_transfer[(1u+i)*stride+authored_idx]=row;
            }
        }
        if (kind==1u) {
            data.request.y=mask;
        } else if (kind==2u) {
            if (lobes<65536u) {
                data.request.z=lobes|(mask<<16u);
            } else {
                [ForceUnroll] for(uint i=0u;i<PATH_CLOSURE_VEC4S;++i) {
                    if ((mask&(1u<<i))==0u)
                        path_surface_transfer[(1u+i)*stride+authored_idx]=asuint(packed[i]);
                }
                data.request.x&=~3u;
            }
        }
        path_surface_transfer[authored_idx]=data.request;
    }
    if ((post_flags&1u)!=0u && ((post_flags&2u)!=0u || lobes>1u)) {
        // Reload hit only on this rare multi-lobe/field emission path so
        // DielectricHit is not live across the surface callable above.
        let ehit=load_hit(slot);
        let edir=load_vector(PathColumn.DirectionX,slot);
        let epixel=float2(2.)/float2(path_image_size());
        let eh=dielectric_point<P,PathGeometry>(PathGeometry(path_words,path_hit_buffers),ehit,edir,epixel);
        float4 emission=float4(0.);
        bool got_emission=false;
        if (P.mesh_request(program_slot,ehit.field ? ~0u : eh.k.triangle_id.x,
                ehit.field ? field_record(slot) : ehit.primitive,ehit.object,
#ifndef VORK_NO_PROCEDURAL_HITS
                ehit.barycentrics.x==-1. ? mul(ehit.world_to_object,float4(ehit.gaussian_point,1.)) :
#endif
                ehit.barycentrics.x<0. ? eh.v.rest : float3(ehit.barycentrics,0.),edir,
                epixel,(float3x3)ehit.world_to_object,true,emission)) {
            emission.w=1.;
            got_emission=true;
        }
        path_surface_transfer[(1u+PATH_CLOSURE_VEC4S)*stride+authored_idx]=asuint(got_emission ? emission : float4(0.));
    }
}
#endif

#ifdef VORK_PHOTON_STAGE
VORK_SURFACE_OUTLINE
void photon_surface_pass(uint slot, DielectricHit hit, HitSurface h, float3 world, float3 view,
    float3 geometric, Closure c, uint bounce, uint published, uint index_in_exposure,
    uint material, bool solid, float incident_ior, uint incident_object, float transmitted_ior,
    float3 throughput, float weight) {
    // Photon surface pass only deposits/scatters non-hair surfaces; keep curve_strand_origin dead in compute Surface.
    let is_hair=h.s.is_hair;
    h.s.is_hair=false;
    path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
    store_vector(PathColumn.TermR,slot,float3(0.));
    let pdepths=path_depths(slot);
    if(!is_hair && photon_receiver(c) && bounce>0u && dot(h.s.geometric,view)>0.) {
        bool pane_owned=false;
#ifdef VORK_PANE_CONNECTION
        // Analytic pane_connection owns parallel flat-pane sun paths with zero variance.
        let flags_at=column_address(PathColumn.FilmFlags,slot);
        if((path_pixels[flags_at]&photon_pane_sun)!=0u && pdepths.w==2u && pdepths.z==0u &&
            pane_sun_direction_match(view) &&
            any(pane_transmittance(path_origin(h,world,surface_position_error(hit.object,world),view),view)>0.)) {
            pane_owned=true;
        }
#endif
        let deposit_tags=path_pixels[column_address(PathColumn.FilmFlags,slot)]&photon_deposit_tag_mask;
        if(!pane_owned) {
            let deferred=deferred_spectrum();
            let wavelength=deferred ? -prefix_wavelength(slot) : vork_path_wavelength;
            let spectral_flux=deferred ? prefix_weight(slot).x*weight : throughput.x;
            photon_deposit(slot,hit.object,world,throughput,view,
                pdepths.w,pdepths.z,deposit_tags,wavelength,spectral_flux);
        } else if(photon_pass_index()==0u) {
            photon_feedback_pane_hit(world,deposit_tags);
        }
    }
    // Pass straight through null boundaries (smooth thin-walled sheets,
    // index-matched submerged sheets, and nonabsorbing equal-IOR solids)
    // without spending a scattering bounce, matching eye-path null crossings.
    if (!is_hair && transport_null_boundary(c, incident_ior, material, incident_object)) {
        let face = dot(h.s.geometric, view) > 0. ? h.s.geometric : geometric;
        let null_prepared = transport_prepare<Unspecialized>(c, view, true, h.s.geometric, face);
        let trans = transport_delta_transmittance(c, view, null_prepared);
        let next = throughput * trans;
        bool live = live_null_throughput(next) || (deferred_spectrum() && any(prefix_weight(slot) > float3(0.)));
        if (live) {
            let at_c = column_address(PathColumn.TransparentCount, slot);
            uint budget = connection_crossings(slot);
            live = take_crossing(budget, !c.geometry_thin_walled, hit.object);
            if (live) path_pixels[at_c] += c.geometry_thin_walled ? 1u : (1u << 16u);
        }
        if (live) {
            if (deferred_spectrum()) {
                BsdfSample null_sample = {};
                null_sample.direction = -view;
                null_sample.event = REG_RAY_TRANSMISSION;
                null_sample.mass = 1.;
                null_sample.weight = trans;
                scale_prefix(slot, weight * spectral_surface_weight(slot, c, view, h.s.geometric, face, null_sample));
            }
            store_vector(PathColumn.ThroughputR, slot, next);
            let ray = transparent_ray(h, -view, hit.t, asfloat(path_pixels[column_address(PathColumn.Maximum, slot)]), true);
            store_vector(PathColumn.OriginX, slot, ray.Origin);
            path_pixels[column_address(PathColumn.Maximum, slot)] = asuint(ray.TMax);
            route_after_surface(slot, true, true);
        } else if (tracks_optics() && path_pixels[column_address(PathColumn.OpticalCount, slot)] != 0u) {
            route_after_surface(slot, false, false);
        }
        return;
    }
    // Own smooth and low-roughness solid dielectric refraction, internal
    // reflections, and polished metallic specular reflections.
    bool dielectric=photon_dielectric(solid,c) && (path_settings.limits.w&PATH_REFRACTIVE_CAUSTICS)!=0u;
    bool reflector=!dielectric && photon_reflective_caster(material_records[material].tag.z,c);
    if(!dielectric && !reflector) {
        if(tracks_optics() && path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u)
            route_after_surface(slot,false,false);
        return;
    }
    TransportPreparation light_prepared;
    let scatter_slot=photon_spectral_bundled(slot) ? (slot>>photon_spectral_bundle_shift) : slot;
    let light_sampler=surface_sampler(uint2(scatter_slot,0x34a19u),index_in_exposure,slot_vertex(slot));
    var scatter_rnd=path_scatter(light_sampler).xyz;
    float scatter_jacobian=1.;
    // On the first interface of a smooth transmissive dielectric (e.g. water
    // or glass under high sun), Fresnel reflection can be only ~2%, starving
    // water-to-hull/wall reflective caustics. Piecewise-linearly remap random.z
    // across the Fresnel threshold with its exact Jacobian using the pass's
    // causally adapted reflection share while remaining identically unbiased.
    if(dielectric && bounce==0u && c.specular_roughness<=photon_reflective_max_roughness
        && (path_settings.limits.w&PATH_REFLECTIVE_CAUSTICS)!=0u
        && c.coat_weight<=0. && c.base_metalness<=0. && c.transmission_weight>=0.99) {
        let f_est=fresnel(abs(dot(h.s.geometric,view)),dielectric_ior(c));
        let b=photon_b0_reflect_prob();
        let a=b>0.165 ? clamp(f_est*1.08,0.015,0.35) : clamp(f_est*1.25,0.02,0.15);
        if(a<b) {
            if(scatter_rnd.z<b) {
                scatter_rnd.z=(scatter_rnd.z/b)*a;
                scatter_jacobian=a/b;
            } else {
                scatter_rnd.z=a+((scatter_rnd.z-b)/(1.-b))*(1.-a);
                scatter_jacobian=(1.-a)/(1.-b);
            }
        }
    }
    let scatter=sample_surface_event(c,view,scatter_rnd,h.s.geometric,geometric,light_prepared);
    // Straight-through visibility already accounts for a null interface.
    // The eye partition also drops ownership on encountering one.
    let transmitted=dielectric && scatter.event==REG_RAY_TRANSMISSION;
    let reflected=((dielectric && (bounce>0u || c.specular_roughness<=photon_reflective_max_roughness)) || reflector)
        && scatter.event==REG_RAY_SPECULAR && (path_settings.limits.w&PATH_REFLECTIVE_CAUSTICS)!=0u;
    if(dielectric && bounce==0u && reflected) {
        path_pixels[column_address(PathColumn.FilmFlags,slot)]|=photon_b0_dielectric_reflect;
    }
    if(transport_null_event(c,incident_ior,scatter,material,incident_object) ||
        (!transmitted && !reflected) || !any(scatter.weight>0.) || pdepths.x>=path_settings.bounces.x ||
        (transmitted && pdepths.w>=path_settings.bounces.w) ||
        (reflected && pdepths.z>=path_settings.bounces.z)) {
        if(tracks_optics() && path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u)
            route_after_surface(slot,false,false);
        return;
    }

    let wo=scatter.direction;
    let shade=light_prepared.interface_normal;
    let geom=dot(geometric,view)>=0. ? geometric : -geometric;
    let wi_geom=dot(view,geom);
    let wo_geom=dot(wo,geom);
    let wi_shade=dot(view,shade);
    let wo_shade=dot(wo,shade);
    if(wi_geom*wi_shade<=0. || wo_geom*wo_shade<=0.) {
        if(tracks_optics() && path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u)
            route_after_surface(slot,false,false);
        return;
    }
    let eta=scatter.event==REG_RAY_TRANSMISSION ? transmitted_ior/incident_ior : 1.;
    // Cap the non-physical shading-normal ratio so bumped or grazing curved
    // glass does not inject unbounded unclamped photon fireflies.
    let normal_adjoint=min(abs((wi_shade*wo_geom)/(wo_shade*wi_geom)),2.);
    let window=bounce==0u ? photon_launch_window(slot,world) : 1.;
    let adjoint=eta*eta*normal_adjoint*scatter_jacobian*window;
    let next=throughput*scatter.weight*adjoint;
    if(deferred_spectrum()) {
        let face=dot(h.s.geometric,view)>0. ? h.s.geometric : geometric;
        scale_prefix(slot,weight*adjoint*spectral_surface_weight(slot,c,view,h.s.geometric,face,scatter));
    }
    store_vector(PathColumn.ThroughputR,slot,next);
    store_vector(PathColumn.DirectionX,slot,wo);
    store_vector(PathColumn.OriginX,slot,path_origin(h,world,surface_position_error(hit.object,world),wo));
    path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(REG_FP32_MAX);
    path_pixels[column_address(PathColumn.RayEvent,slot)]=scatter.event;
    store_scatter_depths(slot,pdepths,scatter.event);
    let keep=any(next>0.) || (deferred_spectrum() && any(prefix_weight(slot)>0.));
    if(keep || (tracks_optics() && path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u))
        route_after_surface(slot,keep,scatter.event==REG_RAY_TRANSMISSION);
}
void shade_photon_surface<P:IProgram>(uint3 dispatch_id) {
    let slot=path_pixels[column_address(PathColumn.SurfaceSlots,dispatch_id.x)];
    restore_wavelength(slot);
    uint2 pixel;
    let bundle_slot=photon_spectral_bundled(slot) ? (slot & ~(photon_spectral_bundle_size-1u)) : slot;
    var sampler=slot_sampler(bundle_slot,pixel);
    sampler.vertex=slot_vertex(slot);
    path_camera_pixel=pixel;
    if (path_settings.pool.y>1u) path_environment_plane=sample_plane(slot);
    set_material_texture_sample_count(path_sample_count());
    let hit=load_hit(slot);
    let direction=load_vector(PathColumn.DirectionX,slot);
    float lobe_sample=path_scatter(sampler).w;
    uint material=material_record(hit.object);
    uint tag=material_records[material].tag.x;
    if (tag!=0u) {
        path_authored_surface_index=path_pixels[column_address(PathColumn.AuthoredIndex,slot)];
        path_authored_surface_stride=path_settings.propagation.y;
    }
    bool authored_triangle=tag!=0u && !hit.field && hit.barycentrics.x>=0.;
    uint width,height; path_output.GetDimensions(width,height);
    var h=dielectric_point<P,PathGeometry>(PathGeometry(path_words,path_hit_buffers),hit,direction,authored_triangle ? float2(0.) : float2(2./float(width),2./float(height)));
    if(!h.entering) h.face=-h.face;
    float3 geometric; bool entering; float weight;
    let rgb=path_closure_from_point<Unspecialized,P,false>(h,direction,lobe_sample,geometric,entering,weight,h);
    let index_in_exposure=sampler.index;
    uint bounce=path_progress(slot);
    uint published=bounce==0u ? connection_first_vertex : 0u;
    if (rejected_cutout(rgb.value,sampler)) {
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        store_vector(PathColumn.TermR,slot,float3(0.));
        if (!take_path_crossing(slot,false,hit.object)) {
            if(tracks_optics() && path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u)
                route_after_surface(slot,false,false);
            return;
        }
        if (!rgb.value.geometry_thin_walled && rgb.value.transmission_weight>0.) clear_fibre_pdf(slot);
        let ray=transparent_ray(h,direction,hit.t,asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]),false);
        store_vector(PathColumn.OriginX,slot,ray.Origin);
        path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(ray.TMax);
        route_after_surface(slot,true,false); return;
    }
    uint index=tracks_optics() ? path_pixels[column_address(PathColumn.Interface,slot)] : 0u;
    let at=index!=0u ? interface_at(index) : 0u;
    let decision=BoundaryDecision.read(index);
    if (decision.samples_wavelength ||
        (rgb.value.transmission_weight>0. && rgb.value.transmission_dispersion_scale>0.))
        enter_dispersive_interface(slot);
    let sampled=prepare_for_wavelength(rgb);
    var c=final_path_closure<Unspecialized>(sampled.value);
#ifdef VORK_NO_FILM
    c.thin_film_weight=0.;
#endif
    let incident=OutgoingSegment(at,0.).medium();
    let incident_ior=incident.ior;
    let solid=decision.change!=PreparedBoundary.None;
    let transmitted_ior=solid ? read_segment(at+segment_words()).ior : dielectric_material_ior(c,incident,vork_path_wavelength);
    c=dielectric_interface(c,incident_ior,solid ? asfloat(path_pixels[at+2u*segment_words()]) : c.specular_ior,transmitted_ior/incident_ior);
    if ((path_settings.sampling.w&PATH_OUTPUT_HOLDOUT)!=0u &&
        (objects[hit.object].metadata.y&REG_OBJECT_HOLDOUT)!=0u) {
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        store_vector(PathColumn.TermR,slot,float3(0.));
        if(tracks_optics() && path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u)
            route_after_surface(slot,false,false);
        return;
    }
    let incoming=load_vector(PathColumn.ThroughputR,slot);
    let throughput=incoming*weight;
    photon_surface_pass(slot,hit,h,h.v.world,-direction,geometric,c,bounce,published,index_in_exposure,
        material,solid,incident_ior,incident.object,transmitted_ior,throughput,weight);
}
#endif

void shade_opaque<P:IProgram>(uint3 dispatch_id) {
    let slots=path_settings.propagation.z==PATH_MARKER_WALK_EXIT ? PathColumn.CameraBoundarySlots : PathColumn.SurfaceSlots;
    uint offset=0u;
#ifdef VORK_METAL
    if(path_settings.metal_dispatch.x==header(PATH_QUEUE_GENERAL_SURFACE)) offset=path_pixels[header(PATH_QUEUE_BASE_SURFACE)];
#endif
    let slot=path_pixels[column_address(slots,offset+dispatch_id.x)];
    CameraEndpoint endpoint={};
    shade_surface_work<P>(slot,endpoint);
    if(endpoint.stopped) {
        // Position already wrote its own plane. Retire the slot just like
        // nominal controls so a full pool can admit the next camera rays.
        if (!position_only()) write_path_controls(slot,load_hit(slot),endpoint.world,endpoint.normal);
        route_after_surface(slot,false,false);
    }
}
void shade_surface_work<P:IProgram>(uint slot,inout CameraEndpoint endpoint) {
    HitSurface h; float3 direction;
    bool resumed_lit=path_settings.propagation.z==PATH_MARKER_RESUME_LIT;
    bool exit_surface=path_settings.propagation.z==PATH_MARKER_WALK_EXIT;
#ifdef VORK_PANE_CONNECTION
    path_pixels[pane_record(slot)+17u]=0u;
#endif
#ifdef VORK_THIN_ROUGH_SURFACE
    path_pixels[thin_sheet_record(slot)+17u]=0u;
#endif
    restore_wavelength(slot);

    uint2 pixel;
    var sampler=slot_sampler(slot,pixel);
    sampler.vertex=slot_vertex(slot);
    path_camera_pixel = pixel;
    if (path_settings.pool.y>1u) path_environment_plane = sample_plane(slot);
    set_material_texture_sample_count(path_sample_count());
    let hit=load_hit(slot);
    float3 geometric; bool entering; float weight;
    direction = load_vector(PathColumn.DirectionX,slot);
    // A spatial exit reconstructs the outward normal from the first lobe.
    // A local walk keeps the lobe chosen at this same entry point.
    float lobe_sample=exit_surface && path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]==0u ? 0. :
        path_scatter(sampler).w;
    uint bounce=path_progress(slot);
    uint material=material_record(hit.object);
    uint tag=material_records[material].tag.x;
    bool authored_triangle=!resumed_lit && tag!=0u && !hit.field && hit.barycentrics.x>=0.;
    uint width,height; path_output.GetDimensions(width,height);
    // Film samples integrate normal variation. Keep material derivatives without widening the BSDF.
    float2 pixel_footprint=authored_triangle && (exit_surface || bounce>0u || (path_settings.sampling.z & PATH_SPECULAR_AA)==0u)
        ? float2(0.) : float2(2./float(width),2./float(height));
    h=dielectric_point<P,PathGeometry>(PathGeometry(path_words,path_hit_buffers),hit,direction,pixel_footprint);
    if(!h.entering) h.face=-h.face;
    RgbClosure rgb;
    if (resumed_lit) {
        h.s={};
        h.s.front_facing=h.entering;
        h.s.geometric=surface_geometric(h.v,h.entering);
        h.s.view=-direction;
        h.s.strand=h.v.TANGENT.xyz;
        h.s.weight=1.;
        h.s.lobes=1u;
        h.s.normal=h.s.geometric;
        h.s.closure=load_lit_closure(slot,h.v.object,h.s.geometric,h.v.TANGENT.xyz);
        geometric=h.face; entering=h.entering; weight=1.;
        rgb.value=h.s.closure;
    } else {
        if (tag!=0u) {
            path_authored_surface_index=path_pixels[column_address(PathColumn.AuthoredIndex,slot)];
            path_authored_surface_stride=path_settings.propagation.y;
        }
        rgb=path_closure_from_point<Unspecialized,P,false>(h,direction,lobe_sample,geometric,entering,weight,h);
    }
    capture_guide_visibility(slot,h,bounce==0u);
    if(REG_SURFACE_CENSUS_ENABLED!=0u) {
        add_counter64(shader_errors,REG_SURFACE_PREPARED_WORD,1u);
        if(resumed_lit) add_counter64(shader_errors,REG_SURFACE_LIT_RESUME_WORD,1u);
        if(exit_surface) add_counter64(shader_errors,REG_SURFACE_WALK_EXIT_WORD,1u);
    }
    let index_in_exposure=sampler.index;
#ifdef VORK_THIN_ROUGH_SURFACE
    if (bounce == 0u) {
        let ts_init = thin_sheet_record(slot);
        path_pixels[ts_init + 8u] = 0u;
        path_pixels[ts_init + 9u] = 0u;
    }
#endif
    uint published=bounce==0u ? connection_first_vertex : 0u;
    if (!resumed_lit && !exit_surface && rejected_cutout(rgb.value,sampler)) {
        if(REG_SURFACE_CENSUS_ENABLED!=0u) add_counter64(shader_errors,REG_SURFACE_CUTOUT_WORD,1u);
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        store_vector(PathColumn.TermR,slot,float3(0.));
        if (!take_path_crossing(slot,false,hit.object)) { route_after_surface(slot,false,false); return; }
        if(has_media() && has_catcher_film() && !catcher_pass() && camera_segment(slot) &&
            (objects[hit.object].metadata.y&REG_OBJECT_CATCHER)==0u)
            path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_camera_null;
        if (!rgb.value.geometry_thin_walled && rgb.value.transmission_weight>0.) clear_fibre_pdf(slot);
        let ray=transparent_ray(h,direction,hit.t,asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]),false);
        store_vector(PathColumn.OriginX,slot,ray.Origin);
        path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(ray.TMax);
        route_after_surface(slot,true,false); return;
    }
    if(REG_SURFACE_CENSUS_ENABLED!=0u && !resumed_lit && !exit_surface)
        add_counter64(shader_errors,REG_SURFACE_ACCEPTED_WORD,1u);
    uint index=tracks_optics() ? path_pixels[column_address(PathColumn.Interface,slot)] : 0u;
    let at=index!=0u ? interface_at(index) : 0u;
    let decision=BoundaryDecision.read(index);
    if(decision.change==PreparedBoundary.Refused) {
        endpoint=CameraEndpoint(true,h.v.world,final_path_closure<Unspecialized>(rgb.value).geometry_normal);
        return;
    }
    if (decision.samples_wavelength ||
        (rgb.value.transmission_weight>0. && rgb.value.transmission_dispersion_scale>0.))
        enter_dispersive_interface(slot);
    SampledClosure sampled;
    if (resumed_lit) {
        sampled.value=rgb.value;
        h.s.closure=sampled.value;
        weight=1.;
    } else {
        sampled=prepare_for_wavelength(rgb);
    }
    var c=final_path_closure<Unspecialized>(sampled.value);
#ifdef VORK_NO_FILM
    c.thin_film_weight=0.;
#endif
#ifdef VORK_BASE_SURFACE
    c.coat_weight=0.; c.fuzz_weight=0.; c.transmission_weight=0.; c.subsurface_weight=0.;
#endif
    let incident=OutgoingSegment(at,0.).medium();
    let incident_ior=incident.ior;
    let solid=decision.change!=PreparedBoundary.None;
    let transmitted_ior=solid ? read_segment(at+segment_words()).ior : dielectric_material_ior(c,incident,vork_path_wavelength);
    c=dielectric_interface(c,incident_ior,solid ? asfloat(path_pixels[at+2u*segment_words()]) : c.specular_ior,transmitted_ior/incident_ior);
    // Only a sampled null transmission can take camera ownership past this hit.
    // End the nominal pass here when sampling cannot change the endpoint.
    let material_flags=material_records[material].tag.z;
    let holdout=(path_settings.sampling.w&PATH_OUTPUT_HOLDOUT)!=0u &&
        (objects[hit.object].metadata.y&REG_OBJECT_HOLDOUT)!=0u;
    if ((nominal_controls() || position_only()) && (h.s.is_hair || holdout ||
        (material_flags&(REG_FLAG_NO_SURFACE_SCATTER|REG_FLAG_LIT_HOOK))!=0u ||
        !transport_null_boundary(c,incident_ior,material,incident.object))) {
        if (position_only()) write_world_surface(slot,h,-direction);
        endpoint=CameraEndpoint(true,h.v.world,h.s.is_hair ? h.s.closure.geometry_normal : c.geometry_normal);
        return;
    }
    let world = h.v.world;
    if (!exit_surface && holdout) {
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        if(!catcher_pass() && camera_segment(slot)) path_pixels[column_address(PathColumn.FilmFlags,slot)]|=1u<<uint(FilmBit.Holdout);
        publish_first_outputs(slot,h,direction,lobe_sample,bounce==0u);
        store_vector(PathColumn.TermR,slot,float3(0.));
        route_after_surface(slot,false,false);
        return;
    }
    let camera_receiver=!nominal_controls() && has_media() && has_catcher_film() && !resumed_lit && !exit_surface &&
        camera_segment(slot) &&
        (objects[hit.object].metadata.y&(REG_OBJECT_CATCHER|REG_OBJECT_HOLDOUT))==REG_OBJECT_CATCHER;
    float3 prefix=0.;
    if(camera_receiver) {
        if(!catcher_pass() && frame.flags.z>0.) {
            float3 transmitted;
            for(uint k=0u;k<3u;++k) transmitted[k]=asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]);
            path_pixels[column_address(PathColumn.ForegroundCoverage,slot)]=asuint(1.-dot(transmitted,float3(1./3.)));
        }
        prefix=load_vector(PathColumn.RadianceR,slot);
        if(!catcher_pass()) store_catcher_foreground(pixel,prefix);
        store_vector(PathColumn.RadianceR,slot,float3(0.));
        path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_receiver_segment;
    }
    let incoming = load_vector(PathColumn.ThroughputR,slot);
    var throughput = exit_surface ? incoming : incoming * weight;


    uint dropped = 0u;
    let limits=scene_clamp_limits();
    let base_limit=bounce==0u ? limits.x : limits.y;
    let limit=base_limit>0. ? base_limit*asfloat(path_pixels[survival_word(slot)]) : base_limit;
    float connection_limit=limit;
    if (!exit_surface && !resumed_lit && h.s.lobes>1u && h.s.picked_leaf>=0 && h.s.picked_weight>0. && limit>0.)
        connection_limit=limit*h.s.weight/h.s.picked_weight; // compensated / physical = 1/p
    float3 emitted=float3(0.);
    let flags=material_flags;
    if (!nominal_controls() && !resumed_lit && !exit_surface && (flags & (REG_FLAG_DARK_SOURCE | (h.entering ? REG_FLAG_NO_FRONT_EMISSION : REG_FLAG_NO_BACK_EMISSION)))==0u && material_covers_side<Unspecialized>(h.v,h.entering)) {
        float4 emission;
        if ((flags & REG_FLAG_CONSTANT_PROGRAM_EMISSION)!=0u) emitted=constant_radiance(material);
        // Reuse the closure at the original shading point for single-lobe
        // and built-in surfaces. Multi-lobe and field authored hits read the
        // precomputed emission stored by prepare_authored_surface.
        else if (tag==0u || (!hit.field && h.s.lobes<=1u))
            emitted=path_spectrum(emitter_mesh_first_lobe<Unspecialized>(h),true);
#ifdef VORK_MESH_SURFACE_CALLS
        else if (P.mesh_request(tag,hit.field ? ~0u : h.k.triangle_id.x,
                hit.field ? field_record(slot) : hit.primitive,hit.object,
                #ifndef VORK_NO_PROCEDURAL_HITS
                hit.barycentrics.x==-1. ? mul(hit.world_to_object,float4(hit.gaussian_point,1.)) :
#endif
                hit.barycentrics.x<0. ? h.v.rest : float3(hit.barycentrics,0.),direction,
                float2(2.)/float2(path_image_size()),(float3x3)hit.world_to_object,true,emission))
            emitted=path_spectrum(emission.xyz,true);
#endif
        else emitted=path_spectrum(emitter_mesh_first_lobe<Unspecialized>(h),true);
    }
    if (photon_caustics_enabled()) {
        let flags_at=column_address(PathColumn.FilmFlags,slot);
        let flags_val=path_pixels[flags_at];
        let chain=flags_val&(photon_receiver_chain|photon_glass_chain|photon_reflect_chain);
        let ray_ev=path_pixels[column_address(PathColumn.RayEvent,slot)]&ray_permission_mask;
        if(((chain==photon_glass_chain && ray_ev==REG_RAY_TRANSMISSION)
            || (chain==photon_reflect_chain && ray_ev==REG_RAY_SPECULAR))
            && !hit.field && (flags&REG_FLAG_CONSTANT_PROGRAM_EMISSION)!=0u
            && path_words[mesh_emitters()]>0u && path_words[mesh_emitters()+3u+hit.instance]!=~0u
            && path_emitter_weights[1]>0. && photon_mesh_emitters_active()
            && photon_compact_mesh_emitter(hit.object,frame.photon_aperture)) {
            emitted*=photon_eye_weight_from_flags(flags_val);
        }
    }
    if(any(emitted!=float3(0.))) {
        let mis=emitter_hit_mis(slot,hit,world,geometric);
        let contribution=incoming*emitted*mis;
        if (arrival_sensor()) {
            store_camera_vector(slot,CameraPlane.Emission,contribution);
            store_camera_value(slot,CameraPlane.EmissionLength,camera_value(slot,CameraPlane.OpticalLength));
            path_pixels[camera_word(slot,CameraPlane.EmissionBounce)]=1u+bounce;
        } else {
            let response=vork_path_wavelength>0. ? spectral_factors(4u) : float3(1.);
            let contrib = clamp_sample(contribution*response,emitter_hit_limit(bounce,contribution_limits(slot)),dropped);
            store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+contrib);
#ifndef VORK_NO_PATH_AOV_PASSES
            add_light_group_radiance(slot, light_group_for_object(hit.object), contrib);
            add_direct_or_hit_layer(slot, LAYER_BUCKET_EMISSION, contrib);
#endif
        }
    }
    record_light_drops(slot,dropped);
    // Opacity and emission are resolved. A closure proved unable to scatter
    // has no light connections or continuation, irrespective of its inputs.
    if (!exit_surface && (flags&REG_FLAG_NO_SURFACE_SCATTER)!=0u) {
#ifndef VORK_NO_PATH_AOV_PASSES
        if (extra_guides_enabled()) {
            uint ebase = extra_guide_pixel_base(slot_pixel_address(slot));
            record_spec_hit_distance_at(ebase, hit.t);
            if (camera_segment(slot)) record_primary_roughness_at(ebase, h);
            record_bounce_guide_values_at(ebase, float3(0.), h.s.closure.geometry_normal);
        }
#endif
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        store_vector(PathColumn.TermR,slot,throughput);
        publish_first_outputs(slot,h,direction,lobe_sample,bounce==0u);
        finish_direct_guides(slot,h,float3(0.));
        route_after_surface(slot,false,false);
        return;
    }
    let lit_hook=!resumed_lit && !exit_surface && (flags&REG_FLAG_LIT_HOOK)!=0u;
    if (!lit_hook && !exit_surface && h.s.is_hair) {
#ifdef VORK_THIN_ROUGH_SURFACE
        path_pixels[thin_sheet_record(slot) + 8u] = 0u;
        path_pixels[thin_sheet_record(slot) + 9u] = 0u;
#endif
        float3 ha = float3(0.);
        bool need_bounce_hair = false;
#ifndef VORK_NO_PATH_AOV_PASSES
        uint hair_ebase = 0u;
        if (extra_guides_enabled()) {
            hair_ebase = extra_guide_pixel_base(slot_pixel_address(slot));
            record_spec_hit_distance_at(hair_ebase, hit.t);
            set_extra_guide_flag_at(hair_ebase, 32u);
            if (camera_segment(slot)) record_primary_roughness_at(hair_ebase, h);
            need_bounce_hair = !bounce_guide_recorded_at(hair_ebase);
        }
#endif
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]=asuint(connection_limit);
        store_vector(PathColumn.TermR,slot,throughput);
        publish_first_outputs(slot,h,direction,lobe_sample,bounce==0u);
#ifdef VORK_INLINE_FIRST_GUIDES
        let need_hair_guides = need_bounce_hair || prepare_first_guides;
#else
        let need_hair_guides = need_bounce_hair;
#endif
        if (need_hair_guides) {
            ha = strand_world(h.s.hair0,h.s.hair1,h.s.strand,h.s.geometric,-direction,float3(1.));
#ifndef VORK_NO_PATH_AOV_PASSES
            if (need_bounce_hair) {
                float3 tint = bounce > 0u ? incoming : float3(1.);
                record_bounce_guide_values_at(hair_ebase, tint * ha, h.s.closure.geometry_normal);
            }
#endif
#ifdef VORK_INLINE_FIRST_GUIDES
            if (prepare_first_guides) finish_direct_guides(slot,h,ha);
#endif
        }
        RgbFibre rgb={h.s.hair0,h.s.hair1};
        if(deferred_spectrum()) scale_prefix(slot,weight);
        queue_hair(slot,h,prepare_for_wavelength(rgb));
        return;
    }
    // Hair already has its own queue, and a subsurface exit scatters as diffuse.
    // Pack only the 19-word non-hair scatter point instead of the 193-word HitSurface.
    let orig=capture_guide_closure_originals(h.s.closure);
    ScatterPoint sp;
    sp.uv=h.v.TEXCOORD_0;
    sp.object=h.v.object;
    sp.world=h.v.world;
    sp.face=h.face;
    sp.smooth_normal=h.s.geometric;
    sp.shadow_offset=(!entering && !c.geometry_thin_walled && c.transmission_weight>0.) ? float4(0.) : h.k.shadow_offset;
    sp.surface_normal=h.s.normal;
    sp.surface_weight=h.s.weight;
    sp.thin_walled=c.geometry_thin_walled;
    scatter_surface(slot,sp,-direction,entering,lobe_sample,c,orig,
        sampler,bounce,flags,published,incident_ior,incident.object,transmitted_ior,solid,
        connection_limit,throughput,camera_receiver,prefix,weight,lit_hook,endpoint);
}

void write_surface_guides(uint slot,HitSurface h,float3 direction,float weight,bool prepared_visibility,float visibility,bool holdout,bool catcher,
    float3 precomputed_albedo=float3(-1.),bool has_metal_compensation=false,float3 precomputed_metal=float3(0.),float3 precomputed_diffuse=float3(-1.)) {
    if (!nominal_controls() && guides_enabled() && !holdout) {
        float4 albedo=0.,normal=0.;
        if(!catcher) {
            first_hit_guides<Unspecialized>(h,direction,weight,prepared_visibility,visibility,albedo,normal,
                precomputed_albedo,has_metal_compensation,precomputed_metal,precomputed_diffuse);
            let t=camera_medium_transmittance(slot);
            albedo.rgb*=t;
            normal.xyz*=dot(t,float3(1./3.));
        }
        add_sample_guides(slot,albedo,normal.xyz);
    }
}

void classify_first_camera_hit(uint slot,bool holdout,bool catcher) {
    if(has_catcher_film()) {
        path_pixels[column_address(PathColumn.FirstAccepted,slot)]=holdout ? 3u : (catcher ? 2u : 1u);
        if(catcher) {
            uint offset=0u,count=WaveActiveCountBits(true);
            if(WaveIsFirstLane()) InterlockedAdd(path_pixels[PATH_CATCHER_DISPATCH],count,offset);
            path_pixels[column_address(PathColumn.CatcherSlots,WaveReadLaneFirst(offset)+queue_lane_offset())]=slot;
        }
    }
}

#ifdef VORK_COVERAGE_FLIGHT
// Continue from the pending chord without integrating the medium a second time.
DielectricHit coverage_flight<P:IProgram>(uint slot,uint event,inout RayDesc ray,uint2 source,
    inout PropagationCall flight,inout float chord,inout float near_left,inout float remaining) {
    PropagationCycle cycle={};
    DielectricHit miss={};
    miss.t=-1.;
    for(uint steps=0u;remaining>0.;steps++) {
        if(loop_exhausted(steps,REG_FLIGHT_DISPATCH_STEPS,REG_LOOP_SITE_CLOSEST_FLIGHT)) break;
        next_flight_segment(ray,near_left,float3(1.),0u,chord,cycle,flight);
        if(flight.status!=0u) {
            if(flight.status==3u) path_boundary_error(REG_PATH_PROPAGATION_ERROR,1u);
            break;
        }
        if(frame.shadow_links.w!=0u && any(ray.Direction!=flight.direction))
            store_vector(PathColumn.LastWorldX,slot,ray.Origin);
        ray.Direction=flight.direction;
        ray.TMax=min(remaining,flight.distance);
        if(near_left<=ray.TMax) {
            ray.TMin=near_left;
            if(ray.TMax<REG_FP32_MAX) ray.TMax=asfloat(asuint(ray.TMax)+1u);
            let light=clip_to_camera_emitter(slot,true,ray);
#ifdef VORK_NO_IMPLICIT
            let hit=staged_closest_hit<P,false>(slot,event,ray,source,ray.TMin);
#else
            let hit=staged_closest_hit<P,true>(slot,event,ray,source,ray.TMin);
#endif
            if(hit.t>=0.) {
                chord=flight.distance;
                near_left=0.;
                return hit;
            }
            if(light!=~0u) break;
        }
        if(flight.distance>=remaining) break;
        near_left=max(0.,near_left-flight.distance);
        remaining-=flight.distance;
        ray.Origin+=ray.Direction*flight.distance;
        source=uint2(~0u);
    }
    return miss;
}
#endif
// Drain before a walk or another closest-hit stage can replace the hit columns.
void first_hit_outputs<P:IProgram,Coverage:IProgram,let medium:bool>(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.OutputSlots,dispatch_id.x)];
    uint width=path_image_size().x;
    uint2 xy=slot_pixel(slot);
    uint address=xy.y*width+xy.x;
    path_camera_pixel=uint2(address%width,address/width);
    let film=path_pixels[column_address(PathColumn.FilmFlags,slot)];
    let pending=medium && (film&film_pending_camera_data)!=0u;
#ifdef VORK_OPAQUE_FIRST_OUTPUTS
    let walk_coverage=false;
#else
    let walk_coverage=true;
#endif
    let object=path_pixels[column_address(PathColumn.HitObject,slot)];
    if(!pending && (film&film_inline_first_outputs)!=0u) {
        let flags=objects[object].metadata.y;
        let holdout=(flags&REG_OBJECT_HOLDOUT)!=0u;
        let catcher=!holdout && (flags&REG_OBJECT_CATCHER)!=0u && (!has_media() || (film&film_receiver_segment)!=0u);
        classify_first_camera_hit(slot,holdout,catcher);
        if(!holdout && (film&film_scattered_camera)==0u && crypto_sample_base()!=0u) {
            let count=path_image_size().x*path_image_size().y;
            film_pixels[crypto_sample_base()*count+address]=object+1u;
        }
        return;
    }
    restore_wavelength(slot);
    set_material_texture_sample_count(path_sample_count());
    var direction=load_vector(PathColumn.OutputDirX,slot);
    let output_offset=path_settings.pool.y>1u ? (PATH_BATCH_AOV_OFFSET | output_address(sample_plane(slot),address,1u)) : 1u+address*path_settings.environment.z;
    bool open_leg=false;
#ifdef VORK_COVERAGE_FLIGHT
    open_leg=pending && asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)])<0.;
#endif
    DielectricHit hit={};
    if(!open_leg) hit=load_hit(slot);
    var lobe=asfloat(path_pixels[column_address(PathColumn.OutputLobe,slot)]);
    var sampler=work_surface_sampler(slot);
    var remaining=lobe;
    float3 origin=float3(0.), throughput=float3(1.);
    uint event=film>>film_pending_ray_event_shift,transparent=0u;
    PathOccupancy<sparse_path_boundaries> state={};
    if(pending) {
        path_pixels[column_address(PathColumn.FilmFlags,slot)]&=~(film_pending_camera_data|0xff000000u);
    }
#ifdef VORK_TRIANGLE_GUIDES
    static const bool camera_fields=false;
    let camera_aovs=false;
#else
    static const bool camera_fields=true;
    let camera_aovs=path_settings.environment.z!=0u;
#endif
#ifdef VORK_NO_CAMERA_OPTICS
    let camera_optics=false;
#else
    let camera_optics=tracks_optics();
#endif
    PropagationCall flight={};
    float chord=0.,near_left=0.;
    if(pending && walk_coverage) {
#ifdef VORK_COVERAGE_FLIGHT
        flight.previous_distance=asfloat(path_pixels[flight_word(slot,FlightPlane.PreviousDistance)]);
        flight.escaped=path_pixels[flight_word(slot,FlightPlane.Escaped)]!=0u;
        near_left=asfloat(path_pixels[flight_word(slot,FlightPlane.NearClip)]);
        chord=asfloat(path_pixels[flight_word(slot,FlightPlane.Pending)])+hit.t;
#endif
        if(camera_optics) {
            state.limit=interior_row();
            state.stride=path_settings.propagation.y;
            state.path_slot=slot;
            state.spill=sparse_boundary_base(1u,state.limit,state.stride);
            let source_state=occupancy(slot);
            for(uint i=0u;i<source_state.count;i++) {
                let entry=source_state.entry(i);
                if(!state.append(entry)) { boundary_overflow(state,entry.boundary.object); state.clear(); return; }
            }
            origin=read_term(slot,REG_PATH_MEDIUM_CAMERA_ORIGIN_TERM);
        }
        throughput=read_term(slot,REG_PATH_MEDIUM_CAMERA_WEIGHT_TERM);
        transparent=connection_crossings(slot);
    }
#ifdef VORK_COVERAGE_FLIGHT
    bool trace_leg=open_leg;
    uint2 launch_source=uint2(~0u);
    if(open_leg) {
        origin=flight_vector(slot,FlightPlane.HitPoint);
        remaining=asfloat(path_pixels[flight_word(slot,FlightPlane.FarClip)]);
    }
#endif
    let g=PathGeometry(path_words,path_hit_buffers);
    bool output=!pending || !walk_coverage;
    bool prepared=false;
    PathBoundary incident=path_air(),transmitted=incident;
    var change=PreparedBoundary.None;
    // A transparent leg can evaluate once for contact and once prepared.
    // The terminal leg may additionally revisit its hit to write AOVs.
    let depth=remaining_crossings(transparent,false)+remaining_crossings(transparent,true);
    let phases=depth>(0xffffffffu-3u)/2u ? 0xffffffffu : 2u*depth+3u;
    // This loop holds every callable site of the stage, so its counter
    // advances at its test, not in the continue block (loop_bound.slang).
    uint visits=0u;
    while(!loop_exhausted(visits,phases,REG_LOOP_SITE_PENDING_CAMERA)) {
#ifdef VORK_COVERAGE_FLIGHT
        if(trace_leg) {
            RayDesc leg;
            leg.Origin=origin; leg.Direction=direction; leg.TMin=0.; leg.TMax=remaining;
            hit=coverage_flight<Coverage>(slot,event,leg,launch_source,flight,chord,near_left,remaining);
            origin=leg.Origin;
            direction=leg.Direction;
            trace_leg=false;
        }
#endif
        if(pending && hit.t<0.) break;
        visits++;
        let table_hit=material_records[material_record(hit.object)].tag.x==0u;
        let flags=objects[hit.object].metadata.y;
        let holdout=(flags&REG_OBJECT_HOLDOUT)!=0u;
        let catcher=(flags&REG_OBJECT_CATCHER)!=0u && !holdout && (pending || !has_media() || (film&film_receiver_segment)!=0u);
        bool aovs=!nominal_controls() && !holdout && camera_aovs && (pending || (film&film_scattered_camera)==0u);
        let scatter=path_scatter(sampler);
        if(pending) lobe=scatter.w;
        material_output_offset=output && aovs ? output_offset : 0u;
        float3 geometric; bool entering; float weight; HitSurface h;
        // Spectral hits fall through to first_hit_outputs even for built-in
        // materials so Surface does not retain a second RGB Closure live.
        let rgb=path_closure<Unspecialized,P,false,true>(hit,direction,lobe,geometric,entering,weight,h);
        // An independent coverage walk can arrive at a built-in after a
        // medium scatter. Preserve its guide tap across a contact query.
        float visibility=1.;
        if(table_hit && !output && camera_optics && !prepared && !nominal_controls() && path_settings.environment.w!=0u)
            visibility=first_hit_visibility<Unspecialized>(h);
        bool saved_visibility=false;
        if(!output) {
            bool straight=false;
            bool solid_crossing=false;
            RayDesc ray;
            bool needs_boundary=camera_optics && !prepared;
            bool evaluate_coverage=!needs_boundary;
            if(needs_boundary) {
                // Compute the submerged continuation before the contact walk. The
                // full material result need not survive a contact material call.
                ray=transparent_ray(h,direction,hit.t,remaining,true);
                float3 contact_error;
                let crossing=prepare_evaluated_crossing<Coverage,true>(g,hit,origin,direction,event,Lobe(LOBE_PICK,lobe),state,incident,transmitted,change,h,contact_error);
                if(crossing==CrossingResult.Exhausted) break;
                throughput*=boundary_attenuation(incident,hit.t);
                if(crossing==CrossingResult.Surface) {
                    if(!table_hit) { prepared=true; continue; }
                    evaluate_coverage=true;
                    saved_visibility=true;
                }
                solid_crossing=crossing==CrossingResult.Matched;
                if(solid_crossing || any(contact_error>float3(0.)))
                    ray=transparent_ray(h,direction,hit.t,remaining,!solid_crossing,contact_error);
            }
            if(evaluate_coverage) {
                let incident_ior=boundary_ior(incident);
                let incident_owner=boundary_medium_owner(incident);
                var c=prepare_for_wavelength(rgb).value;
                c=boundary_closure(final_path_closure<Unspecialized>(c),incident,transmitted,change!=PreparedBoundary.None);
                let cutout=rejected_cutout(c,sampler);
                if(!cutout && !h.s.is_hair && (material_records[material_record(hit.object)].tag.z&REG_FLAG_LIT_HOOK)==0u
                    && ((path_settings.sampling.w&PATH_OUTPUT_HOLDOUT)==0u || (objects[hit.object].metadata.y&REG_OBJECT_HOLDOUT)==0u)
                    && transport_null_boundary(c,incident_ior,material_record(h.v.object),incident_owner)) {
                    let view=-direction;
                    let face=dot(h.s.geometric,view)>0. ? h.s.geometric : geometric;
                    let proposal=transport_prepare<Unspecialized>(c,view,true,h.s.geometric,face);
                    bool continuous;
                    let sample=transport_sample<true>(c,view,scatter.xyz,proposal,continuous);
                    straight=sample.event==REG_RAY_TRANSMISSION;
                    solid_crossing=straight && !c.geometry_thin_walled;
                    if(straight) {
                        throughput=(throughput*weight)*sample.weight;
                        if(!live_null_throughput(throughput)) break;
                    }
                }
                if(!cutout && !straight) {
                    output=true;
                    if(aovs && !table_hit) continue;
                } else {
                    finish_crossing(state,change,straight);
                    ray=transparent_ray(h,direction,hit.t,remaining,straight);
                }
            }
            if(!output) {
                prepared=false;
                origin=ray.Origin;
                remaining=ray.TMax;
                if(remaining<=0. || !take_crossing(transparent,solid_crossing,hit.object)) break;
                if(straight) event=REG_RAY_TRANSMISSION;
                sampler.vertex++;
                uint2 source=uint2(~0u);
                if(!hit.field && hit.barycentrics.x<0.) {
                    source=gaussian_launch_source(g,hit.instance,hit.primitive,hit.object);
                }
#ifdef VORK_COVERAGE_FLIGHT
                chord=max(0.,chord-hit.t-length(ray.Origin-h.v.world));
                launch_source=source;
                trace_leg=true;
#else
                let light_source=clip_to_camera_emitter(slot,true,ray);
                hit=staged_closest_hit<Coverage,camera_fields>(slot,event,ray,source);
                if(light_source!=~0u && hit.t<0. && !hit.field) {
                    break;
                }
#endif
                continue;
            }
        }
        if(!pending) classify_first_camera_hit(slot,holdout,catcher);
        if(pending || (film&film_scattered_camera)==0u) {
            if(!holdout && crypto_sample_base()!=0u) {
                let count=path_image_size().x*path_image_size().y;
                film_pixels[crypto_sample_base()*count+address]=hit.object+1u;
            }
            if(!pending) write_surface_guides(slot,h,direction,weight,saved_visibility,visibility,holdout,catcher);
        }
        break;
    }
    state.clear();
}

// Fold the full-scene sample and its catcher-only reference into separate sums.
void resolve_catcher_film(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.FinishSlots,dispatch_id.x)];
    uint2 size=path_image_size();
    uint2 position=slot_pixel(slot);
    uint pixel=position.y*size.x+position.x;
    uint2 xy=uint2(pixel%size.x,pixel/size.x);
    uint first=path_pixels[column_address(PathColumn.FirstAccepted,slot)];
    bool reference=catcher_pass();
    let flags=path_pixels[column_address(PathColumn.FilmFlags,slot)];
    bool invalid=(flags&film_invalid)!=0u;
    bool stalled=has_authored_flight && (flags&film_stalled)!=0u;
    float4 value=path_output[xy];
    if(first==2u && !reference) {
        // These first-hit inputs are dead after the full path. Keep its result
        // until the reference finishes so either half can invalidate the pair.
        store_vector(PathColumn.OutputDirX,slot,value.rgb);
        path_pixels[column_address(PathColumn.OutputLobe,slot)]=uint(invalid || !all(isfinite(value)))|(uint(stalled)<<1u);
        path_output[xy]=0.;
        return;
    }
    float4 lit=0., baseline=0., background=float4(0.,0.,0.,1.);
    if(reference) {
        let prior=path_pixels[column_address(PathColumn.OutputLobe,slot)];
        invalid=invalid || (has_authored_flight ? (prior&1u)!=0u : prior!=0u) || !all(isfinite(value));
        if(has_authored_flight) stalled=stalled || (prior&2u)!=0u;
        lit=float4(film_radiance(slot,load_vector(PathColumn.OutputDirX,slot)),1.);
        baseline=float4(film_radiance(slot,value.rgb),1.);
        if(frame.flags.z==0.) background.rgb=load_vector(PathColumn.CatcherBackgroundR,slot);
        invalid=invalid || !all(isfinite(background)) || !all(isfinite(lit)) || !all(isfinite(baseline));
        value=float4(0.,0.,0.,float(frame.flags.z==0.));
        if(has_media()) {
            if(frame.flags.z>0.) value.w=asfloat(path_pixels[column_address(PathColumn.ForegroundCoverage,slot)]);
            value.rgb=catcher_foreground(xy);
        }
    } else if(first!=1u && (path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_scattered_camera)==0u) baseline.w=1.;
    if(!commit_film_sample(slot,xy,value,invalid,stalled)) {lit=0.;baseline=0.;background=0.;}
    path_output[xy]=value;
    let cb = pixel * path_catcher_stride();
    if(uint(frame.temporal.x)>0u) {
        lit+=path_catcher[cb];
        baseline+=path_catcher[cb+1u];
        background+=path_catcher[cb+2u];
    }
    path_catcher[cb]=lit;
    path_catcher[cb+1u]=baseline;
    path_catcher[cb+2u]=background;
    float3 ratio=select(baseline.rgb!=float3(0.),lit.rgb/select(baseline.rgb!=float3(0.),baseline.rgb,float3(1.)),float3(1.));
    float3 result=lerp(float3(1.),ratio,lit.w/max(baseline.w,1.));
    for(uint c=0u;c<3u;++c) film_pixels[(path_settings.matte.x+c)*size.x*size.y+pixel]=asuint(result[c]);
}

float3 read_term(uint slot,uint term) {
    uint base=result_address(slot,term);
    return asfloat(uint3(path_pixels[base],path_pixels[base+1u],path_pixels[base+2u]));
}
// Keep visibility and the unattenuated response separate so shadow traversal
// sees the same unit input for every receiver, including dark lobes.
static uint lit_slot;
static uint lit_visibility_index;
static uint lit_world_count;
static bool lit_queued;
void save_receiver_lighting(uint slot,SurfaceLighting input) {
    let at=open_lighting_address(slot);
    write_walk_vector(at+lit_receiver_color,input.color);
    write_walk_vector(at+lit_receiver_direct,input.direct);
    path_pixels[at+lit_receiver_visibility_count]=lit_visibility_index;
    path_pixels[at+lit_receiver_world_count]=lit_world_count;
#ifdef VORK_PATH_LIT_DIRECTION
    write_walk_vector(at+lit_receiver_direction,input.direct_direction);
#endif
}
void resolve_receiver_lighting(uint slot,inout SurfaceLighting input) {
    let at=open_lighting_address(slot);
    float3 direct=0.;
    for(uint i=0u;i<path_pixels[at+lit_receiver_visibility_count];i++)
        direct+=walk_vector(at+lit_receiver_words+3u*i)*read_term(slot,i);
    input.color=walk_vector(at+lit_receiver_color)+direct;
    for(uint i=0u;i<path_pixels[at+lit_receiver_world_count];i++)
        input.color+=read_term(slot,lighting_term_count()-path_settings.receiver.z-1u-i);
    input.direct=walk_vector(at+lit_receiver_direct)+direct;
#ifdef VORK_PATH_LIT_DIRECTION
    input.direct_direction=walk_vector(at+lit_receiver_direction);
#endif
}
// Glossy World taps are non-hair. Keep only the origin inputs across lighting,
// retaining the original offset because each lobe can change transmission.
static ScatterPoint lit_point;
static float4 lit_offset;
static bool lit_entering;
struct LitVisibility : IShadows {
#ifdef VORK_NATIVE_CURVES
    static float3 curve_origin(uint object,uint strand,float3 world,float3 error,float3 outward,float3 direction) {
        return curve_strand_origin(path_scene,PathGeometry(path_words,path_hit_buffers),object,strand,world,error,outward,direction);
    }
#endif
    static const bool probe_rays=true;
    static bool probe_visible(float3 world,float3 normal,float3 error,float3 probe) {return true;}
    static const bool subsurface=true;
    static float thickness(uint object,float3 world,float3 direction) {return subsurface_exit(path_scene,object,world,direction);}
    static uint sample_count() {return path_sample_count();}
    static uint integration_count(uint index,out float3 normalization) {normalization=float3(1.);return 1u;}
    static float3 integration_sample(uint tap,inout uint index,inout float3 world) {return float3(1.);}
    override static bool sample_glossy_world(Surface surface) {
        // Origin correction depends on the current lobe's thin-wall and transmission state.
        lit_point.smooth_normal=surface.geometric;
        lit_point.thin_walled=surface.closure.geometry_thin_walled;
        let internal=!lit_entering && !lit_point.thin_walled && surface.closure.transmission_weight>0.;
        lit_point.shadow_offset=internal ? float4(0.) : lit_offset;
        return path_settings.receiver.y!=0u && (any(frame.radiance.xyz!=float3(0.)) || frame.environment.x>0.);
    }
    override static bool defer_world(float3 world,float3 error,float3 direction,float3 weight,float3 radiance) {
        let contribution=has_authored_flight ? weight : weight*radiance;
        if(!any(contribution!=float3(0.))) return false;
        let term=lighting_term_count()-path_settings.receiver.z-1u-lit_world_count++;
        save_term(result_id(lit_slot,term),float3(0.));
        let origin=path_origin(lit_point,world,error,direction);
        uint kind=REG_RAY_SPECULAR|world_receiver_connection_bit;
#ifdef VORK_METAL_CURVES
        if(objects[lit_point.object].padding.x==~0u) kind|=curve_origin_connection_bit;
#endif
        let segment=outgoing_segment(lit_slot,lit_point.smooth_normal,direction,REG_FP32_MAX);
        OpaqueConnection connection={origin,direction,REG_FP32_MAX,kind,~0u,contribution,segment};
        queue_connection(lit_slot,term,connection,true);
        return true;
    }
    override static void record_direct(float3 contribution) {
        if(lit_queued) write_walk_vector(open_lighting_address(lit_slot)+lit_receiver_words+3u*(lit_visibility_index-1u),contribution);
    }
    static float3 visibility_direction(float3 world,float3 normal,LightValues record,uint light,float3 direction,float distance,float3 error,uint index,uint count,bool fibre=false) {
        let flags=lights[light].shadow_offsets[REG_LIGHT_RAY_WORD];
        bool shadowed=(flags&REG_LIGHT_RAY_SHADOWED)!=0u;
        let segment=outgoing_segment(lit_slot,lit_point.smooth_normal,direction,distance);
        lit_queued=false;
        if (!shadowed && !has_media() && segment.owner==0u && !has_authored_flight && !has_shadow_skip_solids()) return float3(1.);
        uint term=lit_visibility_index++;
        lit_queued=true;
        save_term(result_id(lit_slot,term),float3(0.));
        let origin=surface_ray_origin(world,error,normal,direction);
        let ray=surface_ray_connection(origin,world,direction,distance);
        let groups=(flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u ? ~0u : lights[light].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
        OpaqueConnection connection={origin,ray.xyz,ray.w,shadowed ? REG_RAY_SHADOW : 0u,groups,float3(1.),segment};
        queue_connection(lit_slot,term,connection,true);
        return float3(0.);
    }
};
// The mesh lit callable takes a hit identity plus the vertex values which
// its caller overrides. Ray, triangle and field records already survive Shadow.
void save_lit_point(uint slot,HitSurface h) {
    let at=open_lighting_address(slot);
    write_walk_vector(at+lit_receiver_normal,h.s.normal);
    path_pixels[at+lit_receiver_opacity]=asuint(h.s.closure.geometry_opacity);
    path_pixels[at+lit_receiver_front_facing]=uint(h.s.front_facing);
    write_walk_vector(at+lit_receiver_world,h.v.world);
    write_walk_vector(at+lit_receiver_rest,h.v.rest);
    write_walk_vector(at+lit_receiver_tangent,h.v.TANGENT.xyz);
}
HitSurface receiver_point<P:IProgram>(uint slot,DielectricHit hit,float3 direction,float2 pixel) {
    let at=open_lighting_address(slot);
    HitSurface h={};
#ifdef VORK_MESH_SURFACE_CALLS
    if(P.mesh_lit_call()) {
        h.v.object=hit.object;
        h.v.world=walk_vector(at+lit_receiver_world);
        h.v.rest=walk_vector(at+lit_receiver_rest);
        h.v.TANGENT.xyz=walk_vector(at+lit_receiver_tangent);
        h.k.incoming=-direction;
        h.k.triangle_id=hit.field ? uint2(~0u) : uint2(hit.instance,hit.primitive);
        h.k.bary_pixel=float4(hit.field ? float2(0.) : hit.barycentrics,pixel);
        if(!hit.field && hit.barycentrics.x<0.) {
            let geometry=PathGeometry(path_words,path_hit_buffers);
            let kind=hit_geometry_kind(geometry,instance_hit_record(geometry,hit.instance));
            h.k.triangle_id.x=callable_instance(hit.instance,kind);
            h.k.bary_pixel.xy=kind==REG_HIT_KIND_CURVE ? float2(hit.barycentrics.y,0.) : float2(0.);
        }
        h.k.normal_matrix=hit.field ? float3x3(hit.field_hit.local,hit.field_hit.normal,hit.field_hit.shading_normal) : (float3x3)hit.world_to_object;
    } else
#endif
    {
        h=dielectric_point<P,PathGeometry>(PathGeometry(path_words,path_hit_buffers),hit,direction,pixel);
        h.s.geometric=surface_geometric(h.v,h.entering);
    }
    h.s.normal=walk_vector(at+lit_receiver_normal);
    h.s.closure.geometry_opacity=asfloat(path_pixels[at+lit_receiver_opacity]);
    h.s.front_facing=path_pixels[at+lit_receiver_front_facing]!=0u;
    return h;
}
// Lighting production: the one place a lit receiver's closure and lighting
// are evaluated. It records visibility requests for Shadow Trace and stores
// the receiver point and its unshadowed lighting for resolve_lit.
void record_lit<P:IProgram>(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.BoundarySlots,dispatch_id.x)];
    restore_wavelength(slot);
    path_camera_pixel=slot_pixel(slot);
    if (path_settings.pool.y>1u) path_environment_plane=sample_plane(slot);
    let object=path_pixels[column_address(PathColumn.HitObject,slot)];
    let flags=material_records[material_record(object)].tag.z;
    lit_slot=slot;
    lit_visibility_index=0u;
    lit_world_count=0u;
    let direction=load_vector(PathColumn.DirectionX,slot);
    set_material_texture_sample_count(path_sample_count());
    let hit=load_hit(slot);
    let pixel=2./float2(path_image_size());
    let h=dielectric_surface<Unspecialized,P,PathGeometry,false>(PathGeometry(path_words,path_hit_buffers),hit,direction,pixel,Lobe(0u,0.));
    save_lit_point(slot,h);
    // A hook that ignores RGB reads only the stored point.
    if((flags&REG_FLAG_LIT_IGNORES_RGB)!=0u) return;
    Surface first=h.s;
    let seed=pixel_hash(path_pixels[column_address(PathColumn.Rng,slot)]+slot_vertex(slot));
    let site=hit_site(h.v,h.k,h.face,uint2(seed,pixel_hash(seed)),slot_sample(slot),true);
    lit_point.object=h.v.object;
    lit_point.face=h.face;
    lit_point.smooth_normal=h.s.geometric;
    lit_offset=h.k.shadow_offset;
    lit_entering=h.entering;
    save_receiver_lighting(slot,lit_input<Unspecialized,LitVisibility,P,true,false>(h.v,h.entering,h.k,h.s,site,first));
}
// The authored hook resolve reads only what record_lit stored and Shadow
// Trace resolved; it evaluates no closure or lighting of its own.
void resolve_lit<P:IProgram>(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.BoundarySlots,dispatch_id.x)];
    restore_wavelength(slot);
    path_camera_pixel=slot_pixel(slot);
    if (path_settings.pool.y>1u) path_environment_plane=sample_plane(slot);
    let object=path_pixels[column_address(PathColumn.HitObject,slot)];
    let flags=material_records[material_record(object)].tag.z;
    let direction=load_vector(PathColumn.DirectionX,slot);
    set_material_texture_sample_count(path_sample_count());
    let h=receiver_point<P>(slot,load_hit(slot),direction,2./float2(path_image_size()));
    Surface first=h.s;
    first.closure.emission_luminance=0.;
#ifdef VORK_LIT_DIRECTION
    SurfaceLighting input=SurfaceLighting(float3(0.),first.closure.geometry_opacity,float3(0.),float3(0.));
#else
    SurfaceLighting input=SurfaceLighting(float3(0.),first.closure.geometry_opacity,float3(0.));
#endif
    if((flags&REG_FLAG_LIT_IGNORES_RGB)==0u) resolve_receiver_lighting(slot,input);
    let result=P.apply_lit(h.v,first,h.k,input);
    RgbClosure rgb={surface_response<Unspecialized>(result).closure};
    // Both lit dispatch ABIs clear transmission. Lighting uses the wavelength at arrival.
    let sampled=prepare_for_wavelength(rgb);
    let response=sampled.value.emission_color*sampled.value.emission_luminance;
    let sensor=arrival_sensor() ? load_vector(PathColumn.TermR,slot) : (vork_path_wavelength>0. ? spectral_factors(4u) : float3(1.));
    uint dropped=0u;
    uint published=path_pixels[column_address(PathColumn.ConnectionMask,slot)];
    let limits=contribution_limits(slot);
    let limit=(published>>connection_first_vertex_shift)!=0u ? limits.x : limits.y;
    store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+
        clamp_sample(load_vector(PathColumn.ThroughputR,slot)*response*sensor,limit,dropped));
    record_light_drops(slot,dropped);
    if((flags&REG_FLAG_TERMINAL_LIT)==0u) {
        store_lit_closure(slot,sampled.value);
        append_boundary(round_words+PATH_QUEUE_SURFACE,PathColumn.SurfaceSlots,slot);
    } else route_after_surface(slot,false,false);
}
float3 published_term(uint slot,uint term,uint mask) {
    if((mask&(1u<<term))==0u) return float3(0.);
    return read_term(slot,term);
}
float3 published_family<let First:uint,let Count:uint>(uint slot,uint published) {
    float3 value=published_term(slot,First,published);
    [ForceUnroll] for(uint k=1u;k<Count;++k) value+=published_term(slot,First+k,published);
    return value;
}
void weight_vertex_arrivals(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.SurfaceSlots,dispatch_id.x)];
    uint dropped=0u;
    uint published=path_pixels[column_address(PathColumn.ConnectionMask,slot)];
    let limit=(published>>connection_first_vertex_shift)!=0u ? scene_clamp_limits().x : scene_clamp_limits().y;
    if((published&surface_connection_mask)==0u && !arrival_sensor()) return;
    if (spectral_camera()) restore_wavelength(slot);
    if (arrival_sensor()) {
        uint saved=path_pixels[camera_word(slot,CameraPlane.EmissionBounce)];
        if (saved!=0u) {
            let emitted=camera_vector(slot,CameraPlane.Emission)*arrival(slot,camera_value(slot,CameraPlane.EmissionLength));
            let term=clamp_sample(emitted,emitter_hit_limit(saved-1u,scene_clamp_limits()),dropped);
            store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+term);
        }
        // Lit publishes no surface terms. Retain its sensor response in their
        // weight column until the material stage consumes the hook output.
        uint film=column_address(PathColumn.FilmFlags,slot);
        const uint pending=1u<<uint(FilmBit.PendingLitArrival);
        if((path_pixels[film]&pending)!=0u) {
            store_vector(PathColumn.TermR,slot,arrival(slot,camera_value(slot,CameraPlane.OpticalLength)));
            path_pixels[film]&=~pending;
        }
        uint terms=published&surface_connection_mask;
        while(terms!=0u) {
            uint term=uint(firstbitlow(terms));
            terms&=terms-1u;
            if(has_authored_flight && (published&(1u<<(term+surface_flight_bit_offset)))!=0u) continue;
            let v=read_term(slot,term);
            if (any(v!=float3(0.))) {
                let distance=term<REG_PATH_ENVIRONMENT_BASE ? camera_value(slot,uint(CameraPlane.LightLength)+term-REG_PATH_ANALYTIC_BASE)
                    : (term<REG_PATH_MESH_BASE ? REG_FP32_MAX : camera_value(slot,term<REG_PATH_FIELD_BASE ? CameraPlane.MeshLength : CameraPlane.FieldLength));
                save_term(result_id(slot,term),v*arrival(slot,distance));
            }
        }
    } else store_vector(PathColumn.TermR,slot,load_vector(PathColumn.TermR,slot)*film_response());
    record_light_drops(slot,dropped);
}
void resolve_vertex(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.SurfaceSlots,dispatch_id.x)];
    uint dropped=0u;
    uint conn_lg = light_group_count() != 0u ? path_pixels[column_address(PathColumn.ConnectionGroups,slot)] : 0x3fffffffu;
    bool track_layers = has_lighting_passes();
    uint lstate = track_layers ? load_layer_state(slot_pixel_address(slot)) : 0u;
    uint v_cls = (lstate >> 5u) & 7u;
    uint v_scat = (lstate >> 8u) & 3u;
#ifdef VORK_PANE_CONNECTION
    let at=pane_record(slot);
    let requests=path_pixels[at+17u];
    if(requests!=0u) restore_wavelength(slot);
    if((requests&1u)!=0u && any(pane_transmittance(walk_vector(at),walk_vector(at+3u))>0.))
        path_pixels[column_address(PathColumn.FilmFlags,slot)]|=1u<<uint(FilmBit.PaneEntry);
    if((requests&2u)!=0u) {
        let value=walk_vector(at+12u)*pane_transmittance(walk_vector(at+6u),walk_vector(at+9u));
        let contribution=clamp_sample(value,asfloat(path_pixels[at+15u]),dropped)*asfloat(path_pixels[at+16u]);
        store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+contribution);
        add_light_group_radiance(slot, unpack_lg(conn_lg, 0u), contribution);
        if (any(contribution > float3(0.))) set_extra_guide_flag(slot, 8u);
        if (track_layers) {
            if (v_scat == 0u) {
                let base = layer_pixel_base(slot_pixel_address(slot));
                let share = float3(path_catcher[base+10u].w, path_catcher[base+11u].w, path_catcher[base+12u].w);
                let glossy = contribution * share;
                add_classified_at(base, LAYER_CLASS_GLOSSY, true, glossy);
                add_classified_at(base, LAYER_CLASS_DIFFUSE, true, contribution - glossy);
            } else {
                add_classified(slot, v_cls, true, contribution);
            }
        }
        record_light_drops(slot,dropped);
        dropped=0u;
    }
#endif
#ifdef VORK_THIN_ROUGH_RESOLVE
    thin_sheet_resolve(slot, conn_lg, track_layers, v_cls, v_scat);
#endif
    uint published=path_pixels[column_address(PathColumn.ConnectionMask,slot)];
    if((published&surface_connection_mask)==0u && !arrival_sensor()) return;
    let limit=asfloat(path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]);
    var weight=load_vector(PathColumn.TermR,slot);
    float3 value=load_vector(PathColumn.RadianceR,slot);
    if ((published&connection_mask(REG_PATH_ANALYTIC_BASE,REG_PATH_ANALYTIC_TERMS))!=0u) {
        let like = asfloat(path_pixels[column_address(PathColumn.LampLikelihood,slot)]);
        if (track_layers) {
            let s_val = weight * published_term(slot, REG_PATH_ANALYTIC_SOURCE_TERM, published);
            let k_val = weight * published_term(slot, REG_PATH_ANALYTIC_CONTINUATION_TERM, published);
            let clamped = clamp_sample_result(s_val + k_val, limit, dropped);
            let c = clamped.value * like;
            value += c;
            add_light_group_radiance(slot, unpack_lg(conn_lg, 0u), c);
            if (clamped.valid) {
                if (v_scat == 0u) {
                    let s_c = s_val * (clamped.scale * like);
                    if (any(s_c != float3(0.))) {
                        uint lbase = layer_pixel_base(slot_pixel_address(slot));
                        float3 fd = path_catcher[lbase + 10u].rgb;
                        float3 fg = path_catcher[lbase + 11u].rgb;
                        float3 ft = path_catcher[lbase + 12u].rgb;
                        add_layer_radiance(slot, LAYER_BUCKET_DIFFUSE_DIRECT, s_c * fd);
                        add_layer_radiance(slot, LAYER_BUCKET_GLOSSY_DIRECT, s_c * fg);
                        add_layer_radiance(slot, LAYER_BUCKET_TRANSMISSION_DIRECT, s_c * ft);
                    }
                    let k_c = k_val * (clamped.scale * like);
                    if (any(k_c != float3(0.))) {
                        uint cont_cls = (lstate >> 10u) & 7u;
                        add_classified(slot, cont_cls != 0u ? cont_cls : LAYER_CLASS_DIFFUSE, false, k_c);
                    }
                } else {
                    add_classified(slot, v_cls, true, c);
                }
            }
        } else {
            let c = clamp_sample(weight*published_family<REG_PATH_ANALYTIC_BASE,REG_PATH_ANALYTIC_TERMS>(slot,published),limit,dropped) * like;
            value+=c;
            add_light_group_radiance(slot, unpack_lg(conn_lg, 0u), c);
        }
    }
    if ((published&connection_mask(REG_PATH_ENVIRONMENT_BASE,REG_PATH_EVENT_TERMS))!=0u) {
        if (track_layers) {
            let t0 = weight * published_term(slot, REG_PATH_ENVIRONMENT_BASE + 0u, published);
            let t1 = weight * published_term(slot, REG_PATH_ENVIRONMENT_BASE + 1u, published);
            let t2 = weight * published_term(slot, REG_PATH_ENVIRONMENT_BASE + 2u, published);
            let clamped = clamp_sample_result(t0 + t1 + t2, limit, dropped);
            let c = clamped.value;
            value += c;
            add_light_group_radiance(slot, light_group_env(), c);
            if (clamped.valid) {
                if (v_scat == 0u) {
                    uint hair_env = (lstate >> 13u) & 7u;
                    if (hair_env != 0u) {
                        add_classified(slot, hair_env, false, c);
                    } else {
                        add_layer_radiance(slot, LAYER_BUCKET_DIFFUSE_DIRECT, t0 * clamped.scale);
                        add_layer_radiance(slot, LAYER_BUCKET_GLOSSY_DIRECT, t1 * clamped.scale);
                        add_layer_radiance(slot, LAYER_BUCKET_TRANSMISSION_DIRECT, t2 * clamped.scale);
                    }
                } else {
                    add_classified(slot, v_cls, true, c);
                }
            }
        } else {
            let c = clamp_sample(weight*published_family<REG_PATH_ENVIRONMENT_BASE,REG_PATH_EVENT_TERMS>(slot,published),limit,dropped);
            value+=c;
            add_light_group_radiance(slot, light_group_env(), c);
        }
    }
    if ((published&connection_mask(REG_PATH_MESH_BASE,REG_PATH_EVENT_TERMS))!=0u) {
        let like = asfloat(path_pixels[column_address(PathColumn.MeshLikelihood,slot)]);
        if (track_layers) {
            let t0 = weight * published_term(slot, REG_PATH_MESH_BASE + 0u, published);
            let t1 = weight * published_term(slot, REG_PATH_MESH_BASE + 1u, published);
            let t2 = weight * published_term(slot, REG_PATH_MESH_BASE + 2u, published);
            let clamped = clamp_sample_result(t0 + t1 + t2, limit, dropped);
            let c = clamped.value * like;
            value += c;
            add_light_group_radiance(slot, unpack_lg(conn_lg, 10u), c);
            if (clamped.valid) {
                if (v_scat == 0u) {
                    uint hair_mesh = (lstate >> 16u) & 7u;
                    if (hair_mesh != 0u) {
                        add_classified(slot, hair_mesh, false, c);
                    } else {
                        add_layer_radiance(slot, LAYER_BUCKET_DIFFUSE_DIRECT, t0 * (clamped.scale * like));
                        add_layer_radiance(slot, LAYER_BUCKET_GLOSSY_DIRECT, t1 * (clamped.scale * like));
                        add_layer_radiance(slot, LAYER_BUCKET_TRANSMISSION_DIRECT, t2 * (clamped.scale * like));
                    }
                } else {
                    add_classified(slot, v_cls, true, c);
                }
            }
        } else {
            let c = clamp_sample(weight*published_family<REG_PATH_MESH_BASE,REG_PATH_EVENT_TERMS>(slot,published),limit,dropped) * like;
            value+=c;
            add_light_group_radiance(slot, unpack_lg(conn_lg, 10u), c);
        }
    }
    if ((published&connection_mask(REG_PATH_FIELD_BASE,REG_PATH_EVENT_TERMS))!=0u) {
        if (track_layers) {
            let t0 = weight * published_term(slot, REG_PATH_FIELD_BASE + 0u, published);
            let t1 = weight * published_term(slot, REG_PATH_FIELD_BASE + 1u, published);
            let t2 = weight * published_term(slot, REG_PATH_FIELD_BASE + 2u, published);
            let clamped = clamp_sample_result(t0 + t1 + t2, limit, dropped);
            let c = clamped.value;
            value += c;
            add_light_group_radiance(slot, unpack_lg(conn_lg, 20u), c);
            if (clamped.valid) {
                if (v_scat == 0u) {
                    add_layer_radiance(slot, LAYER_BUCKET_DIFFUSE_DIRECT, t0 * clamped.scale);
                    add_layer_radiance(slot, LAYER_BUCKET_GLOSSY_DIRECT, t1 * clamped.scale);
                    add_layer_radiance(slot, LAYER_BUCKET_TRANSMISSION_DIRECT, t2 * clamped.scale);
                } else {
                    add_classified(slot, v_cls, true, c);
                }
            }
        } else {
            let c = clamp_sample(weight*published_family<REG_PATH_FIELD_BASE,REG_PATH_EVENT_TERMS>(slot,published),limit,dropped);
            value+=c;
            add_light_group_radiance(slot, unpack_lg(conn_lg, 20u), c);
        }
    }
    store_vector(PathColumn.RadianceR,slot,value);
    record_light_drops(slot,dropped);
}
DielectricHit load_hit(uint slot) {
    DielectricHit hit = {};
    hit.instance = path_pixels[column_address(PathColumn.HitInstance,slot)];
    hit.object = path_pixels[column_address(PathColumn.HitObject,slot)];
    hit.primitive = path_pixels[column_address(PathColumn.HitPrimitive,slot)];
    hit.t = asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
    hit.barycentrics = asfloat(uint2(path_pixels[column_address(PathColumn.HitU,slot)],path_pixels[column_address(PathColumn.HitV,slot)]));
#if !defined(VORK_NO_PROCEDURAL_HITS) || defined(VORK_NATIVE_CURVES)
    if(hit.primitive!=~0u && hit.barycentrics.x<0.) hit.gaussian_point=load_vector(PathColumn.PointWorldX,slot);
#endif
    hit.world_to_object = (float3x4)object_normal(hit.object);
#ifndef VORK_NO_IMPLICIT
    if (hit.primitive == ~0u) {
        uint at=field_record(slot);
        hit.field=true;
        hit.field_hit.found=true;
        hit.field_hit.t=hit.t;
        hit.field_hit.local=walk_vector(PATH_FIELD_HIT_LOCAL(at));
        hit.field_hit.normal=walk_vector(at+PATH_FIELD_HIT_NORMAL);
        hit.field_hit.shading_normal=walk_vector(at+PATH_FIELD_HIT_SHADING_NORMAL);
    }
#endif
    return hit;
}
import path_boundary;

// Prepare boundary publishes one immutable pair per compact boundary-queue
// index, never per mutable path slot. Surface and its connections retain the
// pair until the round drains. Continuation edits the separate occupancy list.
uint interface_base() { return shadow_slots()+connection_term_count()*path_settings.propagation.y; }
uint segment_words() { return REG_PATH_SEGMENT_WORDS+uint((frame.medium.w&2u)!=0u); }
uint interface_stride() {
    if (tracks_optics()) return 2u*segment_words()+2u;
    if ((path_settings.sampling.z&PATH_LAMP_REPLAY)!=0u) return REG_PATH_LAMP_REPLAY_PLANES;
    return 0u;
}
uint interface_at(uint index) { return interface_base()+(index-1u)*(2u*segment_words()+2u); }
// The interface record has two exclusive owners (REG_PATH_INTERFACE_WORDS).
// Without boundary queues, lamp replay keeps its receiver state in the
// record's first REG_PATH_LAMP_REPLAY_PLANES planes, indexed by path slot,
// from Surface to the continuation's closest hit. LampReplayPlane is
// generated from the registry's LAMP_REPLAY_PLANES, the list the host sizes.
uint lamp_replay_word(uint slot,LampReplayPlane plane) {
    return interface_base()+slot*REG_PATH_LAMP_REPLAY_PLANES+uint(plane);
}
// Shared lamp hits apply only to opaque reflection, so a refracted direction
// has no weight in the replayed proposal.
FamilyLobes replay_lamp_lobes(uint slot) {
    FamilyLobes lobes={};
    lobes.weights.y=asfloat(path_pixels[lamp_replay_word(slot,LampReplayPlane.SpecularWeight)]);
    if(lobes.weights.y>0.) {
        lobes.weights.x=asfloat(path_pixels[lamp_replay_word(slot,LampReplayPlane.DiffuseWeight)]);
        lobes.roughness=asfloat(path_pixels[lamp_replay_word(slot,LampReplayPlane.Roughness)]);
        lobes.reflected=asfloat(uint3(path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedX)],
            path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedY)],path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedZ)]));
    }
    return lobes;
}
void write_segment(uint base,DielectricSegment s) {
    for(uint i=0;i<3;++i) path_pixels[base+i]=asuint(s.color[i]);
    path_pixels[base+3]=asuint(s.depth);
    path_pixels[base+4]=asuint(s.ior);
    path_pixels[base+5]=asuint(s.reference_ior);
    if((frame.medium.w&2u)!=0u) path_pixels[base+6]=s.object;
}
DielectricSegment read_segment(uint base) {
    return DielectricSegment(asfloat(uint3(path_pixels[base],path_pixels[base+1],path_pixels[base+2])),
        asfloat(path_pixels[base+3]),asfloat(path_pixels[base+4]),asfloat(path_pixels[base+5]),(frame.medium.w&2u)!=0u ? path_pixels[base+6] : ~0u);
}
void append_boundary(uint word,PathColumn column,uint slot) {
    uint first=0u, count=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(word, count, first);
    path_pixels[column_address(column,WaveReadLaneFirst(first)+queue_lane_offset())]=slot;
}
// The host admits only slots whose complete interior rows fit the binding.
// It passes the same row length it divided the binding by.
uint interior_row() {return path_settings.interiors.x;}
void store_occupancy(uint slot,PathOccupancy<sparse_path_boundaries> state) {
    path_pixels[column_address(PathColumn.OpticalCount,slot)]=state.count;
}
PathOccupancy<sparse_path_boundaries> occupancy(uint slot) {
    PathOccupancy<sparse_path_boundaries> state={};
    if(!tracks_optics()) return state;
    state.count=path_pixels[column_address(PathColumn.OpticalCount,slot)];
    state.limit=interior_row();
    state.stride=path_settings.propagation.y;
    state.path_slot=slot;
    state.spill=sparse_boundary_base(0u,state.limit,state.stride);
    return state;
}
void camera_boundary<P:IProgram>(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.CameraBoundarySlots,dispatch_id.x)];
    restore_wavelength(slot);
    let g=PathGeometry(path_words,path_hit_buffers);
    uint2 pixel=slot_pixel(slot);
    let lobe=Lobe(LOBE_PICK,path_scatter(work_surface_sampler(slot)).w);
    let solid_count=g.word(path_settings.boundaries.w-1u);
    let stride=min(solid_count,REG_CAMERA_SOLID_BATCH)*PATH_CAMERA_CROSSING_WORDS;
    let crossings=CameraBufferedCrossings(path_blockers,dispatch_id.x*stride);
    let row=interior_row();
    let occ_stride=path_settings.propagation.y;
    let state=camera_occupancy<Unspecialized,P,PathGeometry,sparse_path_boundaries,CameraBufferedCrossings>(g,path_scene,
        load_vector(PathColumn.OriginX,slot),float3(1.,0.,0.),path_settings.boundaries.xw,float2(2.)/float2(path_image_size()),path_settings.implicit.x,path_settings.implicit.y,solid_count,crossings,lobe,sparse_boundary_base(0u,row,occ_stride),row,occ_stride,slot);
    if (state.current().dispersion_scale>0.) enter_dispersive_interface(slot);
    store_occupancy(slot,state);
    path_pixels[column_address(PathColumn.CameraIor,slot)]=asuint(state.ior());
    enqueue(PathQueue.Closest,PathColumn.ClosestSlots,slot);
}
// Stored in the existing solid-interface word. A lone contact can change
// the optical owner only by adding or removing the last priority entry.
static const uint boundary_samples_wavelength=1u<<31u;
enum PreparedBoundary : uint { None, Contacts, EnterOwner, ExitOwner, Refused }
struct BoundaryDecision {
    PreparedBoundary change;
    bool samples_wavelength;

    static BoundaryDecision read(uint index) {
        let bits=index!=0u ? path_pixels[interface_at(index)+2u*segment_words()+1u] : 0u;
        return BoundaryDecision(PreparedBoundary(bits&~boundary_samples_wavelength),
                                (bits&boundary_samples_wavelength)!=0u);
    }
    void store(uint at) {
        path_pixels[at+2u*segment_words()+1u]=uint(change)
            |(samples_wavelength ? boundary_samples_wavelength : 0u);
    }
};
void route_after_surface(uint slot,bool live,bool crossed) {
#ifdef VORK_METAL_CURVES
    if(live && path_settings.propagation.z!=PATH_MARKER_WALK_EXIT
        && asfloat(path_pixels[column_address(PathColumn.HitU,slot)])==-2.) {
        path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_curve_origin;
    }
#endif
    if(live && tracks_optics()) {
        let index=path_pixels[column_address(PathColumn.Interface,slot)];
        if(index!=0u && BoundaryDecision.read(index).change!=PreparedBoundary.None) {
            append_boundary(PATH_QUEUE_COMMIT,PathColumn.CommitSlots,slot | (crossed ? 0x80000000u : 0u));
            return;
        }
    }
    if(live) enqueue(PathQueue.Closest,PathColumn.ClosestSlots,slot);
    else enqueue(PathQueue.Finish,PathColumn.FinishSlots,slot);
}
void finish_crossing(inout PathOccupancy<sparse_path_boundaries> state,PreparedBoundary change,bool crossed) {
    if((change==PreparedBoundary.EnterOwner && !crossed) || (change==PreparedBoundary.ExitOwner && crossed)) state.pop();
    else if(change==PreparedBoundary.Contacts) {
        BoundaryEvent<sparse_path_boundaries> changes={};
        changes.finish(state,crossed);
    }
}
void commit_boundary(uint3 dispatch_id) {
    uint entry=path_pixels[column_address(PathColumn.CommitSlots,dispatch_id.x)];
    uint slot=entry & 0x7fffffffu;
    bool crossed=(entry & 0x80000000u)!=0u;
    let index=path_pixels[column_address(PathColumn.Interface,slot)];
    if(index!=0u) {
        let change=BoundaryDecision.read(index).change;
        var state=occupancy(slot);
        finish_crossing(state,change,crossed);
        store_occupancy(slot,state);
    }
    enqueue(PathQueue.Closest,PathColumn.ClosestSlots,slot);
}
// Single-lobe material with proven optical fields. Geometry and side are
// reconstructed with the same operations used by triangle_surface.
bool optical_crossing(DielectricHit hit) {
    return !hit.field && hit.barycentrics.x>=0. && (material_records[material_record(hit.object)].tag.z&REG_FLAG_CONSTANT_BOUNDARY)!=0u;
}
#ifndef VORK_CONSTANT_BOUNDARY_ONLY
// Full material evaluation at a boundary crossing when optical words are not
// proven constant or when matched_interior_surface needs full closure fields.
HitSurface crossing_surface_full<P:IProgram>(PathGeometry g,DielectricHit hit,float3 direction,float2 pixel,Lobe lobe) {
    let record=material_records[material_record(hit.object)];
    var h=dielectric_point<P,PathGeometry,false,true>(g,hit,direction,pixel);
    if(record.tag.x!=0u) {
        h.s=surface_at<Unspecialized,P,false>(h.v,h.entering,-direction,h.k,lobe);
        if(!h.entering) h.face=-h.face;
        return h;
    }
    let context=surface_material_context(h.v,h.k);
    var c=material_boundary_inputs<Unspecialized>(material_record(hit.object),context);
    c.geometry_opacity=material_opacity<Unspecialized>(h.v,context);
    if((record.tag.z&REG_FLAG_VERTEX_COLOR)!=0u) c.base_color*=h.v.COLOR_0.rgb;
#ifndef VORK_NO_GLTF_TINT
    c.gltf_flags=record.tag.z&(REG_FLAG_VERTEX_COLOR|REG_FLAG_GLTF_DIELECTRIC_SPECULAR);
#endif
    h.s.closure=c;
    h.s.discarded=!material_covers_side<Unspecialized>(h.v,h.entering);
    h.s.geometric=surface_geometric(h.v,h.entering);
    h.s.lobes=1u;
    h.s.weight=1.;
    if(!h.entering) h.face=-h.face;
    return h;
}
#endif
float3 reconcile_world_point(PathGeometry g,uint slot,DielectricHit hit) {
#ifndef VORK_NO_IMPLICIT
    if(hit.field) return field_varying(hit.object,hit.field_hit).world;
#endif
    if(hit.barycentrics.x<0.) return load_vector(PathColumn.PointWorldX,slot);
    let p=boundary_triangle_positions<PathGeometry>(g,hit.instance,hit.primitive);
    let b=float3(1.-hit.barycentrics.x-hit.barycentrics.y,hit.barycentrics);
    return mul(float4(p[0]*b.x+p[1]*b.y+p[2]*b.z,1.),object_model(hit.object)).xyz;
}
RayDesc boundary_transparent_ray(BoundaryHit bh,float3 direction,float distance,float maximum,bool strand,float3 extra_error=float3(0.)) {
    let world=bh.world;
    let error=surface_position_error(bh.object,world)+extra_error;
    float3 origin;
#ifdef VORK_METAL_CURVES
    if(objects[bh.object].padding.x==~0u) {
        origin=surface_ray_origin(world,error,direction,direction);
    } else
#endif
    if(strand && bh.is_hair) {
        let outward=bh.face*select(bh.entering,1.,-1.);
#if defined(VORK_NATIVE_CURVES) && !defined(VORK_METAL_CURVES)
        if(objects[bh.object].padding.x==~0u)
            origin=curve_strand_origin(path_scene,PathGeometry(path_words,path_hit_buffers),bh.object,uint(bh.tangent_sign),world,error,outward,direction);
        else
#endif
            origin=surface_ray_origin(world,error,outward,direction);
    } else {
        origin=surface_ray_origin(world,error,bh.face,direction);
    }
    RayDesc ray;
    ray.Origin=origin;
    ray.Direction=direction;
    ray.TMin=0.;
    ray.TMax=max(0.,maximum-distance-dot(origin-world,direction));
    return ray;
}
// With one contact, unchanged ownership transmits immediately. A changed
// owner is the top entry: hold it untagged until the BSDF accepts or pops it.
bool prepare_single_boundary(inout PathOccupancy<sparse_path_boundaries> state,
    PathBoundary boundary,bool entering,PathBoundary incident,out PathBoundary transmitted) {
    transmitted=incident;
    if(!entering && incident.object==boundary.object) {
        transmitted=state.count>1u ? state.at(state.count-2u) : path_air();
        return true;
    }
    let slot=state.find(boundary.object);
    if(entering && slot==state.count) {
        let inserted=state.insert_boundary<MaterialBoundaryPriority>(boundary);
        if(inserted==state.count) {boundary_overflow(state,boundary.object);return false;}
        if(inserted+1u==state.count) transmitted=boundary;
    } else if(!entering && slot<state.count) state.remove(slot);
    return true;
}
enum CrossingResult { Surface, Submerged, Matched, Exhausted }

bool matched_interior_optical(uint object,PathBoundary incident,PathBoundary transmitted) {
    // Both sides must have the same optical properties at every wavelength.
    // Keep the occupancy transaction even when the surface itself is invisible.
    if(incident.object==~0u || transmitted.object==~0u ||
        incident.ior!=transmitted.ior || incident.dispersion_scale!=transmitted.dispersion_scale ||
        (incident.dispersion_scale>0. && incident.dispersion_abbe!=transmitted.dispersion_abbe) ||
        incident.attenuation.depth!=transmitted.attenuation.depth ||
        (incident.attenuation.depth>0. && any(incident.attenuation.color!=transmitted.attenuation.color)) ||
        boundary_medium_owner(incident)!=~0u || boundary_medium_owner(transmitted)!=~0u) return false;
    let flags=material_records[material_record(object)].tag.z;
    return (flags&(REG_FLAG_DARK_SOURCE|REG_FLAG_LIT_HOOK))==REG_FLAG_DARK_SOURCE &&
        (objects[object].metadata.y&(REG_OBJECT_CATCHER|REG_OBJECT_HOLDOUT))==0u;
}
bool matched_interior_surface(HitSurface h) {
    let c=h.s.closure;
    return !h.s.discarded && h.s.lobes<=1u && h.s.weight==1. && c.geometry_opacity==1. &&
        c.transmission_weight==1. && c.base_metalness==0. &&
        c.coat_weight==0. && c.fuzz_weight==0. && c.thin_film_weight==0. &&
        all(surface_transmission_tint(c)==float3(1.));
}
CrossingResult prepare_evaluated_crossing<P:IProgram,let full_surface:bool>(PathGeometry g,DielectricHit hit,float3 origin,float3 dir,uint event,Lobe lobe,
    inout PathOccupancy<sparse_path_boundaries> state,out PathBoundary incident,out PathBoundary transmitted,
    out PreparedBoundary change,inout HitSurface h,out float3 contact_error) {
    let tables=path_settings.boundaries.xw;
    let pixel=float2(2.)/float2(path_image_size());
    uint identity=instance_solid<PathGeometry>(g,hit.instance,tables);
    change=PreparedBoundary.None;
    contact_error=float3(0.);
    if(identity==0xffffffffu) {
        if(state.count>0u && g.word(path_settings.boundaries.w-2u)!=0u) {
            float3 face;
            reconcile_occupancy<PathGeometry,sparse_path_boundaries>(g,state,receiver_point(hit,dir,face),identity,tables);
        }
        incident=state.current();transmitted=incident;
        return CrossingResult.Surface;
    }
    if(state.count>0u && g.word(path_settings.boundaries.w-2u)!=0u)
        reconcile_occupancy<PathGeometry,sparse_path_boundaries>(g,state,h.v.world,identity,tables);
    incident=state.current();transmitted=incident;
    if(h.s.closure.geometry_thin_walled || h.s.closure.transmission_weight<=0.) return CrossingResult.Surface;
    let boundary=boundary_descriptor<Unspecialized,P,PathGeometry,true>(g,hit,dir,h,tables,pixel,true);
    let error=surface_position_error(hit.object,h.v.world);
    let changes=boundary_event<Unspecialized,P,PathGeometry,sparse_path_boundaries,true>(g,path_scene,origin,dir,hit,h.v.world,
        error,h.face,boundary,h.entering,state,tables,pixel,event,lobe);
    contact_error=changes.contact_error;
    let single=changes.count==0u;
    if(changes.exhausted || (single && !prepare_single_boundary(state,boundary,h.entering,incident,transmitted))) {
        return CrossingResult.Exhausted;
    }
    change=single ? (h.entering ? PreparedBoundary.EnterOwner : PreparedBoundary.ExitOwner) : PreparedBoundary.Contacts;
    if(!single) transmitted=changes.owner(state);
    if(incident.object==transmitted.object && incident.medium==transmitted.medium) {
        if(!single) changes.finish(state,true);
        return CrossingResult.Submerged;
    }
    if(matched_interior_optical(hit.object,incident,transmitted) && matched_interior_surface(h)) {
        finish_crossing(state,change,true);
        return CrossingResult.Matched;
    }
    return CrossingResult.Surface;
}
CrossingResult prepare_boundary_crossing<P:IProgram,let defer_contacts:bool>(PathGeometry g,uint slot,DielectricHit hit,float3 origin,float3 dir,uint event,
    inout PathOccupancy<sparse_path_boundaries> state,out PathBoundary incident,out PathBoundary transmitted,
    out PreparedBoundary change,out BoundaryHit bh,out bool deferred_contact,out float3 contact_error) {
    bh={};
    deferred_contact=false;
    contact_error=float3(0.);
    let tables=path_settings.boundaries.xw;
    let pixel=float2(2.)/float2(path_image_size());
    uint identity=instance_solid<PathGeometry>(g,hit.instance,tables);
    change=PreparedBoundary.None;
    if(identity==0xffffffffu) {
        if(state.count>0u && g.word(path_settings.boundaries.w-2u)!=0u) {
            reconcile_occupancy<PathGeometry,sparse_path_boundaries>(g,state,reconcile_world_point(g,slot,hit),identity,tables);
        }
        incident=state.current();transmitted=incident;
        return CrossingResult.Surface;
    }
    let fast_optical=optical_crossing(hit);
    bool matched_known=false;
    bool matched_surface=false;
    bool thin_or_opaque=false;
    Lobe lobe=Lobe(LOBE_PICK,0.);
    bool lobe_loaded=false;
    if(fast_optical) {
        bh=optical_boundary_hit<PathGeometry>(g,hit,dir,tables);
    } else {
#ifdef VORK_CONSTANT_BOUNDARY_ONLY
        incident=state.current();transmitted=incident;
        return CrossingResult.Surface;
#else
        lobe=Lobe(LOBE_PICK,path_scatter(work_surface_sampler(slot)).w);
        lobe_loaded=true;
        let h=crossing_surface_full<P>(g,hit,dir,pixel,lobe);
        bh.world=h.v.world;
        bh.face=h.face;
        bh.object=h.v.object;
        bh.entering=h.entering;
        bh.covers_side=!h.s.discarded;
        bh.is_hair=h.s.is_hair;
        bh.tangent_sign=h.v.tangent_metadata.y;
        thin_or_opaque=h.s.closure.geometry_thin_walled || h.s.closure.transmission_weight<=0.;
        if(!thin_or_opaque) {
            bh.boundary=boundary_descriptor<Unspecialized,P,PathGeometry,true>(g,hit,dir,h,tables,pixel,true);
            matched_known=true;
            matched_surface=matched_interior_surface(h);
        }
#endif
    }
#ifdef VORK_NO_BOUNDARY_CONTACTS
    if(defer_contacts && !thin_or_opaque && hit.t>=0.) {
        let error=boundary_search_error<PathGeometry>(g,bh.boundary.object,bh.world,surface_position_error(hit.object,bh.world),tables);
        if(boundary_contact_possible<PathGeometry>(g,bh.boundary.object,bh.world,
            error+abs(dir)*boundary_distance_error(error,bh.face,dir),tables)) {
            incident={};transmitted={};
            deferred_contact=true;
            return CrossingResult.Surface;
        }
    }
#endif
    if(state.count>0u && g.word(path_settings.boundaries.w-2u)!=0u)
        reconcile_occupancy<PathGeometry,sparse_path_boundaries>(g,state,bh.world,identity,tables);
    incident=state.current();transmitted=incident;
    if(thin_or_opaque) return CrossingResult.Surface;
#ifdef VORK_NO_BOUNDARY_CONTACTS
    if(!prepare_single_boundary(state,bh.boundary,bh.entering,incident,transmitted)) {
        return CrossingResult.Exhausted;
    }
    change=bh.entering ? PreparedBoundary.EnterOwner : PreparedBoundary.ExitOwner;
    let single=true;
#else
    let error=surface_position_error(hit.object,bh.world);
#ifndef VORK_CONSTANT_BOUNDARY_ONLY
    if(!lobe_loaded) {
        let search_error=boundary_search_error<PathGeometry>(g,bh.boundary.object,bh.world,error,tables);
        if(boundary_contact_possible<PathGeometry>(g,bh.boundary.object,bh.world,
            search_error+abs(dir)*boundary_distance_error(search_error,bh.face,dir),tables)) {
            lobe=Lobe(LOBE_PICK,path_scatter(work_surface_sampler(slot)).w);
            lobe_loaded=true;
        }
    }
#endif
    let changes=boundary_event<Unspecialized,P,PathGeometry,sparse_path_boundaries,true>(g,path_scene,origin,dir,hit,bh.world,
        error,bh.face,bh.boundary,bh.entering,state,tables,pixel,event,lobe);
    contact_error=changes.contact_error;
    let single=changes.count==0u;
    if(changes.exhausted || (single && !prepare_single_boundary(state,bh.boundary,bh.entering,incident,transmitted))) {
        return CrossingResult.Exhausted;
    }
    change=single ? (bh.entering ? PreparedBoundary.EnterOwner : PreparedBoundary.ExitOwner) : PreparedBoundary.Contacts;
    if(!single) transmitted=changes.owner(state);
#endif
    if(incident.object==transmitted.object && incident.medium==transmitted.medium) {
#ifndef VORK_NO_BOUNDARY_CONTACTS
        if(!single) changes.finish(state,true);
#endif
        return CrossingResult.Submerged;
    }
    if(matched_interior_optical(hit.object,incident,transmitted)) {
        let bflags=material_records[material_record(hit.object)].tag.z;
        bool matched;
        if(matched_known) {
            matched=matched_surface;
        } else if(fast_optical && (bflags&REG_FLAG_BOUNDARY_MATCH_KNOWN)!=0u) {
            matched=(bflags&REG_FLAG_BOUNDARY_MATCH_SURFACE)!=0u && bh.covers_side;
        } else {
#ifdef VORK_CONSTANT_BOUNDARY_ONLY
            matched=false;
#else
            if(!lobe_loaded) lobe=Lobe(LOBE_PICK,path_scatter(work_surface_sampler(slot)).w);
            let fh=crossing_surface_full<P>(g,hit,dir,pixel,lobe);
            matched=matched_interior_surface(fh);
#endif
        }
        if(matched) {
            finish_crossing(state,change,true);
            return CrossingResult.Matched;
        }
    }
    return CrossingResult.Surface;
}
void prepare_boundary_one<P:IProgram,let defer_contacts:bool>(uint id) {
    uint slot=path_pixels[column_address(PathColumn.BoundarySlots,id)];
    restore_wavelength(slot);
#ifndef VORK_CONSTANT_BOUNDARY_ONLY
    uint2 pixel=slot_pixel(slot);
    path_camera_pixel=pixel;
    if (path_settings.pool.y>1u) path_environment_plane = sample_plane(slot);
    set_material_texture_sample_count(path_sample_count());
#endif
    let g=PathGeometry(path_words,path_hit_buffers);
    let hit=load_hit(slot);
    let dir=load_vector(PathColumn.DirectionX,slot);
    var state=occupancy(slot);
    uint initial_count=state.count;
    float initial_ior=arrival_sensor() ? state.ior() : 1.;
#ifdef VORK_NO_BOUNDARY_CONTACTS
    let origin=arrival_sensor() ? load_vector(PathColumn.OriginX,slot) : float3(0.);
#else
    let origin=load_vector(PathColumn.OriginX,slot);
#endif
    PathBoundary incident,transmitted; PreparedBoundary change; BoundaryHit bh; float3 contact_error;
    bool deferred_contact=false;
    let crossing=prepare_boundary_crossing<P,defer_contacts>(g,slot,hit,origin,dir,ray_permissions(slot),state,incident,transmitted,change,bh,deferred_contact,contact_error);
    if(defer_contacts && deferred_contact) {
        // CameraBoundarySlots and PATH_QUEUE_OPAQUE_ENDPOINT are unused while
        // optics are tracked; prepare_boundary_contact drains them next.
        append_boundary(PATH_QUEUE_OPAQUE_ENDPOINT,PathColumn.CameraBoundarySlots,id);
        return;
    }
    if(arrival_sensor()) advance_optics(slot,origin+dir*hit.t,initial_ior);
    if(!has_media() || asfloat(path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)])>=0.) {
        let atten=attenuate_path_prefix(slot,incident,hit.t);
        if (any(atten!=float3(1.)))
            store_vector(PathColumn.ThroughputR,slot,load_vector(PathColumn.ThroughputR,slot)*atten);
    }
    if(crossing!=CrossingResult.Surface) {
        if (state.count!=0u || initial_count!=0u) store_occupancy(slot,state);
        if(crossing==CrossingResult.Exhausted) { invalidate_continuation(slot); return; }
        let matched=crossing==CrossingResult.Matched;
        if(matched) {
            if(!admit_null_surface(slot,hit.object,true,true,id+1u)) return;
        } else {
            clear_fibre_pdf(slot);
            if(!take_path_crossing(slot,false,hit.object)) { route_after_surface(slot,false,false); return; }
        }
        // A matched boundary follows the incoming ray across the actual facet.
        let ray=boundary_transparent_ray(bh,dir,hit.t,asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]),!matched,contact_error);
        store_vector(PathColumn.OriginX,slot,ray.Origin);
        path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(ray.TMax);
        route_after_surface(slot,true,false);
        return;
    }
    if (state.count!=0u || initial_count!=0u) store_occupancy(slot,state);
    // Prepare the optical segments at the eventual wavelength. Coverage in
    // surface shading decides whether the path actually enters spectral transport.
    let deferred=(frame.camera_program.z&32u)!=0u && vork_path_wavelength<=0. &&
        change!=PreparedBoundary.None && (incident.dispersion_scale>0. || transmitted.dispersion_scale>0.);
    if (change!=PreparedBoundary.None || deferred || state.count!=0u || arrival_sensor()) {
        if(deferred) vork_path_wavelength=prefix_wavelength(slot)*path_wavelength_scale;
        uint index=id+1u, at=interface_at(index);
        write_segment(at,path_segment(incident));
        write_segment(at+segment_words(),path_segment(transmitted));
        path_pixels[at+2u*segment_words()]=asuint(transmitted.reference_ior);
        BoundaryDecision(change,deferred).store(at);
        path_pixels[column_address(PathColumn.Interface,slot)]=index;
    }
    publish_surface(slot,hit.object);
}
void prepare_boundary<P:IProgram>(uint3 dispatch_id) {
#ifdef VORK_BOUNDARY_DEFER_CONTACTS
    prepare_boundary_one<P,true>(dispatch_id.x);
#else
    prepare_boundary_one<P,false>(dispatch_id.x);
#endif
}
void prepare_boundary_contact<P:IProgram>(uint3 dispatch_id) {
    uint id=path_pixels[column_address(PathColumn.CameraBoundarySlots,dispatch_id.x)];
    prepare_boundary_one<P,false>(id);
}

// Attenuate drains its indices before Shadow Trace fills the same list for Shadow Shade.
OutgoingSegment outgoing_segment(uint slot,float3 normal,float3 direction,float distance) {
    uint index=tracks_optics() ? path_pixels[column_address(PathColumn.Interface,slot)] : 0u;
    return OutgoingSegment(index==0u ? 0u : interface_at(index)+(dot(normal,direction)<0. ? segment_words() : 0u),distance);
}
// Track solid dielectric crossings skipped by an analytic shadow connection
// (visible_shadow:false, shadowed_by filters, or unshadowed lights). Signed
// crossing counts make endpoint membership invariant to hardware BVH hit order.
static const uint shadow_solid_batch = 8u;
struct ShadowSolidEntry {
    uint solid;
    uint medium;
    float ior;
#ifndef VORK_UNIT_BOUNDARY_IOR
    float reference_ior;
    float specular_weight;
#endif
    float dispersion_scale;
    float dispersion_abbe;
    int depth;
    uint rank;
    float enter_t;
};
bool shadow_connection_skips_object(uint cand_object, uint mask, uint groups) {
    if (mask == 0u) return true;
    if ((objects[cand_object].metadata.y & REG_RAY_SHADOW) == 0u) return true;
    return groups != ~0u && !links_intersect(objects[cand_object].metadata.x, groups);
}
bool shadow_solid_before(ShadowSolidEntry a, ShadowSolidEntry b) {
    let pa = MaterialBoundaryPriority.priority(a.medium);
    let pb = MaterialBoundaryPriority.priority(b.medium);
    if (pa != pb) return pa < pb;
    let a_new = a.enter_t >= 0.;
    let b_new = b.enter_t >= 0.;
    if (a_new != b_new) return !a_new;
    if (!a_new) return a.rank < b.rank;
    if (a.enter_t != b.enter_t) return a.enter_t < b.enter_t;
    return a.solid < b.solid;
}
ShadowSolidEntry shadow_solid_from_boundary(PathBoundary b, int depth, uint rank, float enter_t) {
    ShadowSolidEntry s = {};
    s.solid = b.object;
    s.medium = b.medium;
    s.ior = b.ior;
#ifndef VORK_UNIT_BOUNDARY_IOR
    s.reference_ior = b.reference_ior;
    s.specular_weight = b.specular_weight;
#endif
    s.dispersion_scale = b.dispersion_scale;
    s.dispersion_abbe = b.dispersion_abbe;
    s.depth = depth;
    s.rank = rank;
    s.enter_t = enter_t;
    return s;
}
// Keep the lowest remaining identities. The largest admitted ID can only
// decrease, so every retained solid has seen all its crossings in this walk.
void shadow_solid_add(ShadowSolidEntry entry, inout ShadowSolidEntry active[shadow_solid_batch],
    inout uint count, inout bool deferred) {
    uint insert = count;
    for (uint i = 0u; i < count; i++) {
        if (active[i].solid == entry.solid) {
            let depth = active[i].depth + entry.depth;
            if (entry.enter_t > active[i].enter_t) {
                let rank = active[i].rank;
                active[i] = entry;
                active[i].rank = rank;
            }
            active[i].depth = depth;
            return;
        }
        if (active[i].solid > entry.solid) { insert = i; break; }
    }
    if (count == shadow_solid_batch) {
        deferred = true;
        if (insert == shadow_solid_batch) return;
    } else {
        count++;
    }
    for (uint i = count - 1u; i > insert; i--) active[i] = active[i - 1u];
    active[insert] = entry;
}
void shadow_solid_cross(PathBoundary b, bool entering, float distance,
    inout ShadowSolidEntry active[shadow_solid_batch], inout uint count, inout bool deferred,
    inout bool any_crossing) {
    any_crossing = true;
    shadow_solid_add(shadow_solid_from_boundary(b, entering ? 1 : -1, ~0u, entering ? distance : -1.),
        active, count, deferred);
}
float shadow_skip_ior_scale(uint record, uint seg_owner) {
    let slot = result_slot(path_pixels[connection_word(record, PATH_CONNECTION_RESULT)]);
    if (spectral_camera()) restore_connection_wavelength(record, slot);
    RayDesc ray; float3 unused_value;
    load_connection_ray(record, ray, unused_value);
    if (!any(unused_value != float3(0.)) || ray.TMax <= 0.) return 1.;
    let g = PathGeometry(path_words, path_hit_buffers);
    let tables = path_settings.boundaries.xw;
    let solid_count = g.word(tables.y - 1u);
    if (solid_count == 0u) return 1.;
    let cflags = connection_flags(record);
    let mask = cflags & ray_permission_mask;
    let groups = connection_groups(record);

    // Reconstruct the connection's starting occupancy read-only before commit_boundary runs.
    let src = occupancy(slot);
    bool is_volume = (cflags & volume_connection_mask) != 0u;
    PreparedBoundary change = PreparedBoundary.None;
    bool crossed = false;
    if (!is_volume) {
        let iface = path_pixels[column_address(PathColumn.Interface, slot)];
        if (iface != 0u) {
            change = BoundaryDecision.read(iface).change;
            crossed = seg_owner != 0u && seg_owner != interface_at(iface);
        }
    }
    let n_start = seg_owner != 0u ? OutgoingSegment(seg_owner, 0.).medium().ior : 1.;
    let pixel = float2(2.) / float2(path_image_size());
    let candidate_limit = ray_query_candidate_allowance();
    bool any_crossing = false;
    ShadowSolidEntry resolved = {};
    resolved.ior = 1.;
    resolved.dispersion_abbe = 20.;
    // Each scan resolves at least one surviving layer or finishes. Within
    // a scan each deferred batch retires a disjoint prefix of solid IDs.
    for (uint layers = 0u; ; layers++) {
        if (loop_exhausted(layers, solid_count, REG_LOOP_SITE_SOLID_IDENTITY)) return 1.;
        ShadowSolidEntry first = {};
        ShadowSolidEntry last = {};
        bool found = false;
        uint first_new = 0u;
        for (uint walks = 0u; ; walks++) {
            if (loop_exhausted(walks, solid_count, REG_LOOP_SITE_SOLID_IDENTITY)) return 1.;
            ShadowSolidEntry active[shadow_solid_batch];
            uint batch_count = 0u;
            bool deferred = false;
            for (uint i = 0u; i < src.count; i++) {
                let e = src.entry(i);
                bool keep = true;
                if (change == PreparedBoundary.EnterOwner && !crossed && i + 1u == src.count) keep = false;
                else if (change == PreparedBoundary.ExitOwner && crossed && i + 1u == src.count) keep = false;
                else if (change == PreparedBoundary.Contacts) {
                    let kind = e.tag;
                    if (kind == 3u || kind == (crossed ? 1u : 2u)) keep = false;
                }
                if (keep && e.boundary.object >= first_new)
                    shadow_solid_add(shadow_solid_from_boundary(e.boundary, 1, i, -1.), active, batch_count, deferred);
            }
            SurfaceQuery query;
            query.TraceRayInline(path_scene, RAY_FLAG_FORCE_NON_OPAQUE, REG_RAY_SHADOW_SOLID, ray);
            var progress = ray_query_progress(candidate_limit);
            for (uint trips = 0u; query.Proceed(); trips++) {
                if (ray_query_exhausted(trips, candidate_limit, REG_LOOP_SITE_DIELECTRIC_INTERIOR, progress)) return 1.;
                ray_query_observe(progress, trips, query.CandidateInstanceIndex(), query.CandidatePrimitiveIndex());
                let cand_object = query.CandidateInstanceID();
                if (!catcher_keeps(cand_object)) continue;
                let instance = query.CandidateInstanceIndex();
                let identity = instance_solid<PathGeometry>(g, instance, tables);
                if (identity == 0xffffffffu) continue;
                if (!shadow_connection_skips_object(cand_object, mask, groups)) continue;
                if (identity < first_new) continue;
                if (batch_count == shadow_solid_batch && identity > active[shadow_solid_batch - 1u].solid) {
                    deferred = true;
                    continue;
                }
                RayIntersection candidate;
                float distance;
                if (!dielectric_candidate(g, path_scene, query, 255u, ray, candidate, distance)) continue;
                if (distance <= 0. || distance >= ray.TMax) continue;
                DielectricHit hit = {};
                hit.t = distance;
                hit.instance = instance;
                hit.object = cand_object;
                hit.primitive = candidate.primitive_index;
                hit.barycentrics = candidate.barycentrics;
                hit.world_to_object = query.CandidateWorldToObject3x4();
#if !defined(VORK_NO_PROCEDURAL_HITS) || defined(VORK_NATIVE_CURVES)
                hit.gaussian_point = ray.Origin + ray.Direction * distance;
#endif
                let material = g.word(instance * REG_RAY_SLOT_WORDS + 1u);
                let rec = material_records[material];
                let cand_flags = rec.tag.z;
                // Program boundaries already occupied at the start carry the
                // evaluated material. Only their crossing orientation is needed.
                bool occupied = false;
                PathBoundary existing = {};
                if (rec.tag.x != 0u && (cand_flags & REG_FLAG_CONSTANT_BOUNDARY) == 0u) {
                    for (uint i = 0u; i < batch_count; i++) {
                        if (active[i].solid == identity && active[i].rank != ~0u) {
                            existing = src.entry(active[i].rank).boundary;
                            occupied = true;
                            break;
                        }
                    }
                }
                if (occupied) {
                    let h = dielectric_point<NoPrograms, PathGeometry, false, false>(g, hit, ray.Direction, float2(0.));
                    shadow_solid_cross(existing, h.entering, distance, active, batch_count, deferred, any_crossing);
                } else if (!hit.field && hit.barycentrics.x >= 0.
                    && (cand_flags & REG_FLAG_CONSTANT_BOUNDARY) != 0u
                    && ((cand_flags & REG_FLAG_FULL_COVERAGE) != 0u || rec.tag.x != 0u)) {
                    let bh = optical_boundary_hit<PathGeometry>(g, hit, ray.Direction, tables);
                    shadow_solid_cross(bh.boundary, bh.entering, distance,
                        active, batch_count, deferred, any_crossing);
                } else {
#ifndef VORK_CONSTANT_BOUNDARY_ONLY
                    let h = crossing_surface_full<NoPrograms>(g, hit, ray.Direction, pixel, Lobe(0u, 0.));
                    if (h.s.closure.geometry_thin_walled || !(h.s.closure.transmission_weight > 0.) || !(h.s.closure.geometry_opacity > 0.)) continue;
                    shadow_solid_cross(path_boundary(identity, h.s.closure, material), h.entering, distance,
                        active, batch_count, deferred, any_crossing);
#endif
                }
            }
#ifndef VORK_NO_IMPLICIT
            for (uint i = 0u; i < path_settings.implicit.y; i++) {
                let at = path_settings.implicit.x + 3u * i;
                let instance = g.word(at);
                let fobj = g.word(at + 1u);
                let descriptor = g.word(at + 2u);
                let identity = instance_solid<PathGeometry>(g, instance, tables);
                if (identity == 0xffffffffu || !catcher_keeps(fobj) || collapsed_endpoint(objects[fobj].model)) continue;
                if (!shadow_connection_skips_object(fobj, mask, groups)) continue;
                if (identity < first_new) continue;
                let material = g.word(instance * REG_RAY_SLOT_WORDS + 1u);
                float minimum = ray.TMin;
                let limit = field_root_limit(g, descriptor);
                for (uint crossing = 0u; ; crossing++) {
                    if (minimum >= ray.TMax) break;
                    let root = field_intersection<PathGeometry>(g, descriptor, fobj, ray.Origin, ray.Direction, minimum, ray.TMax);
                    if (!root.found) break;
                    if (loop_exhausted(crossing, limit, REG_LOOP_SITE_BLOCKER_FIELD)) break;
                    minimum = root.t + REG_FP32_GAMMA7 * max(1., abs(root.t));
                    if (root.t <= 0. || root.t >= ray.TMax) continue;
                    let h = field_surface<Unspecialized, NoPrograms>(fobj, root, ray.Direction, float2(0.), Lobe(0u, 0.));
                    if (h.s.closure.geometry_thin_walled || !(h.s.closure.transmission_weight > 0.) || !(h.s.closure.geometry_opacity > 0.)) continue;
                    shadow_solid_cross(path_boundary(identity, h.s.closure, material), h.entering, root.t,
                        active, batch_count, deferred, any_crossing);
                }
            }
#endif
            // Zero weight is the identity, including dispersion. A full-weight
            // top replaces all lower layers. Only a partially weighted top needs
            // the ordered fold, advancing one surviving layer per complete scan.
            for (uint i = 0u; i < batch_count; i++) {
                let entry = active[i];
                if (entry.depth <= 0) continue;
#ifndef VORK_UNIT_BOUNDARY_IOR
                if (entry.specular_weight == 0.) continue;
                if (layers != 0u && !shadow_solid_before(resolved, entry)) continue;
                if (!found || shadow_solid_before(entry, first)) first = entry;
#endif
                if (!found || shadow_solid_before(last, entry)) last = entry;
                found = true;
            }
            if (!deferred) break;
            first_new = active[batch_count - 1u].solid + 1u;
        }
        if (!any_crossing) return 1.;
        if (!found) break;
#ifdef VORK_UNIT_BOUNDARY_IOR
        resolved = last;
        break;
#else
        if (last.specular_weight == 1.) first = last;
        first.ior = dielectric_bulk_ior(first.reference_ior, first.specular_weight, resolved.ior);
        resolved = first;
        if (first.solid == last.solid) break;
#endif
    }
    let n_end = spectral_ior(resolved.ior, vork_path_wavelength, resolved.dispersion_scale, resolved.dispersion_abbe);
    let ratio = n_start / max(n_end, 1e-6);
    return ratio * ratio;
}
void attenuate_connection(uint3 dispatch_id) {
    let index=path_pixels[shadow_slots()+dispatch_id.x];
    let record=connection_record(index);
    let destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    if(is_ao_result(result_slot(destination),destination)) return;
    let seg_owner=path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)];
    let seg_distance=asfloat(path_blockers[blocker_word(index,PATH_BLOCKER_DISTANCE)]);
    var scale=seg_owner!=0u
        ? segment_attenuation(OutgoingSegment(seg_owner,seg_distance).medium(),seg_distance)
        : float3(1.);
    if(has_shadow_skip_solids() && light_shadow_connection(record)) {
        scale*=shadow_skip_ior_scale(record,seg_owner);
    }
    if(any(scale!=float3(1.))) {
        for(uint i=0u;i<3u;++i) path_pixels[connection_word(record,connection_value_word+i)]=asuint(asfloat(path_pixels[connection_word(record,connection_value_word+i)])*scale[i]);
    }
}

import path_subsurface;
[[vk::binding(1,3)]] RaytracingAccelerationStructure walk_scene : register(t28);
import subsurface_transport;

uint walk_base() { return interface_base()+interface_stride()*path_settings.propagation.y; }
uint walk_record(uint id) { return walk_base()+PATH_WALK_WORDS*id; }
uint walk_end() { return walk_base()+((path_settings.sampling.z&PATH_WALK_RECORDS)!=0u ? PATH_WALK_WORDS*path_settings.propagation.y : 0u); }
void write_walk_vector(uint at,float3 value) {
    for(uint i=0u;i<3u;++i) path_pixels[at+i]=asuint(value[i]);
}
float3 walk_vector(uint at) { return asfloat(uint3(path_pixels[at],path_pixels[at+1u],path_pixels[at+2u])); }
void queue_walk(uint slot,float3 world,float3 normal,Closure c,float entry_ratio) {
    uint start=0u, count=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(PATH_QUEUE_WALK, count, start);
    uint at=walk_record(WaveReadLaneFirst(start)+queue_lane_offset());
    path_pixels[PATH_WALK_SLOT(at)]=slot;
    write_walk_vector(at+PATH_WALK_WORLD,world); write_walk_vector(at+PATH_WALK_FACE,normal);
    write_walk_vector(at+PATH_WALK_ALBEDO,c.subsurface_color); write_walk_vector(at+PATH_WALK_RADIUS,c.subsurface_radius*c.subsurface_radius_scale);
    path_pixels[at+PATH_WALK_ANISOTROPY]=asuint(c.subsurface_scatter_anisotropy);
    write_walk_vector(at+PATH_WALK_GEOMETRIC,c.geometry_normal);
    path_pixels[at+PATH_WALK_ROUGHNESS]=asuint(c.specular_roughness);
    path_pixels[at+PATH_WALK_ENTRY_RATIO]=asuint(entry_ratio);
}
static uint subsurface_flight_slot;
struct StagedSubsurfaceSegments : ISubsurfaceSegments {
    static const bool propagated=true;
    static bool segment(float3 p,inout float3 d,inout bool escaped,inout float previous_distance,out float limit,out float3 transfer) {
        PropagationCall flight={};
        flight.previous_distance=previous_distance;
        flight.escaped=escaped;
        advance_flight(0u,p,d,flight);
        d=flight.direction;
        previous_distance=flight.previous_distance;
        escaped=flight.escaped;
        limit=flight.distance;
        transfer=flight.radiance;
        if(flight.status==2u) path_pixels[column_address(PathColumn.FilmFlags,subsurface_flight_slot)]|=film_stalled;
        if(flight.status==3u) path_boundary_error(REG_PATH_PROPAGATION_ERROR,1u);
        return flight.status==0u;
    }
};
// The first sorted list remains the parent list for resolving both passes.
void walk_subsurface<S:ISubsurfaceSegments>(uint3 dispatch_id) {
    // The queue contains one entry per walk, including local and absorbed walks.
    if(dispatch_id.x==0u) add_counter64(shader_errors,REG_SUBSURFACE_WALKS_WORD,path_pixels[header(PATH_QUEUE_WALK)]);
    uint at=walk_record(dispatch_id.x);
    uint slot=path_pixels[PATH_WALK_SLOT(at)], instance=path_pixels[column_address(PathColumn.HitInstance,slot)];
    uint rng=path_pixels[column_address(PathColumn.Rng,slot)];
    var c=Closure(); c.subsurface_color=walk_vector(at+PATH_WALK_ALBEDO);
    c.subsurface_radius=1.;c.subsurface_radius_scale=walk_vector(at+PATH_WALK_RADIUS);
    c.subsurface_scatter_anisotropy=asfloat(path_pixels[at+PATH_WALK_ANISOTROPY]);
    subsurface_flight_slot=slot;
    c.geometry_normal=walk_vector(at+PATH_WALK_GEOMETRIC);
    c.specular_roughness=asfloat(path_pixels[at+PATH_WALK_ROUGHNESS]);
    restore_wavelength(slot);
    let deferred=deferred_spectrum();
    let basis=deferred ? camera_vector(slot,spectral_planes()) : float3(0.);
    let local_query = (path_settings.propagation.x & PATH_LOCAL_WALK_QUERY) != 0u;
    let identities = path_settings.boundaries.y;
    let owner = path_words[identities+instance];
    let mask = local_query ? (1u << (owner % 8u)) : 0xffu;
    let raw_ratio=asfloat(path_pixels[at+PATH_WALK_ENTRY_RATIO]);
    let entry_world=walk_vector(at+PATH_WALK_WORLD);
    var owner_sphere=float4(0.,0.,0.,REG_FP32_MAX);
    let bounds_base=path_words[identities-3u];
    if (bounds_base!=0xffffffffu) {
        let b_at=bounds_base+6u*owner;
        let half_local=asfloat(uint3(path_words[b_at+3u],path_words[b_at+4u],path_words[b_at+5u]));
        if (half_local.x>=0.) {
            let center_local=asfloat(uint3(path_words[b_at],path_words[b_at+1u],path_words[b_at+2u]));
            let hit_object=path_pixels[column_address(PathColumn.HitObject,slot)];
            let r0=objects[hit_object].model[0];
            let r1=objects[hit_object].model[1];
            let r2=objects[hit_object].model[2];
            let world_center=float3(dot(r0,float4(center_local,1.)),dot(r1,float4(center_local,1.)),dot(r2,float4(center_local,1.)));
            let half_world=float3(dot(abs(r0.xyz),half_local),dot(abs(r1.xyz),half_local),dot(abs(r2.xyz),half_local));
            let radius=max(length(half_world),length(entry_world-world_center))*(1.+1e-3)+1e-4;
            if (isfinite(radius) && radius>0.) owner_sphere=float4(world_center,radius);
        }
    }
    let walk=subsurface_walk<S,PathGeometry>(PathGeometry(path_words,path_hit_buffers),local_query ? path_words[identities-2u] : ~0u,walk_scene,path_words,local_query ? path_words[identities-1u] : identities,
        owner,entry_world,walk_vector(at+PATH_WALK_FACE),c,
        load_vector(PathColumn.DirectionX,slot),abs(raw_ratio),arrival_sensor(),basis,work_surface_sampler(slot),rng,mask,raw_ratio>=0.,owner_sphere);
    if(walk.consequential_cap) add_counter64(shader_errors,REG_SUBSURFACE_CAPPED_WORD,1u);
    path_pixels[column_address(PathColumn.Rng,slot)]=rng;
    if (arrival_sensor()) store_camera_value(slot,CameraPlane.OpticalLength,camera_value(slot,CameraPlane.OpticalLength)
        +walk.length*camera_value(slot,CameraPlane.PhysicalOrigin));
    if(deferred) scale_prefix(slot,walk.spectral_weight);
    if(!any(walk.weight>float3(0.)) && !(deferred && any(prefix_weight(slot)>float3(0.)))) { route_after_surface(slot,false,false);return; }
    store_vector(PathColumn.ThroughputR,slot,load_vector(PathColumn.ThroughputR,slot)*walk.weight);
    path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]=uint(walk.local);
    if(!walk.local) {
        path_pixels[column_address(PathColumn.HitInstance,slot)]=local_query ? path_words[path_words[identities-2u]+walk.boundary.instance] : walk.boundary.instance;
        path_pixels[column_address(PathColumn.HitObject,slot)]=walk.boundary.object;
        path_pixels[column_address(PathColumn.HitPrimitive,slot)]=walk.boundary.primitive;
        path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(walk.boundary.t);
        path_pixels[column_address(PathColumn.HitU,slot)]=asuint(walk.boundary.barycentrics.x);
        path_pixels[column_address(PathColumn.HitV,slot)]=asuint(walk.boundary.barycentrics.y);
        if(walk.boundary.barycentrics.x<0.) store_vector(PathColumn.PointWorldX,slot,walk.boundary.world);
        store_vector(PathColumn.DirectionX,slot,-walk.direction);
    }
    // Resolve still needs the parent list. Compact surviving walks directly into the exit list.
    // CameraBoundarySlots is already drained by mode 27 before walk_subsurface runs.
    append_boundary(PATH_QUEUE_WALK_EXIT,PathColumn.CameraBoundarySlots,slot);
    if (path_settings.interiors.y>0u) {
        let exit_object=path_pixels[column_address(PathColumn.HitObject,slot)];
        if (material_records[material_record(exit_object)].tag.x!=0u) {
            uint authored_offset=0u;
            uint count=WaveActiveCountBits(true);
            if (WaveIsFirstLane()) reserve_authored_queue(PATH_QUEUE_WALK_EXIT_AUTHORED,count,authored_offset);
            authored_offset=WaveReadLaneFirst(authored_offset)+queue_lane_offset();
            path_pixels[column_address(PathColumn.AuthoredSlots,authored_offset)]=slot;
            path_pixels[column_address(PathColumn.AuthoredIndex,slot)]=authored_offset;
        }
    }
}

#define fibre_pdf_sign 0x80000000u
void clear_fibre_pdf(uint slot) {
    uint at=column_address(PathColumn.PreviousPdf,slot);
    if ((path_pixels[at]&fibre_pdf_sign)!=0u) path_pixels[at]=asuint(-0.);
}

// Hair pairs light samples by the strand's transmission lobe.
struct StrandPairDensity : IPairDensity {
    HitSurface h;float3 view;
    float density(float3 direction) {
        return strand_tt_density(h.s.hair0,h.s.hair1,h.s.strand,h.s.geometric,view,direction);
    }
};

uint fibre_record(uint i) { return source_end()+(PATH_FIELD_HIT_WORDS*uint(path_settings.implicit.y!=0u)+PATH_FIELD_SOURCE_WORDS*uint(path_settings.implicit.w!=0u || has_volume_sources()))*path_settings.propagation.y+PATH_FIBRE_WORDS*i; }
void queue_hair(uint slot,HitSurface h,SampledFibre fibre) {
    uint first=0u,count=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(PATH_QUEUE_FIBRE,count,first);
    uint at=fibre_record(WaveReadLaneFirst(first)+queue_lane_offset());
    path_pixels[PATH_FIBRE_SLOT(at)]=slot;
    for(uint k=0;k<4;++k) {
        path_pixels[at+PATH_FIBRE_ABSORPTION_ROUGHNESS+k]=asuint(fibre.absorption_roughness[k]);
        path_pixels[at+PATH_FIBRE_PARAMETERS+k]=asuint(fibre.parameters[k]);
    }
    write_walk_vector(at+PATH_FIBRE_STRAND,h.s.strand);
    write_walk_vector(at+PATH_FIBRE_GEOMETRIC,h.s.geometric);
    write_walk_vector(at+PATH_FIBRE_WORLD,h.v.world);
    write_walk_vector(at+PATH_FIBRE_FACE,h.face);
    path_pixels[at+PATH_FIBRE_ENTERING]=uint(h.entering);
    path_pixels[at+PATH_FIBRE_TANGENT_SIGN]=asuint(h.v.tangent_metadata.y);
}

SampledFibre read_fibre(uint at) {
    SampledFibre fibre;
    for(uint k=0;k<4;++k) {
        fibre.absorption_roughness[k]=asfloat(path_pixels[at+PATH_FIBRE_ABSORPTION_ROUGHNESS+k]);
        fibre.parameters[k]=asfloat(path_pixels[at+PATH_FIBRE_PARAMETERS+k]);
    }
    return fibre;
}
void hair_response(uint3 dispatch_id) {
    uint at=fibre_record(dispatch_id.x), slot=path_pixels[PATH_FIBRE_SLOT(at)];
    restore_wavelength(slot);
    uint published=path_pixels[column_address(PathColumn.ConnectionMask,slot)];
    HitSurface h={};
    h.s.is_hair=true;
    let fibre=read_fibre(at);
    h.s.hair0=fibre.absorption_roughness;
    h.s.hair1=fibre.parameters;
    h.s.strand=walk_vector(at+PATH_FIBRE_STRAND); h.s.geometric=walk_vector(at+PATH_FIBRE_GEOMETRIC);
    h.v.world=walk_vector(at+PATH_FIBRE_WORLD); h.face=walk_vector(at+PATH_FIBRE_FACE);
    h.entering=path_pixels[at+PATH_FIBRE_ENTERING]!=0; h.v.tangent_metadata.y=asfloat(path_pixels[at+PATH_FIBRE_TANGENT_SIGN]);
    h.v.object=path_pixels[column_address(PathColumn.HitObject,slot)];
    let world=h.v.world;
    let error=surface_position_error(h.v.object,world);
    let view=-load_vector(PathColumn.DirectionX,slot);
    uint width=path_image_size().x;
    uint2 pixel=slot_pixel(slot);
    path_camera_pixel=pixel;
    var sampler=work_surface_sampler(slot);
    uint rng=path_pixels[column_address(PathColumn.Rng,slot)];
    let bounce=path_progress(slot);
    let depths=path_depths(slot);
    uint diffuse=depths.y, glossy=depths.z, transmission=depths.w;
    let mask=continuation_mask(depths.x,diffuse,glossy,transmission);
    let groups=objects[h.v.object].metadata.x;
    float3 direction; bool reflected; float pdf;
    let weight=strand_sample(h.s.hair0,h.s.hair1,h.s.strand,h.s.geometric,view,path_scatter(sampler).xyz,direction,reflected,pdf);
    uint event=reflected ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION;
    if(!all(isfinite(weight)) || !all(isfinite(direction)) || !isfinite(pdf)) {
        invalidate_continuation(slot); return;
    }
    let propagated=has_authored_flight;
    uint conn_lg_analytic = LIGHT_GROUP_NONE, conn_lg_mesh = LIGHT_GROUP_NONE, conn_lg_field = LIGHT_GROUP_NONE;
    uint hair_env_cls = LAYER_CLASS_GLOSSY;
    uint hair_mesh_cls = LAYER_CLASS_GLOSSY;
    if(path_light_nodes[0].links.w>0u) {
        let u=path_light(sampler); float probability;
        uint i=receiver_lamp(slot,u.zw,world,float3(0.),true,groups,probability);
        let visible=lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
        if(probability>0. && light_receives(visible,lights[i].shadow_offsets[REG_LIGHT_LINK_WORD],groups)) {
            if (light_group_count() != 0u) conn_lg_analytic = light_group_for_light(i);
            let light=light_values<Unspecialized>(i);
            var source=emitter_sample_li<Unspecialized>(light,i,world,u.xy,slot_sample(slot));
            if(propagated && !source.delta) {
                if((visible&event)!=0u) {
                    let mis=pdf>0. ? mis_power(pdf,segment_light_pdf<Unspecialized>(light,world,direction)) : 1.;
                    published|=queue_light_flight(slot,REG_PATH_ANALYTIC_CONTINUATION_TERM,h,error,direction,flight_light,i,weight*(mis/probability));
                }
                float launch_pdf;
                let launch=segment_light_direction<Unspecialized>(light,world,source.direction,source.pdf,rng,launch_pdf);
                if(launch_pdf>0. && (visible&REG_RAY_SPECULAR)!=0u) {
                    float fibre_pdf;
                    let response=strand_direct(h.s.hair0,h.s.hair1,h.s.strand,h.s.geometric,view,launch,fibre_pdf);
                    published|=queue_light_flight(slot,REG_PATH_ANALYTIC_SOURCE_TERM,h,error,launch,flight_light,i,response*(mis_power(launch_pdf,fibre_pdf)/(probability*launch_pdf)));
                }
            } else if((visible&REG_RAY_SPECULAR)!=0u) {
            bool paired=(light.position.w==3. && light.emitter_u.w==0.) || (light.position.w==0. && !source.delta);
            StrandPairDensity strand;strand.h=h;strand.view=view;
            if(paired && source.pdf>0.) source=emitter_pair_sample<Unspecialized>(strand,light,world,source,path_random(rng));
            float fibre_pdf;
            let response=strand_direct(h.s.hair0,h.s.hair1,h.s.strand,h.s.geometric,view,source.direction,fibre_pdf);
            let flags=lights[i].shadow_offsets[REG_LIGHT_RAY_WORD];
            let casters=(flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u ? ~0u : lights[i].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
            bool shadowed=(flags&REG_LIGHT_RAY_SHADOWED)!=0u;
            let factor=source.delta ? 1. : (source.pdf>0. ? mis_power(source.pdf,fibre_pdf)/source.pdf : 0.);
            published|=proposal(slot,REG_PATH_ANALYTIC_SOURCE_TERM,h,error,source.direction,source.distance,REG_RAY_SHADOW,casters,
                light_roulette(response*path_spectrum(source.radiance,true)*(factor/probability),rng),shadowed);
            var end=emitter_eval_li<Unspecialized>(light,world,direction);
            if(end.pdf>0. && any(end.radiance>0.)) {
                if(paired) end.pdf=emitter_pair_pdf(strand,light,world,direction,end.distance,end.pdf);
                published|=proposal(slot,REG_PATH_ANALYTIC_CONTINUATION_TERM,h,error,direction,end.distance,REG_RAY_SHADOW,casters,
                    light_roulette(weight*path_spectrum(end.radiance,true)*(mis_power(pdf,end.pdf)/probability),rng),shadowed);
            }
            }
        }
    }
    if(!propagated && environment_strategy() && light_receives(frame.environment_links.x,frame.environment_links.y,groups)) {
        float density; let axis=environment_direction(path_environment(sampler),density);
        if(density>0.) {
            let light=hair_light_sample(h,view,axis,density,mask&frame.environment_links.x,rng);
            if(light.event!=0u) {
                hair_env_cls = layer_class_for_event(light.event);
                published|=proposal(slot,REG_PATH_ENVIRONMENT_BASE,h,error,axis,REG_FP32_MAX,light.event,~0u,
                    path_environment(axis,light.event,groups)*light.response,true);
            }
        }
    }
    MeshProposal mesh;
    if(!propagated && prepare_mesh_proposal(world,sampler,mesh,true)) {
        if (light_group_count() != 0u) conn_lg_mesh = light_group_for_object(mesh.source.object);
        let light=hair_light_sample(h,view,mesh.axis,mesh.density,mask&mesh.visible,rng);
        if(light.event!=0u) {
            hair_mesh_cls = layer_class_for_event(light.event);
            let start=path_origin(h,world,error,mesh.axis);
            let visibility=finite_ray_segment(start,mesh.endpoint);
            let value=mesh.power*light.response;
            let keep=mesh_connection_keep(mesh,abs(value));
            // A strand exit can advance past a nearby source.
            if(dot(visibility.xyz,mesh.axis)>0. && keep!=0.) {
                path_pixels[column_address(PathColumn.MeshLikelihood,slot)]=asuint(mesh.likelihood/keep);
                let segment=outgoing_segment(slot,h.s.geometric,mesh.axis,mesh.distance);
                OpaqueConnection connection={start,visibility.xyz,visibility.w,light.event,~0u,value,segment};
                connection.mask|=0x80000000u;
#ifdef VORK_METAL_CURVES
                if (objects[h.v.object].padding.x == ~0u) connection.mask |= curve_origin_connection_bit;
#endif
                if(arrival_sensor()) {
                    store_camera_value(slot,CameraPlane.MeshLength,segment.arrival_length(camera_value(slot,CameraPlane.OpticalLength)));
                }
                published|=1u<<REG_PATH_MESH_BASE;
                uint record=queue_connection(slot,REG_PATH_MESH_BASE,connection);
                if(!mesh.constant_source) publish_source(mesh.source,mesh.axis,uint3(record,0u,0u));
            }
        }
    }
    path_pixels[column_address(PathColumn.Rng,slot)]=rng;
    path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
    if (light_group_count() != 0u) {
        path_pixels[column_address(PathColumn.ConnectionGroups,slot)] =
            pack_lg(conn_lg_analytic) | (pack_lg(conn_lg_mesh) << 10u) | (pack_lg(conn_lg_field) << 20u);
    }
    if (has_lighting_passes()) {
        uint addr = slot_pixel_address(slot);
        store_analytic_fractions_at(addr, float3(0.), float3(1.), float3(0.));
        snapshot_layer_vertex_at(addr, layer_class_for_event(event), hair_env_cls, hair_mesh_cls);
    }
    if(deferred_spectrum()) {
        let absorption=spectral_prefix_color(slot,h.s.hair0.xyz);
        float unused_pdf;
        let response=strand_direct(float4(float3(absorption),h.s.hair0.w),h.s.hair1,h.s.strand,
            h.s.geometric,view,direction,unused_pdf);
        scale_prefix(slot,response.x/max(pdf,1e-20));
    }
    var next=load_vector(PathColumn.TermR,slot)*weight;
    bool live=(mask&event)!=0u && bounce<path_settings.bounces.x;
    if(live && !all(isfinite(next))) { invalidate_continuation(slot); return; }
    live=live && (any(next>float3(0.)) || (deferred_spectrum() && any(prefix_weight(slot)>float3(0.))));
    if(live) live=survive_surface_scatter(slot,bounce,h.s.geometric,direction,sampler,next);
    if(live) {
        if (bounce == 0u) set_spec_hit_wait(slot);
        advance_layer_scatter(slot, layer_class_for_event(event));
        store_scatter_depths(slot,depths,event);
        path_pixels[column_address(PathColumn.LightGroups,slot)]=groups;
        path_pixels[column_address(PathColumn.PreviousPdf,slot)]=asuint(propagated ? 0. : pdf)|fibre_pdf_sign;
        path_pixels[column_address(PathColumn.RayEvent,slot)]=event;
        path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(REG_FP32_MAX);
        if (has_media() || path_words[mesh_emitters()]>0u || path_settings.implicit.y>0u)
            store_vector(PathColumn.LastWorldX,slot,world);
        store_vector(PathColumn.ThroughputR,slot,next);
        store_vector(PathColumn.DirectionX,slot,direction);
        store_vector(PathColumn.OriginX,slot,path_origin(h,world,error,direction));
    }
    route_after_surface(slot,live,false);
}

#ifdef VORK_PATH_MEDIA
// Several connections can encounter the same stalled interval. Invalidate the
// owning sample once, without enqueueing it from a connection stage.
void record_medium_stall(uint slot) {
    uint previous;
    InterlockedOr(path_pixels[column_address(PathColumn.FilmFlags,slot)],film_invalid | film_medium_stall,previous);
    if ((previous & film_medium_stall)!=0u) return;
    add_counter64(shader_errors,REG_TERMINATED_MEDIUM_PATHS_WORD,1u);
    record_medium_discarded_radiance(load_vector(PathColumn.RadianceR,slot));
}
PathSampler medium_sampler(uint slot) {
    let pixel=slot_pixel(slot);
    path_camera_pixel=pixel;
    if (path_settings.pool.y>1u) path_environment_plane=sample_plane(slot);
    return work_surface_sampler(slot);
}
// Across adjacent legs one sampled lighting point represents all visited intervals.
struct SegmentProposal { uint source; float3 world; float3 weight; float optical_length; float log_scale; uint count; };
struct SegmentLights { SegmentProposal selected; float3 direction; uint rng; bool scatter; };
// The propagated chord loop's medium leg. A ray-tracing driver builds a
// raygen with one resume shader per callable site, each holding the rest of
// its loop, so the leg's coefficient, sensor and material calls would each
// copy the whole chord loop. As an engine callable (VORK_MEDIUM_LEG_CALLABLE)
// the loop has one site for it, and the leg is compiled once. The record
// carries the invocation state the leg reads and writes, in both directions,
// so caller and callee behave as one invocation.
static const uint medium_leg_ended=1u;
static const uint medium_leg_capped=2u;
static const uint medium_leg_stalled=4u;
static const uint medium_leg_nonfinite=8u;
static const uint medium_leg_catcher_without_cg=16u;
static const uint medium_leg_catcher=32u;
static const uint medium_leg_phase_cache=64u;
struct MediumLegCall {
    float3 origin; float tmin; float3 direction; float tmax;
    float endpoint; uint kind; uint record; uint slot;
    SegmentLights visits;
    PathSensorContext sensor; float wavelength; float wavelength_scale; uint basis_word; uint camera_callable_base;
    uint boundary_steps; uint work_steps; uint tracking_proposals; uint flags; uint dispatch_index; uint path_slot;
    float emission_pdf; float3 emission_origin;
};
void save_medium_leg_state(inout MediumLegCall call) {
    call.flags=(call.flags&medium_leg_ended)
        |(transport_stalled ? medium_leg_stalled : 0u)|(path_sample_nonfinite ? medium_leg_nonfinite : 0u)
        |(catcher_without_cg ? medium_leg_catcher_without_cg : 0u)|(catcher_enabled ? medium_leg_catcher : 0u)
        |(cache_phase_samples ? medium_leg_phase_cache : 0u);
    call.sensor=path_sensor_context;
    call.wavelength=vork_path_wavelength;
    call.wavelength_scale=path_wavelength_scale;
    call.basis_word=path_basis_word;
    call.camera_callable_base=path_camera_callable_base;
#if defined(VORK_PATH_MEDIA) && VORK_PATH_HETEROGENEOUS
    call.tracking_proposals=medium_invocation_proposals;
#endif
#ifdef VORK_MEDIUM_WORK_LIMIT
    call.work_steps=invocation_medium_steps;
#ifdef VORK_PATH_MEDIA
    call.boundary_steps=medium_boundary_steps;
    if(medium_boundary_capped) call.flags|=medium_leg_capped;
#endif
#endif
    call.dispatch_index=medium_dispatch_index;
    call.path_slot=medium_path_slot;
    call.emission_pdf=continuation_emission_pdf;
    call.emission_origin=continuation_emission_origin;
}
void load_medium_leg_state(MediumLegCall call) {
    path_sensor_context=call.sensor;
    vork_path_wavelength=call.wavelength;
    path_wavelength_scale=call.wavelength_scale;
    path_basis_word=call.basis_word;
    path_camera_callable_base=call.camera_callable_base;
#if defined(VORK_PATH_MEDIA) && VORK_PATH_HETEROGENEOUS
    medium_invocation_proposals=call.tracking_proposals;
#endif
#ifdef VORK_MEDIUM_WORK_LIMIT
    invocation_medium_steps=call.work_steps;
#ifdef VORK_PATH_MEDIA
    medium_boundary_steps=call.boundary_steps;
    medium_boundary_capped=(call.flags&medium_leg_capped)!=0u;
#endif
#endif
    medium_dispatch_index=call.dispatch_index;
    medium_path_slot=call.path_slot;
    continuation_emission_pdf=call.emission_pdf;
    continuation_emission_origin=call.emission_origin;
    transport_stalled=(call.flags&medium_leg_stalled)!=0u;
    path_sample_nonfinite=(call.flags&medium_leg_nonfinite)!=0u;
    catcher_without_cg=(call.flags&medium_leg_catcher_without_cg)!=0u;
    catcher_enabled=(call.flags&medium_leg_catcher)!=0u;
    cache_phase_samples=(call.flags&medium_leg_phase_cache)!=0u;
}
bool chord_medium_leg<P:IProgram>(uint slot,uint record,RayDesc ray,float endpoint,EndpointKind kind,inout SegmentLights visits) {
#ifdef VORK_MEDIUM_LEG_CALLABLE
    MediumLegCall call={};
    call.origin=ray.Origin; call.tmin=ray.TMin; call.direction=ray.Direction; call.tmax=ray.TMax;
    call.endpoint=endpoint; call.kind=uint(kind); call.record=record; call.slot=slot;
    call.visits=visits;
    save_medium_leg_state(call);
    CallShader(path_settings.authored_flight.w,call);
    load_medium_leg_state(call);
    visits=call.visits;
    return (call.flags&medium_leg_ended)!=0u;
#else
    return medium_leg<P>(slot,record,ray,endpoint,kind,visits);
#endif
}
// The engine callable's body; the host wraps it in the callable entry.
void medium_leg_unit<P:IProgram>(inout MediumLegCall call) {
    load_medium_leg_state(call);
    RayDesc ray;
    ray.Origin=call.origin; ray.TMin=call.tmin; ray.Direction=call.direction; ray.TMax=call.tmax;
    let ended=medium_leg<P>(call.slot,call.record,ray,call.endpoint,EndpointKind(call.kind),call.visits);
    call.flags=ended ? medium_leg_ended : 0u;
    save_medium_leg_state(call);
}
void flush_segment_light(uint slot,SegmentLights visits) {
    uint kinds=(visits.scatter ? medium_scatter_bit : 0u)|(visits.selected.count!=0u ? medium_segment_bit : 0u);
    if(kinds!=0u) {
        if(path_progress(slot)==0u) kinds|=medium_direct_bit;
        if(deferred_spectrum()) kinds|=medium_rgb_bit;
        queue_medium(PATH_QUEUE_MEDIUM_SOURCE,MediumColumn.SourceSlots,slot|kinds);
    }
    if(visits.selected.count==0u) return;
    let at=medium_word_at(MediumColumn.LightPoints,0u)+MediumColumn.LightPointsWidth*slot;
    if(arrival_sensor()) store_camera_value(slot,CameraPlane.SegmentProposalLength,visits.selected.optical_length);
    write_walk_vector(PATH_SEGMENT_LIGHT_WORLD(at),visits.selected.world);
    write_walk_vector(at+PATH_SEGMENT_LIGHT_WEIGHT,visits.selected.weight*float(visits.selected.count));
    path_pixels[at+PATH_SEGMENT_LIGHT_SOURCE]=visits.selected.source;
    path_pixels[at+PATH_SEGMENT_LIGHT_LOG_SCALE]=asuint(visits.selected.log_scale);
    if(has_authored_flight) store_flight_vector(slot,FlightPlane.SegmentDirection,visits.direction);
}
bool medium_leg<P:IProgram>(uint slot,uint record,RayDesc ray,float endpoint,EndpointKind kind,inout SegmentLights lights_seen) {
    medium_dispatch_index=record;
    medium_path_slot=slot;
    let origin=ray.Origin+ray.TMin*ray.Direction;
    let direction=ray.Direction;
#ifdef VORK_NO_MEDIUM_PHOTONS
    let is_photon=false;
#else
    let is_photon=photon_pass();
#endif
    let primary=!is_photon && camera_segment(slot);
    // The launch plane encloses the scene. Integrate the remaining sun path
    // through world fog once, even if the first surface is a null interface.
    let sun_world_tail=is_photon && path_depths(slot).x==0u
        && path_pixels[column_address(PathColumn.TransparentCount,slot)]==0u
        && (path_pixels[column_address(PathColumn.FilmFlags,slot)]&photon_pane_sun)!=0u
        && has_world_medium();
    let bounded_end=primary ? min(ray.TMax,endpoint) : endpoint;
    let bounded_limit=max(0.,bounded_end-ray.TMin);
    // An open flight carries world fog through to its endpoint, including infinity.
    let limit=has_world_medium() ? max(0.,endpoint-ray.TMin) : bounded_limit;
    uint candidates=0u;
    if(!crosses_medium(origin,direction,limit,candidates) && !sun_world_tail) {
        path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)]=0u;
        return false;
    }
    restore_wavelength(slot);
    path_camera_pixel=slot_pixel(slot);
    if (path_settings.pool.y>1u) path_environment_plane=sample_plane(slot);
    let incoming=load_vector(PathColumn.ThroughputR,slot);
    var weight=incoming;
    let prev_light=load_vector(PathColumn.RadianceR,slot);
    var light=prev_light;
    var rng=path_pixels[column_address(PathColumn.Rng,slot)];
    let sampler=medium_sampler(slot);
    let optical=occupancy(slot).current();
    float distance=limit,analytic=1.;
    PathMediumInterval vertex={};
    MediumLightPoint light_point={};
    var camera_transmittance=float3(1.);
    if(primary && frame.flags.z>0.) for(uint k=0u;k<3u;k++)
        camera_transmittance[k]=asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]);
    if(!is_photon && path_has_arrival_sensor()) restore_sensor(slot);
    let prefix=!is_photon && path_has_arrival_sensor() ? camera_value(slot,CameraPlane.OpticalLength)
        +dot(origin-camera_vector(slot,CameraPlane.PhysicalOrigin),direction)*boundary_ior(optical) : 0.;
    bool noisy_medium=false;
    PrefixMediumWeight medium_prefix={};
    if(deferred_spectrum()) {
        medium_prefix.enabled=any(prefix_weight(slot)>float3(0.));
        medium_prefix.weight=1.;
        medium_prefix.basis=camera_vector(slot,spectral_planes());
        medium_prefix.request_owner(optical,interface_wavelength(slot)*path_wavelength_scale);
    }
    continuation_emission_pdf=!is_photon && has_volume_sources() && !primary ? max(0.,asfloat(path_pixels[column_address(PathColumn.PreviousPdf,slot)])) : 0.;
    continuation_emission_origin=load_vector(PathColumn.LastWorldX,slot);
    float probability=1.;
    let source=is_photon ? ~0u : medium_segment_source<Unspecialized>(origin,direction,limit,rng,probability);
    bool scatter=false;
    let leg_count=sun_world_tail ? 2u : 1u;
    for(uint leg=0u;leg<leg_count;++leg) {
        if(leg>0u && !any(weight>float3(0.)) && !(medium_prefix.enabled && medium_prefix.weight>0.)) break;
        let leg_dir=leg==0u ? direction : -direction;
        let leg_lim=leg==0u ? limit : REG_FP32_MAX;
        let leg_blim=leg==0u ? (path_medium_bounds()==0u ? limit : bounded_limit) : 0.;
        let leg_cand=leg==0u ? candidates : 0u;
        let leg_optical=leg==0u ? optical : path_air();
        scatter=advance_medium<Unspecialized,P>(sampler,!has_authored_flight && !is_photon,
            source,analytic,origin,leg_dir,leg_lim,leg_cand,
            leg_blim,leg_optical,primary,prefix,medium_prefix,weight,camera_transmittance,light,rng,distance,vertex,light_point,noisy_medium,is_photon);
        if(transport_stalled || path_sample_nonfinite) break;
    }
    if(scatter && position_only()) {
        route_after_surface(slot,false,false);
        return true;
    }
    if(medium_prefix.enabled) scale_prefix(slot,medium_prefix.weight);
    if(is_photon) {
        if (transport_stalled) { record_medium_stall(slot); route_after_surface(slot,false,false); return true; }
        if (path_sample_nonfinite) { invalidate_continuation(slot); return true; }
        path_pixels[column_address(PathColumn.Rng,slot)]=rng;
        store_vector(PathColumn.ThroughputR,slot,weight);
        path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)]=asuint(-1.);
        if (!any(weight>float3(0.)) && !(deferred_spectrum() && any(prefix_weight(slot)>float3(0.)))) {
            if (tracks_optics() && path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u)
                enqueue(PathQueue.Finish,PathColumn.FinishSlots,slot);
            return true;
        }
        return false;
    }
    if(primary && frame.flags.z>0. && !scatter) for(uint k=0u;k<3u;k++)
        path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]=asuint(camera_transmittance[k]);
    if (transport_stalled) { record_medium_stall(slot); route_after_surface(slot,false,false); return true; }
    if(primary && !catcher_pass() && path_settings.environment.w!=0u && !nominal_controls()) {
        let prev_weight=load_vector(PathColumn.ThroughputR,slot);
        let prev_light=load_vector(PathColumn.RadianceR,slot);
        if(!scatter && frame.flags.z==0.) {
            for(uint k=0u;k<3u;++k) {
                let prev_t=asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]);
                let ratio=prev_weight[k]>0. ? weight[k]/prev_weight[k] : 0.;
                path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]=asuint(prev_t*ratio);
            }
        }
        if(noisy_medium || scatter || any(weight!=prev_weight) || any(light!=prev_light)) {
            // The radiance delta is already in film space.
            let vol_emit=max(light-prev_light,float3(0.));
            add_sample_guides(slot,float4(vol_emit,1.),float3(0.));
        }
    }
    if(path_sample_nonfinite) { invalidate_continuation(slot); return true; }
    if((light_point.count!=0u || scatter) && tracks_optics()) {
        // The integration queue owns this record until all its phase and
        // interval connections drain. Capture once even when both need it.
        uint segment=0u;
        if(path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u) {
            segment=medium_word_at(MediumColumn.OpticalRecords,0u)+segment_words()*record;
            write_segment(segment,path_segment(optical));
        }
        path_pixels[medium_word_at(MediumColumn.OpticalRecord,slot)]=segment;
    }
    if(light_point.count!=0u) {
        uint total=lights_seen.selected.count+light_point.count;
        if(lights_seen.selected.count==0u || path_random(lights_seen.rng)*float(total)<float(light_point.count)) {
            let words=(path_medium_bounds()+31u)>>5u;
            for(uint word=0u;word<words;word++) {
                path_pixels[membership_address(slot,light_membership,word)]=path_pixels[membership_address(slot,leg_membership,word)];
            }
            lights_seen.selected.world=light_point.world;
            lights_seen.selected.source=source;
            lights_seen.selected.weight=light_point.weight/probability;
            lights_seen.selected.log_scale=light_point.log_scale;
            lights_seen.selected.optical_length=light_point.optical_length;
            lights_seen.direction=direction;
        }
        lights_seen.selected.count=total;
    }
    path_pixels[column_address(PathColumn.Rng,slot)]=rng;
    store_vector(PathColumn.RadianceR,slot,light);
    if (has_lighting_passes()) {
        uint addr = slot_pixel_address(slot);
        let med_emitted = light - prev_light;
        if (any(med_emitted != float3(0.))) add_direct_or_hit_layer_at(addr, LAYER_BUCKET_EMISSION, med_emitted);
        if (scatter || light_point.count != 0u) snapshot_layer_vertex_at(addr, 0u, 0u, 0u);
    }
    if (extra_guides_enabled()) {
        let mark_vol = noisy_medium || scatter || any(weight != incoming) || any(light != prev_light);
        if (scatter || mark_vol) {
            uint ebase = extra_guide_pixel_base(slot_pixel_address(slot));
            if (scatter) record_spec_hit_distance_at(ebase, distance);
            if (mark_vol) set_extra_guide_flag_at(ebase, 16u);
        }
    }
    store_vector(PathColumn.ThroughputR,slot,weight);
    path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)]=asuint(-1.); // Endpoint attenuation has already been applied.
    if(scatter) {
        if(primary && (has_catcher_film() || (first_outputs_requested() && !catcher_pass() && path_pixels[column_address(PathColumn.FirstAccepted,slot)]==0u)))
            path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_scattered_camera;
        if(primary && !catcher_pass() && first_outputs_requested() &&
            (crypto_sample_base()!=0u || path_settings.environment.z!=0u) &&
            path_pixels[column_address(PathColumn.FirstAccepted,slot)]==0u) {
            if(kind==EndpointKind.Geometry || (kind==EndpointKind.Open && endpoint<=ray.TMax && endpoint<REG_FP32_MAX)) {
                path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_pending_camera_data|(ray_permissions(slot)<<film_pending_ray_event_shift);
                // Surface terms are idle until the camera output queue drains.
                save_term(result_id(slot,REG_PATH_MEDIUM_CAMERA_ORIGIN_TERM),ray.Origin);
                save_term(result_id(slot,REG_PATH_MEDIUM_CAMERA_WEIGHT_TERM),incoming);
                store_vector(PathColumn.OutputDirX,slot,direction);
                path_pixels[column_address(PathColumn.OutputLobe,slot)]=path_pixels[column_address(PathColumn.Maximum,slot)];
                append_boundary(PATH_QUEUE_FIRST_OUTPUT,PathColumn.OutputSlots,slot);
            }
        }
        if(has_procedural_hits()) set_gaussian_source(slot,uint2(~0u));
        // The scatter source reads these coefficients using idle surface rows.
        save_membership(slot,scatter_membership,vertex.occupied_mask);
        if(path_medium_bounds()==0u) {
            save_term(result_id(slot,REG_PATH_MEDIUM_SCATTERING_TERM),vertex.components[0].scattering);
            // In a homogeneous world, a connection to infinity has zero
            // transmittance if every spectral channel has positive extinction.
            let opaque_world=!vertex.varying && all(vertex.extinction>float3(0.));
            save_term(result_id(slot,REG_PATH_MEDIUM_PHASE_TERM),float3(vertex.components[0].anisotropy,vertex.scattering_power,float(opaque_world)));
        } else {
            save_term(result_id(slot,REG_PATH_MEDIUM_SCATTERING_TERM),float3(vertex.log_scale,0.,0.));
        }
        store_vector(PathColumn.OriginX,slot,origin+direction*distance);
        path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)]=asuint(analytic/probability);
        path_pixels[medium_word_at(MediumColumn.ScatterSource,slot)]=source;
        lights_seen.scatter=true;
    }
    // Vertex and proposal state is published before evaluating the detector.
    if(path_has_arrival_sensor() && any(light_point.emission>0.)) {
        float3 detected=0.;
        for(uint k=0u;k<3u;k++) if(light_point.emission[k]>0.)
            detected[k]=light_point.emission[k]*arrival(slot,light_point.arrival_length[k])[k];
        store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+detected);
    }
    return scatter;
}
void integrate_medium<P:IProgram>(uint3 dispatch_id) {
    let slot=closest_slot(dispatch_id);
    if(has_catcher_film()) path_pixels[column_address(PathColumn.FilmFlags,slot)]&=~film_receiver_segment;
    if(path_pixels[column_address(PathColumn.RayEvent,slot)]==0u) return;
    let ray=path_segment_ray(slot);
    let kind=EndpointKind(path_pixels[column_address(PathColumn.FilmFlags,slot)]&(film_analytic_emitter|uint(EndpointKind.Geometry)));
    if (photon_pass()) {
        if (kind != EndpointKind.Geometry) return;
        let hit_object = path_pixels[column_address(PathColumn.HitObject, slot)];
        uint flags = material_records[material_record(hit_object)].tag.z;
        if (terminate_opaque_photon(slot,flags)) return;
    }
    if (nominal_controls()) {
        if(kind!=EndpointKind.Geometry)
            enqueue(PathQueue.Miss,PathColumn.MissSlots,slot);
        else route_medium_endpoint(slot,path_pixels[column_address(PathColumn.HitInstance,slot)],path_pixels[column_address(PathColumn.HitObject,slot)]);
        return;
    }
    let endpoint=kind==EndpointKind.Open ? REG_FP32_MAX : asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
    SegmentLights visits={};
    bool ended=medium_leg<P>(slot,dispatch_id.x,ray,endpoint,kind,visits);
    flush_segment_light(slot,visits);
    if(ended) return;
    if(kind!=EndpointKind.Geometry)
        enqueue(PathQueue.Miss,PathColumn.MissSlots,slot);
    else route_medium_endpoint(slot,path_pixels[column_address(PathColumn.HitInstance,slot)],path_pixels[column_address(PathColumn.HitObject,slot)]);

}
uint queue_medium_light(uint slot,uint term,OpaqueConnection c) {
    if(deferred_spectrum()) c.mask|=rgb_connection_bit;
    if(arrival_sensor() && term!=REG_PATH_MEDIUM_ENVIRONMENT_TERM) {
        if((c.mask&flight_light)!=0u) {
            store_camera_value(slot,medium_length_plane(term),detected_flight_length);
            return queue_connection(slot,term,c);
        }
        let ior=c.segment.medium().ior;
        let prefix=term>=segment_light_term() ? camera_value(slot,CameraPlane.SegmentProposalLength)
            : camera_value(slot,CameraPlane.OpticalLength)+length(c.origin-camera_vector(slot,CameraPlane.PhysicalOrigin))*ior;
        store_camera_value(slot,medium_length_plane(term),c.segment.arrival_length(prefix));
    }
    return queue_connection(slot,term,c);
}
uint medium_analytic_proposals(uint slot,uint first,uint index,float3 world,float3 incident,PathMediumInterval medium,PathSampler sampler,float3 weight,uint optical,float3 throughput) {
    uint published=0u;
    if(index!=~0u) {
        let u=path_light(sampler);
        let contribution=lights[index].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
        if((contribution&REG_RAY_VOLUME)!=0u) {
            let light=light_values<Unspecialized>(index);
            let groups=lights[index].shadow_offsets[REG_LIGHT_LINK_WORD];
            let flags=lights[index].shadow_offsets[REG_LIGHT_RAY_WORD];
            let mask=(flags&REG_LIGHT_RAY_SHADOWED)!=0u ? REG_RAY_SHADOW : 0u;
            let casters=(flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u ? ~0u : lights[index].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
            let scale=weight;
            let source=emitter_sample_li<Unspecialized>(light,index,world,u.xy,sampler.index);
            if(has_authored_flight && !source.delta) {
                let phase=phase_direction(medium,incident,path_scatter(sampler).xyz);
                var rng=pixel_hash(path_pixels[column_address(PathColumn.Rng,slot)]^first);
                float pdf;
                let axis=segment_light_direction<Unspecialized>(light,world,source.direction,source.pdf,rng,pdf);
                if(pdf>0.) {
                    let cosine=dot(incident,axis);
                    let value=scale*medium.linked_phase(cosine,contribution,groups)*(mis_power(pdf,medium.pdf(cosine))/pdf);
                    OpaqueConnection c={world,axis,REG_FP32_MAX,flight_light|volume_connection_mask,index,throughput*value,OutgoingSegment(optical,REG_FP32_MAX)};
                    if(any(value>0.)) { queue_medium_light(slot,first+REG_PATH_SOURCE_SAMPLE,c); published|=1u<<REG_PATH_SOURCE_SAMPLE; }
                }
                if(phase.measure>0.) {
                    let mis=phase.pdf>0. ? mis_power(phase.pdf,segment_light_pdf<Unspecialized>(light,world,phase.direction)) : 1.;
                    let value=scale*medium.linked_phase(phase.cosine,contribution,groups,phase.pdf==0.)*(mis/phase.measure);
                    OpaqueConnection c={world,phase.direction,REG_FP32_MAX,flight_light|volume_connection_mask,index,throughput*value,OutgoingSegment(optical,REG_FP32_MAX)};
                    if(any(value>0.)) { queue_medium_light(slot,first+REG_PATH_CONTINUATION_SAMPLE,c); published|=1u<<REG_PATH_CONTINUATION_SAMPLE; }
                }
                return published;
            }
            if(source.delta || source.pdf>0.) {
                let cosine=dot(incident,source.direction);
                let mis=source.delta ? 1. : mis_power(source.pdf,medium.pdf(cosine))/source.pdf;
                let value=scale*mis*medium.linked_phase(cosine,contribution,groups)*path_spectrum(source.radiance,true);
                OpaqueConnection c={world,source.direction,source.distance,mask|volume_connection_mask,casters,throughput*value,OutgoingSegment(optical,source.distance)};
                if(any(value>0.)) {
                    queue_medium_light(slot,first+REG_PATH_SOURCE_SAMPLE,c);
                    published|=1u<<REG_PATH_SOURCE_SAMPLE;
                }
            }
            if(source.delta) return published;
            let phase=phase_direction(medium,incident,path_scatter(sampler).xyz);
            let end=emitter_eval_li<Unspecialized>(light,world,phase.direction);
            if(end.pdf>0. && any(end.radiance>0.) && phase.measure>0.) {
                let mis=phase.pdf>0. ? mis_power(phase.pdf,end.pdf) : 1.;
                let value=scale*mis/phase.measure*medium.linked_phase(phase.cosine,contribution,groups,phase.pdf==0.)*path_spectrum(end.radiance,true);
                OpaqueConnection c={world,phase.direction,end.distance,mask|volume_connection_mask,casters,throughput*value,OutgoingSegment(optical,end.distance)};
                if(any(value>0.)) {
                    queue_medium_light(slot,first+REG_PATH_CONTINUATION_SAMPLE,c);
                    published|=1u<<REG_PATH_CONTINUATION_SAMPLE;
                }
            }
        }
    }
    return published;
}
PathMediumInterval world_scattering_medium(uint slot,out bool opaque_world) {
    PathMediumInterval vertex={};
    vertex.components[0].scattering=read_term(slot,REG_PATH_MEDIUM_SCATTERING_TERM);
    let phase=read_term(slot,REG_PATH_MEDIUM_PHASE_TERM);
    vertex.components[0].anisotropy=phase.x;
    vertex.component_groups[0]=world_medium_groups();
    vertex.scattering_power=phase.y;
    opaque_world=phase.z!=0.;
    return vertex;
}
void finish_medium_sources<P:IProgram>(uint entry,float3 world,float3 incident,PathMediumInterval medium,
    bool opaque_world,PathSampler sampler,float3 weight,uint optical,uint published) {
    let slot=entry&medium_slot_mask;
    let bounce=path_progress(slot);
    if(bounce==0u && !catcher_pass() && path_settings.environment.w!=0u && !nominal_controls()) {
        var scat=float3(0.);
        let guide_components=medium.component_count();
        for(uint i=0u;i<guide_components;++i) scat+=medium.component(i).scattering;
        let resp=vork_path_wavelength>0. ? spectral_factors(4u) : float3(1.);
        add_sample_guides(slot,float4(max(weight*scat*resp,float3(0.)),1.),float3(0.));
    }
    let volume=path_pixels[medium_word_at(MediumColumn.VolumeDepth,slot)];
    let continuation=path_depths(slot).x<path_settings.bounces.x && volume<path_settings.limits.x;
    if(has_authored_flight) {
        let axis=segment_direction(path_environment(sampler));
        let cosine=dot(incident,axis);
        let pdf=1./(4.*REG_PI);
        // One shadow record represents a uniformly selected nonzero component.
        var rng=pixel_hash(path_pixels[column_address(PathColumn.Rng,slot)]^REG_SAMPLING_STREAM_SHADOW_ALPHA);
        uint count=0u,groups=0u;
        float3 response=float3(0.);
        let components=medium.component_count();
        for(uint i=0u;i<components;++i) {
            uint receiver;
            let m=medium.component(i,receiver);
            let value=m.scattering*medium_phase(m.anisotropy,cosine);
            if(any(value>0.)) {
                ++count;
                if(count==1u || path_random(rng)*float(count)<1.) {
                    response=value;
                    groups=receiver;
                }
            }
        }
        let value=response*(float(count)*mis_power(pdf,continuation ? medium.pdf(cosine) : 0.)/pdf);
        OpaqueConnection c={world,axis,REG_FP32_MAX,flight_emission|REG_RAY_VOLUME,groups,weight*value,OutgoingSegment(optical,REG_FP32_MAX)};
        if(count!=0u) {
            queue_connection(slot,REG_PATH_MEDIUM_ENVIRONMENT_TERM,c);
            published|=(1u<<REG_PATH_MEDIUM_ENVIRONMENT_TERM)|detected_emission_bit;
        }

    }
    else {
        if(!opaque_world && (frame.environment_links.x&REG_RAY_VOLUME)!=0u) {
            float pdf;
            let axis=environment_direction(path_environment(sampler),pdf);
            if(pdf>0.) {
                let cosine=dot(incident,axis);
                let response=medium.linked_phase(cosine,frame.environment_links.x,frame.environment_links.y);
                let value=response*path_environment(axis,REG_RAY_VOLUME,0u,float3(0.),true)*(mis_power(pdf,continuation ? medium.pdf(cosine) : 0.)/pdf);
                OpaqueConnection c={world,axis,REG_FP32_MAX,REG_RAY_VOLUME|volume_connection_mask,~0u,weight*value,OutgoingSegment(optical,REG_FP32_MAX)};
                if(any(value>0.)) {
                    queue_medium_light(slot,REG_PATH_MEDIUM_ENVIRONMENT_TERM,c);
                    published|=1u<<REG_PATH_MEDIUM_ENVIRONMENT_TERM;
                }
            }
        }
        uint med_lg_mesh = LIGHT_GROUP_NONE, med_lg_field = LIGHT_GROUP_NONE;
#ifndef VORK_NO_FIELD_SOURCE
        if(path_settings.implicit.w!=0u || has_volume_sources()) {
            let source=field_or_volume_source<P>(world,float3(0.),float3(0.),sampler);
            if(source.found && (objects[source.object].metadata.y&REG_RAY_VOLUME)!=0u && any(source.emitted>float3(0.))) {
                let connection=(all(source.face==float3(0.)) ? source.point : origin_offset(source.object,source.point,source.face,-source.direction))-world;
                let distance=length(connection);
                if(distance>0.) {
                    let cosine=dot(incident,source.direction);
                    let value=medium.phase(cosine)*source.emitted*(mis_power(source.pdf,continuation ? medium.pdf(cosine) : 0.)/source.pdf);
                    OpaqueConnection c={world,connection/distance,distance,REG_RAY_VOLUME|volume_connection_mask,~0u,weight*value,OutgoingSegment(optical,length(source.point-world))};
                    if(any(value>0.)) {
                        queue_medium_light(slot,REG_PATH_MEDIUM_FIELD_TERM,c);
                        published|=1u<<REG_PATH_MEDIUM_FIELD_TERM;
                        if (light_group_count() != 0u) med_lg_field = light_group_for_object(source.object);
                    }
                }
            }
        }
#endif
        MeshProposal mesh;
        if(prepare_mesh_proposal(world,sampler,mesh) && (mesh.visible&REG_RAY_VOLUME)!=0u) {
            let cosine=dot(incident,mesh.axis);
            let value=medium.phase(cosine)*mesh.power*(mis_power(mesh.density,continuation ? medium.pdf(cosine) : 0.)/mesh.density);
            OpaqueConnection c={world,mesh.ray_direction,mesh.maximum,REG_RAY_VOLUME|volume_connection_mask,~0u,weight*value,OutgoingSegment(optical,mesh.distance)};
            if(any(value>0.)) {
                let record=queue_medium_light(slot,REG_PATH_MEDIUM_MESH_TERM,c);
                published|=1u<<REG_PATH_MEDIUM_MESH_TERM;
                if (light_group_count() != 0u) med_lg_mesh = light_group_for_object(mesh.source.object);
                if(!mesh.constant_source) publish_source(mesh.source,mesh.axis,uint3(record,0u,0u));
            }
        }
        if (light_group_count() != 0u && published != 0u) {
            path_pixels[column_address(PathColumn.ConnectionGroups,slot)] =
                PACKED_LIGHT_GROUP_NONE | (pack_lg(med_lg_mesh) << 10u) | (pack_lg(med_lg_field) << 20u);
        }
    }
    if(published!=0u)
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
    if(published!=0u || (entry&medium_segment_bit)!=0u)
        queue_medium(PATH_QUEUE_MEDIUM_RESOLVE,MediumColumn.ResolveSlots,(entry&~medium_scatter_bit)|(published!=0u ? medium_scatter_bit : 0u));
    var rng=path_pixels[column_address(PathColumn.Rng,slot)];
    if(arrival_sensor()) advance_optics(slot,world,boundary_ior(occupancy(slot).current()));
    if(continuation) {
        var phase=phase_direction(medium,incident,path_scatter(sampler).xyz);
        if(path_settings.clamp.y<=0.) phase=medium_guided_continuation<Unspecialized>(medium,phase,incident,world,rng);
        if(deferred_spectrum()) scale_prefix(slot,spectral_prefix_color(slot,phase.weight));
        weight*=phase.weight;
        if(!all(isfinite(weight))) { invalidate_continuation(slot); return; }
        if(bounce>=REG_PATH_ROULETTE_START) {
            let keep=path_survival(weight,boundary_ior(occupancy(slot).current())/(tracks_optics() ? asfloat(path_pixels[column_address(PathColumn.CameraIor,slot)]) : 1.));
            let survives=path_roulette(sampler)<=keep;
            if(deferred_spectrum()) scale_prefix(slot,survives ? 1./keep : 0.);
            weight=survives ? weight/keep : float3(0.);
        }
        if(any(weight>0.) || (deferred_spectrum() && any(prefix_weight(slot)>float3(0.)))) {
            store_vector(PathColumn.ThroughputR,slot,weight);
            let full_phase=phase.pdf>0. ? medium.phase(phase.cosine) : phase.weight*phase.measure;
            let linked=medium.linked_phase(phase.cosine,frame.environment_links.x,frame.environment_links.y,phase.pdf==0.);
            let environment_weight=linked/select(full_phase>float3(0.),full_phase,float3(1.));
            for (uint i=0u;i<3u;++i) path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+i,slot)]=asuint(environment_weight[i]);
            store_vector(PathColumn.DirectionX,slot,phase.direction);
            store_vector(PathColumn.LastWorldX,slot,world);
            path_pixels[column_address(PathColumn.PreviousPdf,slot)]=asuint(phase.pdf);
            path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(REG_FP32_MAX);
            path_pixels[column_address(PathColumn.RayEvent,slot)]=REG_RAY_VOLUME;
            if (photon_caustics_enabled()) {
                path_pixels[column_address(PathColumn.FilmFlags,slot)]&=~(photon_receiver_chain|photon_glass_chain|photon_reflect_chain|photon_eye_weight_mask);
            }
            advance_layer_scatter(slot, LAYER_CLASS_VOLUME);
            path_pixels[column_address(PathColumn.LightGroups,slot)]=0u;
            uint4 depths=path_depths(slot);
            depths.x++;
            store_work_depths(path_pixels,path_settings.propagation.y,slot,depths);
            path_pixels[medium_word_at(MediumColumn.VolumeDepth,slot)]=volume+1u;
            path_pixels[column_address(PathColumn.Rng,slot)]=rng;
            enqueue(PathQueue.Closest,PathColumn.ClosestSlots,slot);
            return;
        }
    }
    enqueue(PathQueue.Finish,PathColumn.FinishSlots,slot);
}
void medium_light_sources<P:IProgram>(uint3 dispatch_id) {
    medium_dispatch_index=dispatch_id.x;
    let entry=path_pixels[medium_word_at(MediumColumn.SourceSlots,dispatch_id.x)];
    let slot=entry&medium_slot_mask;
    medium_path_slot=slot;
    cache_phase_samples=true;
    var segment=(entry&medium_segment_bit)!=0u;
    for(uint phase=0u;;phase++) {
        if(loop_exhausted(phase,REG_PATH_TWO_PHASE_STEPS,REG_LOOP_SITE_MEDIUM_SOURCE_PHASE)) return;
        let at=medium_word_at(MediumColumn.LightPoints,0u)+MediumColumn.LightPointsWidth*slot;
        let world=segment ? walk_vector(PATH_SEGMENT_LIGHT_WORLD(at)) : load_vector(PathColumn.OriginX,slot);
        let incident=segment && has_authored_flight ? flight_vector(slot,FlightPlane.SegmentDirection) : load_vector(PathColumn.DirectionX,slot);
        restore_wavelength(slot);
        bool opaque_world=false;
        PathMediumInterval medium;
        if(segment || path_medium_bounds()!=0u) {
            let log_scale=segment ? asfloat(path_pixels[at+PATH_SEGMENT_LIGHT_LOG_SCALE]) : read_term(slot,REG_PATH_MEDIUM_SCATTERING_TERM).x;
            medium=medium_interval(world,float3(0.),0.,REG_FP32_MAX,false,segment ? light_membership : scatter_membership,false,log_scale);
        } else medium=world_scattering_medium(slot,opaque_world);
        if(transport_stalled) {
            record_medium_stall(slot);
            if(!segment) {
                if((entry&medium_segment_bit)!=0u) queue_medium(PATH_QUEUE_MEDIUM_RESOLVE,MediumColumn.ResolveSlots,entry&~medium_scatter_bit);
                route_after_surface(slot,false,false);
                return;
            }
            transport_stalled=false;
        }
        let first=segment ? segment_light_term() : REG_PATH_ANALYTIC_BASE;
        if(segment) {
            save_term(result_id(slot,first+REG_PATH_SOURCE_SAMPLE),float3(0.));
            save_term(result_id(slot,first+REG_PATH_CONTINUATION_SAMPLE),float3(0.));
        }
        let sampler=medium_sampler(slot);
        let weight=segment ? float3(1.) : load_vector(PathColumn.ThroughputR,slot);
        let proposal_weight=segment ? walk_vector(at+PATH_SEGMENT_LIGHT_WEIGHT) : float3(asfloat(path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)]));
        let optical=tracks_optics() ? path_pixels[medium_word_at(MediumColumn.OpticalRecord,slot)] : 0u;
        let source=segment ? path_pixels[at+PATH_SEGMENT_LIGHT_SOURCE] : path_pixels[medium_word_at(MediumColumn.ScatterSource,slot)];
        let published=medium_analytic_proposals(slot,first,source,world,incident,medium,sampler,proposal_weight,optical,weight);
        if(!segment) {
            finish_medium_sources<P>(entry,world,incident,medium,opaque_world,sampler,weight,optical,published);
            return;
        }
        if((entry&medium_scatter_bit)==0u) {
            queue_medium(PATH_QUEUE_MEDIUM_RESOLVE,MediumColumn.ResolveSlots,entry);
            return;
        }
        segment=false;
    }
}
void medium_connection(uint3 dispatch_id) {
    medium_dispatch_index=dispatch_id.x;
    let record=connection_record(dispatch_id.x);
    // Shadow Trace and Shadow Shade publish the straight connection's final
    // visibility before volume tracking. A blocked connection has zero weight.
    let destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    if(is_ao_result(result_slot(destination),destination)) return;
    let at=connection_base()+3u*destination;
    let value=walk_vector(at);
    if(!any(value!=0.)) return;
    let origin=connection_vector(record,connection_origin_word);
    let direction=connection_vector(record,connection_direction_word);
    let distance=connection_distance(record);
    uint candidates;
    if(!crosses_medium(origin,direction,distance,candidates)) return;
    if(spectral_camera()) restore_connection_wavelength(record,result_slot(path_pixels[connection_word(record,PATH_CONNECTION_RESULT)]));
    uint rng=pixel_hash(path_pixels[connection_word(record,PATH_CONNECTION_SEED)]^REG_SAMPLING_STREAM_VOLUME_RESIDUAL);
    let shadow=light_shadow_connection(record);
    // Publish each interval before the next density callable. Keeping the running
    // RGB in raygen locals across those calls corrupted shadow transmission on 595.
    float cursor=0.;
    let shadow_intervals_limit=medium_interval_limit();
    for(uint trips=0u;;trips++) {
        if(!(cursor<distance)) break;
        if(loop_exhausted(trips,shadow_intervals_limit,REG_LOOP_SITE_SHADOW_INTERVALS)) {return;}
        let segment=medium_interval(origin,direction,cursor,distance,false,~0u,false,0.,(frame.medium.w&2u)!=0u ? OutgoingSegment(path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)],0.).medium().object : ~0u,candidates,REG_FP32_MAX,shadow);
        let tr=interval_transmittance(segment,origin,direction,cursor,segment.end,float3(1.),rng);
        let remaining=walk_vector(at)*tr;
        save_term(destination,remaining);
        if(transport_stalled) {
            record_medium_stall(result_slot(destination));
            return;
        }
        if(!any(remaining!=0.)) return;
        cursor=segment.end;
    }
}
#endif
float3 medium_detector_term(uint slot,uint term) {
    let value=read_term(slot,term);
    if(!arrival_sensor() || !any(value!=0.)) return value;
    let distance=term==REG_PATH_MEDIUM_ENVIRONMENT_TERM ? REG_FP32_MAX : camera_value(slot,medium_length_plane(term));
    if(distance==detected_flight_length) return value;
    return value*arrival(slot,distance);
}
void resolve_segment_light(uint3 dispatch_id) {
    let entry=path_pixels[medium_word_at(MediumColumn.ResolveSlots,dispatch_id.x)];
    let slot=entry&medium_slot_mask;
    restore_incident_wavelength(slot,(entry&medium_rgb_bit)!=0u);
    let response=vork_path_wavelength>0. && !arrival_sensor() ? spectral_factors(4u) : float3(1.);
    var seg_analytic=float3(0.);
    var scat_analytic=float3(0.);
    var light=float3(0.);
    let limit=(entry&medium_direct_bit)!=0u ? scene_clamp_limits().x : scene_clamp_limits().y;
    uint dropped=0u;
    uint conn_lg = light_group_count() != 0u ? path_pixels[column_address(PathColumn.ConnectionGroups,slot)] : 0x3fffffffu;
    if((entry&medium_segment_bit)!=0u) {
        let first=segment_light_term();
        let segment=medium_detector_term(slot,first+REG_PATH_SOURCE_SAMPLE)+medium_detector_term(slot,first+REG_PATH_CONTINUATION_SAMPLE);
        if(has_catcher_film() && (path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_receiver_segment)!=0u) {
            if(!catcher_pass()) {
                let pixel=slot_pixel(slot);
                store_catcher_foreground(pixel,catcher_foreground(pixel)+clamp_sample(segment*response,limit,dropped));
            }
        } else seg_analytic+=segment;
    }
    if((entry&medium_scatter_bit)!=0u) {
        let published=path_pixels[column_address(PathColumn.ConnectionMask,slot)];
        uint terms=published&surface_connection_mask;
        while(terms!=0u) {
            let term=uint(firstbitlow(terms));
            terms&=terms-1u;
            let value=term==REG_PATH_MEDIUM_ENVIRONMENT_TERM && (published&detected_emission_bit)!=0u
                ? read_term(slot,term) : medium_detector_term(slot,term);
            if(term<REG_PATH_ENVIRONMENT_BASE) scat_analytic+=value;
            else {
                let c = clamp_sample(value*response,limit,dropped);
                light+=c;
                if (light_group_count() != 0u) {
                    uint g = term == REG_PATH_MEDIUM_ENVIRONMENT_TERM ? light_group_env()
                        : (term == REG_PATH_MEDIUM_MESH_TERM ? unpack_lg(conn_lg, 10u) : unpack_lg(conn_lg, 20u));
                    add_light_group_radiance(slot, g, c);
                }
            }
        }
    }
    // The equiangular and collision samples estimate the same analytic lamps.
    // Apply the profile clamp once to their MIS sum, including on escaped legs.
    let analytic = seg_analytic + scat_analytic;
    if (light_group_count() != 0u) {
        let clamped = clamp_sample_result(analytic * response, limit, dropped);
        light += clamped.value;
        if (clamped.valid) {
            if (any(seg_analytic != float3(0.))) {
                let at = medium_word_at(MediumColumn.LightPoints, 0u) + MediumColumn.LightPointsWidth * slot;
                uint seg_src = path_pixels[at + PATH_SEGMENT_LIGHT_SOURCE];
                if (seg_src != ~0u) add_light_group_radiance(slot, light_group_for_light(seg_src), seg_analytic * response * clamped.scale);
            }
            if (any(scat_analytic != float3(0.))) {
                uint scat_src = path_pixels[medium_word_at(MediumColumn.ScatterSource, slot)];
                if (scat_src != ~0u) add_light_group_radiance(slot, light_group_for_light(scat_src), scat_analytic * response * clamped.scale);
            }
        }
    } else {
        light+=clamp_sample(analytic*response,limit,dropped);
    }
    store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+light);
    if (has_lighting_passes() && any(light != float3(0.))) {
        uint lstate = load_layer_state(slot_pixel_address(slot));
        uint v_cls = (lstate >> 5u) & 7u;
        uint v_scat = (lstate >> 8u) & 3u;
        add_classified(slot, v_scat == 0u ? LAYER_CLASS_VOLUME : v_cls, v_scat != 0u, light);
    }
    record_light_drops(slot,dropped);
}
