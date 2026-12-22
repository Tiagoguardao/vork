// Unbiased direct-light NEE + exact 3-strategy MIS through rough thin-walled
// dielectric sheets (1-sheet and 2-sheet chains, e.g. single pane or thin box).
// Compiled only when VORK_THIN_ROUGH_CONNECTION is active on scenes that have
// rough thin-walled transmitting materials.
//
// Stage split (keeps SURFACE_STAGE free of RayQuery and dielectric_surface):
//   - SURFACE_STAGE (VORK_THIN_ROUGH_SURFACE): records compact per-vertex
//     descriptors into thin_sheet_record(slot) (PATH_THIN_SHEET_WORDS = 96).
//   - RESOLVE_STAGE (VORK_THIN_ROUGH_RESOLVE): runs thin_sheet_resolve()
//     after Shadow finishes, executing Strategy 2 connections and rescaling
//     Strategy 1a/1b/environment terms by exact 3-strategy power-heuristic MIS.
//     All probes route through a single state-machine loop (one call site to
//     thin_sheet_probe_next and zero [noinline] functions, keeping SPIR-V small
//     and OpFunction DontInline absent).
//   - MISS_STAGE (VORK_THIN_ROUGH_CONNECTION): reads thin_sheet_env_h2(slot)
//     for environment continuation MIS.

static const uint TS_REQ_P_ANALYTIC     = 1u;
static const uint TS_REQ_P_ENV          = 2u;
static const uint TS_REQ_Q_ANALYTIC_NEE = 4u;
static const uint TS_REQ_Q_ANALYTIC_CNT = 8u;
static const uint TS_REQ_Q_ENV_NEE      = 16u;
static const uint TS_REQ_Q_ENV_CNT      = 32u;
static const uint TS_REQ_Q_ADVANCE      = 64u;

bool is_rough_thin_closure(Closure c) {
    return c.geometry_thin_walled && c.transmission_weight > 0. && c.base_metalness < 1.
        && c.subsurface_weight == 0. && transport_rough_transmission(c);
}

#ifdef VORK_THIN_ROUGH_SURFACE
void thin_sheet_pack_receiver(uint at, Closure c, float3 smooth_n, float3 face_n) {
    write_walk_vector(at + 48u, c.base_color);
    path_pixels[at + 51u] = asuint(c.base_weight);
    path_pixels[at + 52u] = asuint(c.base_metalness);
    write_walk_vector(at + 54u, c.specular_color);
    path_pixels[at + 57u] = asuint(c.specular_weight);
    path_pixels[at + 58u] = asuint(c.specular_roughness);
    path_pixels[at + 59u] = asuint(c.specular_ior);
    path_pixels[at + 60u] = asuint(c.specular_roughness_anisotropy);
    path_pixels[at + 61u] = asuint(c.coat_weight);
    write_walk_vector(at + 62u, c.coat_color);
    path_pixels[at + 65u] = asuint(c.coat_roughness);
    path_pixels[at + 66u] = asuint(c.coat_ior);
    path_pixels[at + 67u] = asuint(c.coat_roughness_anisotropy);
    path_pixels[at + 68u] = asuint(c.coat_darkening);
    path_pixels[at + 69u] = asuint(c.fuzz_weight);
    write_walk_vector(at + 70u, c.fuzz_color);
    path_pixels[at + 73u] = asuint(c.fuzz_roughness);
    path_pixels[at + 74u] = asuint(c.thin_film_weight);
    path_pixels[at + 75u] = asuint(c.thin_film_thickness);
    path_pixels[at + 76u] = asuint(c.thin_film_ior);
    path_pixels[at + 77u] = uint(c.geometry_thin_walled);
    write_walk_vector(at + 78u, c.geometry_normal);
    write_walk_vector(at + 81u, c.geometry_tangent);
    write_walk_vector(at + 84u, c.geometry_coat_normal);
    write_walk_vector(at + 87u, c.geometry_coat_tangent);
    write_walk_vector(at + 90u, smooth_n);
    write_walk_vector(at + 93u, face_n);
}
#endif

#ifdef VORK_THIN_ROUGH_RESOLVE

struct ThinSheetProbe {
    bool found;
    bool reached_end;
    uint object;
    float t;
    float3 world;
    float3 face;
    float3 smooth_n;
    float3 normal;
    float3 tangent;
    float alpha;
    float anisotropy;
    float opacity;
    float weight;
    float3 prefix_transmittance;
};

// Advance along (origin, direction, max_t) through empty space, zero-opacity
// cutouts, partial-opacity cutouts and smooth/equal-IOR null thin sheets.
// Stops at the nearest built-in rough thin-walled sheet (found=true),
// at max_t with no rough sheet (reached_end=true), or at any opaque/solid/
// authored blocker (found=false, reached_end=false).
ThinSheetProbe thin_sheet_probe_next(
    float3 origin, float3 direction, float max_t, uint mask, uint groups, bool shadow_ray,
    bool want_closure, out Closure out_c
) {
    ThinSheetProbe result = {};
    out_c = {};
    result.prefix_transmittance = float3(1.);
    if (!(max_t > 0.)) { result.reached_end = true; return result; }
    let g = PathGeometry(path_words, path_hit_buffers);
    let max_crossings = min(max(path_settings.limits.z, 1u), 64u);
    var cur_origin = origin;
    var cur_max = max_t;
    for (uint crossing = 0u; crossing <= max_crossings; ++crossing) {
        RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> query;
        query.TraceRayInline(path_scene, RAY_FLAG_NONE, mask, path_ray(cur_origin, direction, cur_max));
        for (uint trips = 0u; query.Proceed(); ++trips) {
            if (loop_exhausted(trips, REG_RAY_QUERY_CANDIDATE_ALLOWANCE, REG_LOOP_SITE_PANE_QUERY)) return result;
            if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
            uint object = query.CandidateInstanceID();
            if (!catcher_keeps(object)) continue;
            if (shadow_ray) {
                if (groups != ~0u && !links_intersect(objects[object].metadata.x, groups)) continue;
                let cand = RayIntersection(query.CandidateInstanceIndex(), object, query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics());
                if (!connection_owns_hit<PathGeometry>(g, cand, query.CandidateWorldToObject3x4(), direction)) continue;
            } else {
                let owner = instance_has_solid_owner<PathGeometry>(g, query.CandidateInstanceIndex(), path_settings.boundaries.xw);
                if (!candidate_covers_side(object, query.CandidateTriangleFrontFace(), owner)) continue;
            }
            let r = material_record(object);
            let mat = material_records[r];
            if ((mat.tag.z & REG_FLAG_MEDIUM_BOUNDARY) != 0u) continue;
            let cand = RayIntersection(query.CandidateInstanceIndex(), object, query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics());
            let cov = fixed_triangle_coverage(g, cand, r);
            if (cov == 0.) continue;
            query.CommitNonOpaqueTriangleHit();
        }
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            result.reached_end = true;
            return result;
        }
        DielectricHit hit = {};
        hit.t = query.CommittedRayT();
        hit.instance = query.CommittedInstanceIndex();
        hit.object = query.CommittedInstanceID();
        hit.primitive = query.CommittedPrimitiveIndex();
        hit.world_to_object = query.CommittedWorldToObject3x4();
        hit.barycentrics = query.CommittedTriangleBarycentrics();
        let r = material_record(hit.object);
        if (material_records[r].tag.x != 0u) return result;
        let h = dielectric_surface<Unspecialized, NoPrograms, PathGeometry>(g, hit, direction, float2(0.), Lobe(0u, 0.));
        if (h.s.discarded || !material_covers_side<Unspecialized>(h.v, h.entering)) {
            if (crossing == max_crossings) return result;
            let next_o = surface_ray_origin(h.v.world, surface_position_error(hit.object, h.v.world), h.face, direction);
            let step = hit.t + dot(next_o - h.v.world, direction);
            cur_origin = next_o;
            cur_max = cur_max < REG_FP32_MAX ? max(0., cur_max - max(step, 0.)) : REG_FP32_MAX;
            if (cur_max <= 0.) { result.reached_end = true; return result; }
            continue;
        }
        var c = prepare_for_wavelength(RgbClosure(h.s.closure)).value;
        c = final_path_closure<Unspecialized>(c);
#ifdef VORK_NO_FILM
        c.thin_film_weight = 0.;
#endif
        let opacity = saturate(c.geometry_opacity);
        if (opacity <= 0.) {
            if (crossing == max_crossings) return result;
            let next_o = surface_ray_origin(h.v.world, surface_position_error(hit.object, h.v.world), h.face, direction);
            let step = hit.t + dot(next_o - h.v.world, direction);
            cur_origin = next_o;
            cur_max = cur_max < REG_FP32_MAX ? max(0., cur_max - max(step, 0.)) : REG_FP32_MAX;
            if (cur_max <= 0.) { result.reached_end = true; return result; }
            continue;
        }
        if (is_rough_thin_closure(c)) {
            result.found = true;
            result.object = hit.object;
            result.t = hit.t;
            result.world = h.v.world;
            result.face = h.face;
            result.smooth_n = h.s.geometric;
            result.normal = transport_valid_interface_normal(c.geometry_normal, h.face, -direction);
            result.tangent = c.geometry_tangent;
            result.alpha = specular_alpha(c.specular_roughness);
            result.anisotropy = c.specular_roughness_anisotropy;
            result.opacity = opacity;
            result.weight = h.s.weight;
            if (want_closure) out_c = c;
            return result;
        }
        if (crossing == max_crossings) return result;
        float3 pass_t = float3(0.);
        if (transport_null_boundary(c, 1., r, ~0u)) {
            let prep = transport_prepare<Unspecialized>(c, -direction, true, h.s.geometric, h.face);
            pass_t = path_spectrum(transport_delta_transmittance(c, -direction, prep) * h.s.weight);
        }
        let vis = (1. - opacity) + opacity * pass_t;
        result.prefix_transmittance *= vis;
        if (!any(result.prefix_transmittance > float3(0.))) return result;
        let next_o = pass_through_origin(h, h.v.world, surface_position_error(hit.object, h.v.world), direction, false);
        let step = hit.t + dot(next_o - h.v.world, direction);
        cur_origin = next_o;
        cur_max = cur_max < REG_FP32_MAX ? max(0., cur_max - max(step, 0.)) : REG_FP32_MAX;
        if (cur_max <= 0.) { result.reached_end = true; return result; }
    }
    return result;
}

Closure thin_sheet_proposal_closure(float3 n, float3 tangent, float alpha, float anisotropy) {
    Closure prop = {};
    prop.geometry_normal = n;
    prop.geometry_tangent = tangent;
    prop.specular_roughness = sqrt(clamp(alpha, 1e-6, 1.));
    prop.specular_roughness_anisotropy = anisotropy;
    return prop;
}

float3 thin_sheet_sample_dir(Closure prop, float3 target_dir, float2 uv, out float pdf) {
    pdf = 0.;
    let n = prop.geometry_normal;
    if (dot(n, target_dir) >= 0.) return float3(0.);
    let u_ref = reflect(target_dir, n);
    if (dot(n, u_ref) <= 1e-6) return float3(0.);
    let h = transport_visible_normal(prop, u_ref, uv);
    if (dot(n, h) <= 0. || dot(u_ref, h) <= 0.) return float3(0.);
    let v_q = reflect(-u_ref, h);
    if (dot(n, v_q) <= 1e-6) return float3(0.);
    pdf = microfacet_distribution(prop, h) * transport_visible_scale(prop, u_ref) * 0.25;
    if (!isfinite(pdf) || pdf <= 0.) { pdf = 0.; return float3(0.); }
    return -v_q;
}

float thin_sheet_pdf_dir(Closure prop, float3 target_dir, float3 omega) {
    let n = prop.geometry_normal;
    let v_q = -omega;
    if (dot(n, target_dir) >= 0. || dot(n, v_q) <= 1e-6) return 0.;
    let u_ref = reflect(target_dir, n);
    if (dot(n, u_ref) <= 1e-6) return 0.;
    let sum = v_q + u_ref;
    let len2 = dot(sum, sum);
    if (len2 <= 1e-20) return 0.;
    let h = sum * rsqrt(len2);
    if (dot(n, h) <= 0. || dot(u_ref, h) <= 0.) return 0.;
    let pdf = microfacet_distribution(prop, h) * transport_visible_scale(prop, u_ref) * 0.25;
    return isfinite(pdf) && pdf > 0. ? pdf : 0.;
}

struct ThinSheetLightEval {
    bool valid;
    float3 axis_q;
    float dist_q;
    float3 power_q;
    float pdf_shape_p;
    float pdf_shape_q;
    float g_ratio;
};

// Only receiver-independent endpoints can be reconnected through the sheet.
float thin_sheet_emitter_cosine(LightValues lamp,float3 endpoint,float3 world,float3 axis) {
    if(lamp.falloff.y==REG_EMITTER_RECEIVER_DISK) return 0.;
    let outward=lamp.position.w==3. ? lamp.direction.xyz : normalize(endpoint-lamp.position.xyz);
    return dot(emitter_two_sided_interior(lamp,world) ? -outward : outward,-axis);
}

ThinSheetLightEval thin_sheet_eval_light(
    bool is_directional, bool is_delta, bool is_env,
    uint light_index, LightValues lamp,
    float3 world_p, float3 axis_p, float dist_p, float3 endpoint, float density_p, float3 power_p,
    float3 world_q, uint groups_q
) {
    ThinSheetLightEval res = {};
    if (is_directional) {
        res.valid = true;
        res.axis_q = axis_p;
        res.dist_q = REG_FP32_MAX;
        res.power_q = is_env ? (density_p > 0. ? path_environment(axis_p, REG_RAY_TRANSMISSION, groups_q) / density_p : float3(0.)) : power_p;
        res.pdf_shape_p = density_p;
        res.pdf_shape_q = density_p;
        res.g_ratio = 1.;
        return res;
    }
#ifdef VORK_FACE_IMAGES
    let delta_q = emitter_endpoint_delta(lamp,endpoint,world_q);
#else
    let delta_q = endpoint - world_q;
#endif
    let d2_q = dot(delta_q, delta_q);
    if (!(d2_q > 1e-12)) return res;
    let dist_q = sqrt(d2_q);
    let axis_q = delta_q / dist_q;
    if (is_delta) {
        let src_q = emitter_sample_li<Unspecialized>(lamp, light_index, world_q, float2(0.5));
        if (!any(src_q.radiance > float3(0.))) return res;
        res.valid = true;
        res.axis_q = src_q.direction;
        res.dist_q = src_q.distance;
        res.power_q = path_spectrum(src_q.radiance, true);
        res.pdf_shape_p = 0.;
        res.pdf_shape_q = 0.;
        res.g_ratio = 1.;
        return res;
    }
    let cos_p = thin_sheet_emitter_cosine(lamp,endpoint,world_p,axis_p);
    let cos_q = thin_sheet_emitter_cosine(lamp,endpoint,world_q,axis_q);
    if (!(cos_p > 1e-6) || !(cos_q > 1e-6) || !(dist_p > 1e-6) || !(density_p > 0.)) return res;
    let eval_q = emitter_eval_li<Unspecialized>(lamp, world_q, axis_q);
    let eval_p = emitter_eval_li<Unspecialized>(lamp, world_p, axis_p);
    if (!(eval_q.pdf > 0.) || !(eval_p.pdf > 0.) || !any(eval_q.radiance > float3(0.))) return res;
    let g_p = cos_p / (dist_p * dist_p);
    let g_q = cos_q / d2_q;
    let g_ratio = g_p / max(g_q, 1e-30);
    if (!isfinite(g_ratio) || !(g_ratio > 0.)) return res;
    res.valid = true;
    res.axis_q = axis_q;
    res.dist_q = dist_q;
    res.power_q = path_spectrum(eval_q.radiance, true) / (density_p * g_ratio);
    res.pdf_shape_p = eval_p.pdf;
    res.pdf_shape_q = eval_q.pdf;
    res.g_ratio = g_ratio;
    return res;
}

Closure thin_sheet_unpack_closure(uint at, out float3 smooth_n, out float3 face_n) {
    Closure c = {};
    c.base_color = walk_vector(at + 48u);
    c.base_weight = asfloat(path_pixels[at + 51u]);
    c.base_metalness = asfloat(path_pixels[at + 52u]);
    c.specular_color = walk_vector(at + 54u);
    c.specular_weight = asfloat(path_pixels[at + 57u]);
    c.specular_roughness = asfloat(path_pixels[at + 58u]);
    c.specular_ior = asfloat(path_pixels[at + 59u]);
    c.specular_roughness_anisotropy = asfloat(path_pixels[at + 60u]);
    c.coat_weight = asfloat(path_pixels[at + 61u]);
    c.coat_color = walk_vector(at + 62u);
    c.coat_roughness = asfloat(path_pixels[at + 65u]);
    c.coat_ior = asfloat(path_pixels[at + 66u]);
    c.coat_roughness_anisotropy = asfloat(path_pixels[at + 67u]);
    c.coat_darkening = asfloat(path_pixels[at + 68u]);
    c.fuzz_weight = asfloat(path_pixels[at + 69u]);
    c.fuzz_color = walk_vector(at + 70u);
    c.fuzz_roughness = asfloat(path_pixels[at + 73u]);
    c.thin_film_weight = asfloat(path_pixels[at + 74u]);
    c.thin_film_thickness = asfloat(path_pixels[at + 75u]);
    c.thin_film_ior = asfloat(path_pixels[at + 76u]);
#ifdef VORK_NO_FILM
    c.thin_film_weight = 0.;
#endif
    c.geometry_opacity = 1.;
    c.geometry_thin_walled = path_pixels[at + 77u] != 0u;
    c.geometry_normal = walk_vector(at + 78u);
    c.geometry_tangent = walk_vector(at + 81u);
    c.geometry_coat_normal = walk_vector(at + 84u);
    c.geometry_coat_tangent = walk_vector(at + 87u);
    smooth_n = walk_vector(at + 90u);
    face_n = walk_vector(at + 93u);
    return c;
}

// Entry point called from resolve_vertex (RESOLVE_STAGE, mode 9).
// Uses one unified state-machine loop with a single thin_sheet_probe_next
// call site so Slang and Vulkan drivers emit one copy of dielectric_surface
// and RayQuery without retaining OpFunction DontInline.
void thin_sheet_resolve(uint slot, uint conn_lg, bool track_layers, uint first_class, uint scatter_count) {
    let at = thin_sheet_record(slot);
    let requests = path_pixels[at + 17u];
    if (requests == 0u) return;
    restore_wavelength(slot);
    path_camera_pixel = slot_pixel(slot);
    if (path_settings.pool.y > 1u) path_environment_plane = sample_plane(slot);
    set_material_texture_sample_count(path_sample_count());

    let is_mode_p = (requests & (TS_REQ_P_ANALYTIC | TS_REQ_P_ENV)) != 0u;
    let probe_origin_p = walk_vector(at);
    let world_p = walk_vector(at + 3u);

    // Mode P persistent fields
    float3 view_p = float3(0.);
    uint object_p = 0u;
    uint sheet_events_p = 0u, k2_events_p = 0u, env_q1_cont_events = 0u, env_q2_cont_events = 0u;
    uint rng = 0u;
    float3 throughput_p = float3(0.);
    float connection_limit_p = 0.;

    // Mode Q persistent fields
    uint prev_state = 0u, prev_depth = 0u, groups_p = 0u;
    float p_chain = 0.;
    float3 world_q = float3(0.), incoming_dir = float3(0.);
    float env_h2 = 0.;

    if (is_mode_p) {
        view_p = walk_vector(at + 18u);
        object_p = path_pixels[at + 21u];
        let ev_packed = path_pixels[at + 22u];
        sheet_events_p = ev_packed & 0xffu;
        k2_events_p = (ev_packed >> 8u) & 0xffu;
        env_q1_cont_events = (ev_packed >> 16u) & 0xffu;
        env_q2_cont_events = (ev_packed >> 24u) & 0xffu;
        rng = path_pixels[at + 23u];
        throughput_p = walk_vector(at + 24u);
        connection_limit_p = asfloat(path_pixels[at + 27u]);
    } else {
        prev_state = path_pixels[at + 8u];
        prev_depth = prev_state & 3u;
        groups_p = path_pixels[at + 7u];
        p_chain = asfloat(path_pixels[at + 19u]);
        world_q = walk_vector(at + 20u);
        incoming_dir = walk_vector(at + 23u);
    }

    let pass_count = is_mode_p ? 2u : 4u;
    [loop]
    for (uint pass = 0u; pass < pass_count; ++pass) {
        // Per-pass light and request decode.
        bool is_delta = false;
        bool is_directional = true;
        bool is_env = false;
        uint light_index = 0u;
        LightValues lamp = (LightValues)0;
        uint visible = 0u, lamp_links = 0u, casters = ~0u;
        float3 axis_p = float3(0.), endpoint = float3(0.), power_p = float3(0.);
        float dist_p = REG_FP32_MAX, density_p = 0., probability = 1.;
        float scale_p = 1.;
        uint lg_p = LIGHT_GROUP_NONE;

        // Mode Q per-pass fields
        float3 q_term = float3(0.);
        uint q_term_slot = 0u;
        float q_p_w = 0., q_mis_old = 0., q_sample_pdf = 0.;
        float q_pdf_shape_p = 1., q_pdf_shape_q = 0., q_g_ratio = 1.;

        if (is_mode_p) {
            if (pass == 0u) {
                if ((requests & TS_REQ_P_ANALYTIC) == 0u) continue;
                axis_p = walk_vector(at + 28u);
                dist_p = asfloat(path_pixels[at + 31u]);
                endpoint = walk_vector(at + 32u);
                density_p = asfloat(path_pixels[at + 35u]);
                power_p = walk_vector(at + 36u);
                probability = asfloat(path_pixels[at + 39u]);
                let li_packed = path_pixels[at + 40u];
                light_index = li_packed & 0x7fffffffu;
                is_delta = (li_packed & 0x80000000u) != 0u;
                scale_p = asfloat(path_pixels[at + 41u]);
                lg_p = path_pixels[at + 42u];
                lamp = light_values<Unspecialized>(light_index);
#ifdef VORK_FACE_IMAGES
                if (lamp.position.w == 3.) endpoint = emitter_plane_endpoint(lamp,world_p,axis_p);
#endif
                is_directional = lamp.position.w == 0.;
                visible = lights[light_index].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
                lamp_links = lights[light_index].shadow_offsets[REG_LIGHT_LINK_WORD];
                let lflags = lights[light_index].shadow_offsets[REG_LIGHT_RAY_WORD];
                casters = (lflags & REG_LIGHT_RAY_SHADOWED_BY_ALL) != 0u ? ~0u : lights[light_index].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
            } else {
                if ((requests & TS_REQ_P_ENV) == 0u) continue;
                axis_p = walk_vector(at + 43u);
                density_p = asfloat(path_pixels[at + 46u]);
                scale_p = asfloat(path_pixels[at + 47u]);
                lg_p = light_group_env();
                is_env = true;
                is_directional = true;
                visible = frame.environment_links.x;
                lamp_links = frame.environment_links.y;
                casters = ~0u;
            }
            if ((visible & REG_RAY_TRANSMISSION) == 0u || sheet_events_p == 0u) continue;
            if (!is_directional && !(dist_p > 1e-6)) continue;
            if (!is_delta && !(density_p > 0.)) continue;
        } else {
            if (prev_depth == 0u || prev_depth > 2u || !(p_chain > 0.)) break;
            if (prev_depth == 2u && (prev_state & (1u << 12u)) == 0u) break;
            float3 axis_q = float3(0.);
            float dist_q = REG_FP32_MAX;
            if (pass == 0u) {
                if ((requests & TS_REQ_Q_ANALYTIC_NEE) == 0u) continue;
                q_term = read_term(slot, REG_PATH_ANALYTIC_SOURCE_TERM);
                if (!any(q_term != float3(0.))) continue;
                q_term_slot = REG_PATH_ANALYTIC_SOURCE_TERM;
                axis_q = walk_vector(at + 30u);
                dist_q = asfloat(path_pixels[at + 33u]);
                endpoint = walk_vector(at + 34u);
                let li_packed = path_pixels[at + 37u];
                light_index = li_packed & 0x7fffffffu;
                is_delta = (li_packed & 0x80000000u) != 0u;
                q_p_w = asfloat(path_pixels[at + 38u]);
                q_mis_old = asfloat(path_pixels[at + 39u]);
                if (!(q_mis_old > 0.)) continue;
                lamp = light_values<Unspecialized>(light_index);
#ifdef VORK_FACE_IMAGES
                if (lamp.position.w == 3.) endpoint = emitter_plane_endpoint(lamp,world_q,axis_q);
#endif
                is_directional = lamp.position.w == 0.;
                visible = lights[light_index].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
                lamp_links = lights[light_index].shadow_offsets[REG_LIGHT_LINK_WORD];
                let lflags = lights[light_index].shadow_offsets[REG_LIGHT_RAY_WORD];
                casters = (lflags & REG_LIGHT_RAY_SHADOWED_BY_ALL) != 0u ? ~0u : lights[light_index].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
            } else if (pass == 1u) {
                if ((requests & TS_REQ_Q_ANALYTIC_CNT) == 0u) continue;
                q_term = read_term(slot, REG_PATH_ANALYTIC_CONTINUATION_TERM);
                if (!any(q_term != float3(0.))) continue;
                q_term_slot = REG_PATH_ANALYTIC_CONTINUATION_TERM;
                dist_q = asfloat(path_pixels[at + 40u]);
                q_mis_old = asfloat(path_pixels[at + 41u]);
                if (!(q_mis_old > 0.)) continue;
                axis_q = walk_vector(at + 42u);
                q_sample_pdf = asfloat(path_pixels[at + 45u]);
                light_index = path_pixels[at + 51u];
                lamp = light_values<Unspecialized>(light_index);
                is_directional = lamp.position.w == 0.;
#ifdef VORK_FACE_IMAGES
                endpoint = lamp.position.w == 3. ? emitter_plane_endpoint(lamp,world_q,axis_q)
                    : (is_directional ? float3(0.) : world_q + axis_q * dist_q);
#else
                endpoint = is_directional ? float3(0.) : world_q + axis_q * dist_q;
#endif
                visible = lights[light_index].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
                lamp_links = lights[light_index].shadow_offsets[REG_LIGHT_LINK_WORD];
                let lflags = lights[light_index].shadow_offsets[REG_LIGHT_RAY_WORD];
                casters = (lflags & REG_LIGHT_RAY_SHADOWED_BY_ALL) != 0u ? ~0u : lights[light_index].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
            } else if (pass == 2u) {
                if ((requests & TS_REQ_Q_ENV_NEE) == 0u) continue;
                q_term = read_term(slot, REG_PATH_ENVIRONMENT_BASE + 2u);
                if (!any(q_term != float3(0.))) continue;
                q_term_slot = REG_PATH_ENVIRONMENT_BASE + 2u;
                axis_q = walk_vector(at + 46u);
                q_p_w = asfloat(path_pixels[at + 49u]);
                q_mis_old = asfloat(path_pixels[at + 50u]);
                if (!(q_mis_old > 0.)) continue;
                is_env = true;
                is_directional = true;
                visible = frame.environment_links.x;
                lamp_links = frame.environment_links.y;
                casters = ~0u;
            } else {
                if ((requests & TS_REQ_Q_ENV_CNT) == 0u) continue;
                axis_q = walk_vector(at + 42u);
                is_env = true;
                is_directional = true;
                visible = frame.environment_links.x;
                lamp_links = frame.environment_links.y;
                casters = ~0u;
            }
            if (!light_receives(visible, lamp_links, groups_p)) continue;
            if (is_directional) {
                axis_p = axis_q;
                dist_p = REG_FP32_MAX;
                if (!is_delta) {
                    let d = is_env ? environment_density(axis_p) : emitter_eval_li<Unspecialized>(lamp, world_p, axis_p).pdf;
                    if (!(d > 0.)) continue;
                    q_pdf_shape_p = d;
                    q_pdf_shape_q = d;
                }
            } else {
#ifdef VORK_FACE_IMAGES
                let delta_p = emitter_endpoint_delta(lamp,endpoint,world_p);
#else
                let delta_p = endpoint - world_p;
#endif
                let d2_p = dot(delta_p, delta_p);
                if (!(d2_p > 1e-12)) continue;
                dist_p = sqrt(d2_p);
                axis_p = delta_p / dist_p;
                if (!is_delta) {
                    let cos_p = thin_sheet_emitter_cosine(lamp,endpoint,world_p,axis_p);
                    let cos_q = thin_sheet_emitter_cosine(lamp,endpoint,world_q,axis_q);
                    if (!(cos_p > 1e-6) || !(cos_q > 1e-6) || !(dist_q > 1e-6)) continue;
                    let eval_p = emitter_eval_li<Unspecialized>(lamp, world_p, axis_p);
                    let eval_q = emitter_eval_li<Unspecialized>(lamp, world_q, axis_q);
                    if (!(eval_p.pdf > 0.) || !(eval_q.pdf > 0.)) continue;
                    q_pdf_shape_p = eval_p.pdf;
                    q_pdf_shape_q = eval_q.pdf;
                    q_g_ratio = (cos_p / d2_p) / max(cos_q / (dist_q * dist_q), 1e-30);
                    if (!isfinite(q_g_ratio) || !(q_g_ratio > 0.)) continue;
                }
            }
        }

        // Single-probe-site state machine shared across Mode P and Mode Q.
        var p_orig = probe_origin_p;
        var p_dir = axis_p;
        var p_max = is_directional ? REG_FP32_MAX : max(0., dist_p - dot(probe_origin_p - world_p, axis_p));
        var p_mask = REG_RAY_SHADOW;
        var p_groups = casters;
        var p_shadow = true;
        var p_want_c = false;
        uint state = 0u;

        // Straight-ray sheet summary
        float3 s1_normal = float3(0.), s1_tangent = float3(0.);
        float s1_alpha = 0., s1_aniso = 0., s1_t = 0.;
        float s2_alpha = 0., s2_aniso = 0.;
        bool is_k2 = false;

        // Mode P chain state
        float p_s1 = 0., p_s2 = 0.;
        float3 omega_1 = float3(0.), omega_2 = float3(0.);
        uint active_events = 0u;
        float3 axis_q1 = float3(0.);
        float dist_q1 = REG_FP32_MAX;
        ThinSheetProbe q1 = {};
        Closure c_q1 = {};
        float3 f_first = float3(1.), f_last = float3(0.);
        float3 last_prefix = float3(0.);
        float p_w1 = 0., p_w_last = 0.;
        ThinSheetLightEval le = {};
        float3 vis_prefix = float3(0.);
        bool p_ready = false;

        // Mode Q output
        float h2_out = 0.;
        float q_a1 = 0.;

        [loop]
        for (uint step = 0u; step < 8u; ++step) {
            Closure probe_c;
            let pr = thin_sheet_probe_next(p_orig, p_dir, p_max, p_mask, p_groups, p_shadow, p_want_c, probe_c);
            bool launch_q1 = false;
            bool eval_end_light = false;

            if (state == 0u) {
                if (!pr.found) break;
                s1_normal = pr.normal;
                s1_tangent = pr.tangent;
                s1_alpha = pr.alpha;
                s1_aniso = pr.anisotropy;
                s1_t = pr.t;
                let o1 = surface_ray_origin(pr.world, surface_position_error(pr.object, pr.world), pr.face, axis_p);
                p_orig = o1;
                p_dir = axis_p;
                p_max = is_directional ? REG_FP32_MAX : max(0., dist_p - dot(o1 - world_p, axis_p));
                state = 1u;
            } else if (state == 1u) {
                if (pr.found) {
                    if (!is_mode_p && prev_depth != 2u) break;
                    if (is_mode_p && k2_events_p == 0u) break;
                    s2_alpha = pr.alpha;
                    s2_aniso = pr.anisotropy;
                    let o2 = surface_ray_origin(pr.world, surface_position_error(pr.object, pr.world), pr.face, axis_p);
                    p_orig = o2;
                    p_dir = axis_p;
                    p_max = is_directional ? REG_FP32_MAX : max(0., dist_p - dot(o2 - world_p, axis_p));
                    state = 2u;
                } else if (!pr.reached_end) {
                    break;
                } else {
                    is_k2 = false;
                    if (!is_mode_p) {
                        if (prev_depth != 1u) break;
                        let gamma1 = is_directional ? 1. : clamp((dist_p - s1_t) / max(dist_p, 1e-6), 0.05, 1.);
                        let prop1 = thin_sheet_proposal_closure(s1_normal, s1_tangent, s1_alpha * gamma1, s1_aniso);
                        let p1 = thin_sheet_pdf_dir(prop1, axis_p, incoming_dir);
                        if (p1 > 0.) h2_out = is_delta ? p1 : q_pdf_shape_p * q_g_ratio * p1;
                        break;
                    }
                    launch_q1 = true;
                }
            } else if (state == 2u) {
                if (!pr.reached_end) break;
                is_k2 = true;
                if (!is_mode_p) {
                    if (prev_depth != 2u) break;
                    let world_q1 = walk_vector(at + 14u);
                    let delta_1 = world_q1 - world_p;
                    let len2_1 = dot(delta_1, delta_1);
                    if (!(len2_1 > 1e-12)) break;
                    omega_1 = delta_1 * rsqrt(len2_1);
                    let gamma1 = is_directional ? 1. : clamp((dist_p - s1_t) / max(dist_p, 1e-6), 0.05, 1.);
                    let alpha_step1 = gamma1 * sqrt(s1_alpha * s1_alpha + s2_alpha * s2_alpha);
                    let prop1 = thin_sheet_proposal_closure(s1_normal, s1_tangent, alpha_step1, max(s1_aniso, s2_aniso));
                    p_s1 = thin_sheet_pdf_dir(prop1, axis_p, omega_1);
                    if (!(p_s1 > 0.)) break;
                    let origin_q1 = walk_vector(at + 10u);
                    q_a1 = asfloat(path_pixels[at + 13u]);
                    if (is_directional) {
                        axis_q1 = axis_p;
                        dist_q1 = REG_FP32_MAX;
                    } else {
#ifdef VORK_FACE_IMAGES
                        let d_q1 = emitter_endpoint_delta(lamp,endpoint,world_q1);
#else
                        let d_q1 = endpoint - world_q1;
#endif
                        let d2_q1 = dot(d_q1, d_q1);
                        if (!(d2_q1 > 1e-12)) break;
                        dist_q1 = sqrt(d2_q1);
                        axis_q1 = d_q1 / dist_q1;
                    }
                    p_orig = origin_q1;
                    p_dir = axis_q1;
                    p_max = is_directional ? REG_FP32_MAX : max(0., dist_q1 - dot(origin_q1 - world_q1, axis_q1));
                    state = 6u;
                } else {
                    launch_q1 = true;
                }
            } else if (state == 6u) {
                if (!pr.found) break;
                let a2 = pr.alpha;
                let a1_2 = q_a1 * q_a1;
                let a2_2 = a2 * a2;
                var mu_2 = normalize(a2_2 * omega_1 + a1_2 * axis_q1);
                if (dot(pr.normal, mu_2) >= -1e-4) mu_2 = axis_q1;
                let gamma2 = is_directional ? 1. : clamp((dist_q1 - pr.t) / max(dist_q1, 1e-6), 0.05, 1.);
                let alpha_step2 = gamma2 * (q_a1 * a2) / max(sqrt(a1_2 + a2_2), 1e-6);
                let prop2 = thin_sheet_proposal_closure(pr.normal, pr.tangent, alpha_step2, pr.anisotropy);
                let p2 = thin_sheet_pdf_dir(prop2, mu_2, incoming_dir);
                if (p2 > 0.) {
                    let p_s = p_s1 * p2;
                    h2_out = is_delta ? p_s : q_pdf_shape_p * q_g_ratio * p_s;
                }
                break;
            } else if (state == 3u) {
                if (!pr.found) break;
                active_events &= objects[pr.object].metadata.y;
                if (active_events == 0u) break;
                if (!is_k2) {
                    eval_end_light = true;
                } else {
                    q1 = pr;
                    c_q1 = probe_c;
                    let err_q1 = surface_position_error(q1.object, q1.world);
                    let o_q1_trans = surface_ray_origin(q1.world, err_q1, q1.face, -q1.face);
                    if (is_directional) {
                        axis_q1 = axis_p;
                        dist_q1 = REG_FP32_MAX;
                    } else {
#ifdef VORK_FACE_IMAGES
                        let d_q1 = emitter_endpoint_delta(lamp,endpoint,q1.world);
#else
                        let d_q1 = endpoint - q1.world;
#endif
                        let d2_q1 = dot(d_q1, d_q1);
                        if (!(d2_q1 > 1e-12)) break;
                        dist_q1 = sqrt(d2_q1);
                        axis_q1 = d_q1 / dist_q1;
                    }
                    p_orig = o_q1_trans;
                    p_dir = axis_q1;
                    p_max = is_directional ? REG_FP32_MAX : max(0., dist_q1 - dot(o_q1_trans - q1.world, axis_q1));
                    p_mask = REG_RAY_SHADOW;
                    p_groups = casters;
                    p_shadow = true;
                    p_want_c = false;
                    state = 5u;
                }
            } else if (state == 5u) {
                if (!pr.found) break;
                let a1 = q1.alpha;
                let a2 = pr.alpha;
                let a1_2 = a1 * a1;
                let a2_2 = a2 * a2;
                var mu_2 = normalize(a2_2 * omega_1 + a1_2 * axis_q1);
                if (dot(pr.normal, mu_2) >= -1e-4) mu_2 = axis_q1;
                let gamma2 = is_directional ? 1. : clamp((dist_q1 - pr.t) / max(dist_q1, 1e-6), 0.05, 1.);
                let alpha_step2 = gamma2 * (a1 * a2) / max(sqrt(a1_2 + a2_2), 1e-6);
                let prop2 = thin_sheet_proposal_closure(pr.normal, pr.tangent, alpha_step2, pr.anisotropy);
                let uv2 = float2(path_random(rng), path_random(rng));
                omega_2 = thin_sheet_sample_dir(prop2, mu_2, uv2, p_s2);
                if (!(p_s2 > 0.)) break;
                if (!path_event_hemisphere(c_q1, REG_RAY_TRANSMISSION, omega_2, q1.face, q1.smooth_n)) break;
                let err_q1 = surface_position_error(q1.object, q1.world);
                p_orig = surface_ray_origin(q1.world, err_q1, q1.face, omega_2);
                p_dir = omega_2;
                p_max = REG_FP32_MAX;
                p_mask = REG_RAY_TRANSMISSION;
                p_groups = ~0u;
                p_shadow = false;
                p_want_c = true;
                state = 7u;
            } else if (state == 7u) {
                if (!pr.found) break;
                eval_end_light = true;
            } else {
                // state == 4u: final shadow visibility from Q1 (k=1) or Q2 (k=2) to light.
                if (!pr.reached_end || !any(pr.prefix_transmittance > float3(0.))) break;
                vis_prefix = pr.prefix_transmittance;
                p_ready = true;
                break;
            }

            if (launch_q1) {
                let gamma1 = is_directional ? 1. : clamp((dist_p - s1_t) / max(dist_p, 1e-6), 0.05, 1.);
                let alpha_step1 = is_k2 ? gamma1 * sqrt(s1_alpha * s1_alpha + s2_alpha * s2_alpha) : s1_alpha * gamma1;
                let aniso_step1 = is_k2 ? max(s1_aniso, s2_aniso) : s1_aniso;
                let prop1 = thin_sheet_proposal_closure(s1_normal, s1_tangent, alpha_step1, aniso_step1);
                let uv1 = float2(path_random(rng), path_random(rng));
                omega_1 = thin_sheet_sample_dir(prop1, axis_p, uv1, p_s1);
                if (!(p_s1 > 0.)) break;
                // Hemisphere tests use only the receiver normals and thin-wall flag.
                // Keep the full BSDF out of the probe loop and its ray queries.
                float3 smooth_p, face_p;
                let receiver = thin_sheet_unpack_closure(at, smooth_p, face_p);
                active_events = 0u;
                let cand_events = is_k2 ? k2_events_p : sheet_events_p;
                if ((cand_events & REG_RAY_DIFFUSE) != 0u && path_event_hemisphere(receiver, REG_RAY_DIFFUSE, omega_1, face_p, smooth_p))
                    active_events |= REG_RAY_DIFFUSE;
                if ((cand_events & REG_RAY_SPECULAR) != 0u && path_event_hemisphere(receiver, REG_RAY_SPECULAR, omega_1, face_p, smooth_p))
                    active_events |= REG_RAY_SPECULAR;
                if (active_events == 0u) break;
                let err_p = surface_position_error(object_p, world_p);
                p_orig = surface_ray_origin(world_p, err_p, face_p, omega_1);
                p_dir = omega_1;
                p_max = REG_FP32_MAX;
                p_mask = active_events;
                p_groups = ~0u;
                p_shadow = false;
                p_want_c = true;
                state = 3u;
            }

            if (eval_end_light) {
                let eq_obj = pr.object;
                let eq_world = pr.world;
                let eq_face = pr.face;
                let eq_groups = objects[eq_obj].metadata.x;
                if (!light_receives(visible, lamp_links, eq_groups)) break;
                le = thin_sheet_eval_light(
                    is_directional, is_delta, is_env, light_index, lamp,
                    world_p, axis_p, dist_p, endpoint, density_p, power_p,
                    eq_world, eq_groups);
                if (!le.valid || !any(le.power_q > float3(0.))) break;
                if (!path_event_hemisphere(probe_c, REG_RAY_TRANSMISSION, le.axis_q, eq_face, pr.smooth_n)) break;
                let err_eq = surface_position_error(eq_obj, eq_world);
                let o_eq_shadow = surface_ray_origin(eq_world, err_eq, eq_face, -eq_face);
                p_orig = o_eq_shadow;
                p_dir = le.axis_q;
                p_max = is_directional ? REG_FP32_MAX : max(0., le.dist_q - dot(o_eq_shadow - eq_world, le.axis_q));
                p_mask = REG_RAY_SHADOW;
                p_groups = casters;
                p_shadow = true;
                p_want_c = false;
                state = 4u;
            }

            // Once the outgoing direction is known, carry just the response
            // and density through the next query. Only the first sheet of a
            // pair has to wait for a separate direction proposal (state 5).
            if (state == 7u || eval_end_light) {
                let sheet = eval_end_light ? pr : q1;
                let cw = eval_end_light ? probe_c : c_q1;
                let vw = eval_end_light && is_k2 ? -omega_2 : -omega_1;
                let prep_w = transport_prepare<Unspecialized>(cw, vw, true, sheet.smooth_n, sheet.face);
                let fw = transport_eval_mask(cw, vw, p_dir, REG_RAY_TRANSMISSION, prep_w) * (sheet.weight * sheet.opacity);
                if (!any(fw > float3(0.))) break;
                let pw = transport_pdf_mask(cw, vw, p_dir, REG_RAY_TRANSMISSION, prep_w);
                if (eval_end_light) {
                    last_prefix = sheet.prefix_transmittance;
                    f_last = fw;
                    p_w_last = pw;
                } else {
                    if (!(pw > 0.)) break;
                    f_first = fw;
                    p_w1 = pw;
                }
            }
        }

        if (is_mode_p) {
            if (!p_ready) continue;
            float3 f_chain = (is_k2 ? q1.prefix_transmittance : last_prefix) * vis_prefix;
            if (is_k2) { f_chain *= last_prefix; f_chain *= f_first; }
            f_chain *= f_last;
            if (!any(f_chain > float3(0.))) continue;

            let p_s = is_k2 ? (p_s1 * p_s2) : p_s1;
            let h2 = is_delta ? p_s : le.pdf_shape_p * le.g_ratio * p_s;
            let common = f_chain * le.power_q / (p_s * probability);
            let env_cont_events = is_k2 ? env_q2_cont_events : env_q1_cont_events;
            float3 smooth_p, face_p;
            let c_p = thin_sheet_unpack_closure(at, smooth_p, face_p);
            let prep_p = transport_prepare<Unspecialized>(c_p, view_p, true, smooth_p, face_p);
            float3 sheet_contrib = float3(0.);
            float3 receiver_lobes[2] = {float3(0.), float3(0.)};
            [loop]
            for (uint k = 0u; k < 2u; ++k) {
                let ev = k == 0u ? REG_RAY_DIFFUSE : REG_RAY_SPECULAR;
                if ((active_events & ev) == 0u) continue;
                let f_p = transport_eval_mask(c_p, view_p, omega_1, ev, prep_p);
                if (!any(f_p > float3(0.))) continue;
                let p_p = transport_pdf_mask(c_p, view_p, omega_1, ev, prep_p);
                let p_chain_p = is_k2 ? (p_p * p_w1) : p_p;
                let h1a = is_delta ? p_chain_p : p_chain_p * le.pdf_shape_q;
                let h1b = (is_delta || (is_env && (env_cont_events & ev) == 0u)) ? 0. : p_chain_p * p_w_last;
                let w2 = thin_sheet_mis3(h2, h1a, h1b);
                let lobe = f_p * common * w2;
                sheet_contrib += lobe;
                if (track_layers && scatter_count == 0u) receiver_lobes[k] = lobe;
            }
            if (any(sheet_contrib > float3(0.))) {
                uint sheet_dropped = 0u;
                let clipped = clamp_sample_result(throughput_p * sheet_contrib, connection_limit_p, sheet_dropped);
                let contrib = clipped.value * scale_p;
                if (track_layers && clipped.valid) {
                    if (scatter_count == 0u) {
                        let weight = throughput_p * clipped.scale * scale_p;
                        add_layer_radiance(slot, LAYER_BUCKET_DIFFUSE_INDIRECT, receiver_lobes[0] * weight);
                        add_layer_radiance(slot, LAYER_BUCKET_GLOSSY_INDIRECT, receiver_lobes[1] * weight);
                    } else {
                        add_classified(slot, first_class, true, contrib);
                    }
                }
                store_vector(PathColumn.RadianceR, slot, load_vector(PathColumn.RadianceR, slot) + contrib);
                add_light_group_radiance(slot, lg_p, contrib);
                record_light_drops(slot, sheet_dropped);
            }
        } else {
            if (!(h2_out > 0.)) continue;
            if (pass == 0u) {
                let h1a = is_delta ? p_chain : p_chain * q_pdf_shape_q;
                let h1b = is_delta ? 0. : p_chain * q_p_w;
                let w_new = thin_sheet_mis3(h1a, h1b, h2_out);
                save_term(result_id(slot, q_term_slot), q_term * (w_new / q_mis_old));
            } else if (pass == 1u) {
                let w_new = thin_sheet_mis3(p_chain * q_sample_pdf, p_chain * q_pdf_shape_q, h2_out);
                save_term(result_id(slot, q_term_slot), q_term * (w_new / q_mis_old));
            } else if (pass == 2u) {
                let w_new = thin_sheet_mis3(p_chain * q_pdf_shape_q, p_chain * q_p_w, h2_out);
                save_term(result_id(slot, q_term_slot), q_term * (w_new / q_mis_old));
            } else {
                env_h2 = h2_out / max(p_chain, 1e-30);
            }
        }
    }

    if (!is_mode_p) {
        path_pixels[at + 9u] = asuint(env_h2);
        if ((requests & TS_REQ_Q_ADVANCE) != 0u) {
            let next_state = path_pixels[at + 18u];
            if ((next_state & 3u) == 2u) {
                write_walk_vector(at + 10u, walk_vector(at + 27u));
                path_pixels[at + 13u] = path_pixels[at + 26u];
                write_walk_vector(at + 14u, world_q);
            }
            path_pixels[at + 8u] = next_state;
        }
    }
}

#endif
