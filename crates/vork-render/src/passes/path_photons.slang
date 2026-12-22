import photon_tickets;
import photon_strata;
import photon_meta;
import photon_frustum;
// Included in photon-capable fixed stages (admit_camera, reset_all, PHOTON_SURFACE_STAGE, PHOTON_GATHER_STAGE).
static const uint photon_ids=REG_PHOTON_IDS, photon_buckets=REG_PHOTON_BUCKETS;
static const uint photon_bitmap_words=photon_buckets/32u;
static const uint photon_header_words=REG_PHOTON_META_WORDS+photon_bitmap_words;

uint photon_pass_index() {
    return uint(floor(frame.temporal.x/max(1.,float(photon_interval()))));
}
// Each pass jitters a shared set of wavelength strata with one Cranley-Patterson
// golden-ratio offset across progressive passes so correlated 4-wavelength
// bundles span the visible spectrum evenly while camera paths match the exact
// same discrete wavelengths.
float photon_wavelength(uint stratum) {
    let pass_idx=photon_pass_index();
    uint rng=pixel_hash(exposure_seed() ^ 0x5c5fe783u);
    let u_pass=frac(path_random(rng)+float(pass_idx)*0.61803398875);
    let u=(float(stratum)+u_pass)/float(photon_wavelength_strata);
    return visible_spectral_sampling()
        ? spectral_visible_wavelength(u)
        : REG_SPECTRAL_MIN_NM+REG_SPECTRAL_SPAN_NM*u;
}

uint photon_count() {
    return min(photon_ids,min(path_settings.interiors.z,path_settings.propagation.y));
}
bool photon_spectral_bundled(uint slot) {
    return (frame.camera_program.z&32u)!=0u && slot<(photon_count() & ~(photon_spectral_bundle_size-1u));
}
uint photon_base() {
    // Native Metal does not expose StructuredBuffer.GetDimensions; path.rs passes
    // the exact blocker+photon word extent in authored_flight.z (mutually exclusive with propagation).
    return path_settings.authored_flight.z-2u*photon_buckets-REG_PHOTON_RECORD_WORDS*photon_count();
}
uint photon_meta() { return photon_base()-photon_header_words; }
uint photon_bitmap() { return photon_base()-photon_bitmap_words; }
uint photon_caster_table() {
    let lamps=uint(frame_light_count(frame));
    return photon_meta()-(lamps+1u)-REG_PHOTON_CASTER_TABLE_WORDS;
}
static const uint photon_fb_offset = 1u + REG_PHOTON_MAX_CASTERS * REG_PHOTON_CASTER_STRIDE; // 225
uint photon_fb() { return photon_caster_table() + photon_fb_offset; }
float photon_b0_reflect_prob() {
    let b = asfloat(path_blockers[photon_fb() + 1u]);
    return (b >= 0.04 && b <= 0.80) ? b : 0.16;
}
float photon_compute_radius_scale(float f_screen, float n_eff) {
    let pass_index = float(photon_pass_index());
    let py = max(abs(frame.projection.x), 1e-6);
    let px = max(abs(frame.projection.y), 1e-6);
    let aspect = clamp(py / px, 0.25, 4.0);
    let r_ndc = sqrt((4. * aspect * f_screen) / (REG_PI * max(1., n_eff)));
    let h = max(1., float(path_image_size().y));
    let r0_ndc = clamp(r_ndc, min(4.4 / h, 0.025), 0.025);
    let scale = r0_ndc * pow(1. + pass_index, -1. / 6.) / py;
    return frame.flags.x > .5 ? scale : min(.25, scale);
}
void photon_feedback_init_or_fold(uint table, uint pass_idx, bool has_sun, float3 su, float3 sv) {
    let fb = table + photon_fb_offset;
    if (pass_idx == 0u) {
        path_blockers[fb + 0u] = 0u;
        path_blockers[fb + 1u] = asuint(0.16);
        path_blockers[fb + 2u] = 0u;
        path_blockers[fb + 3u] = 0u;
        path_blockers[fb + 4u] = 0u;
        path_blockers[fb + 5u] = asuint(0.);
        path_blockers[fb + 6u] = asuint(0.);
        for (uint k = 7u; k < 25u; ++k) path_blockers[fb + k] = 0u;
        for (uint j = 0u; j < REG_PHOTON_MAX_CASTERS; ++j) {
            path_blockers[fb + 25u + j] = asuint(0.);
            path_blockers[fb + 57u + j] = 0u;
        }
        return;
    }
    // Fold pilot pass 0 once (when advancing past pass 0); freeze adapted
    // weights and lobe split for passes 1..P-1 so every caster sub-box runs
    // an uninterrupted 4D Owen-scrambled Sobol sequence and passes >= 1 pay
    // zero feedback overhead in photon_finalize.
    if (pass_idx > 0u && path_blockers[fb + 3u] == 0u) {
        let p_vis = path_blockers[fb + 16u];
        let p_refl = path_blockers[fb + 17u];
        let p_trans = path_blockers[fb + 18u];
        let prev_b = clamp(asfloat(path_blockers[fb + 14u]), 0.04, 0.80);
        path_blockers[fb + 3u] = 1u;
        path_blockers[fb + 4u] = p_vis;
        path_blockers[fb + 15u] = p_refl;
        path_blockers[fb + 5u] = asuint(float(p_refl) / prev_b);
        path_blockers[fb + 6u] = asuint(float(p_trans) / (1. - prev_b));
        path_blockers[fb + 7u] = path_blockers[fb + 19u];
        path_blockers[fb + 8u] = path_blockers[fb + 20u];
        path_blockers[fb + 9u] = path_blockers[fb + 21u];
        path_blockers[fb + 10u] = path_blockers[fb + 22u];
        path_blockers[fb + 11u] = path_blockers[fb + 23u];
        path_blockers[fb + 12u] = path_blockers[fb + 24u];
        let prev_casters = path_blockers[fb + 13u];
        if (has_sun && prev_casters > 0u && prev_casters <= REG_PHOTON_MAX_CASTERS) {
            float prev_total = 0.;
            for (uint j = 0u; j < prev_casters; ++j) {
                let at = table + 1u + REG_PHOTON_CASTER_STRIDE * j;
                let e = (photon_read3(at + 3u) - photon_read3(at)) * .5;
                let eu_s = max(dot(abs(su), e), 1e-5);
                let ev_s = max(dot(abs(sv), e), 1e-5);
                prev_total += asfloat(path_blockers[at + 6u]) * (4. * eu_s * ev_s);
            }
            if (prev_total > 0.) {
                for (uint j = 0u; j < prev_casters; ++j) {
                    let at = table + 1u + REG_PHOTON_CASTER_STRIDE * j;
                    let e = (photon_read3(at + 3u) - photon_read3(at)) * .5;
                    let eu_s = max(dot(abs(su), e), 1e-5);
                    let ev_s = max(dot(abs(sv), e), 1e-5);
                    let wj = asfloat(path_blockers[at + 6u]) * (4. * eu_s * ev_s);
                    let pj = max(wj / prev_total, 1e-4);
                    let hj = float(path_blockers[fb + 57u + j]);
                    path_blockers[fb + 25u + j] = asuint(hj / pj);
                }
            }
        }
        path_blockers[fb + 0u] = pass_idx;
    }
}
float photon_feedback_compute_b_refl(uint fb) {
    let cum_passes = path_blockers[fb + 3u];
    let cum_vis = path_blockers[fb + 4u];
    float b_refl = 0.16;
    if (cum_passes > 0u && cum_vis >= 64u) {
        let r_refl = max(0., asfloat(path_blockers[fb + 5u]));
        let r_trans = max(0., asfloat(path_blockers[fb + 6u]));
        let r_sum = r_refl + r_trans;
        if (r_sum > 0.) {
            // Unbiased per-ray visible hit share of bounce-0 dielectric reflection
            // vs transmission, gated by exclusive reflective screen coverage so
            // sparse grazing glass reflections never skew refractive scenes.
            let share = r_refl / r_sum;
            let t_refl_only = float(
                countbits(path_blockers[fb + 9u] & ~path_blockers[fb + 11u]) +
                countbits(path_blockers[fb + 10u] & ~path_blockers[fb + 12u]));
            let area_gate = saturate((t_refl_only - 8.) / 16.);
            let share_gate = saturate((share - 0.25) / 0.15);
            let target_b = clamp(share * 1.15, 0.16, 0.65);
            let blend = saturate(float(cum_vis) / 256.) * area_gate * share_gate;
            b_refl = lerp(0.16, target_b, blend);
        }
    }
    return b_refl;
}
void photon_feedback_latch(uint table, uint out_count, uint vis_tiles, float b_refl, float caster_gain) {
    let fb = table + photon_fb_offset;
    let cum_passes = path_blockers[fb + 3u];
    path_blockers[fb + 1u] = asuint(b_refl);
    path_blockers[fb + 13u] = out_count;
    path_blockers[fb + 14u] = asuint(b_refl);
    // Latch progressive gather radius once per pass so deposit and gather use
    // identical hash-grid cell widths. For broad reflective caustics, calibrate
    // against the expected post-adaptation visible reflected deposit density.
    let f_caster = out_count != 0u ? max(4., float(vis_tiles)) / 64. : 0.5;
    let spectral = (frame.camera_program.z & 32u) != 0u;
    let bundle_div = spectral ? float(photon_spectral_bundle_size) : 1.;
    let n_eff = max(1., float(photon_count()) / bundle_div);
    let pass_index = float(photon_pass_index());
    let py = max(abs(frame.projection.x), 1e-6);
    let px = max(abs(frame.projection.y), 1e-6);
    let aspect = clamp(py / px, 0.25, 4.0);
    var r_ndc = sqrt((4. * aspect * 30. * f_caster) / (REG_PI * n_eff));
    let cum_vis_d0_refl = path_blockers[fb + 15u];
    if (cum_passes > 0u && cum_vis_d0_refl >= 64u && b_refl > 0.20) {
        let refl_tiles = countbits(path_blockers[fb + 9u]) + countbits(path_blockers[fb + 10u]);
        let f_refl = max(4., float(refl_tiles)) / 64.;
        let expected_refl = max(1., (float(cum_vis_d0_refl) / float(cum_passes) / bundle_div)
            * (b_refl / 0.16) * max(1., caster_gain));
        let r_refl = sqrt((4. * aspect * 14. * f_refl) / (REG_PI * expected_refl));
        let refl_gate = saturate((b_refl - 0.20) / 0.15) * saturate(float(cum_vis_d0_refl) / 512.);
        r_ndc = max(r_ndc, lerp(r_ndc, r_refl, refl_gate));
    }
    let h = max(1., float(path_image_size().y));
    let r0_ndc = clamp(r_ndc, min(4.4 / h, 0.025), 0.025);
    let scale = r0_ndc * pow(1. + pass_index, -1. / 6.) / py;
    path_blockers[fb + 2u] = asuint(frame.flags.x > .5 ? scale : min(.25, scale));
    // For any on-screen perspective hit the axial distance is at least
    // eye distance times the cosine of the farthest corner angle.
    float corner_cos = 1.;
    if (frame.flags.x <= .5) {
        [unroll] for (uint i = 0u; i < 4u; ++i) {
            float3 origin, direction;
            float2 corner = float2((i & 1u) ? 1. : -1., (i & 2u) ? 1. : -1.);
            camera_ray_line(corner, frame, origin, direction);
            corner_cos = min(corner_cos, abs(mul(float4(direction, 0.), frame.vp).w));
        }
    }
    path_blockers[fb + 90u] = asuint(corner_cos);
}
VORK_SURFACE_OUTLINE
void photon_feedback_pane_hit(float3 world, uint deposit_tags) {
    let ortho = frame.flags.x > .5;
    let clip = mul(float4(world, 1.), frame.vp);
    let w = ortho ? 1. : clip.w;
    if (w > 1e-6 && abs(clip.x) <= w && abs(clip.y) <= w) {
        let ndc = clip.xy / w;
        let tx = uint(clamp(floor((ndc.x * .5 + .5) * 8.), 0., 7.));
        let ty = uint(clamp(floor((ndc.y * .5 + .5) * 8.), 0., 7.));
        let bit = 1u << ((ty & 3u) * 8u + tx);
        let fb = photon_fb();
        uint prev;
        InterlockedAdd(path_blockers[fb + 16u], 1u, prev);
        InterlockedAdd(path_blockers[fb + 18u], 1u, prev);
        InterlockedOr(path_blockers[fb + (ty >= 4u ? 20u : 19u)], bit, prev);
        InterlockedOr(path_blockers[fb + (ty >= 4u ? 24u : 23u)], bit, prev);
        if ((deposit_tags & photon_has_caster_bit) != 0u) {
            let cidx = (deposit_tags >> photon_caster_shift) & 31u;
            InterlockedAdd(path_blockers[fb + 57u + cidx], 1u, prev);
        }
    }
}
float photon_caster_view_weight(float3 lo,float3 hi,inout uint2 vis_mask) {
    bool all_l=true, all_r=true, all_b=true, all_t=true, all_behind=true;
    bool any_behind=false;
    float2 nmin=float2(1e9,1e9);
    float2 nmax=float2(-1e9,-1e9);
    let ortho=frame.flags.x>.5;
    static const float margin=1.45;
    [ForceUnroll] for(uint c=0u;c<8u;++c) {
        let p=float3((c&1u)!=0u ? hi.x : lo.x,
                     (c&2u)!=0u ? hi.y : lo.y,
                     (c&4u)!=0u ? hi.z : lo.z);
        let clip=mul(float4(p,1.),frame.vp);
        let w=ortho ? 1. : clip.w;
        if(w>1e-6) {
            all_behind=false;
            let ndc=clip.xy/w;
            nmin=min(nmin,ndc);
            nmax=max(nmax,ndc);
        } else {
            any_behind=true;
        }
        if(clip.x>=-margin*w) all_l=false;
        if(clip.x<= margin*w) all_r=false;
        if(clip.y>=-margin*w) all_b=false;
        if(clip.y<= margin*w) all_t=false;
    }
    let in_view=!(all_l || all_r || all_b || all_t || all_behind);
    if(in_view) {
        if(any_behind) {
            nmin=min(nmin,float2(-1.,-1.));
            nmax=max(nmax,float2( 1., 1.));
        }
        if(nmax.x>-1. && nmin.x<1. && nmax.y>-1. && nmin.y<1.) {
            let x0=uint(clamp(floor((nmin.x*.5+.5)*8.),0.,7.));
            let x1=uint(clamp(floor((nmax.x*.5+.5)*8.),0.,7.));
            let y0=uint(clamp(floor((nmin.y*.5+.5)*8.),0.,7.));
            let y1=uint(clamp(floor((nmax.y*.5+.5)*8.),0.,7.));
            let row_bits=((1u<<(x1-x0+1u))-1u)<<x0;
            [ForceUnroll] for(uint y=0u;y<8u;++y) {
                if(y>=y0 && y<=y1) {
                    if(y<4u) vis_mask.x|=row_bits<<(y*8u);
                    else vis_mask.y|=row_bits<<((y-4u)*8u);
                }
            }
        }
    }
    return in_view ? 1. : .35;
}
float photon_aabb_surface(float3 lo, float3 hi) {
    let e = max(hi - lo, float3(0.));
    return 2. * (e.x * e.y + e.y * e.z + e.z * e.x);
}
void photon_build_casters() {
    let table=photon_caster_table();
    let pass_idx=photon_pass_index();
    // Locate primary sun direction (if any) for exact projected-area folding.
    bool has_sun=false;
    float3 su=float3(1.,0.,0.), sv=float3(0.,1.,0.);
    let lamps=uint(frame_light_count(frame));
    for(uint li=0u;li<lamps;++li) {
        if(!photon_lamp(li)) continue;
        let source=light_values<Unspecialized>(li);
        if(source.position.w==0.) {
            let sun_axis=normalize(source.direction.xyz);
            su=basis_direction(sun_axis,float3(1.,0.,0.));
            sv=basis_direction(sun_axis,float3(0.,1.,0.));
            has_sun=true;
            break;
        }
    }
    // Fold completed pass-0 feedback BEFORE overwriting the previous caster
    // table so zero temporary caster arrays live on reset_all's per-thread stack.
    photon_feedback_init_or_fold(table,pass_idx,has_sun,su,sv);
    let obj_count=path_settings.interiors.w;
    if(obj_count==0u || obj_count>2048u) {
        path_blockers[table]=0u;
        photon_feedback_latch(table,0u,0u,photon_feedback_compute_b_refl(table+photon_fb_offset),1.);
        return;
    }
    let n=min(obj_count,2048u);
    float3 raw_lo[REG_PHOTON_MAX_CASTERS];
    float3 raw_hi[REG_PHOTON_MAX_CASTERS];
    uint raw_count=0u;
    for(uint i=0u;i<n;++i) {
        let obj=objects[i];
        let mask=obj.metadata.y;
        if((mask&(REG_RAY_TRANSMISSION|REG_RAY_SPECULAR))==0u) continue;
        if((material_records[material_record(i)].tag.z&REG_FLAG_CAUSTIC_CASTER)==0u) continue;
        let b=obj.reserved+6u;
        if(material_words[b+6u]==0u) {
            path_blockers[table]=0u;
            photon_feedback_latch(table,0u,0u,photon_feedback_compute_b_refl(table+photon_fb_offset),1.);
            return;
        }
        let lo=float3(asfloat(material_words[b]),asfloat(material_words[b+1u]),asfloat(material_words[b+2u]));
        let hi=float3(asfloat(material_words[b+3u]),asfloat(material_words[b+4u]),asfloat(material_words[b+5u]));
        if(!all(isfinite(lo)) || !all(isfinite(hi)) || any(lo>hi)) continue;
        let center=(lo+hi)*.5;
        let extent=(hi-lo)*.5;
        let r0=obj.model[0];
        let r1=obj.model[1];
        let r2=obj.model[2];
        let wc=float3(dot(r0.xyz,center)+r0.w,dot(r1.xyz,center)+r1.w,dot(r2.xyz,center)+r2.w);
        let we=float3(dot(abs(r0.xyz),extent),dot(abs(r1.xyz),extent),dot(abs(r2.xyz),extent));
        let wlo=wc-we;
        let whi=wc+we;
        if(!all(isfinite(wlo)) || !all(isfinite(whi))) continue;
        if(raw_count>=REG_PHOTON_MAX_CASTERS) {
            // Greedy SAH clustering when scenes exceed REG_PHOTON_MAX_CASTERS (e.g.
            // 38+ glass rigid-body blocks): merge whichever pair (existing+new or
            // tightest existing pair) minimizes union surface-area growth so nearby
            // hero casters stay compact and distant fallen outliers keep their own
            // cluster instead of aborting to the scene bounding sphere.
            bool already_enclosed=false;
            for(uint k=0u;k<REG_PHOTON_MAX_CASTERS;++k) {
                if(all(raw_lo[k]<=wlo) && all(whi<=raw_hi[k])) {
                    already_enclosed=true;
                    break;
                }
            }
            if(already_enclosed) continue;
            let sa_new=photon_aabb_surface(wlo,whi);
            float best_cost=1e30;
            uint best_a=0u, best_b=REG_PHOTON_MAX_CASTERS;
            for(uint k=0u;k<REG_PHOTON_MAX_CASTERS;++k) {
                let u_lo=min(raw_lo[k],wlo);
                let u_hi=max(raw_hi[k],whi);
                let cost=photon_aabb_surface(u_lo,u_hi)-photon_aabb_surface(raw_lo[k],raw_hi[k])-sa_new;
                if(cost<best_cost) { best_cost=cost; best_a=k; best_b=REG_PHOTON_MAX_CASTERS; }
            }
            for(uint p=0u;p<REG_PHOTON_MAX_CASTERS;++p) {
                let sa_p=photon_aabb_surface(raw_lo[p],raw_hi[p]);
                for(uint q=p+1u;q<REG_PHOTON_MAX_CASTERS;++q) {
                    let u_lo=min(raw_lo[p],raw_lo[q]);
                    let u_hi=max(raw_hi[p],raw_hi[q]);
                    let cost=photon_aabb_surface(u_lo,u_hi)-sa_p-photon_aabb_surface(raw_lo[q],raw_hi[q]);
                    if(cost<best_cost) { best_cost=cost; best_a=p; best_b=q; }
                }
            }
            if(best_b==REG_PHOTON_MAX_CASTERS) {
                raw_lo[best_a]=min(raw_lo[best_a],wlo);
                raw_hi[best_a]=max(raw_hi[best_a],whi);
            } else {
                raw_lo[best_a]=min(raw_lo[best_a],raw_lo[best_b]);
                raw_hi[best_a]=max(raw_hi[best_a],raw_hi[best_b]);
                raw_lo[best_b]=wlo;
                raw_hi[best_b]=whi;
            }
            continue;
        }
        raw_lo[raw_count]=wlo;
        raw_hi[raw_count]=whi;
        raw_count++;
    }
    if(raw_count==0u) {
        path_blockers[table]=0u;
        photon_feedback_latch(table,0u,0u,photon_feedback_compute_b_refl(table+photon_fb_offset),1.);
        return;
    }
    // Prune casters whose world AABB is strictly enclosed inside another caster's
    // AABB (e.g. liquid meshes inside glass vessels). Every sun ray hitting the
    // inner box already traverses the outer box's projected AABB, so pruning
    // eliminates redundant overlap weight jumps and frees subdivision slots.
    uint kept_mask=0u;
    for(uint i=0u;i<raw_count && i<REG_PHOTON_MAX_CASTERS;++i) {
        bool contained=false;
        for(uint k=0u;k<raw_count && k<REG_PHOTON_MAX_CASTERS;++k) {
            if(k==i) continue;
            let encloses=all(raw_lo[k]<=raw_lo[i]) && all(raw_hi[i]<=raw_hi[k]);
            let identical=all(raw_lo[k]==raw_lo[i]) && all(raw_hi[k]==raw_hi[i]);
            if(encloses && (!identical || k<i)) {
                contained=true;
                break;
            }
        }
        if(!contained) kept_mask|=(1u<<i);
    }
    uint kept_count=0u;
    for(uint i=0u;i<raw_count && i<REG_PHOTON_MAX_CASTERS;++i) {
        if((kept_mask&(1u<<i))!=0u) {
            raw_lo[kept_count]=raw_lo[i];
            raw_hi[kept_count]=raw_hi[i];
            kept_count++;
        }
    }
    raw_count=kept_count;
    // Subdivide coarse caster AABBs (e.g., pools, seabeds, tall vessels) along
    // their two widest axes so frustum-weighted aiming concentrates sun photons
    // into the visible region rather than wasting 80%+ off-screen. For ocean-scale
    // sheets whose padded frustum core is >=3.5x smaller than the full sheet,
    // partition into a fine grid over the visible core plus up to 4 disjoint
    // outer strips covering 100% of the sheet with zero overlap or bias.
    let side=raw_count==1u ? 5u : (raw_count==2u ? 4u : (raw_count<=8u ? 2u : 1u));
    let n_raw=min(raw_count,REG_PHOTON_MAX_CASTERS);
    uint out_count=0u;
    uint2 vis_mask=uint2(0u,0u);
    for(uint i=0u;i<n_raw;++i) {
        let lo=raw_lo[i];
        let hi=raw_hi[i];
        let ext=hi-lo;
        uint a_min=ext.x<=ext.y ? (ext.x<=ext.z ? 0u : 2u) : (ext.y<=ext.z ? 1u : 2u);
        uint a0=(a_min+1u)%3u;
        uint a1=(a_min+2u)%3u;
        float2 core_lo, core_hi;
        if(raw_count<=2u && photon_clip_sheet_to_frustum(frame.vp,frame.flags.x>.5,lo,hi,a0,a1,a_min,core_lo,core_hi)) {
            let csx=raw_count==1u ? 5u : 4u;
            let csy=raw_count==1u ? 5u : 3u;
            for(uint iy=0u;iy<csy;++iy) {
                for(uint ix=0u;ix<csx;++ix) {
                    if(out_count>=REG_PHOTON_MAX_CASTERS) break;
                    var slo=lo;
                    var shi=hi;
                    slo[a0]=lerp(core_lo.x,core_hi.x,float(ix)/float(csx));
                    shi[a0]=lerp(core_lo.x,core_hi.x,float(ix+1u)/float(csx));
                    slo[a1]=lerp(core_lo.y,core_hi.y,float(iy)/float(csy));
                    shi[a1]=lerp(core_lo.y,core_hi.y,float(iy+1u)/float(csy));
                    let at=table+1u+REG_PHOTON_CASTER_STRIDE*out_count;
                    photon_write3(at,slo);
                    photon_write3(at+3u,shi);
                    path_blockers[at+6u]=asuint(photon_caster_view_weight(slo,shi,vis_mask));
                    out_count++;
                }
            }
            // Emit up to 4 disjoint outer strips covering [lo, hi] \ [core_lo, core_hi].
            [ForceUnroll] for(uint strip=0u;strip<4u;++strip) {
                if(out_count>=REG_PHOTON_MAX_CASTERS) break;
                var slo=lo;
                var shi=hi;
                bool valid=false;
                if(strip==0u && core_lo.x>lo[a0]+1e-4) {
                    shi[a0]=core_lo.x; valid=true;
                } else if(strip==1u && core_hi.x<hi[a0]-1e-4) {
                    slo[a0]=core_hi.x; valid=true;
                } else if(strip==2u && core_lo.y>lo[a1]+1e-4) {
                    slo[a0]=core_lo.x; shi[a0]=core_hi.x; shi[a1]=core_lo.y; valid=true;
                } else if(strip==3u && core_hi.y<hi[a1]-1e-4) {
                    slo[a0]=core_lo.x; shi[a0]=core_hi.x; slo[a1]=core_hi.y; valid=true;
                }
                if(valid) {
                    let at=table+1u+REG_PHOTON_CASTER_STRIDE*out_count;
                    photon_write3(at,slo);
                    photon_write3(at+3u,shi);
                    // Outer strips lie strictly outside the padded frustum core;
                    // mark them off-frustum directly so behind-camera corners
                    // never falsely set vis_mask or in-view weight.
                    path_blockers[at+6u]=asuint(0.35);
                    out_count++;
                }
            }
            continue;
        }
        for(uint iy=0u;iy<side;++iy) {
            for(uint ix=0u;ix<side;++ix) {
                if(out_count>=REG_PHOTON_MAX_CASTERS) break;
                var slo=lo;
                var shi=hi;
                if(side>1u) {
                    let f0=float(ix)/float(side);
                    let f1=float(ix+1u)/float(side);
                    let g0=float(iy)/float(side);
                    let g1=float(iy+1u)/float(side);
                    slo[a0]=lerp(lo[a0],hi[a0],f0);
                    shi[a0]=lerp(lo[a0],hi[a0],f1);
                    slo[a1]=lerp(lo[a1],hi[a1],g0);
                    shi[a1]=lerp(lo[a1],hi[a1],g1);
                }
                let at=table+1u+REG_PHOTON_CASTER_STRIDE*out_count;
                photon_write3(at,slo);
                photon_write3(at+3u,shi);
                path_blockers[at+6u]=asuint(photon_caster_view_weight(slo,shi,vis_mask));
                out_count++;
            }
        }
    }
    // When huge off-frustum regions vastly outweigh in-view caster area (e.g.
    // ocean-scale sheets or distant off-camera rigid bodies), scale down their
    // prior weight (floored at 0.04 to bound Monte Carlo weight ratio) so pilot
    // pass 0 still densely populates the visible core.
    if(has_sun && out_count>1u) {
        float in_area=0., off_area=0.;
        for(uint j=0u;j<out_count;++j) {
            let at=table+1u+REG_PHOTON_CASTER_STRIDE*j;
            let e=(photon_read3(at+3u)-photon_read3(at))*.5;
            let area=4.*max(dot(abs(su),e),1e-5)*max(dot(abs(sv),e),1e-5);
            if(asfloat(path_blockers[at+6u])>=0.99) in_area+=area;
            else off_area+=area;
        }
        if(in_area>0. && off_area>2.*in_area) {
            let off_w=clamp(0.35*(in_area/off_area),0.04,0.35);
            for(uint j=0u;j<out_count;++j) {
                let at=table+1u+REG_PHOTON_CASTER_STRIDE*j;
                if(asfloat(path_blockers[at+6u])<0.99) path_blockers[at+6u]=asuint(off_w);
            }
        }
    }
    let fb=table+photon_fb_offset;
    let cum_passes=path_blockers[fb+3u];
    let cum_vis=path_blockers[fb+4u];
    let prev_casters=path_blockers[fb+13u];
    let vis_tiles=countbits(vis_mask.x)+countbits(vis_mask.y);
    path_blockers[table]=(out_count&0xffu)|((vis_tiles&0xffu)<<8u);
    let b_cur=photon_feedback_compute_b_refl(fb);
    float caster_gain=1.;
    if(has_sun && cum_passes>0u && out_count>0u && prev_casters==out_count) {
        float sum_prior=0., sum_raw_learned=0., sum_active_area=0., total_area=0.;
        for(uint j=0u;j<out_count;++j) {
            let at=table+1u+REG_PHOTON_CASTER_STRIDE*j;
            let e=(photon_read3(at+3u)-photon_read3(at))*.5;
            let area=4.*max(dot(abs(su),e),1e-5)*max(dot(abs(sv),e),1e-5);
            total_area+=area;
            sum_prior+=asfloat(path_blockers[at+6u])*area;
            let q=max(0.,asfloat(path_blockers[fb+25u+j]));
            if(q>0.) {
                sum_raw_learned+=area*q;
                sum_active_area+=area;
            }
        }
        float q_mean=sum_active_area>0. ? (sum_raw_learned/sum_active_area) : 0.;
        float q_cap=1.25*q_mean;
        float sum_learned=0., dead_area=0.;
        if(q_cap>0.) {
            for(uint j=0u;j<out_count;++j) {
                let at=table+1u+REG_PHOTON_CASTER_STRIDE*j;
                let e=(photon_read3(at+3u)-photon_read3(at))*.5;
                let area=4.*max(dot(abs(su),e),1e-5)*max(dot(abs(sv),e),1e-5);
                let q=max(0.,asfloat(path_blockers[fb+25u+j]));
                if(q<0.10*q_mean) dead_area+=area;
                sum_learned+=area*min(q,q_cap);
            }
        }
        // Engage causal dead-box pruning when broad upward reflection dominates
        // (b_cur > 0.22, e.g. sunlit water reflecting onto a hull/wall while
        // shadowed water behind the hull is dead) or when >=60% of projected
        // caster area is genuinely dead/off-screen (e.g. ocean-scale sheets).
        let has_dead=(b_cur>0.22 && total_area>0. && (dead_area/total_area)>=0.15)
            || (total_area>0. && (dead_area/total_area)>=0.60);
        let learn_alpha=(has_dead && sum_learned>0. && sum_prior>0.)
            ? 0.85*saturate(float(cum_vis)/256.) : 0.;
        if(learn_alpha>0.) {
            float sum_prior_hits=0., sum_new_hits=0.;
            for(uint j=0u;j<out_count;++j) {
                let at=table+1u+REG_PHOTON_CASTER_STRIDE*j;
                let e=(photon_read3(at+3u)-photon_read3(at))*.5;
                let area=4.*max(dot(abs(su),e),1e-5)*max(dot(abs(sv),e),1e-5);
                let p_prior=(asfloat(path_blockers[at+6u])*area)/sum_prior;
                let q=max(0.,asfloat(path_blockers[fb+25u+j]));
                let p_learn=(area*min(q,q_cap))/sum_learned;
                let target_p=lerp(p_prior,p_learn,learn_alpha);
                sum_prior_hits+=p_prior*q;
                sum_new_hits+=target_p*q;
                path_blockers[at+6u]=asuint(target_p/max(area,1e-12));
            }
            if(sum_prior_hits>0.) caster_gain=clamp(sum_new_hits/sum_prior_hits,1.,4.);
        }
    }
    photon_feedback_latch(table,out_count,vis_tiles,b_cur,caster_gain);
}
void photon_reset_meta(uint id,uint dispatch_width) {
    photon_meta_reset(path_blockers,photon_meta(),photon_header_words,id,dispatch_width);
}
bool photon_has_deposits_for(uint object) {
    return photon_meta_has_deposits_for(path_blockers,photon_meta(),object);
}
// Frame.params packs near, far, inverse display gain and the sun launch distance.
float photon_launch_distance() { return frame.params.w; }
// Clip w is axial eye distance for perspective and one for orthographic.
float photon_depth(float3 position) {
    let axial = abs(mul(float4(position, 1.), frame.vp).w);
    // Secondary hits beside the camera can have finite eye distance but
    // vanishing axial depth. Keep the projected gather disk from collapsing.
    return max(axial, length(position - frame.eye.xyz) * asfloat(path_blockers[photon_fb() + 90u]));
}
float photon_radius_scale() {
    let latched=asfloat(path_blockers[photon_fb()+2u]);
    if(latched>0.) return latched;
    let header=path_blockers[photon_caster_table()];
    let vis_tiles=(header>>8u)&0xffu;
    let f_screen=(header&0xffu)!=0u ? max(4.,float(vis_tiles))/64. : 0.5;
    let spectral=(frame.camera_program.z&32u)!=0u;
    let n_eff=max(1.,float(photon_count())/(spectral ? float(photon_spectral_bundle_size) : 1.));
    return photon_compute_radius_scale(30.*f_screen,n_eff);
}
float photon_grid_depth(float3 relative) {
    return frame.flags.x>.5 ? 1. : length(relative);
}
int photon_level(float depth) {
    if(frame.flags.x>.5) return 0;
    return int(floor(log2(min(REG_FP32_MAX,max(depth,max(1e-8,frame.params.x))))));
}
int3 photon_cell(float3 relative,float width) {
    // Largest and smallest fp32 values convertible to signed cell indices.
    return int3(clamp(floor(relative/width),-2147483648.,2147483520.));
}
uint photon_bucket(int3 cell,int level) {
    uint3 u=asuint(cell);
    return pixel_hash(u.x ^ pixel_hash(u.y ^ pixel_hash(u.z ^ pixel_hash(asuint(level))))) % photon_buckets;
}
void photon_write3(uint at,float3 value) {
    for(uint k=0;k<3;k++) path_blockers[at+k]=asuint(value[k]);
}
float3 photon_read3(uint at) {
    return asfloat(uint3(path_blockers[at],path_blockers[at+1u],path_blockers[at+2u]));
}
// Until the first scatter this slot cannot have a deposit. Reuse its
// position and flux words for the sampled emitter endpoint and smoothing,
// leaving the NEXT validity tag untouched across cutouts and null sheets.
uint photon_record_at(uint id) {
    return photon_base()+2u*photon_buckets+REG_PHOTON_RECORD_WORDS*id;
}
float photon_launch_window(uint id,float3 world) {
    let at=photon_record_at(id);
    let smooth=asfloat(path_blockers[at+REG_PHOTON_FLUX]);
    if(smooth==0.) return 1.;
    return emitter_distance_window(smooth,length(world-photon_read3(at+REG_PHOTON_POSITION)));
}
VORK_SURFACE_OUTLINE
void photon_deposit(uint id,uint object,float3 position,float3 flux,float3 incoming,uint transmissions,uint reflections,
    uint deposit_tags,float wavelength,float spectral_flux) {
    let relative=position-frame.eye.xyz;
    let level=photon_level(photon_grid_depth(relative));
    let cell=photon_cell(relative,exp2(float(level)+1.)*photon_radius_scale());
    let bucket=photon_bucket(cell,level);
    let base=photon_base();
    let bitmap=photon_bitmap();
    uint unused_rank;
    InterlockedAdd(path_blockers[base+photon_buckets+bucket],1u,unused_rank);
    uint at=photon_record_at(id);
    photon_write3(at+REG_PHOTON_POSITION,position);
    photon_write3(at+REG_PHOTON_FLUX,flux);
    photon_write3(at+REG_PHOTON_INCOMING,incoming);
    path_blockers[at+REG_PHOTON_OBJECT]=object;
    // Lower 16 bits hold transmission/reflection counts; bits 16..22 carry
    // causal emitter/lobe tags for pass-to-pass importance feedback.
    path_blockers[at+REG_PHOTON_COUNTS]=(transmissions&255u)|((reflections&255u)<<8u)|(deposit_tags&photon_deposit_tag_mask);
    path_blockers[at+REG_PHOTON_WAVELENGTH]=asuint(wavelength);
    path_blockers[at+REG_PHOTON_SPECTRAL_FLUX]=asuint(spectral_flux);
    // Tag the slot with its bucket; post-drain finalization thins from the final bucket
    // count and links surviving photons so thinning is arrival-order independent.
    path_blockers[at+REG_PHOTON_NEXT]=bucket+1u;
}
// Zero (empty head) and the original deposit tags 1..photon_buckets
// are both end markers. A published link outranks either, so no thread
// has to clear a record before another thread can append to it.
static const uint photon_link_base=photon_buckets+1u;
void photon_finalize(uint id,uint dispatch_width) {
    let base=photon_base();
    let bitmap=photon_bitmap();
    let meta=photon_meta();
    let fb=photon_fb();
    let count=photon_count();
    let pass_index=photon_pass_first_sample();
    let collect_fb=photon_pass_index()==0u;
    let seed=exposure_seed();
    let ortho=frame.flags.x>.5;
    let trips=strided_reset_count(id,count,dispatch_width);
    var acc=PhotonMetaAccumulator.empty();
    uint loc_vis=0u, loc_d0_refl=0u, loc_trans=0u;
    uint2 loc_vis_mask=uint2(0u,0u), loc_refl_mask=uint2(0u,0u), loc_trans_mask=uint2(0u,0u);
    uint last_c=0u, last_c_cnt=0u;
    for(uint step=0u;step<trips;++step) {
        let slot=id+step*dispatch_width;
        let at=photon_record_at(slot);
        let tagged=path_blockers[at+REG_PHOTON_NEXT];
        if(tagged==0u) continue;
        let bucket=tagged-1u;
        let total=path_blockers[base+photon_buckets+bucket];
        let thin_id=photon_spectral_bundled(slot) ? (slot>>photon_spectral_bundle_shift) : slot;
        let scale=photon_thin_scale(thin_id,bucket,total,pass_index,seed);
        if(scale==0.) continue;
        if(scale!=1.) {
            photon_write3(at+REG_PHOTON_FLUX,photon_read3(at+REG_PHOTON_FLUX)*scale);
            path_blockers[at+REG_PHOTON_SPECTRAL_FLUX]=
                asuint(asfloat(path_blockers[at+REG_PHOTON_SPECTRAL_FLUX])*scale);
        }
        // Merge descending chains by slot so FP32 gathers have a stable order.
        // Each atomic keeps the larger head and carries the smaller chain to
        // its successor. A concurrent displacement moves the entire suffix
        // with its owner. Each step descends strictly in slot number.
        uint pending=photon_link_base+slot;
        uint previous;
        InterlockedMax(path_blockers[base+bucket],pending,previous);
        uint first=previous;
        // A winner can occur at most once among the count slots.
        for(uint steps=0u;steps<count;++steps) {
            if(previous<photon_link_base) break;
            let winner=max(previous,pending)-photon_link_base;
            pending=min(previous,pending);
            let next=base+2u*photon_buckets+REG_PHOTON_RECORD_WORDS*winner+REG_PHOTON_NEXT;
            InterlockedMax(path_blockers[next],pending,previous);
        }
        if(first==0u) {
            uint prev_bmap;
            InterlockedOr(path_blockers[bitmap+(bucket>>5u)],1u<<(bucket&31u),prev_bmap);
        }
        let pos=photon_read3(at+REG_PHOTON_POSITION);
        acc.record(path_blockers,meta,path_blockers[at+REG_PHOTON_OBJECT],pos);
        // Pilot pass 0 observes camera-visible deposit footprint, lobe balance,
        // and caster sub-box productivity; subsequent passes skip feedback.
        if(collect_fb) {
            let clip=mul(float4(pos,1.),frame.vp);
            let w=ortho ? 1. : clip.w;
            if(w>1e-6 && abs(clip.x)<=w && abs(clip.y)<=w) {
                let ndc=clip.xy/w;
                let tx=uint(clamp(floor((ndc.x*.5+.5)*8.),0.,7.));
                let ty=uint(clamp(floor((ndc.y*.5+.5)*8.),0.,7.));
                let bit=1u<<((ty&3u)*8u+tx);
                let hi_half=ty>=4u;
                loc_vis++;
                if(hi_half) loc_vis_mask.y|=bit; else loc_vis_mask.x|=bit;
                let counts=path_blockers[at+REG_PHOTON_COUNTS];
                if((counts&photon_b0_dielectric_reflect)!=0u) {
                    loc_d0_refl++;
                    if(hi_half) loc_refl_mask.y|=bit; else loc_refl_mask.x|=bit;
                } else if((counts&255u)!=0u) {
                    loc_trans++;
                    if(hi_half) loc_trans_mask.y|=bit; else loc_trans_mask.x|=bit;
                }
                if((counts&photon_has_caster_bit)!=0u) {
                    let cidx=(counts>>photon_caster_shift)&31u;
                    if(last_c_cnt==0u) { last_c=cidx; last_c_cnt=1u; }
                    else if(last_c==cidx) { last_c_cnt++; }
                    else {
                        uint prev_c;
                        InterlockedAdd(path_blockers[fb+57u+last_c],last_c_cnt,prev_c);
                        last_c=cidx; last_c_cnt=1u;
                    }
                }
            }
        }
    }
    if(collect_fb) {
        let lane_c=last_c_cnt!=0u ? last_c : 0xffffffffu;
        let first_c=WaveReadLaneFirst(lane_c);
        let same_c=WaveActiveAllTrue(lane_c==first_c);
        let wave_c_sum=WaveActiveSum(last_c_cnt);
        if(same_c) {
            if(WaveIsFirstLane() && first_c<REG_PHOTON_MAX_CASTERS && wave_c_sum!=0u) {
                uint prev_c;
                InterlockedAdd(path_blockers[fb+57u+first_c],wave_c_sum,prev_c);
            }
        } else if(last_c_cnt!=0u) {
            uint prev_c;
            InterlockedAdd(path_blockers[fb+57u+last_c],last_c_cnt,prev_c);
        }
        let w_vis=WaveActiveSum(loc_vis);
        let w_refl=WaveActiveSum(loc_d0_refl);
        let w_trans=WaveActiveSum(loc_trans);
        let w_vmx=WaveActiveBitOr(loc_vis_mask.x);
        let w_vmy=WaveActiveBitOr(loc_vis_mask.y);
        let w_rmx=WaveActiveBitOr(loc_refl_mask.x);
        let w_rmy=WaveActiveBitOr(loc_refl_mask.y);
        let w_tmx=WaveActiveBitOr(loc_trans_mask.x);
        let w_tmy=WaveActiveBitOr(loc_trans_mask.y);
        if(WaveIsFirstLane()) {
            uint prev;
            if(w_vis!=0u) InterlockedAdd(path_blockers[fb+16u],w_vis,prev);
            if(w_refl!=0u) InterlockedAdd(path_blockers[fb+17u],w_refl,prev);
            if(w_trans!=0u) InterlockedAdd(path_blockers[fb+18u],w_trans,prev);
            if(w_vmx!=0u) InterlockedOr(path_blockers[fb+19u],w_vmx,prev);
            if(w_vmy!=0u) InterlockedOr(path_blockers[fb+20u],w_vmy,prev);
            if(w_rmx!=0u) InterlockedOr(path_blockers[fb+21u],w_rmx,prev);
            if(w_rmy!=0u) InterlockedOr(path_blockers[fb+22u],w_rmy,prev);
            if(w_tmx!=0u) InterlockedOr(path_blockers[fb+23u],w_tmx,prev);
            if(w_tmy!=0u) InterlockedOr(path_blockers[fb+24u],w_tmy,prev);
        }
    }
    acc.flush(path_blockers,meta);
}
struct PhotonReceiverState {
    float3 darkening;
    float coat_path;
    float fuzz_albedo;
    float3 diffuse;
    float3 metal_compensation;
};
VORK_SURFACE_OUTLINE
PhotonReceiverState photon_receiver_prepare(Closure c, float3 interface_normal, float3 view, float coat_albedo,
    bool spectral_eval, float3 basis) {
    if (spectral_eval) {
        c.base_color=reflectance_at(c.base_color,basis);
        c.specular_color=reflectance_at(c.specular_color,basis);
        c.subsurface_color=reflectance_at(c.subsurface_color,basis);
        c.coat_color=reflectance_at(c.coat_color,basis);
        c.fuzz_color=reflectance_at(c.fuzz_color,basis);
    }
    let l=transport_layers<Unspecialized,true>(c,view,coat_albedo);
    c.geometry_normal=interface_normal;
    var directional_albedo=float3(-1.);
    if (diffuse_quadrature(c) && c.base_weight>0. && c.base_metalness<1. && c.transmission_weight<1.) {
        directional_albedo=surface_directional_albedo(c,view);
    }
    let diffuse=direct_diffuse<false>(c,view,directional_albedo);
    let metal_comp=transport_metal_compensation(c,view);
    return PhotonReceiverState(l.darkening,l.coat_path,l.fuzz_albedo,diffuse,metal_comp);
}
struct PhotonReceiverEval {
    float3 diffuse;
    float3 glossy;
    float glossy_bound;
};
// Evaluate the photon-owned receiver lobes (front-hemisphere diffuse/fuzz and
// continuous rough specular/coat, never transmission or glass_return). Matches
// transport_eval_mask for every receiver event owned by photon_gather without
// pulling transmission or glass-return loops into the gather kernel.
PhotonReceiverEval photon_receiver_eval(Closure c, float3 interface_normal, PhotonReceiverState state, float coat_albedo, float3 view,
    float3 incoming, uint receiver_events, float3 smooth_normal, float bump_alpha_squared,
    bool spectral_eval, float3 basis) {
    if (spectral_eval) {
        c.base_color=reflectance_at(c.base_color,basis);
        c.specular_color=reflectance_at(c.specular_color,basis);
        c.coat_color=reflectance_at(c.coat_color,basis);
        c.fuzz_color=reflectance_at(c.fuzz_color,basis);
    }
    let throughput=1.-c.fuzz_weight*state.fuzz_albedo;
    let layers=TransportLayers(state.darkening,1.-coat_albedo,state.coat_path,throughput,state.fuzz_albedo,true);
    let shading_normal=c.geometry_normal;
    let nl=dot(shading_normal,incoming);
    var bump=1.;
    if (nl>0.) {
        let sc=dot(smooth_normal,incoming);
        if (sc*dot(smooth_normal,shading_normal)*nl<0.) { bump=0.; }
        else if (bump_alpha_squared!=0.) {
            let mu=abs(sc);
            bump=mu>0. ? 2.*mu/(mu+sqrt(bump_alpha_squared+(1.-bump_alpha_squared)*mu*mu)) : 0.;
        }
    }
    let diff=(receiver_events&REG_RAY_DIFFUSE)!=0u && nl>0. ? state.diffuse*bump*nl : float3(0.);
    var glossy_layer=float3(0.);
    var glossy_bound=0.;
    let v_plus_l=view+incoming;
    let vl_len2=dot(v_plus_l,v_plus_l);
    let has_half=vl_len2>1e-12;
    let half_vec=has_half ? v_plus_l*rsqrt(vl_len2) : float3(0.,1.,0.);
    let vh=has_half ? max(dot(view,half_vec),0.) : 0.;
    let coat_nv=dot(c.geometry_coat_normal,view);
    if (has_half && c.coat_weight>0. && c.coat_roughness>0. && coat_nv>0. && (receiver_events&REG_RAY_SPECULAR)!=0u) {
        let coat_nl=dot(c.geometry_coat_normal,incoming);
        if (coat_nl>0.) {
            let coat=transport_coat_closure(c);
            let coat_f=c.coat_weight*fresnel(vh,c.coat_ior)
                *microfacet_distribution(coat,half_vec)*microfacet_visibility(coat,view,incoming);
            glossy_bound+=coat_f/max(coat_nv,1e-4);
            glossy_layer=throughput*coat_f*coat_nl;
        }
    }
    var diffuse_layer=float3(0.);
    if (c.fuzz_weight>0. && state.fuzz_albedo>0. && nl>0. && (receiver_events&REG_RAY_DIFFUSE)!=0u) {
        let nv=clamp(dot(shading_normal,view),.0001,1.);
        let fuzz_basis=ltc_basis(shading_normal,view);
        let fuzz_matrix=fuzz_ltc(nv,c.fuzz_roughness);
        if (fuzz_matrix[0].x>0.) {
            let o=mul(mul(incoming,fuzz_basis),fuzz_matrix);
            let len2=dot(o,o);
            diffuse_layer=bump*c.fuzz_weight*c.fuzz_color*state.fuzz_albedo*max(o.z,0.)/REG_PI*pow(fuzz_matrix[0].x/len2,2.);
        }
    }
    let base_scale=throughput*transport_coat_scale(layers,c,incoming,false);
    c.geometry_normal=interface_normal;
    var specular=float3(0.);
    if (has_half && (receiver_events&REG_RAY_SPECULAR)!=0u) {
        let spec_nl=dot(c.geometry_normal,incoming);
        if (spec_nl>0.) {
            let dv=microfacet_distribution(c,half_vec)*microfacet_visibility(c,view,incoming);
            specular=surface_reflection(c,vh,state.metal_compensation)*(dv*spec_nl);
            if (c.specular_roughness>0.) {
                let dielectric_f=c.thin_film_weight>0. ? 1. : fresnel(vh,dielectric_ior(c))*c.specular_weight;
                let bound_f=max(dielectric_f,c.base_metalness*c.base_weight);
                let spec_nv=max(dot(c.geometry_normal,view),1e-4);
                glossy_bound+=bound_f*dv/spec_nv;
            }
        }
    }
    return PhotonReceiverEval(base_scale*diff+diffuse_layer,base_scale*specular+glossy_layer,glossy_bound);
}
// Conservative pre-shade spatial proximity check: returns true if any deposited
// photon for `object` lies within `radius` of `position` in the spatial hash
// grid, avoiding geometry/material decoding on hits far from all caustic patches.
VORK_SURFACE_OUTLINE
bool photon_grid_has_candidate(uint object, float3 position, float radius, float scale) {
    let base=photon_base();
    let count=photon_count();
    let relative=position-frame.eye.xyz;
    let grid_depth=photon_grid_depth(relative);
    let depth_span=frame.flags.x>.5 ? 0. : radius;
    let first_level=photon_level(grid_depth-depth_span);
    let last_level=photon_level(grid_depth+depth_span);
    let levels=uint(clamp(last_level-first_level+1,0,2));
    let radius2=radius*radius;
    for(uint l=0u;l<levels;l++) {
        let level=first_level+int(l);
        let width=exp2(float(level)+1.)*scale;
        let lo=photon_cell(relative-radius,width);
        let hi=photon_cell(relative+radius,width);
        let span=asuint(hi)-asuint(lo);
        // Never allow degenerate fp32/near-eye spans to inflate the pre-check;
        // conservatively fall through to exact photon_gather instead.
        if(any(span>uint3(4u))) return true;
        let cells=span+1u;
        let xy=cells.x*cells.y;
        let total=xy*cells.z;
        for(uint ci=0u;ci<total;ci++) {
            let z=ci/xy;
            let rem=ci-z*xy;
            let y=rem/cells.x;
            let x=rem-y*cells.x;
            let cell=lo+int3(x,y,z);
            let bucket=photon_bucket(cell,level);
            if((path_blockers[base-photon_bitmap_words+(bucket>>5u)]&(1u<<(bucket&31u)))==0u) continue;
            uint link=path_blockers[base+bucket];
            for(uint steps=0u;steps<count;steps++) {
                if(link-photon_link_base>=count) break;
                let at=base+2u*photon_buckets+REG_PHOTON_RECORD_WORDS*(link-photon_link_base);
                link=path_blockers[at+REG_PHOTON_NEXT];
                if(path_blockers[at+REG_PHOTON_OBJECT]!=object) continue;
                let delta=photon_read3(at+REG_PHOTON_POSITION)-position;
                if(dot(delta,delta)<=radius2) return true;
            }
        }
    }
    return false;
}
VORK_SURFACE_OUTLINE
bool photon_gather(uint slot,uint object,float3 position,float3 normal,float3 smooth_normal,Closure c,float3 view,
    float throughput_x,float weight_scale,bool exit_surface,bool split_lobes,out float3 rgb_out,out float3 spec_out,out float3 glossy_out) {
    rgb_out=float3(0.);
    spec_out=float3(0.);
    glossy_out=float3(0.);
    if((path_settings.limits.w&(PATH_REFRACTIVE_CAUSTICS|PATH_REFLECTIVE_CAUSTICS))==0u) return false;
    let depth=photon_depth(position);
    let scale=photon_radius_scale();
    let radius=frame.flags.x>.5 ? scale : max(depth,max(1e-8,frame.params.x))*scale;
    let meta=photon_meta();
    float3 aabb_min,aabb_max;
    photon_meta_bounds(path_blockers,meta,aabb_min,aabb_max);
    if(any(position+radius<aabb_min) || any(position-radius>aabb_max)) return false;
    let depths=path_depths(slot);
    uint events=photon_receiver_events(c);
    if(depths.y>=path_settings.bounces.y) events &= ~REG_RAY_DIFFUSE;
    if(depths.z>=path_settings.bounces.z) events &= ~REG_RAY_SPECULAR;
    if(events==0u) return false;
    if(events==REG_RAY_DIFFUSE && c.fuzz_weight<=0.
        && (c.base_weight<=0. || (!any(c.base_color>float3(0.)) && !any(c.subsurface_color>float3(0.))))) return false;
    let eye_packed=(depths.x&255u) | ((depths.w&255u)<<8u) | ((depths.z&255u)<<16u) | ((events&127u)<<24u) | (split_lobes ? (1u<<31u) : 0u);
    // Caller guarantees dot(smooth_normal, view) > 0, so face == smooth_normal.
    let interface_normal=transport_valid_interface_normal(c.geometry_normal,smooth_normal,view);
    let deviation=abs(dot(smooth_normal,c.geometry_normal));
    let bump_alpha_squared=clamp((1.-deviation*deviation)/max(8.*deviation*deviation,1e-20),0.,1.);
    float coat_albedo=-1.;
    PhotonReceiverState state={};
    state.fuzz_albedo=-1.;
    let eye_wavelength=vork_path_wavelength;
    // With no preceding surface response, integrate every wavelength at the
    // receiver (encoded as merge_nm < 0). With participating media, preserve
    // all-wavelength integration only when camera-to-surface transmittance is
    // achromatic; chromatic media fall through to exact per-wavelength prefix_weight.
    let media_tp=has_media() ? load_vector(PathColumn.ThroughputR,slot) : float3(1.);
    let media_achromatic=!has_media() || (media_tp.x==media_tp.y && media_tp.y==media_tp.z);
    let primary_hit=!exit_surface && eye_wavelength<=0. && depths.x==0u &&
        media_achromatic &&
        path_pixels[column_address(PathColumn.TransparentCount,slot)]==0u &&
        (!tracks_optics() || path_pixels[column_address(PathColumn.OpticalCount,slot)]==0u);
    let merge_nm=primary_hit ? -1. : (eye_wavelength>0. ? eye_wavelength : (spectral_camera() ? prefix_wavelength(slot) : 0.));
    let spec_scale=primary_hit
        ? media_tp.x*weight_scale
        : float(photon_wavelength_strata)*(eye_wavelength>0. ? throughput_x : (merge_nm>0. ? prefix_weight(slot).x*weight_scale : 0.));
    float3 spectral_sum=0.;
    float3 rgb_sum=0.;
    float3 glossy_sum=0.;
    // A point in the support disk differs in distance to the eye by at most
    // radius. Eye-relative coordinates preserve precision at distant origins.
    let relative=position-frame.eye.xyz;
    let grid_depth=photon_grid_depth(relative);
    let depth_span=frame.flags.x>.5 ? 0. : radius;
    let first_level=photon_level(grid_depth-depth_span);
    let last_level=photon_level(grid_depth+depth_span);
    let levels=uint(clamp(last_level-first_level+1,0,2));
    let radius2=radius*radius;
    for(uint l=0u;l<levels;l++) {
        let level=first_level+int(l);
        let width=exp2(float(level)+1.)*photon_radius_scale();
        let r=sqrt(radius2);
        let lo=photon_cell(relative-r,width);
        let hi=photon_cell(relative+r,width);
        // The disk diameter is under three cell widths. At distant origins
        // fp32 endpoint arithmetic can also round across coarse grid indices.
        // In the signed cell range each rounding costs at most 128 cells
        // (half an ulp at 2^31), at each of two operations on each endpoint.
        let cells=min(asuint(hi)-asuint(lo),uint3(515u))+1u;
        let packed_cells=cells.x | (cells.y<<10u) | (cells.z<<20u);
        let total_cells=cells.x*cells.y*cells.z;
        for(uint ci=0u;ci<total_cells;ci++) {
            uint bucket;
            {
                let cx=packed_cells&1023u;
                let cy=(packed_cells>>10u)&1023u;
                let xy=cx*cy;
                let z=ci/xy;
                let rem=ci-z*xy;
                let y=rem/cx;
                let x=rem-y*cx;
                bucket=photon_bucket(lo+int3(x,y,z),level);
            }
            let base=photon_base();
            if((path_blockers[base-photon_bitmap_words+(bucket>>5u)]&(1u<<(bucket&31u)))==0u) continue;
            uint link=path_blockers[base+bucket];
            let count=photon_count();
            for(uint steps=0u;steps<count;steps++) {
                if(link-photon_link_base>=count) break;
                let at=base+2u*photon_buckets+REG_PHOTON_RECORD_WORDS*(link-photon_link_base);
                link=path_blockers[at+REG_PHOTON_NEXT];
                if(path_blockers[at+REG_PHOTON_OBJECT]!=object) continue;
                let relative_point=photon_read3(at+REG_PHOTON_POSITION)-frame.eye.xyz;
                let delta=relative_point-relative;
                let dist2=dot(delta,delta);
                if(dist2>radius2) continue;
                {
                    let cx=packed_cells&1023u;
                    let cy=(packed_cells>>10u)&1023u;
                    let xy=cx*cy;
                    let z=ci/xy;
                    let rem=ci-z*xy;
                    let y=rem/cx;
                    let x=rem-y*cx;
                    if(photon_level(photon_grid_depth(relative_point))!=level || any(photon_cell(relative_point,width)!=lo+int3(x,y,z))) continue;
                }
                let incoming=photon_read3(at+REG_PHOTON_INCOMING);
                let geom_cos=dot(normal,incoming);
                let shade_cos=dot(c.geometry_normal,incoming);
                if(geom_cos<=0. || shade_cos<=1e-4) continue;
                let counts=path_blockers[at+REG_PHOTON_COUNTS];
                let transmissions=counts&255u;
                let reflections=(counts>>8u)&255u;
                let eye_depth=eye_packed&255u;
                let eye_transmissions=(eye_packed>>8u)&255u;
                let eye_reflections=(eye_packed>>16u)&255u;
                if(eye_depth+1u+transmissions+reflections>path_settings.bounces.x ||
                    eye_transmissions+transmissions>path_settings.bounces.w ||
                    eye_reflections+reflections>path_settings.bounces.z ||
                    (transmissions>0u && (path_settings.limits.w&PATH_REFRACTIVE_CAUSTICS)==0u) ||
                    (reflections>0u && (path_settings.limits.w&PATH_REFLECTIVE_CAUSTICS)==0u)) continue;
                let nm=asfloat(path_blockers[at+REG_PHOTON_WAVELENGTH]);
                let eye_spectral=eye_wavelength>0.;
                let primary=merge_nm<0.;
                // Negative wavelength tags the spectral prefix of an RGB photon.
                let rgb_branch=nm<=0. && !eye_spectral;
                let spec_branch=!rgb_branch && nm!=0. && (primary || abs(nm)==merge_nm);
                if(!rgb_branch && !spec_branch) continue;
                if(coat_albedo<0.) {
                    coat_albedo=c.coat_weight>0. ? c.coat_weight*coat_directional_albedo<Unspecialized>(c,view) : 0.;
                }
                let base_events=(eye_packed>>24u)&127u;
                let receiver_events=eye_reflections+reflections==path_settings.bounces.z ? base_events&~REG_RAY_SPECULAR : base_events;
                // Divide by the shading cosine matching photon_receiver_eval so bumped or
                // curved receivers stay free of grazing 1/dot(Ng, incoming) fireflies.
                let cosine=max(max(shade_cos,dot(interface_normal,incoming)),c.coat_weight>0. ? dot(c.geometry_coat_normal,incoming) : 0.);
                // A normalized parabolic disk reaches zero continuously at its edge.
                let kc=2.*(1.-dist2/radius2)/cosine;
                let use_cached=rgb_branch || (!primary && eye_spectral);
                let spec_nm=primary ? nm : merge_nm;
                float3 basis=float3(0.);
                if(!use_cached) {
                    vork_path_wavelength=spec_nm;
                    basis=spectral_basis(spec_nm);
                }
                if(!use_cached || state.fuzz_albedo<0.) {
                    state=photon_receiver_prepare(c,interface_normal,view,coat_albedo,!use_cached,basis);
                }
                let eval=photon_receiver_eval(c,interface_normal,state,coat_albedo,view,incoming,receiver_events,smooth_normal,bump_alpha_squared,!use_cached,basis);
                if(!use_cached) {
                    vork_path_wavelength=eye_wavelength;
                    state.fuzz_albedo=-1.;
                }
                let glossy_w=(counts&photon_finite_source_bit)!=0u
                    ? photon_glossy_pm_weight(photon_glossy_pt_quant_from_bound(eval.glossy_bound))
                    : 1.;
                let eval_glossy=eval.glossy*glossy_w;
                if(rgb_branch) {
                    let photon_flux=kc*photon_read3(at+REG_PHOTON_FLUX);
                    if((eye_packed>>31u)!=0u) {
                        rgb_sum+=photon_flux*eval.diffuse;
                        glossy_sum+=(load_vector(PathColumn.ThroughputR,slot)*weight_scale)*(photon_flux*eval_glossy);
                    } else {
                        rgb_sum+=photon_flux*(eval.diffuse+eval_glossy);
                    }
                } else {
                    let flux=asfloat(path_blockers[at+REG_PHOTON_SPECTRAL_FLUX]);
                    let spec_vis=visible_spectral_sampling() ? spectral_visible_weight(spec_nm) : 1.;
                    let spec_weight=kc*flux*(spectral_response(spec_nm)*(spec_vis*spec_scale));
                    if((eye_packed>>31u)!=0u) {
                        spectral_sum+=eval.diffuse.x*spec_weight;
                        glossy_sum+=eval_glossy.x*spec_weight;
                    } else {
                        spectral_sum+=(eval.diffuse.x+eval_glossy.x)*spec_weight;
                    }
                }
            }
        }
    }
    if(coat_albedo<0.) return false;
    let normalization=REG_PI*radius2*float(photon_count());
    rgb_out=rgb_sum/normalization;
    spec_out=spectral_sum/normalization;
    if((eye_packed>>31u)!=0u) glossy_out=glossy_sum/normalization;
    return true;
}
void shade_photon_gather<P:IProgram>(uint3 dispatch_id) {
    if ((path_settings.limits.w & (PATH_REFRACTIVE_CAUSTICS | PATH_REFLECTIVE_CAUSTICS)) == 0u) return;
    let meta = photon_meta();
    if (path_blockers[meta] == 0u) return;
    bool exit_surface = path_settings.propagation.z == PATH_MARKER_WALK_EXIT_PHOTON_GATHER;
    let slots = exit_surface ? PathColumn.CameraBoundarySlots : PathColumn.SurfaceSlots;
    let slot = path_pixels[column_address(slots, dispatch_id.x)];
    let object = path_pixels[column_address(PathColumn.HitObject, slot)];
    if (!photon_has_deposits_for(object)) return;
    uint material = material_record(object);
    uint flags = material_records[material].tag.z;
    if (!exit_surface && (flags & (REG_FLAG_NO_SURFACE_SCATTER | REG_FLAG_LIT_HOOK)) != 0u) return;
    if (!exit_surface && (path_settings.sampling.w & PATH_OUTPUT_HOLDOUT) != 0u &&
        (objects[object].metadata.y & REG_OBJECT_HOLDOUT) != 0u) return;
    let pre_depths = path_depths(slot);
    if (pre_depths.y >= path_settings.bounces.y && pre_depths.z >= path_settings.bounces.z) return;
    var direction = load_vector(PathColumn.DirectionX, slot);
    if (!exit_surface) {
        let primitive = path_pixels[column_address(PathColumn.HitPrimitive, slot)];
        let hit_u = asfloat(path_pixels[column_address(PathColumn.HitU, slot)]);
        if (primitive != ~0u && hit_u >= 0.) {
            let scale = photon_radius_scale();
            float3 aabb_min, aabb_max;
            photon_meta_bounds(path_blockers, meta, aabb_min, aabb_max);
            let hit_t = asfloat(path_pixels[column_address(PathColumn.HitDistance, slot)]);
            let approx_world = load_vector(PathColumn.OriginX, slot) + direction * hit_t;
            let eps = max(1e-5, 1e-5 * max(abs(approx_world.x), max(abs(approx_world.y), abs(approx_world.z))));
            let approx_depth = photon_depth(approx_world);
            let r_base = frame.flags.x > .5 ? scale : max(approx_depth, max(1e-8, frame.params.x)) * scale;
            let r_pad = (frame.flags.x > .5 ? scale : max(approx_depth + eps * 2., max(1e-8, frame.params.x)) * scale) + eps;
            if (any(approx_world + r_pad < aabb_min) || any(approx_world - r_pad > aabb_max)) return;
            let gd = photon_grid_depth(approx_world - frame.eye.xyz);
            if (frame.flags.x > .5 || (eps <= 0.1 * r_base && r_pad <= 0.25 * gd)) {
                if (!photon_grid_has_candidate(object, approx_world, r_pad, scale)) return;
            }
        }
    }
    let hit = load_hit(slot);
    restore_wavelength(slot);
    path_camera_pixel = slot_pixel(slot);
    if (path_settings.pool.y > 1u) path_environment_plane = sample_plane(slot);
    set_material_texture_sample_count(path_sample_count());
    uint bounce = path_progress(slot);
    uint tag = material_records[material].tag.x;
    bool authored_triangle = tag != 0u && !hit.field && hit.barycentrics.x >= 0.;
    uint width, height; path_output.GetDimensions(width, height);
    // Film samples integrate normal variation. Keep material derivatives without widening the BSDF.
    float2 pixel_footprint = authored_triangle && (exit_surface || bounce > 0u || (path_settings.sampling.z & PATH_SPECULAR_AA) == 0u)
        ? float2(0.) : float2(2. / float(width), 2. / float(height));
    var h = dielectric_point<P, PathGeometry, false>(PathGeometry(path_words, path_hit_buffers), hit, direction, pixel_footprint);
    if (!h.entering) h.face = -h.face;
    let world = h.v.world;
    {
        let scale = photon_radius_scale();
        float3 aabb_min, aabb_max;
        photon_meta_bounds(path_blockers, meta, aabb_min, aabb_max);
        let depth = photon_depth(world);
        let radius = frame.flags.x > .5 ? scale : max(depth, max(1e-8, frame.params.x)) * scale;
        if (any(world + radius < aabb_min) || any(world - radius > aabb_max)) return;
    }
    uint2 pixel;
    var sampler = slot_sampler(slot, pixel);
    sampler.vertex = slot_vertex(slot);
    float lobe_sample = exit_surface && path_pixels[column_address(PathColumn.WalkExitOrBlendLimit, slot)] == 0u ? 0. :
        path_scatter(sampler).w;
    if (tag != 0u) {
        path_authored_surface_index = path_pixels[column_address(PathColumn.AuthoredIndex, slot)];
        path_authored_surface_stride = path_settings.propagation.y;
    }
    float3 geometric; bool entering; float weight;
    let rgb = path_closure_from_point<Unspecialized, P, false>(h, direction, lobe_sample, geometric, entering, weight, h);
    if (!exit_surface && rejected_cutout(rgb.value, sampler)) return;
    if (!exit_surface && h.s.is_hair) return;
    let smooth_normal = h.s.geometric;
    uint index = tracks_optics() ? path_pixels[column_address(PathColumn.Interface, slot)] : 0u;
    let at = index != 0u ? interface_at(index) : 0u;
    let decision = BoundaryDecision.read(index);
    bool used_prefix = false;
    if ((frame.camera_program.z & 32u) != 0u && vork_path_wavelength <= 0.
        && (decision.samples_wavelength
            || (rgb.value.transmission_weight > 0. && rgb.value.transmission_dispersion_scale > 0.))) {
        let wavelength = prefix_wavelength(slot);
        path_sensor_context.wavelength = wavelength;
        path_wavelength_scale = authored_camera() ? camera_value(slot, CameraPlane.Scale) : 1.;
        vork_path_wavelength = wavelength * path_wavelength_scale;
        path_basis_word = camera_word(slot, spectral_planes());
        used_prefix = true;
    }
    let sampled = prepare_for_wavelength(rgb);
    var c = final_path_closure<Unspecialized>(sampled.value);
#ifdef VORK_NO_FILM
    c.thin_film_weight = 0.;
    c.thin_film_thickness = 0.;
    c.thin_film_ior = 0.;
#endif
    let incident = OutgoingSegment(at, 0.).medium();
    let incident_ior = incident.ior;
    let solid = decision.change != PreparedBoundary.None;
    let transmitted_ior = solid ? read_segment(at + segment_words()).ior : dielectric_material_ior(c, incident, vork_path_wavelength);
    c = dielectric_interface(c, incident_ior, solid ? asfloat(path_pixels[at + 2u * segment_words()]) : c.specular_ior, transmitted_ior / incident_ior);
    var view = -direction;
    var weight_scale = exit_surface ? 1. : weight;
    if (exit_surface) {
        c = walk_exit_closure(c.geometry_normal);
        view = geometric;
    } else if (random_walk_eligible(entering, solid, c)) {
        float amount;
        let probability = random_walk_entry_probability(c, view, amount);
        if (probability == 1. || path_subsurface_entry(sampler) < probability) return;
        weight_scale /= 1. - probability;
        c.subsurface_color = float3(0.);
    }
    if (!exit_surface && (frame.integrator.w & REG_INTEGRATOR_SUBSURFACE_THICKNESS) != 0u) {
        let thickness = asfloat(path_pixels[slab_thickness(walk_record(slot))]);
        if (thickness >= 0. && thickness_active(c)) {
            c.subsurface_color = subsurface_slab(c, thickness).reflection;
        }
    }
    if (!photon_receiver(c) || dot(smooth_normal, view) <= 0.) return;
    bool split_lobes = has_lighting_passes()
        && ((load_layer_state(slot_pixel_address(slot)) >> 3u) & 3u) == 0u
        && (photon_receiver_events(c) & REG_RAY_SPECULAR) != 0u;
    // Clear fields never read by photon_gather to shrink live ranges.
    c.emission_luminance = 0.;
    c.emission_color = float3(0.);
    c.subsurface_radius = 0.;
    c.subsurface_radius_scale = float3(0.);
    c.subsurface_scatter_anisotropy = 0.;
    c.transmission_color = float3(0.);
    c.transmission_depth = 0.;
    c.transmission_dispersion_scale = 0.;
    c.transmission_dispersion_abbe_number = 0.;
    c.geometry_opacity = 0.;
    let throughput_x = vork_path_wavelength > 0.
        ? (used_prefix ? prefix_weight(slot).x : asfloat(path_pixels[column_address(PathColumn.ThroughputR, slot)])) * weight_scale
        : 0.;
    float3 rgb_out, spec_out, glossy_value;
    if (!photon_gather(slot, object, world, geometric, smooth_normal, c, view,
        throughput_x, weight_scale, exit_surface, split_lobes, rgb_out, spec_out, glossy_value)) return;
    let throughput = (used_prefix ? prefix_weight(slot) : load_vector(PathColumn.ThroughputR, slot)) * weight_scale;
    let diffuse_or_total = throughput * rgb_out + spec_out;
    let value = split_lobes ? (diffuse_or_total + glossy_value) : diffuse_or_total;
    if (any(value != float3(0.)) || (split_lobes && (any(diffuse_or_total != float3(0.)) || any(glossy_value != float3(0.))))) {
        store_vector(PathColumn.RadianceR, slot, load_vector(PathColumn.RadianceR, slot) + value);
        if (any(value > float3(0.))) set_extra_guide_flag(slot, 8u);
        if (has_lighting_passes()) {
            uint state = load_layer_state(slot_pixel_address(slot));
            uint layer_cls = state & 7u;
            uint layer_scatters = (state >> 3u) & 3u;
            if (layer_scatters == 0u) {
                if (any(diffuse_or_total != float3(0.))) {
                    add_layer_radiance(slot, LAYER_BUCKET_DIFFUSE_INDIRECT, diffuse_or_total);
                }
                if (any(glossy_value != float3(0.))) {
                    add_layer_radiance(slot, LAYER_BUCKET_GLOSSY_INDIRECT, glossy_value);
                }
            } else {
                add_classified(slot, layer_cls, true, value);
            }
        }
    }
}
// Aimed cone solid-angle half-height (1 - cos theta) from a point/spot emitter
// of radius r to the caster bounding sphere `aperture`, or 2 for the full sphere.
float punctual_photon_cap(LightValues lamp, float4 aperture, out float3 axis, out bool aimed) {
    let r = max(0., lamp.params.y);
    let delta = aperture.xyz - lamp.position.xyz;
    let dist2 = dot(delta, delta);
    let combined = aperture.w + r;
    aimed = dist2 > combined * combined;
    axis = aimed ? delta * rsqrt(dist2) : float3(0., 1., 0.);
    if (!aimed) return 2.;
    let sin2 = combined * combined / dist2;
    return sin2 / (1. + sqrt(max(0., 1. - sin2)));
}
bool punctual_spot_overlaps(float3 axis, float cap, float3 spot_axis, float outer) {
    let spot_cap = max(0., 1. - outer);
    if (spot_cap <= 0.) return false;
    let cos_a = 1. - cap;
    if (cos_a + outer <= 0.) return true;
    let sin_a = sqrt(max(0., cap * (2. - cap)));
    let sin_s = sqrt(max(0., spot_cap * (2. - spot_cap)));
    return dot(axis, spot_axis) >= cos_a * outer - sin_a * sin_s;
}
// Photon emission from a point or spot light (delta or finite sphere of radius
// lamp.params.y). For a sphere of radius r with radiance Phi / (4 pi^2 r^2),
// parameterizing outward rays by direction w and perpendicular disk point
// (area pi r^2) cancels pi r^2 identically, yielding ratio = (cap / 2) * cone(w).
bool punctual_photon_emission(LightValues lamp, float4 aperture, float2 uv, float2 disk,
    out float3 origin, out float3 direction, out float ratio) {
    origin = lamp.position.xyz;
    direction = float3(0., 1., 0.);
    ratio = 0.;
    float3 axis;
    bool aimed;
    var cap = punctual_photon_cap(lamp, aperture, axis, aimed);
    var cone = 1.;
    if (lamp.position.w == 2.) {
        let spot_axis = normalize(lamp.direction.xyz);
        let outer = lamp.direction.w;
        let spot_cap = max(0., 1. - outer);
        if (spot_cap <= 0.) return false;
        if (aimed && !punctual_spot_overlaps(axis, cap, spot_axis, outer)) return false;
        if (spot_cap < cap) {
            axis = spot_axis;
            cap = spot_cap;
        }
    }
    direction = emitter_cone_direction(axis, cap, uv.x, uv.y);
    if (lamp.position.w == 2.) {
        let spot_axis = normalize(lamp.direction.xyz);
        let cosine = dot(direction, spot_axis);
        let outer = lamp.direction.w;
        let inner = lamp.radiance.w;
        if (cosine < outer) return false;
        if (inner > outer) {
            let t = saturate((cosine - outer) / (inner - outer));
            cone = select(lamp.projection.z > 0., t * t, smoothstep(outer, inner, cosine));
        }
        if (cone <= 0.) return false;
    }
    let r = max(0., lamp.params.y);
    if (r > 0.) {
        let z = sqrt(max(0., 1. - dot(disk, disk)));
        origin += basis_direction(direction, float3(disk, z)) * r;
    }
    ratio = 0.5 * cap * cone;
    return ratio > 0.;
}
struct PathPhotonSourceWeights : IPhotonSourceWeights {
    static float weight(uint i, uint lamps) {
        let aperture=frame.photon_aperture;
        if(aperture.w<=0.) return 0.;
        if(i==lamps) {
            return path_words[mesh_emitters()]!=0u && photon_mesh_emitters_active() ? path_emitter_weights[1]*REG_PI : 0.;
        }
        if(!photon_lamp(i)) return 0.;
        let source=light_values<Unspecialized>(i);
#ifdef VORK_FACE_IMAGES
        let power=lamp_profile_guide(lights[i],max(source.radiance.x,max(source.radiance.y,source.radiance.z)));
#else
        let power=max(source.radiance.x,max(source.radiance.y,source.radiance.z));
#endif
        if(source.position.w==0.) return power*REG_PI*aperture.w*aperture.w;
        if(source.position.w==1. || source.position.w==2.) {
            float3 axis; bool aimed;
            var cap=punctual_photon_cap(source,aperture,axis,aimed);
            if(source.position.w==2.) {
                let spot_axis=normalize(source.direction.xyz);
                let outer=source.direction.w;
                let spot_cap=max(0.,1.-outer);
                if(spot_cap<=0. || (aimed && !punctual_spot_overlaps(axis,cap,spot_axis,outer))) return 0.;
                cap=min(cap,spot_cap);
            }
            return power*0.5*cap;
        }
        let delta=aperture.xyz-source.position.xyz;
        return power*min(1.,aperture.w*aperture.w/max(dot(delta,delta),1e-30));
    }
}
// The reset dispatch owns the source prefix immediately before the fast-skip metadata header.
void photon_build_sources() {
    let count=uint(frame_light_count(frame))+1u;
    photon_build_prefix<PathPhotonSourceWeights>(path_blockers,photon_meta()-count,count);
}
bool photon_source(uint id,out float3 origin,out float3 direction,out float3 power,out uint source_flags,out float smoothing) {
    smoothing=0.;
    origin=0.;direction=float3(0.,1.,0.);power=0.;source_flags=0u;
    let bundled=photon_spectral_bundled(id);
    let active_ids=photon_count();
    let source_id=bundled ? (id>>photon_spectral_bundle_shift) : id;
    let source_ids=bundled ? max(1u,active_ids>>photon_spectral_bundle_shift) : active_ids;
    let pass_idx=photon_pass_index();
    let total_passes=max(1u,uint(ceil(frame.temporal.y/max(1.,float(photon_interval())))));
    let base_seed=pixel_hash(exposure_seed() ^ 0xa4b73291u);
    uint pass_seed=pixel_hash(exposure_seed() ^ 0xa4b73291u ^ pixel_hash(photon_pass_first_sample()+17u));
    uint rng=pixel_hash(source_id ^ pass_seed);
    let lamps=uint(frame_light_count(frame));
    let aperture=frame.photon_aperture;
    if(aperture.w<=0.) return false;
    let start=photon_meta()-(lamps+1u);
    if(path_blockers[start+lamps]==0u) return false;
    float inverse_probability;
    let choice=photon_select_ticket(path_blockers,start,lamps,rng,inverse_probability);
    // Advance one continuous Owen-scrambled Sobol sequence across progressive
    // passes so successive photon maps fill gaps rather than re-clumping.
    let safe_global_passes=min(total_passes,0x40000000u/max(1u,source_ids));
    let global_qmc_total=max(1u,safe_global_passes*source_ids);
    let global_qmc_index=(pass_idx*source_ids+source_id)&0x3fffffffu;
    let sampler=path_sampler(uint2(0u),global_qmc_index,global_qmc_total,base_seed);
    let emission=path_camera_sample(sampler);
    let uv=emission.xy;
    let disk=polar_disk(uv);
    if(choice<lamps) {
        let lamp=light_values<Unspecialized>(choice);
        smoothing=lamp.falloff.x;
        let finite_flag=emitter_delta(lamp) ? 0u : photon_finite_source_bit;
        if(lamp.position.w==3.) {
            source_flags=finite_flag;
            float2 area_uv=lamp.emitter_u.w>0. ? 0.5*polar_disk(emission.zw) : emission.zw-0.5;
#ifdef VORK_FACE_IMAGES
            let face_offset=area_uv.x*lamp.emitter_u.xyz+area_uv.y*lamp.emitter_v.xyz;
            origin=lamp.position.xyz+face_offset;
#else
            origin=lamp.position.xyz+area_uv.x*lamp.emitter_u.xyz+area_uv.y*lamp.emitter_v.xyz;
#endif
            float pdf_ratio;
#ifdef VORK_FACE_IMAGES
            direction=area_photon_direction(lamp,face_offset,float4(aperture.xyz-lamp.position.xyz,aperture.w),uv,disk,pdf_ratio);
            power=panel_radiance(lamp.radiance.rgb,emitter_face<Unspecialized>(lamp,face_offset,material_words),
                emitter_profile<Unspecialized>(lamp,direction,material_words),inverse_probability*pdf_ratio);
#else
            direction=area_photon_direction(lamp,origin,aperture,uv,disk,pdf_ratio);
            power=inverse_probability*pdf_ratio*lamp.radiance.rgb*emitter_profile<Unspecialized>(lamp,direction,material_words);
#endif
            return any(power>0.);
        }
        if(lamp.position.w==1. || lamp.position.w==2.) {
            source_flags=finite_flag;
            float pdf_ratio;
            if(!punctual_photon_emission(lamp,aperture,uv,polar_disk(emission.zw),origin,direction,pdf_ratio)) return false;
            power=inverse_probability*pdf_ratio*lamp.radiance.rgb*emitter_profile<Unspecialized>(lamp,direction,material_words);
            return any(power>0.);
        }
        if(lamp.position.w!=0.) return false;
        source_flags=photon_pane_sun|finite_flag;
        float unused_distance;
        direction=-emitter_direction(lamp,float3(0.),emission.zw,unused_distance);
        let ctable=photon_caster_table();
        let casters=min(path_blockers[ctable]&0xffu,REG_PHOTON_MAX_CASTERS);
        var area_scale=REG_PI*aperture.w*aperture.w;
        if(casters>0u && source_ids>=casters) {
            // Deterministically partition source_ids across caster sub-boxes
            // using the fixed sun axis so each sub-box runs its own uninterrupted
            // 4D Owen-scrambled Sobol sequence across passes, then evaluate the
            // exact mixture density over all sub-boxes containing puv.
            let sun_axis=normalize(lamp.direction.xyz);
            let su=basis_direction(sun_axis,float3(1.,0.,0.));
            let sv=basis_direction(sun_axis,float3(0.,1.,0.));
            float total_w=0.;
            for(uint j=0u;j<casters;++j) {
                let at=ctable+1u+REG_PHOTON_CASTER_STRIDE*j;
                let wlo=photon_read3(at);
                let whi=photon_read3(at+3u);
                let e=(whi-wlo)*.5;
                let eu_s=max(dot(abs(su),e),1e-5);
                let ev_s=max(dot(abs(sv),e),1e-5);
                let m=asfloat(path_blockers[at+6u]);
                total_w+=m*(4.*eu_s*ev_s);
            }
            if(total_w>0.) {
                let rem=source_ids-casters;
                float accum=0.;
                uint chosen=casters-1u;
                uint chosen_start=0u;
                uint chosen_count=1u;
                for(uint j=0u;j<casters;++j) {
                    let at=ctable+1u+REG_PHOTON_CASTER_STRIDE*j;
                    let wlo=photon_read3(at);
                    let whi=photon_read3(at+3u);
                    let e=(whi-wlo)*.5;
                    let eu_s=max(dot(abs(su),e),1e-5);
                    let ev_s=max(dot(abs(sv),e),1e-5);
                    let wj=asfloat(path_blockers[at+6u])*(4.*eu_s*ev_s);
                    let s_j=j+uint(floor(saturate(accum/total_w)*float(rem)));
                    accum+=wj;
                    let e_j=(j+1u==casters) ? source_ids : (j+1u+uint(floor(saturate(accum/total_w)*float(rem))));
                    if(source_id>=s_j && source_id<e_j) {
                        chosen=j;
                        chosen_start=s_j;
                        chosen_count=max(1u,e_j-s_j);
                        break;
                    }
                }
                let local_id=source_id-chosen_start;
                let caster_seed=pixel_hash(base_seed ^ pixel_hash(chosen+1u));
                let safe_caster_passes=min(total_passes,0x40000000u/max(1u,chosen_count));
                let caster_qmc_total=max(1u,safe_caster_passes*chosen_count);
                let caster_qmc_index=(pass_idx*chosen_count+local_id)&0x3fffffffu;
                let caster_em=path_camera_sample(path_sampler(uint2(0u),caster_qmc_index,caster_qmc_total,caster_seed));
                direction=-emitter_direction(lamp,float3(0.),caster_em.zw,unused_distance);
                let u_axis=basis_direction(direction,float3(1.,0.,0.));
                let v_axis=basis_direction(direction,float3(0.,1.,0.));
                let cat=ctable+1u+REG_PHOTON_CASTER_STRIDE*chosen;
                let cwlo=photon_read3(cat);
                let cwhi=photon_read3(cat+3u);
                let cc=(cwlo+cwhi)*.5;
                let ce=(cwhi-cwlo)*.5;
                let chosen_c=float2(dot(cc,u_axis),dot(cc,v_axis));
                let chosen_e=float2(max(dot(abs(u_axis),ce),1e-5),max(dot(abs(v_axis),ce),1e-5));
                let puv=chosen_c+(caster_em.xy*2.-1.)*chosen_e;
                float pdf_sum=0.;
                float accum2=0.;
                for(uint j=0u;j<casters;++j) {
                    let at=ctable+1u+REG_PHOTON_CASTER_STRIDE*j;
                    let wlo=photon_read3(at);
                    let whi=photon_read3(at+3u);
                    let e=(whi-wlo)*.5;
                    let eu_s=max(dot(abs(su),e),1e-5);
                    let ev_s=max(dot(abs(sv),e),1e-5);
                    let wj=asfloat(path_blockers[at+6u])*(4.*eu_s*ev_s);
                    let s_j=j+uint(floor(saturate(accum2/total_w)*float(rem)));
                    accum2+=wj;
                    let e_j=(j+1u==casters) ? source_ids : (j+1u+uint(floor(saturate(accum2/total_w)*float(rem))));
                    let c=(wlo+whi)*.5;
                    let cu=dot(c,u_axis);
                    let cv=dot(c,v_axis);
                    let eu=max(dot(abs(u_axis),e),1e-5);
                    let ev=max(dot(abs(v_axis),e),1e-5);
                    if(j==chosen || (abs(puv.x-cu)<=eu && abs(puv.y-cv)<=ev)) {
                        let pj=float(max(1u,e_j-s_j))/float(source_ids);
                        pdf_sum+=pj/(4.*eu*ev);
                    }
                }
                origin=puv.x*u_axis+puv.y*v_axis+dot(aperture.xyz,direction)*direction
                    -photon_launch_distance()*direction;
                area_scale=1./max(pdf_sum,1e-30);
                source_flags|=photon_has_caster_bit|((chosen&31u)<<photon_caster_shift);
            } else {
                origin=aperture.xyz+basis_direction(direction,float3(disk,0.))*aperture.w
                    -photon_launch_distance()*direction;
            }
        } else {
            origin=aperture.xyz+basis_direction(direction,float3(disk,0.))*aperture.w
                -photon_launch_distance()*direction;
        }
        power=lamp.radiance.rgb*emitter_profile<Unspecialized>(lamp,direction,material_words)*(inverse_probability*area_scale/pow(cos(.5*lamp.params.y),2.));
    } else {
        let g=PathGeometry(path_words,path_hit_buffers);
        if(path_emitter_weights[1]<=0.) return false;
        let u=path_triangle(sampler);
        let tri=emitter_mesh_sample<PathGeometry>(g,mesh_emitters(),u,path_point_primitive_bits(sampler),path_emitter_weights);
        let point=hit_emitter<PathGeometry>(g,tri.instance,tri.primitive,tri.object,(float3x4)object_normal(tri.object),tri.barycentrics);
        let material=material_record(tri.object);
        let flags=material_records[material].tag.z;
        if((flags&REG_FLAG_CONSTANT_PROGRAM_EMISSION)==0u || tri.probability<=0.
            || !photon_compact_mesh_emitter(tri.object,aperture)) return false;
        bool two=(flags&REG_FLAG_DOUBLE_SIDED)!=0u;
        let normal=two && path_random(rng)<.5 ? -point.face : point.face;
        direction=basis_direction(normal,float3(disk,sqrt(max(0.,1.-dot(disk,disk)))));
        origin=origin_offset(tri.object,point.point,normal,direction);
        source_flags=photon_finite_source_bit;
        power=constant_radiance(material)*material_constant_alpha(material)*(REG_PI*point.area*inverse_probability*(two?2.:1.)/tri.probability);
    }
    return any(power>0.);
}
