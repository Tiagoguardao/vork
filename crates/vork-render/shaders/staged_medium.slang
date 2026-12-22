import loop_bound;
#ifdef VORK_PATH_CONTEXT
#ifdef VORK_PATH_MEDIA
import path_medium;
import volume_emission;
import vork_medium_point;
import vork_medium_domain;
export Frame medium_frame() {return frame;}
#endif
#if defined(VORK_PATH_MEDIA) || defined(VORK_PROPAGATION) || defined(VORK_QUEUED_PATH)
// This measures only radiance already evaluated and then discarded. The
// untraced continuation is unknowable without finishing the path; report it
// as unknown, never as zero. Include absolute signed-spectral contributions.
void record_medium_discarded_radiance(float3 value) {
    if(!all(isfinite(value))) {return;}
    let amount=dot(abs(value),REG_LUMINANCE);
    if(amount<=0.) {return;}
    uint expected;
    InterlockedOr(shader_errors[REG_DISCARDED_MEDIUM_RADIANCE_WORD],0u,expected);
    // Only positive additions write this sticky sum. A failed strong CAS
    // observes a strictly larger float bit pattern even when other additions
    // round to the same number. Once saturated the next CAS must succeed.
    let maximum=asuint(REG_FP32_MAX);
    let limit=1u+maximum-min(expected,maximum);
    for(uint attempts=0u;;attempts++) {
        if(loop_exhausted(attempts,limit,REG_LOOP_SITE_MEDIUM_RADIANCE_SUM)) return;
        let sum=min(asfloat(expected)+amount,REG_FP32_MAX);
        uint observed;
        InterlockedCompareExchange(shader_errors[REG_DISCARDED_MEDIUM_RADIANCE_WORD],expected,asuint(sum),observed);
        if(observed==expected) {break;}
        expected=observed;
    }
}
#endif
#ifdef VORK_PATH_MEDIA
#ifdef VORK_MEDIUM_WORK_LIMIT
static uint medium_boundary_steps=0u;
static bool medium_boundary_capped=false;
export bool medium_boundary_step() {
    if(medium_boundary_steps>=VORK_MEDIUM_WORK_LIMIT) {medium_boundary_capped=true;return false;}
    medium_boundary_steps++;return true;
}
#endif
#if !defined(VORK_MEDIUM_CONVEX) && (!defined(VORK_MEDIUM_WORLD_ONLY) || !VORK_MEDIUM_WORLD_ONLY)
float2 path_carrier_ray_bounds(uint object,uint root,float3 origin,float3 direction,float after) {
    let lo=volume_vec3(root);let hi=volume_vec3(root+4u);
    let model=object_model(object);
    let center=lo*.5+hi*.5;
    let extent=hi*.5-lo*.5;
    let relative=mul(float4(center,1.),model).xyz-origin;
    let magnitude=mul(float4(max(abs(lo),abs(hi)),1.),abs(model)).xyz+abs(origin);
    let radius=mul(float4(extent,0.),abs(model)).xyz+16.*REG_FP32_EPSILON*magnitude;
    var near=after;var far=REG_FP32_MAX;
    if(!all(isfinite(relative)) || !all(isfinite(radius))) {return float2(near,far);}
    for(uint axis=0u;axis<3u;axis++) {
        if(direction[axis]==0.) {
            if(abs(relative[axis])>radius[axis]) {return float2(REG_FP32_MAX,0.);}
        } else {
            let a=(relative[axis]-radius[axis])/direction[axis];
            let b=(relative[axis]+radius[axis])/direction[axis];
            near=max(near,min(a,b)*(1.-6.*REG_FP32_EPSILON));
            far=min(far,max(a,b)*(1.+6.*REG_FP32_EPSILON));
        }
    }
    return float2(near,far);
}
// Medium-only triangles already have a BLAS with unique any-hit candidates.
// Count signed crossings without committing a hit: faces beyond the transport
// endpoint still determine occupancy, including for overlapping closed shells.
export bool path_carrier_crossings(uint object,uint root,float3 origin,float3 direction,float after,float limit,out float2 boundary) {
    boundary=float2(limit,0.);
    if((material_records[material_record(object)].tag.z&REG_FLAG_MEDIUM_BOUNDARY)==0u) {return false;}
    // The root box encloses all possible crossings, including when the
    // integration endpoint cuts an occupied interval short.
    let bounds=path_carrier_ray_bounds(object,root,origin,direction,after);
    if(bounds.x>bounds.y || bounds.x>limit) {return true;}
    RayDesc ray;ray.Origin=origin;ray.Direction=direction;ray.TMin=after;ray.TMax=bounds.y;
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> query;
    query.TraceRayInline(path_scene,RAY_FLAG_NONE,REG_RAY_VOLUME,ray);
    let candidate_limit=ray_query_candidate_allowance();
    var progress=ray_query_progress(candidate_limit);
    for(uint trips=0u;query.Proceed();trips++) {
        if(ray_query_exhausted(trips,candidate_limit,REG_LOOP_SITE_MEDIUM_CARRIER,progress)) return true;
        ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
#ifdef VORK_MEDIUM_WORK_LIMIT
        if(!medium_boundary_step()) {return true;}
#endif
        if(query.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE || query.CandidateInstanceID()!=object) {continue;}
        let t=query.CandidateTriangleRayT();
        if(t<=after) {continue;}
        let uv=query.CandidateTriangleBarycentrics();
        // Hardware edge ownership can differ between backends. The software
        // crossing predicate resolves exact edge/vertex hits consistently.
        if(uv.x==0. || uv.y==0. || 1.-uv.x-uv.y==0.) {return false;}
        boundary.x=min(boundary.x,t);
        boundary.y+=query.CandidateTriangleFrontFace() ? 1. : -1.;
    }
    return true;
}
#endif
export uint medium_word(uint index) {return material_words[index];}
import path_medium_scene;
// The interval is a per-path occupancy snapshot. Additive participating media
// stay independent of the exclusive dielectric owner in PathOccupancy.
uint path_medium_bounds() {
#ifdef VORK_WORLD_INTERVAL_ONLY
    return 0u;
#else
    return volume_domain_count();
#endif
}
uint cached_medium_bounds() { return min(path_medium_bounds(),uint(VORK_PATH_MEDIUM_BOUNDS)); }
// Connection tracing can launch several rays per path slot. The dispatch index
// owns one scratch row until this stage finishes reading its current interval.
static uint medium_dispatch_index;
uint medium_mask_address(uint carrier) {
    return path_settings.queue_layout.w+medium_dispatch_index
        +((carrier>>5u)-1u)*path_settings.queue_layout.x;
}
// Each camera slot owns snapshots for the collision, the selected light point
// across legs, and the current leg's reservoir. Live traversal scratch is
// indexed by dispatch invocation and can be reused as soon as a leg returns.
static const uint scatter_membership=0u, light_membership=1u, leg_membership=2u;
uint membership_address(uint slot,uint kind,uint word) {
    let words=(path_medium_bounds()+31u)>>5u;
    return path_settings.queue_layout.w+(words-1u)*path_settings.queue_layout.x
        +(3u*word+kind)*path_settings.propagation.y+slot;
}
void save_membership(uint slot,uint kind,uint first) {
    let words=(path_medium_bounds()+31u)>>5u;
    for(uint word=0u;word<words;word++) {
        let carrier=word<<5u;
        let bits=carrier==0u ? first : path_pixels[medium_mask_address(carrier)];
        path_pixels[membership_address(slot,kind,word)]=bits;
    }
}
static uint medium_path_slot;
// Stage 35 revisits the same scattering coefficients for several proposal
// directions. Its slot owns the overflow samples until both records finish.
static bool cache_phase_samples;
uint phase_sample_address(uint component) {
    let words=(path_medium_bounds()+31u)>>5u;
    return membership_address(medium_path_slot,0u,words)
        +4u*(component-VORK_PATH_MEDIUM_BOUNDS-1u)*path_settings.propagation.y;
}

// LLPC needs constant-index accesses to preserve anisotropy in a small fog
// cache. For a large scene kernel, index the array at the caller: passing the
// interval through a mutating accessor makes NVIDIA's compiler fail at 257.
#if VORK_PATH_MEDIUM_BOUNDS <= 2
#define VORK_MEDIUM_READ(interval,slot) interval.cached(slot)
#define VORK_MEDIUM_WRITE(interval,slot,value) interval.cache(slot,value)
#else
#define VORK_MEDIUM_READ(interval,slot) interval.components[slot]
#define VORK_MEDIUM_WRITE(interval,slot,value) interval.components[slot]=value
#endif
void check_declared_extinction(MediumSample m, uint input_base) {
    if(material_words[frame.medium.x+REG_MEDIUM_CEILING_FLAG]==0u) return;
    let ceiling=asfloat(material_words[input_base-REG_MEDIUM_CEILING_VALUE_BACK]);
    if(ceiling<0.) return;
    let rgb=m.absorption+m.scattering;
    let sigma=max(rgb,path_spectrum(m.absorption)+path_spectrum(m.scattering));
    let observed=max(sigma.x,max(sigma.y,sigma.z));
    if(observed>ceiling) {
        uint previous;
        InterlockedCompareExchange(shader_errors[REG_MEDIUM_VIOLATION_WORD],0u,material_words[input_base-REG_MEDIUM_CEILING_BINDING_BACK],previous);
        if(previous==0u) shader_errors[REG_MEDIUM_VIOLATION_WORD+1u]=asuint(observed);
        path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(observed));
    }
}
#if VORK_PATH_HETEROGENEOUS
void scale_medium_point(inout MediumSample m,uint program,uint base,float height,float log_scale);
#endif
// The world medium's carrier is the environment light: its link tags are the world's.
uint world_medium_groups() {return material_words[frame.medium.x+REG_MEDIUM_WORLD_GROUPS];}
struct PathMediumInterval {
    MediumSample components[VORK_PATH_MEDIUM_BOUNDS+1];
    float end;
    float3 extinction;
    float3 emission;
    float scattering_power;
    uint component_groups[VORK_PATH_MEDIUM_BOUNDS+1];
#if VORK_PATH_HETEROGENEOUS
    uint programs[VORK_PATH_MEDIUM_BOUNDS+1];
    uint input_bases[VORK_PATH_MEDIUM_BOUNDS+1];
    uint component_objects[VORK_PATH_MEDIUM_BOUNDS+1];
    float majorant;
#ifdef VORK_SPATIAL_MAJORANTS
    uint spatial_directory;
    uint spatial_object;
    float other_majorant;
    float source_floor;
    float span_begin;
    float span_end;
    float span_rate;
#endif
    float log_scale;
    bool varying;
    bool varying_support;
    bool exponential;
    bool valid;
#endif
    // The installed descriptor table backs carriers beyond the local cache.
    // Keep one membership bit for each and the sample point for density.
    // Membership is never traced again from here: this accessor is inlined at
    // every reader, and a boundary traversal beside each density call multiplies
    // the stage past what a driver that splits it at every call can compile.
    float3 sample_position;
    float3 finite_extinction;
    uint occupied_mask,last_occupied;
    bool contains_owner;
    MediumInstance streamed_instance(uint slot) {
        let carrier=slot-1u;
        var mask=occupied_mask;
        if(carrier>=32u) mask=path_pixels[medium_mask_address(carrier)];
        return volume_instance_binding(carrier,(mask&(1u<<(carrier&31u)))!=0u);
    }
    // Loops read this once before they start: a buffer read in a loop condition puts the
    // descriptor in a per-lane register that lavapipe before Mesa 26.2 can read through lane 0.
    uint component_count() {
        // One world slot plus the carriers in the packed descriptor table.
        return 1u+max(cached_medium_bounds(),last_occupied);
    }
    MediumSample component(uint slot,out uint groups,bool phase_only=true) {
        if(slot>VORK_PATH_MEDIUM_BOUNDS) {
            let instance=streamed_instance(slot);
            groups=0u;
            if(instance.program==0xffffffffu || !catcher_keeps(instance.object)) return MediumSample();
            groups=objects[instance.object].metadata.x;
            if(phase_only && cache_phase_samples) {
                MediumSample cached=MediumSample();
                let at=phase_sample_address(slot);
                let stride=path_settings.propagation.y;
                cached.scattering=float3(asfloat(path_pixels[at]),asfloat(path_pixels[at+stride]),asfloat(path_pixels[at+2u*stride]));
                cached.anisotropy=asfloat(path_pixels[at+3u*stride]);
                return cached;
            }
            var m=path_medium_coefficients(instance.program,sample_position,instance.context);
            check_declared_extinction(m,instance.context.input_base);
            if(!valid_medium_point(m)) {path_boundary_error(REG_PATH_MEDIUM_INVALID,instance.program);return MediumSample();}
            m.absorption=path_spectrum(m.absorption);m.scattering=path_spectrum(m.scattering);m.emission=path_spectrum(m.emission,true);
#if VORK_PATH_HETEROGENEOUS
            if(log_scale!=0.) scale_medium_point(m,instance.program,instance.context.input_base,sample_position.y,log_scale);
#endif
            return m;
        }
        groups=component_groups[slot];return VORK_MEDIUM_READ(this,slot);
    }
#if VORK_PATH_MEDIUM_BOUNDS <= 2
    MediumSample cached(uint slot) {
        var m=components[0];
        [ForceUnroll] for(uint k=1u;k<=VORK_PATH_MEDIUM_BOUNDS;k++) if(slot==k) m=components[k];
        return m;
    }
    [mutating] void cache(uint slot,MediumSample m) {
        [ForceUnroll] for(uint k=0u;k<=VORK_PATH_MEDIUM_BOUNDS;k++) if(slot==k) components[k]=m;
    }
#endif
    MediumSample component(uint slot) { uint groups;return component(slot,groups); }
    float3 linked_phase(float cosine,uint contribution,uint groups,bool delta=false) {
        var value=float3(0.);
        let count=component_count();
        for(var i=0u;i<count;i++) {
            uint receiver;let m=component(i,receiver);
            if(light_receives(contribution,groups,receiver)) {
                value+=m.scattering*(delta ? (m.anisotropy==cosine ? 1. : 0.) : medium_phase(m.anisotropy,cosine));
            }
        }
        return value;
    }
    float3 phase(float cosine) {
        var value=float3(0.);
        let count=component_count();
        for (var i=0u;i<count;i++) {
            let m=component(i);value+=m.scattering*medium_phase(m.anisotropy,cosine);
        }
        return value;
    }
    float pdf(float cosine) {return scattering_power>0. ? dot(phase(cosine),REG_LUMINANCE)/scattering_power : 0.;}
};
bool valid_medium_point(MediumSample m) {
    return all(isfinite(m.absorption)) && all(isfinite(m.scattering)) && all(isfinite(m.emission)) && isfinite(m.anisotropy) && all(m.absorption>=float3(0.)) && all(m.scattering>=float3(0.)) && all(m.emission>=float3(0.)) && (abs(m.anisotropy)<1. || (m.anisotropy>5. && m.anisotropy<50.));
}
#if VORK_PATH_HETEROGENEOUS
bool height_program(uint id) {
    let base = frame.medium.x;
    return (material_words[base + material_words[base+16u] + id] & 2u) != 0u;
}
float height_input(uint base, uint slot, uint channel, float fallback) {
    let header = frame.medium.x;
    let location = material_words[header + material_words[header + 5u] + slot];
    let supplied = material_words[base] & (1u << (location >> 16));
    return supplied != 0u ? asfloat(material_words[base + (location & 0xffffu) + channel]) : fallback;
}
struct HeightTerm {
    float density;
    float falloff;
    float base_height;
    float3 absorption;
    float3 scattering;
    float log_density(float height) {
        return log(density) - (falloff == 0. ? 0. : falloff*(height-base_height));
    }
    float log_majorant(float height) {
        let sigma=medium_log_extinction(absorption,scattering,log_density(height));
        return max(sigma.x,max(sigma.y,sigma.z));
    }
};
float3 height_color(uint base, uint slot, float fallback) {
    return float3(height_input(base, slot, 0, fallback), height_input(base, slot, 1, fallback),
                  height_input(base, slot, 2, fallback));
}
HeightTerm height_term(uint base, uint term) {
    HeightTerm t={};
    t.density = height_input(base, term * 3u, 0, term == 0u ? .01 : 0.);
    // An absent layer has no optical depth. Skip its remaining table and spectral reads.
    if(t.density==0.) return t;
    t.falloff = height_input(base, term * 3u + 1u, 0, term == 0u ? .1 : 0.);
    t.base_height = height_input(base, term * 3u + 2u, 0, 0.);
    t.scattering = path_spectrum(height_color(base, 6u + 2u*term, 1.));
    t.absorption = path_spectrum(height_color(base, 7u + 2u*term, 0.));
    return t;
}
void scale_medium_point(inout MediumSample m,uint program,uint base,float height,float log_scale) {
    if(!height_program(program)) {
        m.absorption=medium_rescale(m.absorption,log_scale);
        m.scattering=medium_rescale(m.scattering,log_scale);
        return;
    }
    m.absorption=0.;m.scattering=0.;
    for(uint k=0;k<2;++k) {
        let t=height_term(base,k);
        if(t.density==0.) continue;
        let log_density=t.log_density(height);
        m.absorption+=medium_scaled_density(t.absorption,log_density,log_scale);
        m.scattering+=medium_scaled_density(t.scattering,log_density,log_scale);
    }
}
// Walk the same occupied carriers as medium_sum, including streamed instances.
uint height_base(PathMediumInterval interval, uint slot) {
    if (slot > VORK_PATH_MEDIUM_BOUNDS) {
        let instance = interval.streamed_instance(slot);
        if (instance.program == ~0u || !catcher_keeps(instance.object)) return ~0u;
        return height_program(instance.program) ? instance.context.input_base : ~0u;
    }
    let id = interval.programs[slot];
    if (id == ~0u || !height_program(id)) return ~0u;
    return interval.input_bases[slot];
}
float3 height_tau(PathMediumInterval interval, float3 position, float3 direction, float length, bool infinite, bool absorption_only=false, bool tail_only=false, float3 spectral_basis=float3(0.)) {
    var tau = float3(0.);
    let components=interval.component_count();
    for (uint slot=0; slot<components; ++slot) {
        let base = height_base(interval, slot);
        if (base == ~0u) continue;
        for (uint k=0; k<2; ++k) {
            let t = height_term(base, k);
            if (t.density == 0.) continue;
            if (tail_only) {
                if (t.falloff==0. || direction.y<=0.)
                    tau=max(tau,select(max(t.absorption,t.scattering)>float3(0.),float3(1.),float3(0.)));
                continue;
            }
            var absorption = t.absorption;
            var scattering = absorption_only ? float3(0.) : t.scattering;
            if (any(spectral_basis != 0.)) {
                absorption = float3(dot(spectral_basis, absorption));
                scattering = float3(dot(spectral_basis, scattering));
            }
            tau += medium_log_tau(medium_log_extinction(absorption, scattering, t.log_density(position.y)),
                                          -t.falloff*direction.y, length, infinite);
        }
    }
    return tau;
}
#endif
void medium_component(inout PathMediumInterval interval,uint slot,uint id,uint object,MediumSample sample,MediumTransportContext context) {
    var m=sample;
    check_declared_extinction(m,context.input_base);
    if(!valid_medium_point(m)) {
        path_boundary_error(REG_PATH_MEDIUM_INVALID,id);m=MediumSample();
    }
    m.absorption=path_spectrum(m.absorption);m.scattering=path_spectrum(m.scattering);m.emission=path_spectrum(m.emission,true);VORK_MEDIUM_WRITE(interval,slot,m);
#if VORK_PATH_HETEROGENEOUS
    interval.programs[slot]=id;interval.input_bases[slot]=context.input_base;interval.component_objects[slot]=object;
    if (height_program(id)) {
        interval.exponential=true;
        interval.varying=true;
        return;
    }
    let sigma=m.absorption+m.scattering;let constant=path_medium_homogeneous(id);
    let bound=constant ? medium_sample_majorant(m.absorption,m.scattering) : asfloat(material_words[context.input_base-REG_MEDIUM_TRACKING_BOUND_BACK]);
    interval.varying|=!constant;
    if(!isfinite(bound) || bound<0. || !all(isfinite(sigma)) || !all(isfinite(m.emission)) || any(m.absorption<float3(0.)) || any(m.scattering<float3(0.))) {path_boundary_error(REG_PATH_MEDIUM_MAJORANT,medium_range_payload(m.absorption,m.scattering,m.emission,bound>=0. && (!isfinite(bound) || !all(isfinite(sigma)))));interval.valid=false;}
    else if(any(sigma>float3(bound))) {path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(max(sigma.x,max(sigma.y,sigma.z))));interval.valid=false;}
#endif
}
// Both estimators pick the same labelled carrier in an overlap. Other
// carriers and world emission keep their own independent MIS partitions.
uint emission_header(uint carrier) {
    let base=frame.medium.x;
    let offset=medium_word(volume_descriptor(volume_domain_count())+carrier);
    return offset!=0u ? base+offset : 0u;
}
float emission_angular_pdf(float density,float3 local,float3 axis,float distance,float4x4 inverse) {
    return density*distance*distance*emission_chord(local,mul(float4(axis,0.),inverse).xyz,distance)/float(volume_domain_count());
}
static float continuation_emission_pdf=0.;
static float3 continuation_emission_origin=float3(0.);
float segment_emission_weight(uint carrier,float3 world,MediumInstance instance) {
    let header=emission_header(carrier);
    if(header==0u) return 1.;
    let proposal=volume_emission_proposal(header);
    let local=mul(float4(world,1.),instance.context.inverse).xyz;
    let cells=.5*(local+1.)*float3(proposal.grid_cells);
    let cell_volume=emission_cell_volume(proposal.grid_cells,(float3x3)object_model(instance.object));
    let density=proposal.pdf(cells,cell_volume);
    let delta=world-continuation_emission_origin;
    let distance=length(delta);
    if(density<=0. || distance<=0.) return 1.;
    return mis_power(continuation_emission_pdf,emission_angular_pdf(density,local,delta/distance,distance,instance.context.inverse));
}
// The participating solid's own medium at the RGB proposal and at the deferred
// wavelength. A requested owner is evaluated by medium_sum's coefficient
// dispatch, never by a call of its own: RADV compiles one resume shader per
// callable call site, and the stage has no room for another.
struct MediumOwner {
    bool requested;
    uint solid;
    float wavelength;
    float3 rgb_extinction;
    float spectral_extinction;
    // The dielectric's first owned carrier; no program when it is not kept.
    MediumInstance instance() {
        MediumInstance none={};none.program=~0u;
        for (uint i=0u;i<volume_domain_count();++i) {
            if (!volume_matches_owner(volume_descriptor(i),solid)) continue;
            let instance=volume_instance_binding(i,true);
            return catcher_keeps(instance.object) ? instance : none;
        }
        return none;
    }
};
float3 component_emission(uint slot,float3 emission,float3 position,MediumInstance instance) {
    if(slot!=0u && continuation_emission_pdf>0. && any(emission!=float3(0.)))
        emission*=segment_emission_weight(slot-1u,position,instance);
    return emission;
}
// Only collision requests consume emission. Weight each carrier after
// spectral conversion and MIS, while its coefficients are still in registers.
struct CollisionEmission {
    bool enabled;
    float3 throughput;
    float3 attenuation;
    float distance;
    float rate;
};
CollisionEmission collision_emission(float3 throughput,float3 attenuation,float distance,float rate) {
    CollisionEmission result={true,throughput,attenuation,distance,rate};
    return result;
}
bool grouped_medium_emission() {
#if defined(VORK_LIGHT_PATHS) && defined(VORK_STAGED_CAMERA)
    return light_group_count()!=0u;
#else
    return false;
#endif
}
// Convert to the film basis once, then reduce the same signed value
// into both outputs. Arrival sensors defer conversion to the detector.
float3 film_emission(uint object,float3 value) {
#if defined(VORK_LIGHT_PATHS) && defined(VORK_STAGED_CAMERA)
    if(path_has_arrival_sensor()) return value;
    if(vork_path_wavelength>0.) value*=spectral_factors(4u);
    if(grouped_medium_emission()) {
        let group=object==~0u ? light_group_world_medium() : light_group_for_object(object);
        add_light_group_pixel(path_camera_pixel,group,value);
    }
#endif
    return value;
}
void medium_sum(inout PathMediumInterval interval,bool derive_bound=false,float log_scale=0.) {
    MediumOwner none={};
    CollisionEmission unused={};
    medium_sum(interval,derive_bound,log_scale,none,unused);
}
void medium_sum(inout PathMediumInterval interval,bool derive_bound,float log_scale,inout MediumOwner owner) {
    CollisionEmission unused={};
    medium_sum(interval,derive_bound,log_scale,owner,unused);
}
void medium_sum(inout PathMediumInterval interval,bool derive_bound,float log_scale,inout MediumOwner owner,CollisionEmission collision) {
    MediumAggregate sum={};
    interval.finite_extinction=0.;
#if VORK_PATH_HETEROGENEOUS
    if(derive_bound) {
        interval.majorant=0.;
#ifdef VORK_SPATIAL_MAJORANTS
        interval.spatial_directory=0u;
        interval.other_majorant=0.;
        interval.span_end=0.;
#endif
    }
#endif
    MediumInstance owned={};owned.program=~0u;
    if(owner.requested && interval.contains_owner) owned=owner.instance();
    owner.requested=false;
    let components=interval.component_count();
    let wavelength=vork_path_wavelength;
    for(var i=0u;i<components+(owned.program!=~0u ? 2u : 0u);i++) {
        // Cached and streamed carriers use one coefficient dispatch. A streamed
        // sample contributes to the sum without displacing a cached carrier.
        // A requested owner takes two more passes: RGB, then its wavelength.
        let owner_pass=i>=components;
        let streamed=!owner_pass && i>VORK_PATH_MEDIUM_BOUNDS;
        let slot=streamed || owner_pass ? 1u : i;
        MediumInstance instance={};
        if(owner_pass) {
            instance=owned;
            vork_path_wavelength=i==components ? wavelength : owner.wavelength;
        } else if(streamed) {
            instance=interval.streamed_instance(i);
            if(instance.program==~0u || !catcher_keeps(instance.object)) continue;
        } else {
            instance.program=interval.programs[slot];
            if(instance.program==~0u) continue;
            instance.object=interval.component_objects[slot];
            instance.context.input_base=interval.input_bases[slot];
            instance.context.inverse=instance.object==~0u ? float4x4(float4(1.,0.,0.,0.),float4(0.,1.,0.,0.),float4(0.,0.,1.,0.),float4(0.,0.,0.,1.)) : transpose(object_normal(instance.object));
        }
        var m=VORK_MEDIUM_READ(interval,slot);
        let resample=owner_pass || streamed || derive_bound || !path_medium_homogeneous(instance.program) || interval.log_scale!=log_scale;
        if(resample) {
            let point=path_medium_coefficients(instance.program,interval.sample_position,instance.context);
            vork_path_wavelength=wavelength;
            if(owner_pass) {
                if(i==components) owner.rgb_extinction=point.absorption+point.scattering;
                else owner.spectral_extinction=point.absorption.x+point.scattering.x;
                continue;
            }
            PathMediumInterval single={};single.valid=true;
            medium_component(single,slot,instance.program,instance.object,point,instance.context);
            m=VORK_MEDIUM_READ(single,slot);
            interval.valid=interval.valid && single.valid;
            interval.varying=interval.varying || single.varying;
            interval.exponential |= single.exponential;
        }
        let height=height_program(instance.program);
        if(!height && log_scale==0.) interval.finite_extinction+=m.absorption+m.scattering;
        if(derive_bound && !height) {
            let homogeneous=path_medium_homogeneous(instance.program);
            if(!homogeneous) {
                let first=asfloat(material_words[instance.context.input_base-REG_MEDIUM_VACUUM_START_BACK]);
                let last=asfloat(material_words[instance.context.input_base-REG_MEDIUM_VACUUM_END_BACK]);
                interval.varying_support|=!(frame.scene.x>=first && frame.scene.x<=last);
            }
            let bound=homogeneous ? medium_sample_majorant(m.absorption,m.scattering) : asfloat(material_words[instance.context.input_base-REG_MEDIUM_TRACKING_BOUND_BACK]);
            interval.majorant=medium_majorant_add(interval.majorant,bound);
#ifdef VORK_SPATIAL_MAJORANTS
            uint directory=0u;
            if(instance.object!=~0u && !path_medium_homogeneous(instance.program))
                directory=material_words[instance.context.input_base-REG_MEDIUM_SPATIAL_DIRECTORY_BACK];
            if(directory!=0u && interval.spatial_directory==0u) {
                interval.spatial_directory=frame.medium.x+directory;
                interval.spatial_object=instance.object;
            } else interval.other_majorant=medium_majorant_add(interval.other_majorant,bound);
#endif
        }
        if(log_scale!=0. && resample) {
            scale_medium_point(m,instance.program,instance.context.input_base,interval.sample_position.y,log_scale);
        }
        if(!streamed) {VORK_MEDIUM_WRITE(interval,slot,m);}
        if(streamed) {
            if(cache_phase_samples) {
                let at=phase_sample_address(i);
                let stride=path_settings.propagation.y;
                path_pixels[at]=asuint(m.scattering.x);
                path_pixels[at+stride]=asuint(m.scattering.y);
                path_pixels[at+2u*stride]=asuint(m.scattering.z);
                path_pixels[at+3u*stride]=asuint(m.anisotropy);
            }
        }
        // Cached samples stay unweighted. Reduce the MIS-weighted source
        // here when homogeneous integration needs no carrier identities.
        if(collision.enabled || (derive_bound && !grouped_medium_emission()))
            m.emission=component_emission(i,m.emission,interval.sample_position,instance);
        if(collision.enabled && any(m.emission!=float3(0.))) {
            m.emission=medium_rescale(collision.throughput*m.emission,log_scale)/collision.rate
                *collision.attenuation*collision.distance;
            m.emission=film_emission(instance.object,m.emission);
        }
        medium_add(sum,m);
    }
    interval.log_scale=log_scale;
    interval.extinction=sum.extinction;interval.emission=sum.emission;interval.scattering_power=sum.scattering_power;
}
#if VORK_PATH_HETEROGENEOUS
PathMediumInterval medium_at(PathMediumInterval interval,float3 position VORK_WORK_PARAMETER) {
    CollisionEmission unused={};
    return medium_at(interval,position VORK_WORK_ARGUMENT,0.,unused);
}
PathMediumInterval medium_at(PathMediumInterval interval,float3 position VORK_WORK_PARAMETER,float log_scale,CollisionEmission collision) {
#ifdef VORK_MEDIUM_WORK_LIMIT
    if(!medium_work_step(medium_work)) {interval.valid=false;return interval;}
#endif
    interval.sample_position=position;
    MediumOwner none={};
    medium_sum(interval,false,log_scale,none,collision);return interval;
}
float medium_candidate(float cursor,float majorant,inout uint rng VORK_WORK_PARAMETER) {
#ifdef VORK_MEDIUM_WORK_LIMIT
    if(!medium_work_step(medium_work)) {return REG_FP32_MAX;}
#endif
    let step=-log(1.-path_random(rng))/majorant;
    // IEEE progress when a free-flight step is below the accumulated distance's
    // representable spacing; no density threshold or collision-count cutoff.
    return max(cursor+step,asfloat(asuint(cursor)+1u));
}
#endif
#if VORK_PATH_HETEROGENEOUS
float medium_interval_candidate(PathMediumInterval medium,float3 origin,float3 direction,float cursor,float majorant,float end,inout uint rng VORK_WORK_PARAMETER) {
    if(!medium.exponential) {return medium_candidate(cursor,majorant,rng VORK_WORK_ARGUMENT);}
#ifdef VORK_MEDIUM_WORK_LIMIT
    // All component proposals together sample one free-flight event.
    if(!medium_work_step(medium_work)) {return REG_FP32_MAX;}
#endif
    // The first arrival of independent Poisson processes samples their summed rate.
    var step = -1.;
    if (majorant > 0.) step = -log(1.-path_random(rng))/majorant;
    let position = origin+direction*cursor;
    let components=medium.component_count();
    for (uint slot=0; slot<components; ++slot) {
        let base = height_base(medium, slot);
        if (base == ~0u) continue;
        for (uint k=0; k<2; ++k) {
            let t = height_term(base, k);
            if (t.density == 0.) continue;
            let optical = -log(1.-path_random(rng));
            let arrival = medium_log_distance(t.log_majorant(position.y), -t.falloff*direction.y, optical);
            if (arrival>=0. && (step<0. || arrival<step)) step=arrival;
        }
    }
    if(step<0.) return end;
    if(end==REG_FP32_MAX && cursor+step>=REG_FP32_MAX)
        path_boundary_error(REG_PATH_MEDIUM_DISTANCE,0xffffffffu);
    if(step>=end-cursor) {return end;}
    return max(cursor+step,asfloat(asuint(cursor)+1u));
}
#include "spatial_majorant.slang"
MediumRate medium_interval_rate(PathMediumInterval medium,float3 position) {
    if(!medium.exponential) {return MediumRate(medium.majorant,0.);}
    MediumRate rate={};
    if(medium.majorant>0.) rate.add_log(log(medium.majorant));
    let components=medium.component_count();
    for (uint slot=0; slot<components; ++slot) {
        let base = height_base(medium, slot);
        if (base == ~0u) continue;
        for (uint k=0; k<2; ++k) {
            let t = height_term(base, k);
            if (t.density != 0.) rate.add_log(t.log_majorant(position.y));
        }
    }
    // Use ordinary units when their reciprocal and all significant terms fit.
    // At either end of the float range, keep the shared logarithmic unit.
    if(abs(rate.log_scale)<64.) {
        rate.scaled*=exp(rate.log_scale);
        rate.log_scale=0.;
    }
    return rate;
}
float3 medium_finite_extinction(PathMediumInterval medium) {
    return medium.finite_extinction;
}
#endif
PathMediumInterval medium_interval(float3 origin,float3 direction,float after,float limit,bool camera_ray VORK_WORK_PARAMETER
    ,uint saved_membership=~0u,bool defer_samples=false,float log_scale=0.,uint inside_object=~0u,uint candidates=~0u,float bounded_limit=REG_FP32_MAX,bool shadow_ray=false
) {
    MediumOwner none={};
    return medium_interval(origin,direction,after,limit,camera_ray VORK_WORK_ARGUMENT,saved_membership,defer_samples,log_scale,inside_object,candidates,bounded_limit,shadow_ray,none);
}
PathMediumInterval medium_interval(float3 origin,float3 direction,float after,float limit,bool camera_ray VORK_WORK_PARAMETER
    ,uint saved_membership,bool defer_samples,float log_scale,uint inside_object,uint candidates,float bounded_limit,bool shadow_ray,inout MediumOwner owner
) {
    let bounded_end=min(limit,bounded_limit);
    // The world can continue past the camera's bounded-medium interval.
    PathMediumInterval result={};result.end=after<bounded_end ? bounded_end : limit;
#ifdef VORK_MEDIUM_WORK_LIMIT
    // Count the interval actually visited. Boundary traversal has its own
    // per-iteration watchdog; never precharge hypothetical carrier/triangle
    // or coefficient instruction maxima against path continuation.
    if(!medium_work_step(medium_work)) {return result;}
#endif
#if VORK_PATH_HETEROGENEOUS
    result.valid=true;
    for(var i=0u;i<=cached_medium_bounds();i++) {result.programs[i]=0xffffffffu;result.component_objects[i]=0xffffffffu;}
#endif
    result.sample_position=origin+direction*after;
    uint overflow_mask=0u;
    // Each carrier owns multiple packed words, leaving room for the world slot.
    let carriers=path_medium_bounds();
    // The first word lives in the zeroed interval. Skip its absent prefix
    // directly, but still visit overflow words to overwrite scratch masks.
    let first=candidates==0u ? 32u : uint(firstbitlow(candidates));
    for(uint i=min(first,carriers);i<carriers+1u;i++) {
        let world=i==carriers;
        let missed=!world && (candidates&(1u<<(i&31u)))==0u;
        if(missed && i<32u) continue;
        MediumInstance instance;
        // An invisible boundary cannot end a shadow interval. Keep the empty
        // binding so the last carrier in an overflow word still flushes its mask.
        if(!world && (missed || after>=bounded_end ||
            (shadow_ray && (objects[medium_word(volume_descriptor(i))].metadata.y&REG_RAY_SHADOW)==0u))) {
            instance=volume_instance_binding(i,false);
        } else if(saved_membership!=~0u) {
            bool occupied=world;
            if(!world) occupied=(path_pixels[membership_address(medium_path_slot,saved_membership,i>>5u)]&(1u<<(i&31u)))!=0u;
            instance=volume_instance_binding(i,occupied);
        } else instance=volume_instance(i,origin,direction,after,bounded_end,inside_object,camera_ray,result.end);
        if(!world && instance.program!=~0u && volume_matches_owner(volume_descriptor(i),inside_object)) result.contains_owner=true;
        if(!world && i<32u && instance.program!=~0u) result.occupied_mask|=1u<<(i&31u);
        if(!world && i>=VORK_PATH_MEDIUM_BOUNDS) {
            let bit=1u<<(i&31u);
            if(instance.program!=~0u) {
                if(i>=32u) overflow_mask|=bit;
                result.last_occupied=i+1u;
            }
            if(i>=32u && ((i&31u)==31u || i+1u==path_medium_bounds())) {
                path_pixels[medium_mask_address(i)]=overflow_mask;
                overflow_mask=0u;
            }
            continue;
        }
        if(instance.program==0xffffffffu || (instance.object!=0xffffffffu && !catcher_keeps(instance.object))) {continue;}
        let slot=world ? 0u : i+1u;
        // Groups are word addresses of whole sets: each component keeps its own, and
        // linking is applied per component, never to a merged address.
        if(instance.object!=0xffffffffu) result.component_groups[slot]=objects[instance.object].metadata.x;
        else if(world) result.component_groups[slot]=world_medium_groups();
        result.programs[slot]=instance.program;
        result.input_bases[slot]=instance.context.input_base;
        result.component_objects[slot]=instance.object;
    }
    // Every caller is walking a nonempty ray interval. Repeating its
    // endpoint would leave both the camera and shadow loops at this cursor.
    if(!(result.end>after) && after<limit) {
        transport_stalled=true;
        result.end=limit;
    }
    if(defer_samples) return result;
    medium_sum(result,true,log_scale,owner);
#if VORK_PATH_HETEROGENEOUS
    // Finite bounds of overlapping components can sum past the float range:
    // report the sum itself, which the host reads as the scene's numeric range
    // and not as a broken certificate.
    if(!isfinite(result.majorant)) {path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(result.majorant));result.valid=false;}
#endif
    return result;
}
uint medium_interval_limit() {
#if VORK_MEDIUM_WORLD_ONLY
    return 2u;
#else
    return material_words[frame.medium.x+REG_MEDIUM_INTERVAL_LIMIT];
#endif
}
// All path distances are nonnegative finite floats. medium_candidate and
// medium_interval_candidate force progress by at least one representable
// distance, and medium_interval enforces a strictly advancing endpoint.
// abs canonicalizes negative zero before reinterpreting the distance.
uint medium_distance_steps(float begin,float end) {
    return asuint(abs(end))-asuint(abs(begin))+1u;
}
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
float3 interval_transmittance(PathMediumInterval segment,float3 origin,float3 direction,float cursor,float end,float3 attenuation,inout uint rng VORK_WORK_PARAMETER) {
    segment.end=end;
#include "path_interval_transmittance.slang"
    return attenuation;
}
#endif
float3 straight_participating_transmittance(float3 origin,float3 direction,float distance,inout uint rng VORK_WORK_PARAMETER,uint inside_object=~0u,bool shadow_ray=false) {
    var attenuation=float3(1.);var cursor=0.;
    PathMediumInterval segment={};
    bool initial=true;
    float candidate=0.,proposal_rate=0.;
    MediumTrackingWork transmission_work={};
    let straight_transmission_limit=2u*medium_distance_steps(0.,distance);
    for(uint trips=0u;;trips++) {
        if(!(cursor<distance)) break;
        if(loop_exhausted(trips,straight_transmission_limit,REG_LOOP_SITE_STRAIGHT_TRANSMISSION)) {return float3(0.);}
        if(initial) {
            transmission_work={};
            segment=medium_interval(origin,direction,cursor,distance,false VORK_WORK_ARGUMENT,~0u,true,0.,inside_object,~0u,REG_FP32_MAX,shadow_ray);
        } else {
#ifdef VORK_MEDIUM_WORK_LIMIT
            if(!medium_work_step(medium_work)) return float3(0.);
#endif
            segment.sample_position=origin+direction*candidate;
        }
        // Initial and ratio-tracking samples share a coefficient instruction.
        medium_sum(segment,initial);
        if(initial && !isfinite(segment.majorant)) {path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(segment.majorant));segment.valid=false;}
        if(!segment.valid) return float3(0.);
        if(initial && segment.exponential) {
            let tau=height_tau(segment,origin+direction*cursor,direction,segment.end-cursor,segment.end==REG_FP32_MAX);
            attenuation*=exp(-tau);
            if(!any(attenuation>float3(0.))) return float3(0.);
        }
        if(!segment.varying) {
            attenuation*=segment.end==REG_FP32_MAX ? medium_infinite_transmittance(segment.extinction) : exp(-segment.extinction*(segment.end-cursor));
        } else if(segment.majorant>0.) {
            if(!initial) {
                let ratio=medium_finite_extinction(segment)/proposal_rate;
                medium_tracking_observe(transmission_work,ratio);
                attenuation*=float3(1.)-ratio;
            }
            if(!any(attenuation>float3(0.))) return float3(0.);
            candidate=next_medium_proposal(segment,origin,direction,initial ? cursor : candidate,segment.end,false,proposal_rate,rng,transmission_work VORK_WORK_ARGUMENT);
            if(!segment.valid) return float3(0.);
            if(candidate<segment.end) {initial=false;continue;}
        } else if(initial && !segment.exponential) {
            candidate=lerp(cursor,segment.end,path_random(rng));
            initial=false;continue;
        }
        cursor=segment.end;initial=true;
    }
    return attenuation;
}
struct PathPhaseDirection {float3 direction;float3 weight;float pdf;float measure;float cosine;};
// u: x the phase cosine, y the azimuth, z the component pick (path_scatter's convention).
PathPhaseDirection phase_direction(PathMediumInterval medium,float3 incident,float3 u) {
    PathPhaseDirection result={};if(medium.scattering_power<=0.) {return result;}
    var select=u.z*medium.scattering_power;var selected=0u;
    let components=medium.component_count();
    for (var i=0u;i<components;i++) {
        let power=dot(medium.component(i).scattering,REG_LUMINANCE);
        if(power>0.) {selected=i;}if (select<power) {break;}select-=power;
    }
    let phase=medium_phase_sample(medium.component(selected).anisotropy,u.x);result.cosine=phase.cosine;
    if(phase.delta) {
        result.direction=incident*phase.cosine;var mass=0.;var value=float3(0.);
        for (var i=0u;i<components;i++) {
            let m=medium.component(i);if(m.anisotropy==phase.cosine) {mass+=dot(m.scattering,REG_LUMINANCE);value+=m.scattering;}
        }
        result.measure=mass/medium.scattering_power;result.weight=value/result.measure;return result;
    }
    let tangent=normalize(cross(abs(incident.z)<abs(incident.x) ? float3(0.,0.,1.) : float3(1.,0.,0.),incident));
    let bitangent=cross(incident,tangent);let radius=sqrt(max(1.-phase.cosine*phase.cosine,0.));let phi=REG_TAU*u.y;
    result.direction=incident*phase.cosine+radius*(tangent*cos(phi)+bitangent*sin(phi));
    let response=medium.phase(phase.cosine);
    result.pdf=medium.scattering_power>0. ? dot(response,REG_LUMINANCE)/medium.scattering_power : 0.;result.measure=result.pdf;result.weight=response/result.pdf;return result;
}
// Return a real scattering vertex, or finish the complete segment. True null
// boundaries never spend a surface/volume bounce or an alpha crossing budget.
// The payload of a refused medium component. Finite, nonnegative coefficients
// whose extinction adds past the float range are the scene's numeric range:
// report infinity, as an overflowing sum of components does. A coefficient that
// is itself invalid reports zero. The error record keeps the least payload, so
// an overflow must never report zero.
uint medium_range_payload(float3 absorption,float3 scattering,float3 emission,bool overflow) {
    let physical=all(isfinite(absorption)) && all(isfinite(scattering)) && all(isfinite(emission))
        && !any(absorption<float3(0.)) && !any(scattering<float3(0.));
    return physical && overflow ? 0x7f800000u : 0u;
}
// Mix the surviving channel distribution equally with uniform RGB before
// each proposal. Even a transparent survivor leaves at least half the
// uniform collision hazard. The deferred wavelength keeps its RGB prior.
struct MediumChannelFlight {
    float3 prior;
    float event_probability(float3 ratio) {
        let event=dot(prior,ratio);
        return event/(event+dot(prior,float3(1.)-ratio));
    }
    float vertex_density(float3 extinction) {
        return dot(prior/(prior.x+prior.y+prior.z),extinction);
    }
    [mutating] float3 survived(float3 ratio,bool deferred) {
        let remaining=prior*(float3(1.)-ratio);
        let posterior=remaining/(remaining.x+remaining.y+remaining.z);
        let weight=posterior/prior;
        if(!deferred) prior=.5*(posterior+float3(1./3.));
        return weight;
    }
};

// Likelihood of this RGB-sampled free flight at the deferred wavelength.
// Densities and roulette decisions remain those of the sampled proposal.
struct PrefixMediumWeight {
    bool enabled;
    float3 basis;
    float weight;
    MediumOwner owner;

    // The proposal uses RGB rates. For its deferred likelihood, replace the
    // participating solid's contribution with that same program at the sample
    // wavelength. Other RGB medium coefficients are linear in the basis. The
    // leg's first medium sum evaluates the owner at the leg's origin.
    [mutating] void request_owner(PathBoundary optical,float wavelength) {
        owner.requested=enabled && material_has_interior_medium(optical.medium)
            && material_records[optical.medium].tag.x==0u;
        owner.solid=optical.object;
        owner.wavelength=wavelength;
    }
    float extinction(float3 total,float log_scale=0.) {
        let remaining=max(float3(0.),total-medium_rescale(owner.rgb_extinction,log_scale));
        return dot(basis,remaining)+medium_rescale(float3(owner.spectral_extinction),log_scale).x;
    }
    [mutating] void null_collision(float3 total,MediumRate rate,float real) {
        if(enabled) weight*=(1.-min(1.,extinction(total,rate.log_scale)/rate.scaled))/(1.-real);
    }
    [mutating] void ratio_collision(float3 total,float rate) {
        if(enabled) weight*=1.-min(1.,extinction(total)/rate);
    }
    float boundary(PathBoundary optical,float distance) {
        if(optical.attenuation.depth<=0. || distance>=REG_FP32_MAX) return 1.;
        let tint=dot(basis,optical.attenuation.color);
        return transmission_attenuation(float3(tint),optical.attenuation.depth,distance).x;
    }
    [mutating] void segment(PathBoundary optical,float distance) {
        if(enabled) weight*=boundary(optical,distance);
    }
#if VORK_PATH_HETEROGENEOUS
    [mutating] void absorption(PathMediumInterval medium,float3 finite,float3 position,float3 direction,
        PathBoundary optical,float distance,bool infinite) {
        if(!enabled) return;
        let tau=height_tau(medium,position,direction,distance,infinite,true,false,basis).x;
        weight*=exp(-tau-extinction(finite)*distance)*boundary(optical,distance);
    }
    [mutating] void extinction_tau(PathMediumInterval medium,float3 position,float3 direction,
        float distance,bool infinite) {
        if(!enabled) return;
        let tau=height_tau(medium,position,direction,distance,infinite,false,false,basis).x;
        weight*=exp(-tau);
    }
#endif
    [mutating] void free_flight(float3 total,PathFreeFlight flight,bool infinite,PathBoundary optical) {
        if(!enabled) return;
        let escaped=infinite && !flight.event;
        let sigma=extinction(total);
        let tau=flight.event ? (flight.optical>0. ? (sigma/flight.sampled_sigma)*flight.optical : 0.) : sigma*flight.distance;
        let transmission=escaped ? float(sigma==0.) : exp(-tau);
        weight*=flight.pdf>0. ? transmission/flight.pdf*boundary(optical,flight.distance) : 0.;
    }
}
// Opaque installed views do not estimate medium coverage. Remove its live
// state and arithmetic before compilation, including the null-loop exception.
#ifdef VORK_OPAQUE_MEDIA_VIEWS
#define VORK_COVERAGE_PARAMETER
#define VORK_COVERAGE_ARGUMENT
#define VORK_COVERAGE_ATTENUATE(weight)
#else
#define VORK_COVERAGE_PARAMETER , inout float3 transmitted
#define VORK_COVERAGE_ARGUMENT , camera_transmittance
#define VORK_COVERAGE_ATTENUATE(weight) if(camera_ray && frame.flags.z>0.) transmitted*=weight;
#endif
// `transmitted` takes every attenuation the media apply to `throughput` and
// nothing else: what they alone passed along this ray. A camera ray is
// integrated to the end of its media or a real collision whatever radiance it
// carries, so its coverage does not depend on the throughput it arrived with.
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
// The direction from the emitter point to the ray sweeps an arc on a great
// circle. A uniform angle on this arc has density proportional to 1/r^2.
struct EquiangularDistance {
    float projection, height, lower, upper;
    float pdf(float distance) {
        if(upper<=lower) return 0.;
        let along=distance-projection;
        let angle=atan2(along,height);
        if(angle<lower || angle>upper) return 0.;
        let radius=length(float2(height,along));
        return (height/radius)/((upper-lower)*radius);
    }
};
#ifndef VORK_NO_AREA_SPREAD
// Intersect a medium segment with the positive half-space value + t*slope >= 0.
void medium_clip_plane(float value,float slope,inout float lower,inout float upper) {
    if(slope>0.) lower=max(lower,-value/slope);
    else if(slope<0.) upper=min(upper,-value/slope);
    else if(value<0.) upper=lower;
}
// The part [lower, upper] of a segment inside a spread area light's beam: in
// front of the emitter and inside the expanding rectangle that encloses the
// cones from every emitter point (the emitter prism for a parallel beam).
void medium_spread_segment(float3 origin,float3 direction,float limit,LightValues light,out float lower,out float upper) {
    let tangent=max(0.,light.emitter_v.w);
    let forward=normalize(light.direction.xyz);
    let relative=origin-light.position.xyz;
    let z=dot(relative,forward);let dz=dot(direction,forward);
    lower=0.;upper=limit;
    medium_clip_plane(z,dz,lower,upper);
    [unroll] for(uint dim=0u;dim<2u;dim++) {
        let edge=dim==0u ? light.emitter_u.xyz : light.emitter_v.xyz;
        let axis=normalize(edge);
        let extent=.5*length(edge)+z*tangent;
        let x=dot(relative,axis);let dx=dot(direction,axis);
        medium_clip_plane(extent-x,dz*tangent-dx,lower,upper);
        medium_clip_plane(extent+x,dz*tangent+dx,lower,upper);
    }
}
#endif
EquiangularDistance medium_point_arc(float3 origin,float3 direction,float limit,float3 point,LightValues light) {
    EquiangularDistance arc={};
    let offset=origin-point;
    arc.projection=-dot(offset,direction);
    let normal=offset+arc.projection*direction;
    arc.height=length(normal);
    if(arc.height<=0. || !isfinite(arc.height)) return arc;
    arc.lower=atan2(-arc.projection,arc.height);
    arc.upper=atan2(limit-arc.projection,arc.height);
#ifndef VORK_NO_AREA_SPREAD
    if(light.position.w==3. && light.emitter_v.w!=0.) {
        float lower,upper;
        medium_spread_segment(origin,direction,limit,light,lower,upper);
        arc.lower=atan2(lower-arc.projection,arc.height);
        arc.upper=atan2(upper-arc.projection,arc.height);
    }
#endif
    // The center cone does not bound rays from an explicit finite emitter.
    // Retain the whole segment as proposal support and evaluate the exact cone at the sample.
    if(light.position.w==2. && light.direction.w>=0. && !(light.falloff.y!=0. && light.params.y>0.)) {
        let axis=normalize(light.direction.xyz);
        let a=dot(axis,normal/arc.height);let b=dot(axis,direction);
        let amplitude=length(float2(a,b));
        if(amplitude<=light.direction.w) {arc.upper=arc.lower;return arc;}
        let center=atan2(b,a);let width=acos(light.direction.w/amplitude);
        arc.lower=max(arc.lower,center-width);
        arc.upper=min(arc.upper,center+width);
    }
    return arc;
}
// The integral of inverse square along a segment is the swept angle divided
// by the impact parameter. Broaden internal nodes by their bounding radius.
float segment_importance<V:IVariant>(LightTreeNode node,float3 origin,float3 direction,float limit) {
    if(light_tree_infinite(node)) return node.lower_power.w;
    let center=.5*node.lower_power.xyz+.5*node.upper_infinite.xyz;
    let delta=origin-center;
    let along=-dot(delta,direction);
    let h=max(sqrt(REG_LIGHT_TREE_MIN_DISTANCE_SQUARED),max(length(delta+along*direction),
        length(.5*node.upper_infinite.xyz-.5*node.lower_power.xyz)));
    var angle=atan2(limit-along,h)-atan2(-along,h);
    let leaf=node.links.x==0xffffffffu;
    if(leaf || node.source.x!=0u) {
        var light=light_values<V>(leaf ? node.source.y : node.source.x-1u);
        if(light.position.w==2.) {
            var apex=light.position.xyz;
            if(!leaf) {
                let radius=length(.5*node.upper_infinite.xyz-.5*node.lower_power.xyz);
                light.direction.w=asfloat(node.source.y);
                let sine=sqrt(max(0.,1.-light.direction.w*light.direction.w));
                if(radius>0. && sine==0.) return node.lower_power.w*(angle/h);
                apex=center-(radius>0. ? radius/sine : 0.)*normalize(light.direction.xyz);
            }
            let arc=medium_point_arc(origin,direction,limit,apex,light);
            if(arc.height>0.) angle=max(0.,arc.upper-arc.lower);
        }
#ifndef VORK_NO_AREA_SPREAD
        // A spread light is finite: score only the part of the segment its
        // beam reaches, with the same broadened inverse-square sweep.
        else if(leaf && light.position.w==3. && light.emitter_v.w!=0.) {
            float lower,upper;
            medium_spread_segment(origin,direction,limit,light,lower,upper);
            angle=upper>lower ? atan2(upper-along,h)-atan2(lower-along,h) : 0.;
        }
#endif
    }
    return node.lower_power.w*(angle/h);
}
struct SegmentLightImportance<V:IVariant> : ILightTreeImportance {
    float3 origin;
    float3 direction;
    float limit;
    float branch(LightTreeNode left, LightTreeNode right) {
        let x=segment_importance<V>(left,origin,direction,limit);
        let y=segment_importance<V>(right,origin,direction,limit);
        return light_tree_branch_ratio(x,y,saturate(float(left.links.w)/float(left.links.w+right.links.w)));
    }
}
uint medium_segment_source<V:IVariant>(float3 origin,float3 direction,float limit,inout uint rng,out float probability) {
    let count=path_light_nodes[0].links.w;
    probability=1.;
    if(count==0u) return ~0u;
    if(count==1u) return path_light_nodes[0].source.y;
    let u=path_random(rng);
    let v=path_random(rng);
    SegmentLightImportance<V> importance;
    importance.origin=origin;
    importance.direction=direction;
    importance.limit=limit;
    let pick=light_tree_pick<SegmentLightImportance<V>>(path_light_nodes,2u*count-1u,importance,float2(u,v));
    probability=pick.probability;
    return pick.leaf==~0u ? ~0u : pick.identity;
}
EquiangularDistance medium_light_arc<V:IVariant>(float3 origin,float3 direction,float limit,uint i,PathSampler sampler,bool stratify,inout uint rng) {
    EquiangularDistance arc={};
#ifdef VORK_NO_LOCAL_MEDIUM_GUIDES
    return arc;
#else
    if(i==~0u) return arc;
    let light=light_values<V>(i);
    if(light.position.w<=0. || (lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&REG_RAY_VOLUME)==0u) return arc;
    var point=light.position.xyz;
    if(light.position.w==3.) {
        let u=path_random(rng);let v=path_random(rng);
        let point_sample=stratify ? path_medium_guide_point(sampler) : float2(u,v);
        float distance;let axis=emitter_direction(light,origin,point_sample,distance);
        point=origin+axis*distance;
    }
    return medium_point_arc(origin,direction,limit,point,light);
#endif
}
// For a scattering vertex at distance R from a light, the next ray
// misses by R*sin(theta). Uniform polar angle supplies the matching
// 1/sin(theta) solid-angle density. Retain the original physical phase
// PDF for the complementary emitter/phase MIS weights on other terms.
PathPhaseDirection medium_guided_continuation<V:IVariant>(PathMediumInterval medium,PathPhaseDirection phase,float3 incident,float3 world,inout uint rng) {
    let count=path_light_nodes[0].links.w;if(count==0u) return phase;
    var i=path_light_nodes[0].source.y;
    if(count>1u) {
        let u=path_random(rng);let v=path_random(rng);
        float probability;i=pick_light(float2(u,v),world,probability);
        if(probability<=0.) return phase;
    }
    let l=light_values<V>(i);
    if((l.position.w!=1. && l.position.w!=2.) || l.params.y!=0.
        || (lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&REG_RAY_VOLUME)==0u) return phase;
    let delta=l.position.xyz-world;let distance=length(delta);
    if(distance<=0.) return phase;
    let axis=delta/distance;
    if(path_random(rng)<.5) {
        let theta=REG_PI*path_random(rng);let phi=REG_TAU*path_random(rng);
        let tangent=normalize(cross(abs(axis.z)<abs(axis.x) ? float3(0.,0.,1.) : float3(1.,0.,0.),axis));
        phase.direction=cos(theta)*axis+sin(theta)*(cos(phi)*tangent+sin(phi)*cross(axis,tangent));
        phase.cosine=dot(incident,phase.direction);
        phase.pdf=medium.pdf(phase.cosine);
        phase.measure=phase.pdf;
        phase.weight=phase.pdf>0. ? medium.phase(phase.cosine)/phase.pdf : float3(0.);
    } else if(phase.pdf==0.) {
        phase.weight*=2.;phase.measure*=.5;return phase;
    }
    let sine=length(cross(axis,phase.direction));
    let ratio=REG_TAU*REG_PI*sine*phase.pdf;
    phase.weight*=2.*ratio/(1.+ratio);
    return phase;
}
float medium_distance_density(PathMediumInterval medium,float distance) {
#if VORK_PATH_HETEROGENEOUS
    // A pointwise proxy gives complementary weights without putting a noisy
    // estimate of optical depth in the denominator of an MIS weight.
    if(medium.varying) return medium_channel_mean(medium.extinction);
#endif
    return medium_channel_mean(medium.extinction*exp(-medium.extinction*distance));
}
// One independently selected interval represents the sum of all proposals on
// this segment. The selected spectral weight is multiplied by the visit count.
enum MediumRequest { Initial, Transmission, Guide, GuidePoint, Collision }
struct MediumLightPoint {
    float optical_length;
    float3 world;
    float3 weight;
    float log_scale;
    uint count;
    // Independent per-channel weighted samples of all emission on this segment.
    float3 emission;
    float3 arrival_length;
};
void accumulate_segment_emission(inout MediumLightPoint point,inout uint selection_rng,inout float3 radiance,float3 value,float3 lengths) {
#if defined(VORK_LIGHT_PATHS) && defined(VORK_STAGED_CAMERA)
    if(!path_has_arrival_sensor()) {
        radiance+=value;
        return;
    }
    if(!any(value>0.)) return;
    let sum=point.emission+value;
    let u=path_random(selection_rng);
    point.arrival_length=select(value>u*sum,lengths,point.arrival_length);
    point.emission=sum;
#else
    radiance+=value;
#endif
}
#define VORK_SEGMENT_EMISSION(value, distance) accumulate_segment_emission(light_point,emission_rng,radiance,(value),float3(distance))
bool advance_medium<V:IVariant,P:IProgram>(PathSampler sampler,bool stratify,uint guide_light,out float analytic_weight,float3 origin,float3 direction,float limit,uint candidates,float bounded_limit,PathBoundary optical,bool camera_ray,float optical_length,inout PrefixMediumWeight prefix,inout float3 throughput VORK_COVERAGE_PARAMETER,inout float3 radiance,inout uint rng,out float distance,out PathMediumInterval vertex,out MediumLightPoint light_point,inout bool noisy_medium VORK_WORK_PARAMETER,bool transmittance_only=false) {
#else
bool advance_medium(float3 origin,float3 direction,float limit,uint candidates,float bounded_limit,PathBoundary optical,bool camera_ray,float optical_length,inout PrefixMediumWeight prefix,inout float3 throughput VORK_COVERAGE_PARAMETER,inout float3 radiance,inout uint rng,out float distance,out PathMediumInterval vertex,inout bool noisy_medium VORK_WORK_PARAMETER,bool transmittance_only=false) {
#endif
    var cursor=0.;vertex={};distance=limit;
    light_point={};
    MediumChannelFlight channels={float3(1./3.)};
    uint selection_rng=pixel_hash(rng^0xee2a3c71u);
    uint emission_rng=pixel_hash(rng^0x9a358cafU);
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
    analytic_weight=1.;
    float3 distances=0.;
#endif
    let medium_intervals_limit=medium_interval_limit();
    for(uint trips=0u;;trips++) {
        if(!(cursor<limit)) break;
        if(loop_exhausted(trips,medium_intervals_limit,REG_LOOP_SITE_MEDIUM_INTERVALS)) {throughput=float3(0.);return false;}
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
        bool stratified=false;
#endif
#if defined(VORK_MEDIUM_LOCAL_LIGHTS) && VORK_PATH_HETEROGENEOUS && !defined(VORK_NO_LOCAL_MEDIUM_GUIDES)
        // The guided estimator shares one density call site across requests.
        // Without finite guide points the straight collision loop suffices.
        const bool defer_samples=true;
#else
        const bool defer_samples=false;
#endif
        var medium=medium_interval(origin,direction,cursor,limit,camera_ray VORK_WORK_ARGUMENT,~0u,defer_samples,0.,optical.object,candidates,bounded_limit,false,prefix.owner);
        // A surface-owned carrier follows the selected dielectric for the entire
        // leg, until bounded media end. World-only intervals use the RGB basis.
        if(!medium.contains_owner) {
            prefix.owner.rgb_extinction=0.;
            prefix.owner.spectral_extinction=0.;
        }
#if defined(VORK_MEDIUM_LOCAL_LIGHTS) && VORK_PATH_HETEROGENEOUS && !defined(VORK_NO_LOCAL_MEDIUM_GUIDES)
        let interval_start=cursor;
        let length=medium.end-cursor;
        EquiangularDistance arc={};
        float guide_t=0.,guide_pdf=0.,candidate=cursor,sample=0.,proposal_rate=0.;
        float3 transmission=1.,initial_finite=0.,initial_world_emission=0.;
        bool emission_only=false;
        MediumTrackingWork transmission_work={};
        MediumTrackingWork collision_work={};
        var request=MediumRequest.Initial;
        let medium_requests_limit=2u*medium_distance_steps(cursor,medium.end)+3u;
        for(uint trips=0u;;trips++) {
            if(loop_exhausted(trips,medium_requests_limit,REG_LOOP_SITE_MEDIUM_REQUESTS)) {throughput=float3(0.);return false;}
            // All densities for this leg go through one dispatch. The request
            // identifies which estimator consumes the returned coefficients.
#ifdef VORK_MEDIUM_WORK_LIMIT
            if(request!=MediumRequest.Initial && !medium_work_step(medium_work)) {throughput=float3(0.);return false;}
#endif
            medium.sample_position=origin+direction*candidate;
            MediumRate rate={};
            if((request==MediumRequest.Collision && !emission_only) || request==MediumRequest.GuidePoint)
            {
                var proposal=medium;
                if(request==MediumRequest.Collision) proposal.majorant=proposal_rate;
                rate=medium_interval_rate(proposal,medium.sample_position);
            }
            CollisionEmission collision={};
            if(request==MediumRequest.Collision) {
                if(!emission_only && (!isfinite(rate.scaled) || !isfinite(rate.log_scale) || rate.scaled<=0.)) {
                    path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(rate.scaled));throughput=float3(0.);return false;
                }
                collision=emission_only ? collision_emission(throughput,boundary_attenuation(optical,sample),length,1.)
                    : collision_emission(throughput,float3(1.),1.,rate.scaled);
            }
            medium_sum(medium,request==MediumRequest.Initial,rate.log_scale,prefix.owner,collision);
            if(request==MediumRequest.Initial && !isfinite(medium.majorant)) {
                path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(medium.majorant));medium.valid=false;
            }
            if(!medium.valid) {throughput=float3(0.);return false;}
            if(request==MediumRequest.Initial) {
                initial_finite=medium.finite_extinction;
                initial_world_emission=medium.components[0].emission;
                if(transmittance_only) {
                    if(!medium.varying) break;
                    if(medium.exponential) {
                        let tau=height_tau(medium,origin+direction*cursor,direction,length,medium.end==REG_FP32_MAX,false);
                        throughput*=exp(-tau);
                        prefix.extinction_tau(medium,origin+direction*cursor,direction,length,medium.end==REG_FP32_MAX);
                    }
                    prefix.segment(optical,length);
                    throughput*=boundary_attenuation(optical,length);
                    if(medium.majorant>0. && (any(throughput>float3(0.)) || (prefix.enabled && prefix.weight>0.))) {
                        candidate=next_medium_proposal(medium,origin,direction,cursor,medium.end,false,proposal_rate,rng,transmission_work VORK_WORK_ARGUMENT);
                        if(!medium.valid) {throughput=float3(0.);return false;}
                        if(candidate<medium.end) {request=MediumRequest.Transmission;continue;}
                    }
                    cursor=medium.end;break;
                }
                // A camera sample can escape without evaluating any proposal.
                noisy_medium|=length>0. && (medium.scattering_power>0. || medium.varying_support);
                stratified=stratify && !medium.varying && medium.scattering_power>0.;
                if(stratified) {distances=path_medium_distance(sampler);stratify=false;}
                if(medium.scattering_power>0. || medium.varying) {
                    arc=medium_light_arc<V>(origin+direction*cursor,direction,length,guide_light,sampler,stratified,rng);
                    if(arc.upper>arc.lower) {
                        let u=path_random(rng);
                        guide_t=arc.projection+arc.height*tan(lerp(arc.lower,arc.upper,stratified ? distances.z : u));
                        guide_pdf=arc.pdf(guide_t);
                        if(guide_t>=0. && guide_t<length && guide_pdf>0.) {
                            let guide_length=(cursor+guide_t)-cursor;
                            if(medium.exponential) {
                                transmission=exp(-height_tau(medium,origin+direction*cursor,direction,guide_length,cursor+guide_t==REG_FP32_MAX));
                            }
                            if(!medium.varying) transmission*=cursor+guide_t==REG_FP32_MAX ? medium_infinite_transmittance(medium.extinction) : exp(-medium.extinction*guide_length);
                            if(any(transmission>0.)) {
                                if(medium.varying) {
                                    if(medium.majorant>0.) candidate=next_medium_proposal(medium,origin,direction,cursor,cursor+guide_t,false,proposal_rate,rng,transmission_work VORK_WORK_ARGUMENT);
                                    else if(!medium.exponential) candidate=lerp(cursor,cursor+guide_t,path_random(rng));
                                    if(!medium.valid) {throughput=float3(0.);return false;}
                                    if((medium.majorant>0. && candidate<cursor+guide_t) || (medium.majorant<=0. && !medium.exponential)) {
                                        request=MediumRequest.Transmission;continue;
                                    }
                                }
                                request=MediumRequest.Guide;
                            }
                        }
                    }
                }
            } else if(request==MediumRequest.Transmission) {
                if(transmittance_only) {
                    if(medium.majorant>0.) {
                        let ratio=medium.finite_extinction/proposal_rate;
                        medium_tracking_observe(transmission_work,ratio);
                        throughput*=float3(1.)-ratio;
                        prefix.ratio_collision(medium.finite_extinction,proposal_rate);
                        if(any(throughput>float3(0.)) || (prefix.enabled && prefix.weight>0.)) {
                            candidate=next_medium_proposal(medium,origin,direction,candidate,medium.end,false,proposal_rate,rng,transmission_work VORK_WORK_ARGUMENT);
                            if(!medium.valid) {throughput=float3(0.);return false;}
                            if(candidate<medium.end) continue;
                        }
                    }
                    cursor=medium.end;break;
                }
                if(medium.majorant>0.) {
                    let ratio=medium.finite_extinction/proposal_rate;
                    medium_tracking_observe(transmission_work,ratio);
                    transmission*=float3(1.)-ratio;
                    if(any(transmission>0.)) {
                        candidate=next_medium_proposal(medium,origin,direction,candidate,cursor+guide_t,false,proposal_rate,rng,transmission_work VORK_WORK_ARGUMENT);
                        if(!medium.valid) {throughput=float3(0.);return false;}
                        if(candidate<cursor+guide_t) continue;
                    }
                }
                request=MediumRequest.Guide;
            } else if(request==MediumRequest.Collision) {
                noisy_medium|=any(medium.extinction>0.) || any(medium.emission>0.);
                VORK_SEGMENT_EMISSION(medium.emission,optical_length+candidate*boundary_ior(optical));
                if(emission_only) {
                    prefix.segment(optical,length);
                    throughput*=boundary_attenuation(optical,length);
                    VORK_COVERAGE_ATTENUATE(boundary_attenuation(optical,length))
                    cursor=medium.end;
                    break;
                }
                let ratio=medium_collision_ratio(medium.extinction,rate);
                let real=channels.event_probability(ratio);
                let vertex_density=channels.vertex_density(medium.extinction);
                if(path_random(rng)<real) {
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
                    if(arc.upper>arc.lower) {
                        let guide_rate=medium_rescale(float3(arc.pdf(candidate-interval_start)),rate.log_scale).x;
                        let guide_competitor=medium_channel_mean(medium.extinction);
                        analytic_weight=guide_competitor/(guide_competitor+guide_rate);
                    }
#endif
                    if(prefix.enabled) prefix.weight/=vertex_density;
                    throughput/=vertex_density;distance=candidate;vertex=medium;return true;}
                medium_tracking_observe(collision_work,ratio);
                let null_weight=channels.survived(ratio,prefix.enabled);
                prefix.null_collision(medium.extinction,rate,real);
                throughput*=null_weight;
                VORK_COVERAGE_ATTENUATE(null_weight)

                // A ray that carries no radiance has nothing more to trace, but a
                // camera ray's coverage is still being estimated: finish its media.
#ifndef VORK_OPAQUE_MEDIA_VIEWS
                if(!(camera_ray && frame.flags.z>0.) && !any(throughput>float3(0.)) && !(prefix.enabled && prefix.weight>0.)) {return false;}
#else
                if(!any(throughput>float3(0.)) && !(prefix.enabled && prefix.weight>0.)) {return false;}
#endif

            }
            if(request==MediumRequest.Guide) {
                transmission*=boundary_attenuation(optical,guide_t);
                if(any(transmission!=float3(0.)) && medium.varying) {
                    candidate=cursor+guide_t;request=MediumRequest.GuidePoint;continue;
                }
                request=MediumRequest.GuidePoint;
            }
            if(request==MediumRequest.GuidePoint && any(transmission!=float3(0.)) && medium.scattering_power>0.) {
                noisy_medium=true;
                light_point.count++;
                if(light_point.count==1u || path_random(selection_rng)*float(light_point.count)<1.) {
                    save_membership(medium_path_slot,leg_membership,medium.occupied_mask);
                    light_point.optical_length=optical_length+(cursor+guide_t)*boundary_ior(optical);
                    light_point.world=origin+direction*(cursor+guide_t);
                    light_point.log_scale=medium.log_scale;
                    let guide_rate=medium_rescale(float3(guide_pdf),medium.log_scale).x;
                    light_point.weight=throughput*transmission/(guide_rate+medium_distance_density(medium,guide_t));
                }
            }
            if(request!=MediumRequest.Collision) {
                let analytic_absorption=(material_words[frame.medium.x+4u]&2u)!=0u;
                if(medium.exponential && analytic_absorption) {
                    let tau=height_tau(medium,origin+direction*cursor,direction,length,medium.end==REG_FP32_MAX,true);
                    let transmission=exp(-tau-initial_finite*length)*boundary_attenuation(optical,length);
                    prefix.absorption(medium,initial_finite,origin+direction*cursor,direction,optical,length,medium.end==REG_FP32_MAX);
                    throughput*=transmission;
                    VORK_COVERAGE_ATTENUATE(transmission)

                    cursor=medium.end;break;
                }
                if(medium.varying) {
                    if (medium.exponential && medium.end == REG_FP32_MAX) {
                        let closed = height_tau(medium,origin+direction*cursor,direction,REG_FP32_MAX,true,false,true);
                        if (any(closed==float3(0.) && initial_world_emission > float3(0.))) {
                            path_boundary_error(REG_PATH_MEDIUM_DIVERGENT,0xffffffffu);
                            throughput=float3(0.);return false;
                        }
                    }
                    emission_only=medium.majorant==0. && !medium.exponential;
#ifdef VORK_MEDIUM_EMISSION
                    if(!emission_only && medium.end!=REG_FP32_MAX) {
                        // Source sampling must not vanish with extinction. One expected
                        // proposal per normal-length interval bounds thin-emitter variance;
                        // normal-float limits keep the reciprocal representable.
                        let minimum_normal=1.17549435e-38;
                        let source_rate=max(minimum_normal,1./max(length,minimum_normal));
                        medium.majorant=max(medium.majorant,source_rate);
#ifdef VORK_SPATIAL_MAJORANTS
                        medium.source_floor=source_rate;
#endif
                    }
#endif
                } else break;
            }
            if(emission_only) {
                sample=length*path_random(rng);
                candidate=cursor+sample;
            } else {
                candidate=next_medium_proposal(medium,origin,direction,cursor,medium.end,true,proposal_rate,rng,collision_work VORK_WORK_ARGUMENT);
                if(!medium.valid) {throughput=float3(0.);return false;}
                let stop=min(candidate,medium.end);
                prefix.segment(optical,stop-cursor);
                throughput*=boundary_attenuation(optical,stop-cursor);
                VORK_COVERAGE_ATTENUATE(boundary_attenuation(optical,stop-cursor))
                cursor=stop;
                if(candidate>=medium.end) break;
            }
            request=MediumRequest.Collision;
        }
        if(cursor>=medium.end) continue;
#else
        let length=medium.end-cursor;
        // Include uncertain varying intervals even when this sample escapes.
        bool medium_support=medium.scattering_power>0.;
#if VORK_PATH_HETEROGENEOUS
        medium_support|=medium.varying_support;
#endif
        noisy_medium |= length>0. && medium_support;
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
        EquiangularDistance arc={};
        stratified=stratify && medium.scattering_power>0.;
        if(stratified) {distances=path_medium_distance(sampler);stratify=false;}
        if(!transmittance_only && (medium.scattering_power>0.
#if VORK_PATH_HETEROGENEOUS
            || medium.varying
#endif
        )) {
            arc=medium_light_arc<V>(origin+direction*cursor,direction,length,guide_light,sampler,stratified,rng);
            if(arc.upper>arc.lower) {
                let u=path_random(rng);
                let t=arc.projection+arc.height*tan(lerp(arc.lower,arc.upper,stratified ? distances.z : u));
                let q=arc.pdf(t);
                if(t>=0. && t<length && q>0.) {
                    // A guide can propose a point far beyond an opaque exponential tail.
                    // Test its transmission before evaluating coefficients at that point.
                    let transmission=interval_transmittance(medium,origin,direction,cursor,cursor+t,float3(1.),rng VORK_WORK_ARGUMENT)*boundary_attenuation(optical,t);
                    if(any(transmission!=float3(0.))) {
                        let world=origin+direction*(cursor+t);
                        var point=medium;
#if VORK_PATH_HETEROGENEOUS
                        if(medium.varying) point=medium_at(medium,world VORK_WORK_ARGUMENT);
#endif
                        if(point.scattering_power>0.) {
                            noisy_medium=true;
                            light_point.count++;
                            if(light_point.count==1u || path_random(selection_rng)*float(light_point.count)<1.) {
                                save_membership(medium_path_slot,leg_membership,point.occupied_mask);
                                light_point.optical_length=optical_length+(cursor+t)*boundary_ior(optical);
                                light_point.world=world;
                                light_point.weight=throughput*transmission/(q+medium_distance_density(point,t));
                            }
                        }
                    }
                }
            }
        }
        let interval_start=cursor;
#endif
#if VORK_PATH_HETEROGENEOUS
        if(!medium.valid) {throughput=float3(0.);return false;}
#ifdef VORK_MEDIUM_ABSORPTION_ONLY
        const bool analytic_absorption=true;
#else
        let analytic_absorption=(material_words[frame.medium.x+4u]&2u)!=0u;
#endif
        if(medium.exponential && analytic_absorption) {
            let tau=height_tau(medium,origin+direction*cursor,direction,length,medium.end==REG_FP32_MAX,true);
            let transmission=exp(-tau-medium_finite_extinction(medium)*length)*boundary_attenuation(optical,length);
            prefix.absorption(medium,medium_finite_extinction(medium),origin+direction*cursor,direction,optical,length,medium.end==REG_FP32_MAX);
            throughput*=transmission;
            VORK_COVERAGE_ATTENUATE(transmission)

            cursor=medium.end;continue;
        }
        if(medium.varying) {
            if(transmittance_only) {
                if(medium.exponential) {
                    let tau=height_tau(medium,origin+direction*cursor,direction,length,medium.end==REG_FP32_MAX,false);
                    throughput*=exp(-tau);
                    prefix.extinction_tau(medium,origin+direction*cursor,direction,length,medium.end==REG_FP32_MAX);
                }
                prefix.segment(optical,length);
                throughput*=boundary_attenuation(optical,length);
                if(medium.majorant<=0. || (!any(throughput>float3(0.)) && !(prefix.enabled && prefix.weight>0.))) {
                    cursor=medium.end;continue;
                }
            }
            if (!transmittance_only && medium.exponential && medium.end == REG_FP32_MAX) {
                let closed = height_tau(medium,origin+direction*cursor,direction,REG_FP32_MAX,true,false,true);
                if (any(closed==float3(0.) && medium.component(0u).emission > float3(0.))) {
                    path_boundary_error(REG_PATH_MEDIUM_DIVERGENT,0xffffffffu);
                    throughput=float3(0.);return false;
                }
            }
            let emission_only=!transmittance_only && medium.majorant==0. && !medium.exponential;
#ifdef VORK_MEDIUM_EMISSION
            if(!transmittance_only && !emission_only && medium.end!=REG_FP32_MAX) {
                // Source sampling must not vanish with extinction. One expected
                // proposal per normal-length interval bounds thin-emitter variance;
                // normal-float limits keep the reciprocal representable.
                let minimum_normal=1.17549435e-38;
                let source_rate=max(minimum_normal,1./max(length,minimum_normal));
                medium.majorant=max(medium.majorant,source_rate);
#ifdef VORK_SPATIAL_MAJORANTS
                        medium.source_floor=source_rate;
#endif
            }
#endif
            let medium_collisions_limit=medium_distance_steps(cursor,medium.end);
            MediumTrackingWork collision_work={};
            for(uint trips=0u;;trips++) {
                if(!(cursor<medium.end)) break;
                if(loop_exhausted(trips,medium_collisions_limit,REG_LOOP_SITE_MEDIUM_COLLISIONS)) {throughput=float3(0.);return false;}
                float sample=0.;
                float candidate,proposal_rate=0.;
                if(emission_only) {
                    sample=length*path_random(rng);
                    candidate=cursor+sample;
                } else {
                    candidate=next_medium_proposal(medium,origin,direction,cursor,medium.end,!transmittance_only,proposal_rate,rng,collision_work VORK_WORK_ARGUMENT);
                    if(!medium.valid) {throughput=float3(0.);return false;}
                    let stop=min(candidate,medium.end);
                    if(!transmittance_only) {
                        prefix.segment(optical,stop-cursor);
                        throughput*=boundary_attenuation(optical,stop-cursor);
                        VORK_COVERAGE_ATTENUATE(boundary_attenuation(optical,stop-cursor))
                    }
                    cursor=stop;
                    if(candidate>=medium.end) break;
                }
                let position=origin+direction*candidate;
                MediumRate rate={};
                if(!transmittance_only && !emission_only) {var proposal=medium;proposal.majorant=proposal_rate;rate=medium_interval_rate(proposal,position);}
                CollisionEmission collision={};
                if(!transmittance_only) {
                    if(!emission_only && (!isfinite(rate.scaled) || !isfinite(rate.log_scale) || rate.scaled<=0.)) {
                        path_boundary_error(REG_PATH_MEDIUM_MAJORANT,asuint(rate.scaled));throughput=float3(0.);return false;
                    }
                    collision=emission_only ? collision_emission(throughput,boundary_attenuation(optical,sample),length,1.)
                        : collision_emission(throughput,float3(1.),1.,rate.scaled);
                }
                let point=medium_at(medium,position VORK_WORK_ARGUMENT,rate.log_scale,collision);
                if(!point.valid) {throughput=float3(0.);return false;}
                if(transmittance_only) {
                    let finite_ext=medium_finite_extinction(point);
                    let ratio=finite_ext/proposal_rate;
                    medium_tracking_observe(collision_work,ratio);
                    throughput*=float3(1.)-ratio;
                    prefix.ratio_collision(finite_ext,proposal_rate);
                    if(!any(throughput>float3(0.)) && !(prefix.enabled && prefix.weight>0.)) {cursor=medium.end;break;}
                    continue;
                }
                noisy_medium|=any(point.extinction>0.) || any(point.emission>0.);
                VORK_SEGMENT_EMISSION(point.emission,optical_length+candidate*boundary_ior(optical));
                if(emission_only) {
                    prefix.segment(optical,length);
                    throughput*=boundary_attenuation(optical,length);
                    VORK_COVERAGE_ATTENUATE(boundary_attenuation(optical,length))
                    cursor=medium.end;
                    break;
                }
                let ratio=medium_collision_ratio(point.extinction,rate);
                let real=channels.event_probability(ratio);
                let vertex_density=channels.vertex_density(point.extinction);
                if(path_random(rng)<real) {
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
                    if(arc.upper>arc.lower) {
                        let guide_rate=medium_rescale(float3(arc.pdf(candidate-interval_start)),rate.log_scale).x;
                        let guide_competitor=medium_channel_mean(point.extinction);
                        analytic_weight=guide_competitor/(guide_competitor+guide_rate);
                    }
#endif
                    if(prefix.enabled) prefix.weight/=vertex_density;
                    throughput/=vertex_density;distance=candidate;vertex=point;return true;}
                medium_tracking_observe(collision_work,ratio);
                let null_weight=channels.survived(ratio,prefix.enabled);
                prefix.null_collision(point.extinction,rate,real);
                throughput*=null_weight;
                VORK_COVERAGE_ATTENUATE(null_weight)

                // A ray that carries no radiance has nothing more to trace, but a
                // camera ray's coverage is still being estimated: finish its media.
#ifndef VORK_OPAQUE_MEDIA_VIEWS
                if(!(camera_ray && frame.flags.z>0.) && !any(throughput>float3(0.)) && !(prefix.enabled && prefix.weight>0.)) {return false;}
#else
                if(!any(throughput>float3(0.)) && !(prefix.enabled && prefix.weight>0.)) {return false;}
#endif
            }
            continue;
        }
#endif
#endif
        let infinite=medium.end==REG_FP32_MAX;
        let attenuation=infinite ? medium_infinite_transmittance(medium.extinction) : exp(-medium.extinction*length);
        if(transmittance_only) {
            if(prefix.enabled) {
                let sigma=prefix.extinction(medium.extinction);
                prefix.weight*=(infinite ? float(sigma==0.) : exp(-sigma*length))*prefix.boundary(optical,length);
            }
            throughput*=attenuation*boundary_attenuation(optical,length);
            cursor=medium.end;
            continue;
        }
        var emission_extinction=medium.extinction;
        let optical_color=prepare_for_wavelength(optical.attenuation).color;
        if(optical.attenuation.depth>0.) {emission_extinction+=-log(select(optical_color>float3(0.),optical_color,float3(1.)))/optical.attenuation.depth;}
        var unattenuated_emission=medium.emission;
        if(optical.attenuation.depth>0.) {unattenuated_emission=select(optical_color>float3(0.),unattenuated_emission,float3(0.));}
        if(medium.end==REG_FP32_MAX && any(select(emission_extinction==float3(0.),unattenuated_emission,float3(0.))>float3(0.))) {
            path_boundary_error(REG_PATH_MEDIUM_DIVERGENT,0xffffffffu);throughput=float3(0.);return false;
        }
        // All sources in this interval share the same extinction. Only
        // group output requires separate integrals for the individual sources.
        bool arrival=false;
#ifdef VORK_LIGHT_PATHS
        arrival=path_has_arrival_sensor() && any(medium.emission!=float3(0.));
#endif
        float arrival_u=0.;
        if(arrival) arrival_u=path_random(rng);
        let t=arrival && !infinite ? length*arrival_u : length;
        let emission_transmission=infinite ? float3(0.) : exp(-emission_extinction*t);
        float3 emission=0.;
        if(any(medium.emission!=float3(0.))) {
            let grouped=grouped_medium_emission();
            let count=grouped ? medium.component_count() : 1u;
            for(uint i=0u;i<count;++i) {
                var coefficient=medium.emission;
                uint object=~0u;
                if(grouped) {
                    // Streamed phase samples contain no emission.
                    uint groups;
                    coefficient=medium.component(i,groups,false).emission;
                    if(!any(coefficient!=float3(0.))) continue;
                    MediumInstance instance={};instance.object=~0u;
                    if(i!=0u) instance=medium.streamed_instance(i);
                    coefficient=component_emission(i,coefficient,medium.sample_position,instance);
                    object=instance.object;
                }
                if(optical.attenuation.depth>0.) coefficient=select(optical_color>float3(0.),coefficient,float3(0.));
                let value=infinite ? throughput*medium_equilibrium(coefficient,MediumExtinction(float3(1.),emission_extinction))
                    : arrival ? throughput*coefficient*emission_transmission*length
                    : throughput*medium_integrated_coefficient(coefficient,emission_extinction,length,emission_transmission);
                emission+=film_emission(object,value);
            }
        }
#ifdef VORK_LIGHT_PATHS
        if(arrival && infinite) {
            let lengths=optical_length+(cursor-log(1.-arrival_u)/select(emission!=0.,emission_extinction,float3(1.)))*boundary_ior(optical);
            accumulate_segment_emission(light_point,emission_rng,radiance,emission,lengths);
        } else {
            VORK_SEGMENT_EMISSION(emission,arrival ? optical_length+(cursor+t)*boundary_ior(optical) : REG_FP32_MAX);
        }
#else
        radiance+=emission;
#endif

        if(medium.scattering_power>0.) {
            let ux=path_random(rng);let uy=path_random(rng);
            var u=float2(ux,uy);
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
            // Advance the fallback stream even when the fixed dimensions supply this draw.
            if(stratified) u=distances.xy;
#endif
            let flight=medium_free_flight(medium.extinction,length,u,infinite);
            if(flight.event && !isfinite(flight.distance)) {path_sample_nonfinite=true;throughput=float3(0.);return false;}
            prefix.free_flight(medium.extinction,flight,infinite,optical);
            throughput*=flight.weight*boundary_attenuation(optical,flight.distance);
            VORK_COVERAGE_ATTENUATE(flight.weight*boundary_attenuation(optical,flight.distance))

            if(flight.event) {
#ifdef VORK_MEDIUM_LOCAL_LIGHTS
                if(arc.upper>arc.lower) {
                    let p=flight.pdf;
                    let q=medium_rescale(float3(arc.pdf(flight.distance)),flight.log_scale).x;
                    if(q>0.) analytic_weight=p/(p+q);
                }
#endif
                if(flight.log_scale!=0.) {
#if VORK_PATH_HETEROGENEOUS
                    medium.log_scale=flight.log_scale;
#endif
                    if(path_medium_bounds()==0u) {
                        var m=VORK_MEDIUM_READ(medium,0u);
                        m.scattering=medium_rescale(m.scattering,flight.log_scale);
                        VORK_MEDIUM_WRITE(medium,0u,m);
                        medium.scattering_power=dot(m.scattering,REG_LUMINANCE);
                    }
                }
                distance=cursor+flight.distance;vertex=medium;return true;}
        }else{
            if(prefix.enabled) {
                let sigma=prefix.extinction(medium.extinction);
                prefix.weight*=(infinite ? float(sigma==0.) : exp(-sigma*length))*prefix.boundary(optical,length);
            }
            throughput*=attenuation*boundary_attenuation(optical,length);
            VORK_COVERAGE_ATTENUATE(attenuation*boundary_attenuation(optical,length))
        }
        cursor=medium.end;
    }
    return false;
}
#else
float3 straight_participating_transmittance(float3 origin,float3 direction,float distance,inout uint rng VORK_WORK_PARAMETER,uint inside_object=~0u,bool shadow_ray=false) {return float3(1.);}
#endif

#endif
