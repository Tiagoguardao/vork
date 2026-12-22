import emitter_rectangle;
import frame;
import material;
import variant;
import vork_constants;
__exported import light_connection;
__exported import emitter_geometry;

EmitterEvaluation emitter_eval_li<V:IVariant>(LightValues l,float3 world,float3 direction) {
    return emitter_eval_li<V>(l,world,direction,material_words);
}

// A dark crossing of the launch proposal leaves the full flight segment open.
bool emitter_segment_hit<V:IVariant>(LightValues light,float3 origin,float3 direction,inout float distance,out float3 radiance) {
    let source=emitter_eval_li<V>(light,origin,direction);
    radiance=source.radiance;
    if(source.distance>distance || !any(radiance>0.)) return false;
    distance=source.distance;
    return true;
}

struct EmitterProposal {
    SphericalRectangle rectangle;
};

EmitterProposal emitter_proposal(LightValues light,float3 world,bool allow_solid_angle) {
    EmitterProposal proposal={};
#ifndef VORK_NO_AREA_SPREAD
    if(light.emitter_v.w!=0.) return proposal;
#endif
    if(allow_solid_angle && light.position.w==3. && light.emitter_u.w==0. && dot(light.direction.xyz,world-light.position.xyz)>0.) {
        proposal.rectangle=spherical_rectangle(light.position.xyz,light.emitter_u.xyz,light.emitter_v.xyz,world);
    }
    return proposal;
}

float emitter_proposal_pdf(float shape_pdf,EmitterProposal proposal) {
    return shape_pdf>0. && proposal.rectangle.solid_angle>0. ? 1./proposal.rectangle.solid_angle : shape_pdf;
}

#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
EmitterEvaluation emitter_eval_proposal_li<V:IVariant>(LightValues light,float3 world,float3 direction,EmitterProposal proposal) {
    var value=emitter_eval_li<V>(light,world,direction);
    value.pdf=emitter_proposal_pdf(value.pdf,proposal);
    return value;
}

#ifndef VORK_NO_AREA_SPREAD
// One continuous quadrature point, independent of the stochastic proposal
// shape, in emitter coordinates.
float2 spread_center(SpreadFrame f) {
    let half_size=f.extent;
    let beam=f.beam;
    let radius=f.radius;
    let ellipse=f.ellipse;
    // Project the beam axis onto the emitter. For an exterior ellipse point
    // the nearest point is a² b / (a² + lambda), with unit ellipse norm.
    var nearest=clamp(beam,-half_size,half_size);
    if(ellipse) {
        nearest=beam;
        if(length(beam/half_size)>1.) {
            let axes2=half_size*half_size;
            var lo=0.;
            var hi=length(half_size*beam);
            for(uint i=0;i<32;i++) {
                let mid=.5*(lo+hi);
                if(length(half_size*beam/(axes2+mid))>1.) lo=mid;
                else hi=mid;
            }
            nearest=beam*(axes2/(axes2+hi));
        }
    }
    // A fully contained disk uses its axis. As it approaches the rim,
    // bias toward the emitter center, using at most half the spare radius.
    // The minor semiaxis times the unit-ellipse margin bounds clearance below.
    let scaled=abs(beam)/half_size;
    let inside=ellipse ? min(half_size.x,half_size.y)*(1.-length(scaled))
                       : min(half_size.x-abs(beam.x),half_size.y-abs(beam.y));
    let clearance=radius-distance(nearest,beam);
    let inset=.5*max(0.,clearance-max(inside,0.));
    return nearest*(1.-saturate(inset/max(length(nearest),1e-20)));
}

// The central connection of a spread light carries the footprint's
// irradiance weight (spread_footprint_weight), not the beam profile at its one
// point: radiance/pdf times the cosine of the central direction is then the
// irradiance of a plane parallel to the emitter, at every spread and across
// the rim, and it meets the parallel beam's value as the spread closes.
// The spread tent lives only in that weight; emitter_profile is the authored
// photometric profile alone and multiplies it once, at the central direction.
LightConnection spread_center_li<V:IVariant>(LightValues l,float3 world,LightConnection sample,StructuredBuffer<uint> words) {
    let f=spread_frame(l,world);
    let region=spread_region(f);
    let weight=spread_footprint_weight(f,l.emitter_v.w);
    if(region.area<=0. || !(weight>0.)) return sample;
    let offset=spread_center(f)-f.beam;
    let distance=length(float2(f.z,length(offset)));
    sample.direction=spread_offset_vector(f,offset)/distance;
    sample.distance=distance;
    sample.endpoint=world+sample.direction*distance;
    sample.pdf=distance*distance*distance/(region.area*f.z);
    let incident=l.projection.w*weight*(distance/f.z)/(REG_PI*spread_emitter_area(f));
#ifdef VORK_FACE_IMAGES
    let profile=emitter_profile<V>(l,-sample.direction,words);
    let window=emitter_window(l,world,sample.direction,sample.distance);
    if(!V.has_emitter_profiles || asuint(l.radiance.w)==0u)
        sample.radiance=l.radiance.rgb*profile*(incident*sample.pdf)*window;
    else sample.radiance=panel_radiance(l.radiance.rgb,emitter_ray_face<V>(l,world,sample.direction,words),profile,incident*sample.pdf,window);
#else
    sample.radiance=l.radiance.rgb*emitter_profile<V>(l,-sample.direction,words)
        *(incident*sample.pdf)*emitter_window(l,world,sample.direction,sample.distance);
#endif
    return sample;
}

// A parallel beam reaches a receiver only along the axis, from its projection.
LightConnection spread_parallel_li<V:IVariant>(LightValues l,float3 world,LightConnection sample,StructuredBuffer<uint> words) {
    let f=spread_frame(l,world);
    if(f.z<=0. || !spread_covers(f,0.)) return sample;
    sample.direction=-f.forward;
    sample.distance=f.z;
    sample.endpoint=world+sample.direction*f.z;
#ifdef VORK_FACE_IMAGES
    let profile=emitter_profile<V>(l,f.forward,words);
    let window=emitter_window(l,world,sample.direction,sample.distance);
    if(!V.has_emitter_profiles || asuint(l.radiance.w)==0u)
        sample.radiance=l.radiance.rgb*profile/spread_emitter_area(f)*window;
    else sample.radiance=panel_radiance(l.radiance.rgb,emitter_ray_face<V>(l,world,sample.direction,words),profile,1./spread_emitter_area(f),window);
#else
    sample.radiance=l.radiance.rgb*emitter_profile<V>(l,f.forward,words)/spread_emitter_area(f)
        *emitter_window(l,world,sample.direction,sample.distance);
#endif
    return sample;
}
#endif

[noinline]
#ifdef VORK_FACE_IMAGES
LightConnection emitter_sample_non_area<V:IVariant>(LightValues l,float3 world,float2 u,LightConnection sample,StructuredBuffer<uint> words) {
#else
LightConnection emitter_sample_non_area<V:IVariant>(LightValues l,float3 world,float2 u,LightConnection sample) {
#endif
    if(l.position.w==0.) {
        let axis=normalize(-l.direction.xyz);
        let half_sine=sin(l.params.y*.5);
        sample.direction=emitter_cone_direction(axis,2.*half_sine*half_sine,u.x,u.y);
        sample.distance=REG_FP32_MAX;
        let sine=sin(l.params.y);
        let perpendicular=cross(axis,sample.direction);
        if(dot(axis,sample.direction)>0. && dot(perpendicular,perpendicular)<=sine*sine) {
            sample.pdf=1./(4.*REG_PI*half_sine*half_sine);
#ifdef VORK_FACE_IMAGES
            sample.radiance=l.radiance.rgb*emitter_profile<V>(l,-sample.direction,words)/(REG_PI*sine*sine);
#else
            sample.radiance=l.radiance.rgb*emitter_profile<V>(l,-sample.direction,material_words)/(REG_PI*sine*sine);
#endif
        }
        return sample;
    }
    sample.direction=sample_local_emitter(l,world,u,sample.distance,sample.pdf);
    if(sample.pdf<=0.) return sample;
    sample.endpoint=world+sample.direction*sample.distance;
#ifdef VORK_FACE_IMAGES
    sample.radiance=local_emitter_radiance<V>(l,world,sample.direction,sample.distance,words);
#else
    sample.radiance=local_emitter_radiance<V>(l,world,sample.direction,sample.distance,material_words);
#endif
    return sample;
}

// Conditional source measure. Discrete source-selection probability remains in
// the consumer, never folded into these shape PDFs. Delta radiance is the
// integrated connection weight (a unit probability mass, no sr^-1 density).
#ifdef VORK_FACE_IMAGES
LightConnection emitter_sample_li_no_spread<V:IVariant>(LightValues l,LightConnection sample,float3 world,float2 u,EmitterProposal proposal,StructuredBuffer<uint> words) {
#else
LightConnection emitter_sample_li_no_spread<V:IVariant>(LightValues l,LightConnection sample,float3 world,float2 u,EmitterProposal proposal) {
#endif
    if(sample.delta) {
        // Delta lights have neither a surface nor an angular extent.
        sample.direction=normalize(-l.direction.xyz);
        sample.distance=REG_FP32_MAX;
        if(l.position.w>0.) {
            let delta=l.position.xyz-world;
            sample.distance=length(delta);
            sample.direction=sample.distance>0. ? delta/sample.distance : float3(0.);
        }
        if(l.position.w>0.) {sample.endpoint=world+sample.direction*sample.distance;}
#ifdef VORK_FACE_IMAGES
        sample.radiance=l.radiance.rgb*emitter_profile<V>(l,-sample.direction,words);
#else
        sample.radiance=l.radiance.rgb*emitter_profile<V>(l,-sample.direction,material_words);
#endif
        if(l.position.w>0.) {
            let squared=sample.distance*sample.distance;
            let denominator=4.*REG_PI*squared;
            sample.radiance=denominator>0. ? sample.radiance/denominator*emitter_window(l,world,sample.direction,sample.distance) : float3(0.);
        }
        return sample;
    }
#ifdef VORK_FACE_IMAGES
    if(l.position.w<3.) return emitter_sample_non_area<V>(l,world,u,sample,words);
#else
    if(l.position.w<3.) return emitter_sample_non_area<V>(l,world,u,sample);
#endif
    // Area rectangle or ellipse (unspread).
    if(dot(l.direction.xyz,world-l.position.xyz)<=0.) return sample;
    let normal=cross(l.emitter_u.xyz,l.emitter_v.xyz);
    let parallelogram_area=length(normal);
    if(!(parallelogram_area>0.)) return sample;
    let ellipse=l.emitter_u.w>0.;
    let shape_scale=ellipse ? REG_PI*.25 : 1.;
    let area=parallelogram_area*shape_scale;
    if(proposal.rectangle.solid_angle>0.) {
        sample.direction=spherical_rectangle_direction(proposal.rectangle,u,sample.distance);
        sample.endpoint=world+sample.direction*sample.distance;
        sample.pdf=1./proposal.rectangle.solid_angle;
    } else {
        var offset=u-.5;
        if(ellipse) {
            let r=sqrt(u.x)*.5;
            let phi=REG_TAU*u.y;
            offset=r*float2(cos(phi),sin(phi));
        }
#ifdef VORK_FACE_IMAGES
        let from_center=offset.x*l.emitter_u.xyz+offset.y*l.emitter_v.xyz;
        sample.endpoint=l.position.xyz+from_center;
        let delta=(l.position.xyz-world)+from_center;
#else
        sample.endpoint=l.position.xyz+offset.x*l.emitter_u.xyz+offset.y*l.emitter_v.xyz;
        let delta=sample.endpoint-world;
#endif
        let d2=dot(delta,delta);
        sample.distance=sqrt(d2);
        if(!(sample.distance>0.)) return sample;
        sample.direction=delta/sample.distance;
        let denom=abs(dot(normal,sample.direction))*shape_scale;
        if(!(denom>0.)) return sample;
        sample.pdf=d2/denom;
    }
#ifdef VORK_FACE_IMAGES
    let profile=emitter_profile<V>(l,-sample.direction,words);
    let window=emitter_window(l,world,sample.direction,sample.distance);
    if(!V.has_emitter_profiles || asuint(l.radiance.w)==0u)
        sample.radiance=l.radiance.rgb*profile/(REG_PI*area)*window;
    else sample.radiance=panel_radiance(l.radiance.rgb,emitter_ray_face<V>(l,world,sample.direction,words),profile,1./(REG_PI*area),window);
#else
    sample.radiance=l.radiance.rgb*emitter_profile<V>(l,-sample.direction,material_words)/(REG_PI*area)
        *emitter_window(l,world,sample.direction,sample.distance);
#endif
    return sample;
}

#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
LightConnection emitter_sample_li<V:IVariant>(LightValues l,uint identity,float3 world,float2 u,uint sample_index,EmitterProposal proposal,bool center=false) {
    LightConnection sample={};sample.identity=identity;sample.sample_index=sample_index;sample.delta=emitter_delta(l);
#ifndef VORK_NO_AREA_SPREAD
    if(l.position.w==3. && l.emitter_v.w!=0.) {
        if(l.emitter_v.w<0.) return spread_parallel_li<V>(l,world,sample,material_words);
        if(center) return spread_center_li<V>(l,world,sample,material_words);
        let f=spread_frame(l,world);
        let region=spread_region(f);
        if(region.area<=0.) return sample;
        let offset=spread_region_point(region,u);
        let value=spread_eval_offset<V>(l,world,f,region,offset,material_words);
        let distance=length(float2(f.z,length(offset)));
        sample.direction=spread_offset_vector(f,offset)/distance;
        sample.distance=distance;
        sample.endpoint=world+sample.direction*distance;
        sample.pdf=value.pdf;
        sample.radiance=value.radiance;
        return sample;
    }
#endif
    if(center) u=l.position.w==3. && l.emitter_u.w==0. ? float2(.5) : float2(0.);
#ifdef VORK_FACE_IMAGES
    return emitter_sample_li_no_spread<V>(l,sample,world,u,proposal,material_words);
#else
    return emitter_sample_li_no_spread<V>(l,sample,world,u,proposal);
#endif
}

LightConnection emitter_sample_li<V:IVariant>(LightValues l,uint identity,float3 world,float2 u,uint sample_index=0u) {
    EmitterProposal proposal={};
    return emitter_sample_li<V>(l,identity,world,u,sample_index,proposal);
}

// Analytic secondary-response approximation: one central source connection.
// Shape construction still belongs to the physical sampler (including the
// first sphere surface), independently of this consumer's quadrature policy.
LightConnection emitter_center_li<V:IVariant>(LightValues light,uint identity,float3 world,uint sample_index=0u,float3 receiver_normal=float3(0.)) {
    LightConnection sample={};sample.identity=identity;sample.sample_index=sample_index;sample.delta=emitter_delta(light);
    if(emitter_two_sided_interior(light,world) && !sample.delta && any(receiver_normal!=float3(0.))) {
        // Central quadrature for diffuse irradiance under full spherical coverage:
        // integral of the cosine over a hemisphere is pi.
        sample.direction=normalize(receiver_normal);
        sample.distance=emitter_exit_distance(light.position.xyz-world,light.params.y,sample.direction);
        if(sample.distance<=0.) return sample;
        sample.endpoint=world+sample.direction*sample.distance;
        sample.pdf=1./REG_PI;
        sample.radiance=local_emitter_radiance<V>(light,world,sample.direction,sample.distance,material_words);
        return sample;
    }
    EmitterProposal proposal={};
    return emitter_sample_li<V>(light,identity,world,float2(0.),sample_index,proposal,true);
}

// Antithetic pairs (hair) reflect a sampled point through the centre of the
// region it was drawn from: the lamp centre for a full rectangle, the cover's
// centre for a spread footprint, the pole for a solar cap. The reflection maps
// the region onto itself with unit area Jacobian, so the pair keeps the
// proposal density. Both the sampling and the replay of a continuation's
// density use this one function. `jacobian` converts the partner's
// solid-angle density to the sampled point's measure.
bool emitter_pair_partner(LightValues l,float3 world,float3 direction,float distance,out float3 partner,out float jacobian) {
    partner=direction;jacobian=1.;
    if(l.position.w==0.) {
        let pole=normalize(-l.direction.xyz);
        partner=2.*dot(pole,direction)*pole-direction;
        return true;
    }
#ifndef VORK_NO_AREA_SPREAD
    if(l.emitter_v.w>0.) {
        let f=spread_frame(l,world);
        let region=spread_region(f);
        let cosine=-dot(direction,f.forward);
        if(region.area<=0. || cosine<=0. || f.z<=0.) return false;
        let offset=f.z*float2(dot(direction,f.u),dot(direction,f.v))/cosine;
        let opposite=2.*region.offset-offset;
        let along=length(float2(f.z,length(offset)));
        let reach=length(float2(f.z,length(opposite)));
        partner=spread_offset_vector(f,opposite)/reach;
        // dOmega/dA has the common plane height in its numerator.
        jacobian=pow(along/reach,3.);
        return true;
    }
#endif
    let offset=2.*(l.position.xyz-world)-direction*distance;
    let r=length(offset);
    if(r<=0.) return false;
    partner=offset/r;
    jacobian=pow(distance/r,3.);
    return true;
}

// The density a pair consumer (hair) wants its light samples to follow.
interface IPairDensity { float density(float3 direction); }
// Keep `direction` with this probability, else its partner. Swapping the two
// gives one minus it, so either outcome has twice its probability times the
// proposal density at that outcome.
float emitter_pair_probability<D:IPairDensity>(D d,LightValues l,float3 world,float3 direction,float distance,out float3 partner,out float jacobian) {
    if(!emitter_pair_partner(l,world,direction,distance,partner,jacobian)) return .5;
    let a=d.density(direction);
    let b=d.density(partner)*jacobian;
    return a+b>0. ? lerp(.5,a/(a+b),.875) : .5;
}
// Pair a sampled light connection with its partner and choose one.
LightConnection emitter_pair_sample<V:IVariant,D:IPairDensity>(D d,LightValues l,float3 world,LightConnection source,float choice) {
    float3 partner;float jacobian;
    let p=emitter_pair_probability(d,l,world,source.direction,source.distance,partner,jacobian);
    if(choice<p) {source.pdf*=2.*p;return source;}
    let swapped=emitter_eval_li<V>(l,world,partner);
    // The partner's proposal density, also where it carries no radiance.
    source.pdf*=2.*(1.-p)/jacobian;
    source.direction=partner;
    source.distance=swapped.distance;
    source.endpoint=world+partner*swapped.distance;
    source.radiance=swapped.radiance;
    return source;
}
// The paired density of a direction found by another strategy (a continuation).
float emitter_pair_pdf<D:IPairDensity>(D d,LightValues l,float3 world,float3 direction,float distance,float pdf) {
    float3 partner;float jacobian;
    return pdf*2.*emitter_pair_probability(d,l,world,direction,distance,partner,jacobian);
}

// Distant declared emitters have no finite surface in the ray hierarchy.
// Camera escapes see their ordinary shape and radiance, including bent exits.
float3 camera_distant_lights(Frame f,StructuredBuffer<Light> source_lights,float3 direction) {
    var radiance=float3(0.);
    for(uint i=0u;i<uint(frame_light_count(f));i++) {
        let l=specialized_light<Unspecialized>(source_lights[i]);
        if(l.position.w!=0. || (source_lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&REG_RAY_CAMERA)==0u) {continue;}
        radiance+=emitter_eval_li<Unspecialized>(l,float3(0.),direction).radiance;
    }
    return radiance;
}

EmitterEvaluation camera_local_emitter(float3 origin,float3 direction,float minimum,float maximum,out uint source) {
    return camera_local_emitter(frame,lights,material_words,origin,direction,minimum,maximum,source);
}
