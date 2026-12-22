import loop_bound;
#ifdef VORK_PATH_CONTEXT
// Position-dependent analytic source proposal; both direct strategies divide
// by this same complete mixture mass at the scattering vertex.
uint pick_light(float2 u, float3 world, out float probability) {
    let count=path_light_nodes[0].links.w;
    let pick=light_tree_pick(path_light_nodes,count==0u ? 0u : 2u*count-1u,world,u);
    probability=pick.probability;
    return pick.identity;
}

bool path_event_hemisphere(Closure c,uint event,float3 direction,float3 face,float3 smooth) {
    if(event==REG_RAY_TRANSMISSION) {return dot(face,direction)<0. && dot(smooth,direction)<0.;}
    return (event==REG_RAY_DIFFUSE && c.geometry_thin_walled) || dot(smooth,direction)>0.;
}
float3 analytic_mis_response(Closure c, float3 view, float3 direction, float3 geometric, uint contribution, float light_pdf, TransportPreparation prepared, out float3 diffuse, out float3 glossy, out float3 transmission) {
    diffuse=glossy=transmission=float3(0.);
    var value=float3(0.);
    // A constant event mask lets the BSDF omit the other lobes' value and PDF.
    [ForceUnroll] for (var i=0u;i<3u;i++) {
        let event=i==0u ? REG_RAY_DIFFUSE : (i==1u ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION);
        if ((event==REG_RAY_TRANSMISSION && c.transmission_weight==0.) ||
            (contribution&event)==0u || !path_event_hemisphere(c,event,direction,geometric,prepared.smooth_normal)) {continue;}
        float pdf;
        let response=transport_eval_and_pdf_mask(c,view,direction,event,prepared,light_pdf>0.,pdf);
        if (!any(response!=float3(0.))) {continue;}
        let weight=light_pdf>0. ? mis_power(light_pdf,pdf) : 1.;
        let weighted=response*weight;
        value+=weighted;
        if (i==0u) diffuse=weighted;
        else if (i==1u) glossy=weighted;
        else transmission=weighted;
    }
    return value;
}

float3 analytic_mis_response(Closure c, float3 view, float3 direction, float3 geometric, uint contribution, float light_pdf, TransportPreparation prepared) {
    float3 diffuse,glossy,transmission;
    return analytic_mis_response(c,view,direction,geometric,contribution,light_pdf,prepared,diffuse,glossy,transmission);
}

// Both strategies use the same joint event / solid-angle measure. Scaling by
// the largest density avoids overflow for tiny or nearly edge-on emitters.
uint mesh_emitters() {return asuint(path_settings.adaptive.y);}
float mesh_pdf<V:IVariant>(DielectricHit hit, float3 from, float3 point, float3 face,bool unclamped) {
    if(hit.field) {return field_emitter_pdf<PathGeometry>(PathGeometry(path_words,path_hit_buffers),path_fields<V>(),hit.instance,from);}
    return emitter_mesh_surface_pdf<PathGeometry>(
        PathGeometry(path_words,path_hit_buffers),mesh_emitters(),path_emitter_weights,
        hit.instance,hit.primitive,hit.object,hit.world_to_object,from,point,face,unclamped);
}
uint continuation_mask(uint bounce, uint diffuse, uint glossy, uint transmission) {
    if (bounce>=path_settings.bounces.x) {return 0u;}
    var mask=0u;
    if (diffuse<path_settings.bounces.y) {mask|=REG_RAY_DIFFUSE;}
    if (glossy<path_settings.bounces.z && (diffuse==0u || (path_settings.limits.w&1u)!=0u)) {mask|=REG_RAY_SPECULAR;}
    if (transmission<path_settings.bounces.w && (diffuse==0u || (path_settings.limits.w&2u)!=0u)) {mask|=REG_RAY_TRANSMISSION;}
    return mask;
}

#if !defined(VORK_PROPAGATION) || defined(VORK_STAGED_FLIGHT)
struct HairLightSample {uint event;float3 response;};
HairLightSample hair_light_sample(HitSurface receiver,float3 view,float3 direction,float pdf,uint events,inout uint rng) {
    HairLightSample result={};
    if ((events&(REG_RAY_SPECULAR|REG_RAY_TRANSMISSION))==0u) {return result;}
    float fibre_pdf,reflection_pdf;
    let response=strand_direct(receiver.s.hair0,receiver.s.hair1,receiver.s.strand,receiver.s.geometric,view,direction,fibre_pdf,reflection_pdf);
    if (fibre_pdf<=0. || !any(response>float3(0.))) {return result;}
    // Both strategies select the ray event with the same probability given
    // the direction. That factor cancels in MIS and in response / light PDF.
    // Match the continuation's last bounce and per-event visibility limits.
    let event=path_random(rng)*fibre_pdf<reflection_pdf ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION;
    if ((events&event)==0u) {return result;}
    result.event=event;result.response=response*(mis_power(pdf,fibre_pdf)/pdf);
    return result;
}
#endif

struct PathSourceSample {bool found;uint object;float3 point;float3 face;float3 direction;float distance;float pdf;float3 emitted;};
PathSourceSample implicit_source<V:IVariant,P:IProgram>(float3 world,float3 error,float3 geometric,PathSampler sampler) {
    PathSourceSample result={};let count=path_fields<V>().w;
    if(count==0u) {return result;}
    let u=path_triangle(sampler);
    let selected=field_emitter<PathGeometry>(PathGeometry(path_words,path_hit_buffers),path_fields<V>(),min(uint(u.x*float(count)),count-1u));
    if(!catcher_keeps(selected.object) || collapsed_endpoint(objects[selected.object].model)) {return result;}
    float density;let direction=field_emitter_direction<PathGeometry>(PathGeometry(path_words,path_hit_buffers),selected,world,u.yz,density);
    if(density<=0.) {return result;}
    // The receiver can be on this emitter. Leave its position uncertainty
    // before looking for a source, just as for the visibility connection.
    let origin=surface_ray_origin(world,error,geometric,direction);
    var minimum=0.;
    let limit=field_root_limit(PathGeometry(path_words,path_hit_buffers),selected.descriptor);
    for(uint crossing=0u;;crossing++) {
        let root=field_intersection<PathGeometry>(PathGeometry(path_words,path_hit_buffers),selected.descriptor,selected.object,origin,direction,minimum,REG_FP32_MAX);
        if(!root.found) {return result;}
        if(loop_exhausted(crossing,limit,REG_LOOP_SITE_EMITTER_FIELD)) return result;
        let source=field_surface<V,P>(selected.object,root,direction,float2(0.),Lobe(0u,0.));
        if(!source.s.discarded && source.s.closure.geometry_opacity>0.) {
            if(root.t<=0. || !material_covers_side<V>(source.v,source.entering)) {return result;}
            result.found=true;result.object=selected.object;result.point=source.v.world;
            result.face=source.face;result.direction=direction;result.distance=length(source.v.world-world);
            result.pdf=density/float(count);
            result.emitted=path_spectrum(emitter_mesh_first_radiance<V,P>(source),true)*source.s.closure.geometry_opacity;
            return result;
        }
        minimum=root.t+REG_FP32_GAMMA7*max(1.,abs(root.t));
    }
}

bool sampled_mesh_emission<V:IVariant,P:IProgram>(DielectricHit hit,float3 axis,float3 face,out float3 offset_face,out float3 emitted) {
    let r=material_record(hit.object);
#if defined(VORK_PATH_MEDIA) || !defined(VORK_NO_PROCEDURAL_HITS)
    {
#else
    if (!V.installed || (material_records[r].tag.z&(REG_FLAG_CONSTANT_PROGRAM_EMISSION|REG_FLAG_VERTEX_ALPHA|REG_FLAG_GLTF_UNLIT))!=REG_FLAG_CONSTANT_PROGRAM_EMISSION) {
#endif
        float4 answer;
        uint tag=material_records[r].tag.x;
        if(P.mesh_request(tag,hit.instance,hit.primitive,hit.object,float3(hit.barycentrics,0.),axis,float2(0.),(float3x3)hit.world_to_object,true,answer)) {
            offset_face=dot(face,axis)<0. ? face : -face;
            emitted=path_spectrum(answer.xyz,true)*answer.w;
            return material_covers_side<V>(hit.object,dot(face,axis)<0.);
        }
        let source=dielectric_surface<V,P,PathGeometry>(PathGeometry(path_words,path_hit_buffers),hit,axis,float2(0.),Lobe(0u,0.));
        offset_face=source.face;
        if(source.s.discarded) {emitted=float3(0.);return false;}
        emitted=path_spectrum(emitter_mesh_first_radiance<V,P>(source),true)*source.s.closure.geometry_opacity;return true;
    }
    let entering=dot(face,axis)<0.;offset_face=entering ? face : -face;
    if(!material_covers_side<V>(hit.object,entering)) {emitted=float3(0.);return false;}
    emitted=path_spectrum(material_constant_color(r,MATERIAL_EMISSION_COLOR_WORD)*material_value(r,MATERIAL_EMISSION_LUMINANCE_WORD),true)*material_constant_alpha(r);return true;
}

float3 segment_direction(float2 u) {
    let z=1.-2.*u.x;let r=sqrt(max(0.,1.-z*z));let phi=REG_TAU*u.y;
    return float3(r*cos(phi),z,r*sin(phi));
}
// The ordinary light shape is only a proposal in launch coordinates. The
// uniform half preserves support when bending moves the source's apparent image.
float segment_light_pdf<V:IVariant>(LightValues light,float3 world,float3 direction) {
    return .5*(1./(4.*REG_PI)+max(0.,emitter_eval_li<V>(light,world,direction).pdf));
}
float3 segment_light_direction<V:IVariant>(LightValues light,float3 world,float3 proposed,float proposed_pdf,inout uint rng,out float pdf) {
    var direction=proposed;
    if(path_random(rng)<.5) {
        if(proposed_pdf<=0.) {pdf=0.;return float3(0.);}
    } else direction=segment_direction(float2(path_random(rng),path_random(rng)));
    pdf=segment_light_pdf<V>(light,world,direction);
    return direction;
}
bool segment_event_hemisphere(Closure c,uint event,float3 direction,float3 geometric) {
    return (event==REG_RAY_DIFFUSE && c.geometry_thin_walled) ||
        (event==REG_RAY_TRANSMISSION)==(dot(geometric,direction)<0.);
}
#endif
