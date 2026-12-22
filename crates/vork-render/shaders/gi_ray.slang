#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
// Preparation is retained with the incident accumulator for this exposure.
struct GiQuery {
    float4 accumulation;
    float4 position_world;
    float4 normal_view;
    float4 geometric_active;
    float4 error;
    float4 moments;
};
#ifdef VORK_METAL
[[vk::binding(1,3)]] RWStructuredBuffer<GiQuery> gi_accumulation : register(VORK_GI_QUERY_REGISTER);
#else
[[vk::binding(1,3)]] RWStructuredBuffer<GiQuery> gi_accumulation;
#endif
// Ray diffuse indirect shades off-screen hits through the raster surface
// evaluation (hit.slang) and the shared BSDF evaluator.
import vork_constants;
import openpbr_core;
import frame;
import vork_ray_sampling;
import loop_bound;
import gi_emitter_walk;
import vork_sampling;
import vork_ray_alpha;
import openpbr_inputs;
import bsdf_response;
import closure;
import variant;
import material;
import surface;
import hit;
import dielectric_scene;
import ray_coverage;
import curve_candidate;
import vork_visibility;
import vork_ray_visibility;
import material_layout;
import vork_material_table;
import hit_lighting;
import light_tree;
import emitter;
import gi_proposal;
import environment_proposal;
import gi_guide;
import emitter_mesh;
import emitter_implicit;
import implicit_scene;
import surface_lighting;
import subsurface_transport;
#ifdef VORK_PROBES
import probes;
#endif
#ifdef VORK_HIT_WAVEFRONT
import hit_eval_wavefront;
static uint hit_eval_sorted_pos;
#endif
// rt::gi_entries: the scene globals (frame.slang) occupy bindings 0-9.
[[vk::binding(11,0)]] Texture2D<float4> receivers : register(t4);
[[vk::binding(12,0)]] Texture2D<float4> normals : register(t5);
[[vk::binding(13,0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> output : register(u6);
[[vk::binding(14,0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> incident_output : register(u7);
[[vk::binding(15,0)]] RaytracingAccelerationStructure ray_scene : register(t6);
[[vk::binding(16,0)]] StructuredBuffer<uint> ray_alpha : register(t7);
[[vk::binding(17,0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> cell_receivers : register(u8);
struct GiSources {uint4 topology;uint4 batch;uint4 tile;};
[[vk::binding(18,0)]] ConstantBuffer<GiSources> gi_source_data : register(b8);
#define gi_sources gi_source_data.topology
[[vk::binding(23,0)]] Texture2DArray<uint4> gi_environment_source : register(t11);
[[vk::binding(24,0)]] StructuredBuffer<uint> gi_environment_distribution : register(t11);
[[vk::binding(19,0)]] StructuredBuffer<float> gi_emitter_weights : register(t9);

#ifdef VORK_METAL
[[vk::binding(2,3)]] RWStructuredBuffer<GiGuideRecord> gi_guide : register(VORK_GI_GUIDE_REGISTER);
#else
[[vk::binding(2,3)]] RWStructuredBuffer<GiGuideRecord> gi_guide;
#endif
#ifdef VORK_METAL
[[vk::binding(3,3)]] StructuredBuffer<LightTreeNode> gi_light_nodes : register(VORK_GI_LIGHT_REGISTER);
#else
[[vk::binding(3,3)]] StructuredBuffer<LightTreeNode> gi_light_nodes;
#endif
// Discovery already distinguishes bounded infinite-only source sets. Keep
// their cheap exact beauty lighting too: a discrete source lottery adds
// variance without spatial selection benefit. The static kind is a fast proof;
// conservative variants prove the same property from the current records.
bool gi_small_infinite_set<V:IVariant>(uint count) {
    if(count>REG_GI_PILOT_RAYS) return false;
    if(V.light_types==1u) return true;
    for(uint i=0u;i<analytic_light_count<V>(frame);i++) {if(any(lights[i].radiance.rgb!=float3(0.)) && lights[i].position.w>0.) return false;}
    return true;
}
float2 gi_hit_light<V:IVariant>(float3 world,uint2 pixel,uint index,uint count,bool pilot,bool lit_material) {
    if(!V.has_multiple_analytic_lights) return float2(-1.,1.);
    let lights_count=analytic_tree_sources<V>(gi_light_nodes[0].links.w);
    // Authored Shader-to-RGB can apply nonlinear functions to `lit`.
    // Preserve its complete input lighting; sampling before that function
    // would change authored semantics rather than merely estimator variance.
    if(lights_count<=1u || (!pilot && lit_material)) return float2(-1.,1.);
    if(!pilot && gi_small_infinite_set<V>(lights_count)) return float2(-1.,1.);
    // One spatial-tree connection, divided by its full selection probability
    // in shared hit lighting. Beauty stratifies over its actual ray budget;
    // the four-ray pilot sequence stays independent and unchanged.
    let u=sample_2d(pixel,index,pilot ? REG_GI_PILOT_RAYS : count,REG_SAMPLING_STREAM_MEDIUM_LIGHT);
    let pick=light_tree_pick(gi_light_nodes,2u*lights_count-1u,world,u);
    return float2(float(pick.identity),pick.probability);
}
// Independent pilots learn where reflected illumination is visible. The guide
// changes only the proposal: every beauty sample still traces and shades its hit.
// Respect render-call seed without changing the default-zero sequence.
uint2 gi_pixel_key(uint2 cell) {
    let seed=pixel_hash(asuint(frame.display.x));
    return cell^uint2(seed,pixel_hash(seed));
}
int2 gi_guide_cell(uint2 pixel,uint tap,int2 size) {
    let maximum=((size-1)/2)*2;
    return clamp(int2((pixel/2u)*2u)+(int2(int(tap%3u),int(tap/3u))-1)*4,int2(0),maximum);
}
GiProposal gi_proposal(uint2 pixel,float3 position,float3 normal) {
    GiProposal result={};uint w,h;output.GetDimensions(w,h);let size=int2(w,h);
    for(uint i=0u;i<9u;i++) {
        let q=gi_guide_cell(pixel,i,size);
        let guide=gi_guide[gi_pilot_index(uint2(q),uint2(size))].point();
        let delta=guide.xyz-position;let distance2=dot(delta,delta);
        result.axis[i]=distance2>0. ? delta*rsqrt(distance2) : normal;
        result.weight[i]=guide.w*max(dot(normal,result.axis[i]),0.)/max(distance2,0.01);
        result.total+=result.weight[i];
    }
    if(result.total>0.) {
        var mean=float3(0.);
        for(uint i=0u;i<9u;i++) mean+=result.axis[i]*(result.weight[i]/result.total);
        // A uniform cap of height h has mean cosine 1 - h/2.
        result.cap_height=2.*(1.-saturate(length(mean)));
    }
    return result;
}
// Raster geometry buffers ray hits read in place (rt::hit_record, rt::hits_layout).
#if (defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)) || defined(VORK_PACKED_SECONDARY_HITS)
#define ray_hit_buffers staged_hit_buffers
#elif defined(VORK_METAL)
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> ray_hit_buffers : register(VORK_HIT_REGISTER);
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> ray_hit_buffers[REG_RAY_HIT_BUFFERS];
#endif

typedef RayGeometry GiGeometry;

float gi_light_signal<V:IVariant>(uint identity,uint receiver_links,float3 position,float3 normal,out LightConnection source) {
    source={};
    let contribution_mask=lights[identity].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
    if((contribution_mask&REG_RAY_DIFFUSE)==0u ||
        !light_receives(contribution_mask,lights[identity].shadow_offsets[REG_LIGHT_LINK_WORD],receiver_links)) return 0.;
    source=emitter_center_li<V>(specialized_light<V>(lights[identity]),identity,position,0u,normal);
    let density=source.delta ? 1. : source.pdf;
    let cosine=max(dot(normal,source.direction),0.);
    return density>0. && cosine>0. ? max(dot(source.radiance,REG_LUMINANCE),0.)*cosine*
        frame.radiance.w/(REG_PI*density) : 0.;
}
// Visibility check for direct-light promotion suppression: opaque blockers
// (including single-sided back faces, shadow-linked casters, cutouts, and
// fields) prevent a blocked light from inflating the receiver's baseline.
#if defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))
[noinline]
#endif
bool gi_light_occluded<V:IVariant,C:IProgram>(uint identity,float3 position,float3 geometric,float3 position_error,float3 direction,float distance) {
    if(!V.has_shadow_rays) return false;
    let flags=lights[identity].shadow_offsets[REG_LIGHT_RAY_WORD];
    if((flags&REG_LIGHT_RAY_SHADOWED)==0u) return false;
    // Offset into the receiver's front geometric side so a light behind a thin
    // wall cannot step across the wall before tracing.
    let origin=surface_ray_origin(position,position_error,geometric,geometric);
    let connection=surface_ray_connection(origin,position,direction,distance);
    let ray_dir=connection.xyz;
    let max_t=connection.w;
    if(max_t<=0.) return false;
    let groups=lights[identity].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
    let all_casters=(flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u;
    let proven_opaque=(flags&REG_LIGHT_RAY_OPAQUE)!=0u;
    let g=GiGeometry(ray_alpha,ray_hit_buffers);
#ifndef VORK_NO_IMPLICIT
    if(V.has_implicit_geometry) {
        let fields=ray_fields(ray_alpha);
        for(uint i=0u;i<fields.y;i++) {
            let at=fields.x+i*3u;
            let object=g.word(at+1u);
            if((objects[object].metadata.y&REG_RAY_SHADOW)==0u || collapsed_endpoint(objects[object].model)
                || (!all_casters && !links_intersect(objects[object].metadata.x,groups))) continue;
            let descriptor=g.word(at+2u);
            if(proven_opaque) {
                if(field_intersection<GiGeometry>(g,descriptor,object,origin,ray_dir,0.,max_t).found) return true;
            } else {
                var minimum=0.;
                let limit=field_root_limit(g,descriptor);
                for(uint crossing=0u;;crossing++) {
                    let root=field_intersection<GiGeometry>(g,descriptor,object,origin,ray_dir,minimum,max_t);
                    if(!root.found) break;
                    if(loop_exhausted(crossing,limit,REG_LOOP_SITE_DIFFUSE_FIELD)) return true;
                    if((material_records[objects[object].material_index].tag.z&REG_FLAG_RASTER_OPAQUE_BLOCKER)!=0u) return true;
                    let h=field_surface<Unspecialized,C>(object,root,ray_dir,float2(0.),Lobe(0u,0.));
                    if(!h.s.discarded && h.s.closure.geometry_opacity>=1. && h.s.closure.transmission_weight<=0.) return true;
                    minimum=root.t+REG_FP32_GAMMA7*max(1.,abs(root.t));
                    if(minimum>=max_t) break;
                }
            }
        }
    }
#endif
    if(proven_opaque) {
        return opaque_shadow_hit(ray_scene,origin,ray_dir,max_t,REG_RAY_SHADOW);
    }
    RayDesc ray;
    ray.Origin=origin;
    ray.Direction=ray_dir;
    ray.TMin=0.;
    ray.TMax=max_t;
    SurfaceQuery query;
    query.TraceRayInline(ray_scene,RAY_FLAG_FORCE_NON_OPAQUE,REG_RAY_SHADOW,ray);
    var pending=curve_crossing_state();
    RayIntersection candidate;
    let crossing_limit=ray_query_crossing_allowance();
    var progress=ray_query_progress(crossing_limit);
    for(uint trips=0u;pending.pending>=0. || query.Proceed();trips++) {
        if(ray_query_exhausted(trips,crossing_limit,REG_LOOP_SITE_SURFACE_SHADOW,progress)) return true;
        ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
        float candidate_distance;
        if(!next_surface_crossing(g,query,ray,pending,candidate,candidate_distance)) continue;
        let obj=candidate.instance_custom_data;
        if(!all_casters && !links_intersect(objects[obj].metadata.x,groups)) continue;
        let mat=objects[obj].material_index;
        let mat_flags=material_records[mat].tag.z;
        if((mat_flags&REG_FLAG_RASTER_OPAQUE_BLOCKER)!=0u) return true;
        if(!V.has_surface_coverage && !V.has_transmission) {
            if((mat_flags&REG_FLAG_MEDIUM_BOUNDARY)==0u) return true;
            continue;
        }
#ifdef VORK_NO_CONNECTION_TRANSMISSION
        let may_transmit=false;
#else
        let may_transmit=V.has_transmission && (material_records[mat].tag.x!=0u
            || material_value(mat,MATERIAL_TRANSMISSION_WORD)>0.
            || (material_byte<Unspecialized>(mat,MATERIAL_TRANSMISSION)&15u)!=0u);
#endif
        if(!may_transmit && (mat_flags&REG_FLAG_MEDIUM_BOUNDARY)==0u && candidate.barycentrics.x!=-2.) {
            if(!V.has_surface_coverage) return true;
            if((!C.coverage || (mat_flags&REG_FLAG_FRACTIONAL_COVERAGE)==0u)
                && candidate_coverage<C,GiGeometry,V>(g,ray_alpha,candidate,query.CandidateWorldToObject3x4(),ray_dir,float2(0.))>=1.) {
                return true;
            }
        }
    }
    return false;
}
// Compare within-receiver pilot variance and the brightest measured continuation
// against total visible receiver illumination. Both observations precede beauty,
// so allocation cannot select beauty noise.
#if defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))
[noinline]
#endif
bool gi_needs_samples<V:IVariant,C:IProgram>(uint2 pixel,float3 position,float3 normal,float3 geometric,float3 position_error,uint receiver_key,uint base_rays) {
    uint w,h;output.GetDimensions(w,h);let size=int2(w,h);
    var mean=0.;var variance=0.;var active_cells=0.;var peak=0.;
    for(uint i=0u;i<9u;i++) {
        let q=gi_guide_cell(pixel,i,size);
        let observation=gi_guide[gi_receiver_index(uint2(q),w)];
        gi_accumulate_pilot_cell(observation,mean,variance,active_cells);
        let budget=gi_guide[gi_pilot_index(uint2(q),uint2(w,h))+1u].point();
        peak=max(peak,gi_budget_score(budget,position,normal));
    }
    let scale=max(active_cells,1.);
    mean/=scale;
    variance/=scale;
    // Once indirect variance and peak fall below the indirect mean alone,
    // non-negative direct or world illumination cannot promote the budget.
    if(!gi_pilot_needs_samples(mean,variance,peak,0.,base_rays)) return false;
    var baseline=0.;
    if(ao_receiver_world(receiver_key) && (frame.environment_links.x&REG_RAY_DIFFUSE)!=0u) {
#ifdef VORK_PROBES
        let world_irradiance=world_radiance(normal);
#else
        var world_irradiance=frame.radiance.xyz;
        if(frame.environment.x>0.) {
            world_irradiance+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*
                env_diffuse.SampleLevel(env_sampler,environment_uv(normal,frame.environment_rotation),0.).rgb;
        }
#endif
        baseline=max(dot(world_irradiance*frame.radiance.w,REG_LUMINANCE),0.);
    }
    // If diffuse world illumination alone suppresses promotion, skip direct-light rays.
    if(!gi_pilot_needs_samples(mean,variance,peak,baseline,base_rays)) return false;
    let receiver_links=objects[ao_receiver_object(receiver_key)].metadata.x;
    let count=analytic_tree_sources<V>(gi_light_nodes[0].links.w);
    let sampled=V.has_multiple_analytic_lights && count>REG_GI_PILOT_RAYS;
    var pick_identity=0u;
    var pick_probability=1.;
    if(sampled) {
        let u=sample_2d(gi_pixel_key(pixel)^uint2(0x4a39b70du,0x12fad5c9u),0u,1u,REG_SAMPLING_STREAM_MEDIUM_LIGHT);
        let pick=light_tree_pick(gi_light_nodes,2u*count-1u,position,u);
        if(!(pick.probability>0.)) return true;
        pick_identity=pick.identity;
        pick_probability=pick.probability;
    }
    let light_count=sampled ? 1u : analytic_light_count<V>(frame);
    // Keep one emitter_center_li and one visibility call site across both small
    // and tree-sampled light sets. Pass 0 computes a pure-ALU unoccluded upper
    // bound so receivers that still promote trace zero shadow rays; pass 1
    // checks visibility only when unoccluded direct lights would suppress.
    for(uint pass=0u;pass<2u;pass++) {
        var unoccluded=0.;
        for(uint i=0u;i<light_count;i++) {
            let identity=sampled ? pick_identity : i;
            LightConnection source;
            let signal=gi_light_signal<V>(identity,receiver_links,position,normal,source)/pick_probability;
            if(signal<=0.) continue;
            if(pass==0u) {
                unoccluded+=signal;
            } else if(!gi_light_occluded<V,C>(identity,position,geometric,position_error,source.direction,source.distance)) {
                baseline+=signal;
                if(!gi_pilot_needs_samples(mean,variance,peak,baseline,base_rays)) return false;
            }
        }
        if(pass==0u && gi_pilot_needs_samples(mean,variance,peak,baseline+unoccluded,base_rays)) return true;
    }
    return gi_pilot_needs_samples(mean,variance,peak,baseline,base_rays);
}
#ifdef VORK_PROGRAM_TRACE
import geometric_trace;
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),ray_scene,origin,direction,minimum,maximum,mask,object);
}
#endif

uint2 image_size(Texture2D<float4> t) {uint w,h;t.GetDimensions(w,h);return uint2(w,h);}
uint2 image_size(RWTexture2D<float4> t) {uint w,h;t.GetDimensions(w,h);return uint2(w,h);}


float gi_emitter_pdf(RayIntersection hit,float3x4 inverse,float3 from) {
    return mesh_emitter_hit_pdf<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),gi_sources.x,gi_emitter_weights,hit.instance_index,hit.primitive_index,hit.instance_custom_data,hit.barycentrics,inverse,from);
}
uint4 gi_fields() {return uint4(frame.field_geometry.xy,gi_sources.yz);}
// A physical source connection complements the cosine continuation. Only source
// emission receives MIS; reflected radiance retains the hemisphere estimator.
struct GiEmitterHit {
    DielectricHit hit;
    float3 direction;
    float3 point;
    float3 face;
    float cosine;
    float pdf;
};

bool gi_mesh_emitter_hit<P:IProgram>(float3 from,float3 normal,float3 geometric,uint2 pixel,uint index,uint count,out GiEmitterHit pending) {
    pending={};
    let base=gi_sources.x;if(ray_alpha[base]==0u) {return false;}
    let uv=sample_2d(pixel,index,count,REG_SAMPLING_STREAM_PROBE_EMITTER);
    let extra=sample_2d(pixel,index,count,REG_SAMPLING_STREAM_PROBE_TRIANGLE);
    let primitiveBits=screen_ray_hash(pixel,index,REG_SAMPLING_STREAM_POINT_PRIMITIVE);
    let selected=emitter_mesh_sample<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),base,float3(extra.x,uv),primitiveBits,gi_emitter_weights);
    if((objects[selected.object].metadata.y&REG_RAY_DIFFUSE)==0u) {return false;}
    let inverse=(float3x4)object_normal(selected.object);
    let geometry=hit_emitter<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),selected.instance,selected.primitive,selected.object,inverse,selected.barycentrics);
    let delta=geometry.point-from;let distance=length(delta);if(distance<=0.) {return false;}
    let direction=delta/distance;let cosine=max(dot(normal,direction),0.);
    if(cosine<=0. || dot(geometric,direction)<0.) {return false;}
    let hit=RayIntersection(selected.instance,selected.object,selected.primitive,selected.barycentrics);
    let pdf=gi_emitter_pdf(hit,inverse,from);if(pdf<=0.) {return false;}
    let entering=dot(geometry.face,-direction)>0.;
    if(!diffuse_candidate_accepts<P,GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),ray_alpha,hit,entering,inverse,direction,float2(0.))) {return false;}
    pending.hit.instance=selected.instance;
    pending.hit.primitive=selected.primitive;
    pending.hit.object=selected.object;
    pending.hit.barycentrics=selected.barycentrics;
    pending.hit.world_to_object=inverse;
    pending.direction=direction;
    pending.point=geometry.point;
    pending.face=entering ? geometry.face : -geometry.face;
    pending.cosine=cosine;
    pending.pdf=pdf;
    return true;
}

// The domain cone proposes a direction; only the exact field root emits.
bool gi_field_emitter_hit(float3 from,float3 normal,float3 geometric,uint2 pixel,uint index,uint count,inout GiEmitterWalk walk,out GiEmitterHit pending) {
    pending={};
    let table=gi_fields();if(table.w==0u) return false;
    let uv=sample_2d(pixel,index,count,REG_SAMPLING_STREAM_PROBE_EMITTER);
    let extra=sample_2d(pixel,index,count,REG_SAMPLING_STREAM_PROBE_TRIANGLE);
    let selected=field_emitter<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),table,min(uint(extra.x*float(table.w)),table.w-1u));
    if((objects[selected.object].metadata.y&REG_RAY_DIFFUSE)==0u || collapsed_endpoint(objects[selected.object].model)) return false;
    float density;let direction=field_emitter_direction<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),selected,from,uv,density);
    let cosine=max(dot(normal,direction),0.);let pdf=density/float(table.w);
    if(pdf<=0. || cosine<=0. || dot(geometric,direction)<0.) return false;
    let root=field_intersection<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),selected.descriptor,selected.object,from,direction,walk.minimum,REG_FP32_MAX);
    if(!walk.visit_root(GiGeometry(ray_alpha,ray_hit_buffers),selected.descriptor,root.found)) return false;
    pending.hit.field=true;
    pending.hit.field_hit=root;
    pending.hit.object=selected.object;
    pending.direction=direction;
    pending.cosine=cosine;
    pending.pdf=pdf;
    return true;
}

uint2 gi_environment_size() {return uint2(gi_sources.w&65535u,gi_sources.w>>16u);}
float gi_direction_pdf(GiProposal guide,float3 normal,float3 direction,float environment_weight,uint sampled_cap=~0u) {
    let local_pdf=gi_proposal_pdf(guide,normal,direction,sampled_cap);
    if(environment_weight==0.) return local_pdf;
    let local=normalize(mul(float4(direction,0.),frame.environment_rotation).xyz);
    let environment_pdf=environment_proposal_pdf(gi_environment_distribution,gi_environment_size(),local);
    return lerp(local_pdf,environment_pdf,environment_weight);
}
bool gi_visible_endpoint<P:IProgram>(float3 from,float3 geometric,float3 error,float3 direction,float3 point,uint object,float3 face) {
    let start=ray_origin(from,geometric,direction,error);
    let end=surface_ray_origin(point,surface_position_error(object,point),face,-direction);
    let segment=finite_ray_segment(start,end);
    if(segment.w<=0.) return false;
    RayDesc ray;ray.Origin=start;ray.Direction=segment.xyz;ray.TMin=0.;ray.TMax=segment.w;
    return !diffuse_ray_occluded<P,GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),ray_scene,ray_alpha,ray,REG_RAY_DIFFUSE,float2(0.));
}
float3 gi_connect_emitter<P:IProgram>(GiEmitterHit pending,HitSurface source,float3 from,float3 normal,float3 geometric,float3 error,GiProposal guide,float3 emitted,float environment_weight) {
    let point=pending.hit.field ? source.v.world : pending.point;
    if(!gi_visible_endpoint<P>(from,geometric,error,pending.direction,point,pending.hit.object,source.face)) return float3(0.);
    let cosine_pdf=pending.cosine/REG_PI;
    let balance=mis_power(pending.pdf,gi_direction_pdf(guide,normal,pending.direction,environment_weight));
    return emitted*(cosine_pdf/pending.pdf)*balance*frame.radiance.w;
}

// Shared surface shadows at GI hits: one ray toward each light (hit_lighting).
uint secondary_sample_count() {return uint(frame.temporal.y)*max(frame.sampling.w,1u)*uint(frame.ao.z);}
#include "secondary_hit_lighting.slang"
// Secondary diffuse hits see the World only along directions that escape.
SecondaryHitWorld<P> gi_visible_world<P:IProgram>(uint2 pixel,uint index,uint count) {
    return SecondaryHitWorld<P>(sample_2d(pixel,index,count,REG_SAMPLING_STREAM_MEDIUM_ENVIRONMENT),float2(2.)/float2(image_size(receivers)));
}
// Absolute cell addressing: the mask contains the exact full-support OR.
[[vk::binding(22,0)]] Texture2D<uint> demand_mask : register(t10);
bool gi_consumed(uint2 cell) {return demand_mask.Load(int3(cell,0))!=0u;}
// Scenes with programs compile their own entry with their Programs (SlangForward::compute_program).
void gi_pixel<V:IVariant,P:IProgram,C:IProgram=P,S:IProgram=C>(uint3 gid) {
    if(any(gid.xy>=gi_source_data.tile.zw)) return;
    gid.xy+=gi_source_data.tile.xy;
    if(gid.y>=gi_source_data.batch.z) return;
    let at=gid.y*image_size(output).x+gid.x;
    gid.y+=gi_source_data.batch.y;
    if (any(gid.xy>=image_size(output))) {return;}
    let begin=gi_source_data.batch.x;
    // Dispatch mode: 0 = beauty, 1 = pilots.
    // Compare the uniform mode word directly rather than masking bits:
    // AMD proprietary LLPC 2.0.342 miscompiles `(batch.w & 1u) != 0u` when the
    // boolean stays live across gi_pixel, corrupting batch bounds on V710.
    let pilot=gi_source_data.batch.w==1u;
    // Four discovery rays per 2x2 query tile; beauty and reconstruction stay at
    // their original receiver resolution. Every guide record is initialized.
    if(pilot && ((gid.x|gid.y)&1u)!=0u) {
        GiGuideRecord empty={-1.,0.,0.,0.};
        gi_guide[gi_receiver_index(gid.xy,image_size(output).x)]=empty;
        return;
    }
    var rays=REG_GI_PILOT_RAYS;
    if(pilot) {
        let count=analytic_tree_sources<V>(gi_light_nodes[0].links.w);
        // A small infinite-only source set has no light origins to explore.
        // Keep the independent hemisphere pilots; omit the two unavailable
        // source-origin pilots instead of replacing them with redundant rays.
        if(gi_small_infinite_set<V>(count)) rays=REG_GI_PILOT_RAYS/2u;
    }
    if(!pilot) {
        rays=begin==0u ? uint(frame.ao.z)*max(frame.sampling.w,1u) : uint(gi_accumulation[at].error.w);
    }
    if(begin>=rays) return;
    GiQuery prepared;
    if(begin==0u) {
    let surface=ao_surface(receivers,normals,gid.xy,int(frame.ao.w),frame.view);
    if(!pilot && surface.depth<1.) {cell_receivers[gid.xy]=float4(surface.position,asfloat(surface.key));}
    let active=surface.depth<1. && gi_consumed(gid.xy);
    let ng=active ? screen_geometric_normal(receivers,surface.pixel,surface.position,surface.normal) : surface.normal;
    let position_error=active ? surface_position_error(ao_receiver_object(surface.key),surface.position) : float3(0.);
    if(active && !pilot) {
        let maximum=uint(frame.ao.z);
        let base=max(maximum/REG_GI_ADAPTIVE_RATIO,1u);
        let concentrated=gi_needs_samples<V,C>(gid.xy,surface.position,surface.normal,ng,position_error,surface.key,base*max(frame.sampling.w,1u));
        let budget=concentrated ? maximum : base;
        rays=budget*max(frame.sampling.w,1u);
    }
    prepared.accumulation=float4(0.);
    let receives_world=ao_receiver_world(surface.key);
    var environment_weight=0.;
#ifndef VORK_PROBES
    if(active && !pilot && receives_world && gi_sources.w!=0u && frame.environment.x>0.) {
        // Compare cosine-weighted sky energy on the two sides of the receiver.
        // The local proposal retains at least half the draws for secondary hits.
        let front=env_diffuse.SampleLevel(env_sampler,environment_uv(surface.normal,frame.environment_rotation),0.).rgb;
        let back=env_diffuse.SampleLevel(env_sampler,environment_uv(-surface.normal,frame.environment_rotation),0.).rgb;
        environment_weight=diffuse_environment_probability(front,back,frame.environment_color.rgb);
    }
#endif
    prepared.position_world=float4(surface.position,environment_weight);
    prepared.normal_view=float4(surface.normal,surface.view_depth);
    prepared.geometric_active=float4(ng,active ? 1. : 0.);
    prepared.error=float4(position_error,float(rays));
    prepared.moments=float4(0.);
    if(pilot) {
        GiGuideRecord inactive={-1.,0.,0.,0.};
        GiGuideRecord empty={};
        let size=image_size(output);
        let winner=gi_pilot_index(gid.xy,size);
        gi_guide[gi_receiver_index(gid.xy,size.x)]=inactive;
        gi_guide[winner]=empty;
        gi_guide[winner+1u]=empty;
    }
    // Pilots publish only gi_guide; beauty initializes its own query and guides.
    if(!pilot) gi_accumulation[at]=prepared;
    if(!active) {
        if(pilot) return;
        output[gid.xy]=surface.depth>=1. ? float4(1.,0.,0.,0.) : float4(1.,surface.view_depth,encode_octahedron(surface.normal));
        incident_output[gid.xy]=float4(0.);return;
    }
    } else {prepared=gi_accumulation[at];}
    // Inactive cells skip every later batch before receiver reconstruction or
    // the support-aware demand scan. Their first batch published filter guides.
    if(prepared.geometric_active.w==0.) {return;}
    let position=prepared.position_world.xyz;let n=prepared.normal_view.xyz;
#ifdef VORK_PROBES
    let full_world=false;
#else
    // The prefiltered world has no per-direction visibility. With a retained
    // map, beauty estimates the complete visible diffuse world on escapes.
    let full_world=!pilot && gi_sources.w!=0u && frame.environment.x>0.;
#endif
    let environment_weight=full_world ? prepared.position_world.w : 0.;
    let world_proposal=environment_weight>0.;
    let view_depth=prepared.normal_view.w;
    let ng=prepared.geometric_active.xyz;let position_error=prepared.error.xyz;
    let count=rays*uint(max(frame.temporal.y,1.));let first=uint(frame.temporal.x)*rays;
    // Replacement and radiance estimate the same clipped cosine measure.
    // The signed residual may be negative at finite sample counts.
    var hits=0.;var incident=float3(0.);
    let end=pilot ? rays : min(begin+REG_GI_RAY_BATCH,rays);
    // Narrow caps help concentrated secondary patches. Broad illumination keeps
    // the cheaper cosine proposal and its full support. The independent pilot
    // work decision is retained in rays before any beauty values are observed.
    GiProposal guide={};
    if(!pilot && rays>max(uint(frame.ao.z)/REG_GI_ADAPTIVE_RATIO,1u)*max(frame.sampling.w,1u)) {
        guide=gi_proposal(gid.xy,position,n);
    }
    var learned=float4(0.);var budget=float4(0.);var moments=prepared.moments;var pilot_stats=float4(0.);
    // Pilot and beauty streams must be independent for conditional unbiasedness.
    let sample_pixel=pilot ? gi_pixel_key(gid.xy)^uint2(0x91e10da5u,0x6c8e9cf5u) : gi_pixel_key(gid.xy);
    incident=prepared.accumulation.xyz;hits=prepared.accumulation.w;
    // The installed field allowance covers the roots. Reserve a trip each
    // for the mesh connection, a field miss, and the continuation.
    let phase_limit=field_visit_limit(GiGeometry(ray_alpha,ray_hit_buffers),gi_fields().xy)+3u;
    for(var k=begin;k<end;k++) {
        let before=incident;let before_hits=hits;
        float covered_emission=0.;
        bool light_pilot=false;
        bool has_hit=false;
        float3 hit_world=float3(0.);
        // Mesh connection, field connection (possibly several roots), then
        // continuation. Keep one material site irrespective of the hit source.
#ifdef VORK_NO_IMPLICIT
        let field_emitters=false;
#else
        let field_emitters=true;
#endif
        var walk=GiEmitterWalk.begin(pilot,V.has_mesh_emitters,field_emitters);
        uint phase;
        [loop] for(uint step=0u;;step++) {
            if(walk.phase>=3u) break;
            if(loop_exhausted(step,phase_limit,REG_LOOP_SITE_EMITTER_FIELD)) break;
            if(!walk.next(phase_limit,field_emitters,phase)) break;
            GiEmitterHit emitter={};
            DielectricHit closest={};
            float3 shading_direction=float3(0.);
            float2 footprint=float2(0.);
            float weight=0.;
            float continuation_pdf=0.;
            Lobe lobe=Lobe(0u,0.);
            bool curve=false;
            let connection=(V.has_mesh_emitters || field_emitters) && phase<2u;
            if(connection) {
                if(V.has_mesh_emitters && phase==0u) {
                    if(!gi_mesh_emitter_hit<C>(position,n,ng,sample_pixel,first+k,count,emitter)) continue;
                } else {
                    if(!gi_field_emitter_hit(position,n,ng,sample_pixel,first+k,count,walk,emitter)) {
                        walk.phase=2u;continue;
                    }
                }
                closest=emitter.hit;
                shading_direction=emitter.direction;
            } else {
                footprint=float2(2.)/float2(image_size(receivers));
                let u=sample_2d(sample_pixel,first+k,count,REG_SAMPLING_STREAM_RAY_GI);
                let strategy=sample_2d(sample_pixel,first+k,count,REG_SAMPLING_STREAM_PROBE_TRIANGLE);
                uint sampled_cap=~0u;
                float3 direction;
                float density;
                if(strategy.x<environment_weight) {
                    float environment_pdf;
                    let local=environment_proposal_sample(gi_environment_distribution,gi_environment_size(),u,environment_pdf);
                    direction=normalize(mul(frame.environment_rotation,float4(local,0.)).xyz);
                    density=lerp(gi_proposal_pdf(guide,n,direction),environment_pdf,environment_weight);
                } else {
                    var local_strategy=world_proposal ? float2((strategy.x-environment_weight)/(1.-environment_weight),strategy.y) : strategy;
                    var local_u=u;
                    if(!world_proposal && guide.total>0. && rays%4u==0u) {
                        // Separate cosine and cap lattices cover each component's full domain.
                        let index=first+k;
                        let period=gi_guide_mix(guide)>.5 ? 4u : 2u;
                        let cosine=index%period==0u;
                        let group=index/period;
                        let component_index=cosine ? group : index-group-1u;
                        let component_count=cosine ? count/period : count-count/period;
                        local_u=sample_2d(sample_pixel,component_index,component_count,REG_SAMPLING_STREAM_RAY_GI);
                        local_strategy=float2(cosine ? 1. : 0.,
                            sample_2d(sample_pixel,component_index,component_count,REG_SAMPLING_STREAM_PROBE_TRIANGLE).y);
                    }
                    direction=gi_proposal_direction(guide,n,local_u,local_strategy,sampled_cap);
                    density=gi_direction_pdf(guide,n,direction,environment_weight,sampled_cap);
                }
                var direction_weight=density>0. ? max(dot(n,direction),0.)/(REG_PI*density) : 0.;
                var light_origin=float3(0.);
                if(pilot && k>=REG_GI_PILOT_RAYS/2u) {
                    let light_count=analytic_tree_sources<V>(gi_light_nodes[0].links.w);
                    if(light_count>0u) {
                        let identity=V.has_multiple_analytic_lights
                            ? light_tree_pick(gi_light_nodes,2u*light_count-1u,position,strategy).identity
                            : gi_light_nodes[0].source.y;
                        let source=specialized_light<V>(lights[identity]);
                        if(source.position.w>0.) {
                            light_pilot=true;light_origin=source.position.xyz;
                            let area=source.position.w==3.;
                            if(area) {
                                let aperture=source.emitter_u.w!=0. ? .5*polar_disk(u) : u-.5;
                                light_origin+=aperture.x*source.emitter_u.xyz+aperture.y*source.emitter_v.xyz;
                            }
                            let uv=sample_2d(sample_pixel,first+k,count,REG_SAMPLING_STREAM_SECONDARY_EMITTER);
#ifndef VORK_NO_AREA_SPREAD
                            if(area && source.emitter_v.w<0.) {
                                direction=normalize(source.direction.xyz);
                            } else if(area && source.emitter_v.w>0. && spread_cone_solid_angle(source)<REG_PI) {
                                // The light-origin pilots locate bright bounce patches.
                                // Their proposal is independent of the beauty MIS and
                                // must reach the lamp's actual illuminated footprint.
                                float unused_ratio;
                                direction=spread_cone_direction(source,uv,unused_ratio);
                            } else
#endif
                            if(source.position.w==2.) {
                                // Punctual spot lights illuminate only their authored cone.
                                direction=emitter_cone_direction(normalize(source.direction.xyz),1.-source.direction.w,uv.x,uv.y);
                            } else {
                                // Compute sqrt(1 - uv.x) directly for area lights instead of 1 - z*z so
                                // area-only specialization (V.light_types == 8u) does not fold sqrt(uv.x)^2
                                // differently from generic plain_hit (V.light_types == 15u).
                                let z=area ? sqrt(uv.x) : 1.-2.*uv.x;
                                let radius=area ? sqrt(max(0.,1.-uv.x)) : sqrt(max(0.,1.-z*z));let phi=2.*REG_PI*uv.y;
                                direction=float3(radius*cos(phi),radius*sin(phi),z);
                                if(area) direction=mul(direction,ray_basis(normalize(source.direction.xyz)));
                            }
                            light_origin+=direction*(REG_FP32_GAMMA7*max(1.,length(light_origin)));
                            direction_weight=1.;
                        }
                    }
                }
                // Directions below the geometric plane would hit the receiver itself: misses.
                // Tangent ones (the sample square's edge maps to the horizon) are traced.
                if (!light_pilot && (dot(direction,ng)<0. || direction_weight<=0.)) {
                    break;
                }
                let origin=light_pilot ? light_origin : ray_origin(position,ng,direction,position_error);
                RayDesc ray;ray.Origin=origin;ray.Direction=direction;ray.TMin=0.;ray.TMax=REG_FP32_MAX;
                bool exhausted;
                closest=trace_diffuse_hit<V,C,GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),ray_scene,ray_alpha,ray,
                    light_pilot ? REG_RAY_SHADOW : REG_RAY_GI_OCCLUDER,
                    light_pilot ? REG_RAY_SHADOW : REG_RAY_DIFFUSE,
                    !light_pilot,footprint,REG_LOOP_SITE_GI_CANDIDATES,exhausted);
                if (closest.t<0.) {
                    if(world_proposal) {
                        let uv=environment_uv(direction,frame.environment_rotation);
                        let rgb=environment_radiance(gi_environment_source,uv,uint(frame.environment_color.w));
                        incident+=rgb*frame.environment.x*frame.environment_color.rgb*frame.radiance.w*direction_weight;
                    }
#if defined(VORK_PROBES)
                    // Integrate the complete escaping segment, including medium sources.
                    hits+=direction_weight;var radiance=world_radiance(direction);
                    incident+=radiance*frame.radiance.w*direction_weight;
#endif
                    break;
                }
                hits+=direction_weight;
                hit_world=origin+direction*closest.t;
                has_hit=true;
#ifdef VORK_NATIVE_CURVES
                curve=closest.barycentrics.x==-2.;
#endif
                if(!closest.field && !curve && ray_alpha[closest.instance*REG_RAY_SLOT_WORDS+2u]==REG_RAY_NO_ALPHA) break;
                shading_direction=gi_receiver_direction(light_pilot,direction,hit_world,position);
                weight=direction_weight;
                // Light-origin discovery has unit weight. Forecast a cosine continuation from the receiver.
                continuation_pdf=gi_continuation_pdf(n,shading_direction,weight);
                if(!closest.field && !curve && P.lobes) {
                    let random=float(screen_ray_hash(sample_pixel,first+k,REG_SAMPLING_STREAM_RAY_GI_LOBE))*REG_RADICAL_INVERSE_SCALE;
                    lobe=Lobe(LOBE_PICK,random);
                }
            }

            let h=dielectric_surface<V,P,GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),closest,shading_direction,footprint,lobe);
            if(connection && closest.field) {
                let rejected=h.s.discarded || h.s.closure.geometry_opacity<=0.;
                walk.shade_root(closest.field_hit.t,rejected);
                if(rejected) continue;
                if(!material_covers_side<V>(h.v,h.entering)) continue;
            }
            if(connection && h.s.discarded) continue;
            let emitted=h.s.discarded ? float3(0.) : emitter_mesh_radiance<V,P>(h);
            if(connection) {
                let radiance=closest.field ? emitted*h.s.closure.geometry_opacity : emitted;
                if(closest.field ? any(radiance>float3(0.)) : any(radiance!=float3(0.)))
                    incident+=gi_connect_emitter<C>(emitter,h,position,n,ng,position_error,guide,radiance,environment_weight);
                continue;
            }

            if(light_pilot && (dot(n,shading_direction)<=0. ||
                !gi_visible_endpoint<C>(position,ng,position_error,shading_direction,hit_world,closest.object,h.face))) break;
            let radiance=light_hit_radiance<V,SecondaryShadows<V,S>,P,SecondaryHitWorld<C>>(h,sample_pixel,first+k,REG_RAY_DIFFUSE,emitted,false,false,gi_hit_light<V>(h.v.world,sample_pixel,first+k,count,pilot,P.lit && P.lit_material(h.v)),gi_visible_world<C>(sample_pixel,first+k,count));
            float source_pdf=0.;
            if((V.has_mesh_emitters || field_emitters) && any(emitted!=float3(0.))) {
                if(field_emitters && closest.field) {
                    source_pdf=field_emitter_pdf<GiGeometry>(GiGeometry(ray_alpha,ray_hit_buffers),gi_fields(),closest.instance,position);
                } else if(V.has_mesh_emitters && !curve && !closest.field) {
                    let triangle=RayIntersection(closest.instance,closest.object,closest.primitive,closest.barycentrics);
                    source_pdf=gi_emitter_pdf(triangle,closest.world_to_object,position);
                }
            }
            let covered=emitted*(1.-mis_power(continuation_pdf,source_pdf));
            let scale=frame.radiance.w*weight;
            // Beauty also draws a source connection. Forecast its continuation
            // share separately from the full signal measured by the pilot.
            if(pilot) covered_emission=dot(covered,REG_LUMINANCE)*scale;
            incident+=(pilot ? radiance : radiance-covered)*scale;
        }
        let value=dot(incident-before,REG_LUMINANCE);
        if(!pilot) moments+=float4((incident-before)*(incident-before),(hits-before_hits)*(hits-before_hits));
        if(pilot && !light_pilot) {
            let residual=max(value-covered_emission,0.);
            pilot_stats+=float4(value,1.,residual,residual*residual);
        }
        if(pilot && has_hit) gi_record_pilot(learned,budget,hit_world,value,covered_emission);
    }
    if(pilot) {
        let size=image_size(output);
        let winner=gi_pilot_index(gid.xy,size);
        let samples=max(pilot_stats.y,1.);
        gi_guide[gi_receiver_index(gid.xy,size.x)].x=max(pilot_stats.x/samples,0.);
        gi_guide[gi_receiver_index(gid.xy,size.x)].w=gi_pilot_variance(pilot_stats.z,pilot_stats.w,pilot_stats.y);
        gi_guide[winner]=gi_guide_record(learned);
        gi_guide[winner+1u]=gi_guide_record(budget);
        return;
    }
    if(end<rays) {gi_accumulation[at].accumulation=float4(incident,hits);gi_accumulation[at].moments=moments;return;}
    let total=float(max(rays,1u));
    var estimate=incident/total;
    // Zero baseline retention replaces the unoccluded prefilter exactly once.
    output[gid.xy]=float4(full_world ? 0. : 1.-hits/total,view_depth,encode_octahedron(n));
    let variance=dot(max(float3(0.),moments.xyz/total-estimate*estimate),float3(1./3.))/max(total-1.,1.);
    incident_output[gid.xy]=float4(estimate,log2(1.+variance));
    let visibility_mean=hits/total;
    let receiver=gi_receiver_index(gid.xy,image_size(output).x);
    gi_guide[receiver].y=full_world ? 0. : max(0.,moments.w/total-visibility_mean*visibility_mean)/max(total-1.,1.);
    gi_guide[receiver].z=(demand_mask.Load(int3(gid.xy,0)) & 2u)!=0u ? total : -total;
}
#ifdef VORK_HIT_WAVEFRONT
float3 prepared_gi_emitted<V:IVariant>(HitSurface h, uint sorted_pos) {
    if (h.s.discarded) { return float3(0.); }
    let header = asuint(hit_eval_transfer[sorted_pos]);
    if ((header.y & HIT_TRANSFER_HAS_EMISSION) != 0u) {
        return hit_eval_transfer[hit_eval_config.y + sorted_pos].rgb;
    }
    return emitter_mesh_first_lobe<V>(h);
}

void gi_publish_beauty(uint2 pixel, uint at, uint end, uint rays, bool full_world, float view_depth, float3 n, float3 incident, float hits, float4 moments) {
    if (end < rays) {
        gi_accumulation[at].accumulation = float4(incident, hits);
        gi_accumulation[at].moments = moments;
        return;
    }
    let total = float(max(rays, 1u));
    let estimate = incident / total;
    output[pixel] = float4(full_world ? 0. : 1. - hits / total, view_depth, encode_octahedron(n));
    let variance = dot(max(float3(0.), moments.xyz / total - estimate * estimate), float3(1. / 3.)) / max(total - 1., 1.);
    incident_output[pixel] = float4(estimate, log2(1. + variance));
    let visibility_mean = hits / total;
    let receiver = gi_receiver_index(pixel, image_size(output).x);
    gi_guide[receiver].y = full_world ? 0. : max(0., moments.w / total - visibility_mean * visibility_mean) / max(total - 1., 1.);
    gi_guide[receiver].z = (demand_mask.Load(int3(pixel, 0)) & 2u) != 0u ? total : -total;
}

void gi_publish_pilot(uint2 pixel, float4 pilot_stats, float4 learned, float4 budget) {
    let size = image_size(output);
    let winner = gi_pilot_index(pixel, size);
    let samples = max(pilot_stats.y, 1.);
    gi_guide[gi_receiver_index(pixel, size.x)].x = max(pilot_stats.x / samples, 0.);
    gi_guide[gi_receiver_index(pixel, size.x)].w = gi_pilot_variance(pilot_stats.z, pilot_stats.w, pilot_stats.y);
    gi_guide[winner] = gi_guide_record(learned);
    gi_guide[winner + 1u] = gi_guide_record(budget);
}

void gi_trace<V:IVariant, C:IProgram=NoPrograms>(uint3 gid) {
    if (any(gid.xy >= gi_source_data.tile.zw)) return;
    let local_pixel = gid.y * gi_source_data.tile.z + gid.x;
    hit_eval_bins[hit_wf_pixel_head_at(local_pixel)] = 0xffffffffu;
    gid.xy += gi_source_data.tile.xy;
    if (gid.y >= gi_source_data.batch.z) return;
    let at = gid.y * image_size(output).x + gid.x;
    gid.y += gi_source_data.batch.y;
    if (any(gid.xy >= image_size(output))) return;
    let begin = gi_source_data.batch.x;
    let pilot = gi_source_data.batch.w == 1u;
    if (pilot && ((gid.x | gid.y) & 1u) != 0u) {
        GiGuideRecord empty = {-1., 0., 0., 0.};
        gi_guide[gi_receiver_index(gid.xy, image_size(output).x)] = empty;
        return;
    }
    var rays = REG_GI_PILOT_RAYS;
    if (pilot) {
        let count = analytic_tree_sources<V>(gi_light_nodes[0].links.w);
        if (gi_small_infinite_set<V>(count)) rays = REG_GI_PILOT_RAYS / 2u;
    }
    if (!pilot) {
        rays = begin == 0u ? uint(frame.ao.z) * max(frame.sampling.w, 1u) : uint(gi_accumulation[at].error.w);
    }
    if (begin >= rays) return;
#ifdef VORK_PROBES
    let full_world = false;
#else
    let full_world = !pilot && gi_sources.w != 0u && frame.environment.x > 0.;
#endif
    GiQuery prepared;
    if (begin == 0u) {
        let surface = ao_surface(receivers, normals, gid.xy, int(frame.ao.w), frame.view);
        if (!pilot && surface.depth < 1.) { cell_receivers[gid.xy] = float4(surface.position, asfloat(surface.key)); }
        let active = surface.depth < 1. && gi_consumed(gid.xy);
        let ng = active ? screen_geometric_normal(receivers, surface.pixel, surface.position, surface.normal) : surface.normal;
        let position_error = active ? surface_position_error(ao_receiver_object(surface.key), surface.position) : float3(0.);
        if (active && !pilot) {
            let maximum = uint(frame.ao.z);
            let base = max(maximum / REG_GI_ADAPTIVE_RATIO, 1u);
            let concentrated = gi_needs_samples<V, C>(gid.xy, surface.position, surface.normal, ng, position_error, surface.key, base * max(frame.sampling.w, 1u));
            let budget = concentrated ? maximum : base;
            rays = budget * max(frame.sampling.w, 1u);
        }
        prepared.accumulation = float4(0.);
        let receives_world = ao_receiver_world(surface.key);
        var environment_weight = 0.;
#ifndef VORK_PROBES
        if (active && !pilot && receives_world && gi_sources.w != 0u && frame.environment.x > 0.) {
            let front = env_diffuse.SampleLevel(env_sampler, environment_uv(surface.normal, frame.environment_rotation), 0.).rgb;
            let back = env_diffuse.SampleLevel(env_sampler, environment_uv(-surface.normal, frame.environment_rotation), 0.).rgb;
            environment_weight = diffuse_environment_probability(front, back, frame.environment_color.rgb);
        }
#endif
        prepared.position_world = float4(surface.position, environment_weight);
        prepared.normal_view = float4(surface.normal, surface.view_depth);
        prepared.geometric_active = float4(ng, !active ? 0. : (full_world ? 2. : 1.));
        prepared.error = float4(position_error, float(rays));
        prepared.moments = float4(0.);
        if (pilot) {
            GiGuideRecord inactive = {-1., 0., 0., 0.};
            GiGuideRecord empty = {};
            let size = image_size(output);
            let winner = gi_pilot_index(gid.xy, size);
            gi_guide[gi_receiver_index(gid.xy, size.x)] = inactive;
            gi_guide[winner] = empty;
            gi_guide[winner + 1u] = empty;
        }
        if (!pilot) gi_accumulation[at] = prepared;
        if (!active) {
            if (pilot) return;
            output[gid.xy] = surface.depth >= 1. ? float4(1., 0., 0., 0.) : float4(1., surface.view_depth, encode_octahedron(surface.normal));
            incident_output[gid.xy] = float4(0.);
            return;
        }
    } else {
        prepared = gi_accumulation[at];
    }
    if (prepared.geometric_active.w == 0.) { return; }
    let position = prepared.position_world.xyz;
    let n = prepared.normal_view.xyz;
    let environment_weight = full_world ? prepared.position_world.w : 0.;
    let world_proposal = environment_weight > 0.;
    let view_depth = prepared.normal_view.w;
    let ng = prepared.geometric_active.xyz;
    let position_error = prepared.error.xyz;
    let count = rays * uint(max(frame.temporal.y, 1.));
    let first = uint(frame.temporal.x) * rays;
    let end = pilot ? rays : min(begin + REG_GI_RAY_BATCH, rays);
    GiProposal guide = {};
    if (!pilot && rays > max(uint(frame.ao.z) / REG_GI_ADAPTIVE_RATIO, 1u) * max(frame.sampling.w, 1u)) {
        guide = gi_proposal(gid.xy, position, n);
    }
    var learned = float4(0.);
    var budget = float4(0.);
    var moments = prepared.moments;
    var pilot_stats = float4(0.);
    let sample_pixel = pilot ? gi_pixel_key(gid.xy) ^ uint2(0x91e10da5u, 0x6c8e9cf5u) : gi_pixel_key(gid.xy);
    var incident = prepared.accumulation.xyz;
    var hits = prepared.accumulation.w;
    let pixel_packed = (gid.x & 0xffffu) | (gid.y << 16u);
    var list_head = 0xffffffffu;
    var list_tail = 0xffffffffu;
    for (uint ray_i = 0u; ray_i < REG_GI_RAY_BATCH; ray_i++) {
        let k = begin + ray_i;
        if (k >= end) break;
        let before = incident;
        let before_hits = hits;
        float covered_emission = 0.;
        bool light_pilot = false;
        bool has_hit = false;
        float3 hit_world = float3(0.);
        uint conn_slot = 0xffffffffu;
        uint cont_slot = 0xffffffffu;
        // Phase 0: mesh emitter connection (pre-culled for visibility and weighted with guide).
        if (!pilot && V.has_mesh_emitters) {
            GiEmitterHit emitter = {};
            if (gi_mesh_emitter_hit<C>(position, n, ng, sample_pixel, first + k, count, emitter)
                && gi_visible_endpoint<C>(position, ng, position_error, emitter.direction, emitter.point, emitter.hit.object, emitter.face))
            {
                let tag = material_records[material_record(emitter.hit.object)].tag.x;
                let cosine_pdf = emitter.cosine / REG_PI;
                let balance = mis_power(emitter.pdf, gi_direction_pdf(guide, n, emitter.direction, environment_weight));
                let conn_scale = (cosine_pdf / emitter.pdf) * balance * frame.radiance.w;
                let slot = hit_wf_enqueue(emitter.hit.instance, emitter.hit.primitive, emitter.hit.object, tag, false, emitter.hit.barycentrics, float2(0.), emitter.direction, 0., emitter.point, 0u, false);
                if (slot != 0xffffffffu) {
                    if (list_head == 0xffffffffu) { list_head = slot; }
                    else {
                        var prev = asuint(hit_eval_pending[list_tail * GI_PEND_WORDS + 0u]);
                        prev.w = slot;
                        hit_eval_pending[list_tail * GI_PEND_WORDS + 0u] = asfloat(prev);
                    }
                    list_tail = slot;
                    hit_eval_pending[slot * GI_PEND_WORDS + 0u] = asfloat(uint4(pixel_packed, k, GI_PEND_FLAG_CONNECTION, 0xffffffffu));
                    hit_eval_pending[slot * GI_PEND_WORDS + 1u] = float4(conn_scale, 0., 0., 0.);
                    hit_eval_pending[slot * GI_PEND_WORDS + 2u] = float4(0., 0., 0., 0.);
                    conn_slot = slot;
                }
            }
        }
        // Phase 2: hemisphere / guide / light-pilot continuation ray.
        {
            let footprint = float2(2.) / float2(image_size(receivers));
            let u = sample_2d(sample_pixel, first + k, count, REG_SAMPLING_STREAM_RAY_GI);
            let strategy = sample_2d(sample_pixel, first + k, count, REG_SAMPLING_STREAM_PROBE_TRIANGLE);
            uint sampled_cap = ~0u;
            float3 direction;
            float density;
            if (strategy.x < environment_weight) {
                float environment_pdf;
                let local = environment_proposal_sample(gi_environment_distribution, gi_environment_size(), u, environment_pdf);
                direction = normalize(mul(frame.environment_rotation, float4(local, 0.)).xyz);
                density = lerp(gi_proposal_pdf(guide, n, direction), environment_pdf, environment_weight);
            } else {
                var local_strategy = world_proposal ? float2((strategy.x - environment_weight) / (1. - environment_weight), strategy.y) : strategy;
                var local_u = u;
                if (!world_proposal && guide.total > 0. && rays % 4u == 0u) {
                    let index = first + k;
                    let period = gi_guide_mix(guide) > .5 ? 4u : 2u;
                    let cosine = index % period == 0u;
                    let group = index / period;
                    let component_index = cosine ? group : index - group - 1u;
                    let component_count = cosine ? count / period : count - count / period;
                    local_u = sample_2d(sample_pixel, component_index, component_count, REG_SAMPLING_STREAM_RAY_GI);
                    local_strategy = float2(cosine ? 1. : 0.,
                        sample_2d(sample_pixel, component_index, component_count, REG_SAMPLING_STREAM_PROBE_TRIANGLE).y);
                }
                direction = gi_proposal_direction(guide, n, local_u, local_strategy, sampled_cap);
                density = gi_direction_pdf(guide, n, direction, environment_weight, sampled_cap);
            }
            var direction_weight = density > 0. ? max(dot(n, direction), 0.) / (REG_PI * density) : 0.;
            var light_origin = float3(0.);
            if (pilot && k >= REG_GI_PILOT_RAYS / 2u) {
                let light_count = analytic_tree_sources<V>(gi_light_nodes[0].links.w);
                if (light_count > 0u) {
                    let identity = V.has_multiple_analytic_lights
                        ? light_tree_pick(gi_light_nodes, 2u * light_count - 1u, position, strategy).identity
                        : gi_light_nodes[0].source.y;
                    let source = specialized_light<V>(lights[identity]);
                    if (source.position.w > 0.) {
                        light_pilot = true;
                        light_origin = source.position.xyz;
                        let area = source.position.w == 3.;
                        if (area) {
                            let aperture = source.emitter_u.w != 0. ? .5 * polar_disk(u) : u - .5;
                            light_origin += aperture.x * source.emitter_u.xyz + aperture.y * source.emitter_v.xyz;
                        }
                        let uv = sample_2d(sample_pixel, first + k, count, REG_SAMPLING_STREAM_SECONDARY_EMITTER);
#ifndef VORK_NO_AREA_SPREAD
                        if (area && source.emitter_v.w < 0.) {
                            direction = normalize(source.direction.xyz);
                        } else if (area && source.emitter_v.w > 0. && spread_cone_solid_angle(source) < REG_PI) {
                            float unused_ratio;
                            direction = spread_cone_direction(source, uv, unused_ratio);
                        } else
#endif
                        if (source.position.w == 2.) {
                            direction = emitter_cone_direction(normalize(source.direction.xyz), 1. - source.direction.w, uv.x, uv.y);
                        } else {
                            // Compute sqrt(1 - uv.x) directly for area lights instead of 1 - z*z so
                            // area-only specialization (V.light_types == 8u) does not fold sqrt(uv.x)^2
                            // differently from generic plain_hit (V.light_types == 15u).
                            let z = area ? sqrt(uv.x) : 1. - 2. * uv.x;
                            let radius = area ? sqrt(max(0., 1. - uv.x)) : sqrt(max(0., 1. - z * z));
                            let phi = 2. * REG_PI * uv.y;
                            direction = float3(radius * cos(phi), radius * sin(phi), z);
                            if (area) direction = mul(direction, ray_basis(normalize(source.direction.xyz)));
                        }
                        light_origin += direction * (REG_FP32_GAMMA7 * max(1., length(light_origin)));
                        direction_weight = 1.;
                    }
                }
            }
            if (light_pilot || (dot(direction, ng) >= 0. && direction_weight > 0.)) {
                let origin = light_pilot ? light_origin : ray_origin(position, ng, direction, position_error);
                RayDesc ray;
                ray.Origin = origin;
                ray.Direction = direction;
                ray.TMin = 0.;
                ray.TMax = REG_FP32_MAX;
                bool exhausted;
                let closest = trace_diffuse_hit<V, C, GiGeometry>(GiGeometry(ray_alpha, ray_hit_buffers), ray_scene, ray_alpha, ray,
                    light_pilot ? REG_RAY_SHADOW : REG_RAY_GI_OCCLUDER,
                    light_pilot ? REG_RAY_SHADOW : REG_RAY_DIFFUSE,
                    !light_pilot, footprint, REG_LOOP_SITE_GI_CANDIDATES, exhausted);
                if (closest.t < 0.) {
                    if (world_proposal) {
                        let uv = environment_uv(direction, frame.environment_rotation);
                        let rgb = environment_radiance(gi_environment_source, uv, uint(frame.environment_color.w));
                        incident += rgb * frame.environment.x * frame.environment_color.rgb * frame.radiance.w * direction_weight;
                    }
#if defined(VORK_PROBES)
                    hits += direction_weight;
                    let radiance = world_radiance(direction);
                    incident += radiance * frame.radiance.w * direction_weight;
#endif
                } else {
                    hits += direction_weight;
                    hit_world = origin + direction * closest.t;
                    has_hit = true;
                    bool curve = false;
#ifdef VORK_NATIVE_CURVES
                    curve = closest.barycentrics.x == -2.;
#endif
                    if (curve || ray_alpha[closest.instance * REG_RAY_SLOT_WORDS + 2u] != REG_RAY_NO_ALPHA) {
                        let shading_direction = gi_receiver_direction(light_pilot, direction, hit_world, position);
                        let weight = direction_weight;
                        let continuation_pdf = gi_continuation_pdf(n, shading_direction, weight);
                        let tag = material_records[material_record(closest.object)].tag.x;
                        let use_pick = tag != 0u && !curve && V.has_lobes;
                        let lobe_u = use_pick ? float(screen_ray_hash(sample_pixel, first + k, REG_SAMPLING_STREAM_RAY_GI_LOBE)) * REG_RADICAL_INVERSE_SCALE : 0.;
                        let slot = hit_wf_enqueue(closest.instance, closest.primitive, closest.object, tag, use_pick, closest.barycentrics, footprint, shading_direction, lobe_u, hit_world, 0u, false);
                        if (slot != 0xffffffffu) {
                            if (list_head == 0xffffffffu) { list_head = slot; }
                            else {
                                var prev = asuint(hit_eval_pending[list_tail * GI_PEND_WORDS + 0u]);
                                prev.w = slot;
                                hit_eval_pending[list_tail * GI_PEND_WORDS + 0u] = asfloat(prev);
                            }
                            list_tail = slot;
                            let flags = (pilot ? GI_PEND_FLAG_PILOT : 0u) | (light_pilot ? GI_PEND_FLAG_LIGHT_PILOT : 0u) | (has_hit ? GI_PEND_FLAG_HAS_HIT : 0u);
                            hit_eval_pending[slot * GI_PEND_WORDS + 0u] = asfloat(uint4(pixel_packed, k, flags, 0xffffffffu));
                            hit_eval_pending[slot * GI_PEND_WORDS + 1u] = float4(weight, continuation_pdf, 0., 0.);
                            hit_eval_pending[slot * GI_PEND_WORDS + 2u] = float4(incident - before, hits - before_hits);
                            cont_slot = slot;
                        }
                    }
                }
            }
        }
        if (conn_slot == 0xffffffffu && cont_slot == 0xffffffffu) {
            let value = dot(incident - before, REG_LUMINANCE);
            if (!pilot) moments += float4((incident - before) * (incident - before), (hits - before_hits) * (hits - before_hits));
            if (pilot && !light_pilot) {
                let residual = max(value - covered_emission, 0.);
                pilot_stats += float4(value, 1., residual, residual * residual);
            }
            if (pilot && has_hit) gi_record_pilot(learned, budget, hit_world, value, covered_emission);
        } else if (conn_slot != 0xffffffffu && cont_slot == 0xffffffffu) {
            hit_eval_pending[conn_slot * GI_PEND_WORDS + 2u] = float4(incident - before, hits - before_hits);
        }
    }
    if (list_head == 0xffffffffu) {
        if (pilot) {
            gi_publish_pilot(gid.xy, pilot_stats, learned, budget);
        } else {
            gi_publish_beauty(gid.xy, at, end, rays, full_world, view_depth, n, incident, hits, moments);
        }
        return;
    }
    hit_eval_bins[hit_wf_pixel_head_at(local_pixel)] = list_head;
    if (pilot) {
        prepared.accumulation = learned;
        prepared.moments = budget;
        gi_accumulation[at] = prepared;
        gi_guide[gi_receiver_index(gid.xy, image_size(output).x)] = gi_guide_record(pilot_stats);
    } else {
        gi_accumulation[at].accumulation = float4(incident, hits);
        gi_accumulation[at].moments = moments;
    }
}

void gi_shade<V:IVariant, P:IProgram, C:IProgram=NoPrograms, S:IProgram=C>(uint3 gid) {
    let pos = gid.x;
    if (pos >= hit_eval_bins[0u]) return;
    let slot = hit_eval_bins[hit_wf_sorted_at(pos)];
    hit_eval_sorted_pos = pos;
    let ids = asuint(hit_eval_requests[slot * 4u + 0u]);
    let bary_foot = hit_eval_requests[slot * 4u + 1u];
    let dir_lobe = hit_eval_requests[slot * 4u + 2u];
    let world_orig = hit_eval_requests[slot * 4u + 3u];
    let p0 = asuint(hit_eval_pending[slot * GI_PEND_WORDS + 0u]);
    let p1 = hit_eval_pending[slot * GI_PEND_WORDS + 1u];
    let flags = p0.z;
    let connection = (flags & GI_PEND_FLAG_CONNECTION) != 0u;
    let tag = ids.w & HIT_REQ_TAG_MASK;
    let world_to_object = (float3x4)object_normal(ids.z);
    DielectricHit closest = {};
    closest.t = 1.;
    closest.instance = ids.x;
    closest.primitive = ids.y;
    closest.object = ids.z;
    closest.barycentrics = bary_foot.xy;
    closest.world_to_object = world_to_object;
#if !defined(VORK_NO_PROCEDURAL_HITS) || defined(VORK_NATIVE_CURVES)
    closest.gaussian_point = world_orig.xyz;
#endif
    let use_pick = (ids.w & HIT_REQ_FLAG_LOBE_PICK) != 0u;
    let h = dielectric_surface<V, P, GiGeometry, true>(
        GiGeometry(ray_alpha, ray_hit_buffers),
        closest,
        dir_lobe.xyz,
        tag == 0u ? bary_foot.zw : float2(0.),
        Lobe(use_pick ? LOBE_PICK : 0u, dir_lobe.w)
    );
    let emitted = h.s.discarded
        ? float3(0.)
        : (tag == 0u ? emitter_mesh_radiance<V, NoPrograms>(h) : prepared_gi_emitted<V>(h, pos));
    if (connection) {
        let rgb = (!h.s.discarded && any(emitted != float3(0.))) ? emitted * p1.x : float3(0.);
        hit_eval_pending[slot * GI_PEND_WORDS + 1u] = float4(rgb, 0.);
        return;
    }
    let pixel = uint2(p0.x & 0xffffu, p0.x >> 16u);
    let k = p0.y;
    let light_pilot = (flags & GI_PEND_FLAG_LIGHT_PILOT) != 0u;
    let pilot = (flags & GI_PEND_FLAG_PILOT) != 0u;
    let at = (pixel.y - gi_source_data.batch.y) * image_size(output).x + pixel.x;
    let prepared = gi_accumulation[at];
    let position = prepared.position_world.xyz;
    let n = prepared.normal_view.xyz;
    let ng = prepared.geometric_active.xyz;
    let position_error = prepared.error.xyz;
    let rays = uint(prepared.error.w);
    let count = rays * uint(max(frame.temporal.y, 1.));
    let first = uint(frame.temporal.x) * rays;
    let sample_pixel = pilot ? gi_pixel_key(pixel) ^ uint2(0x91e10da5u, 0x6c8e9cf5u) : gi_pixel_key(pixel);
    if (light_pilot && (dot(n, dir_lobe.xyz) <= 0. ||
        !gi_visible_endpoint<C>(position, ng, position_error, dir_lobe.xyz, world_orig.xyz, closest.object, h.face))) {
        hit_eval_pending[slot * GI_PEND_WORDS + 1u] = float4(0.);
        return;
    }
    let radiance = light_hit_radiance<V, SecondaryShadows<V, S>, P, SecondaryHitWorld<C>>(
        h, sample_pixel, first + k, REG_RAY_DIFFUSE, emitted, false, false,
        gi_hit_light<V>(h.v.world, sample_pixel, first + k, count, pilot, false),
        gi_visible_world<C>(sample_pixel, first + k, count));
    float source_pdf = 0.;
    bool curve = false;
#ifdef VORK_NATIVE_CURVES
    curve = closest.barycentrics.x == -2.;
#endif
    if (V.has_mesh_emitters && !curve && any(emitted != float3(0.))) {
        let triangle = RayIntersection(closest.instance, closest.object, closest.primitive, closest.barycentrics);
        source_pdf = gi_emitter_pdf(triangle, world_to_object, position);
    }
    let weight = p1.x;
    let continuation_pdf = p1.y;
    let covered = emitted * (1. - mis_power(continuation_pdf, source_pdf));
    let scale = frame.radiance.w * weight;
    let covered_emission = pilot ? dot(covered, REG_LUMINANCE) * scale : 0.;
    let cont_rgb = (pilot ? radiance : radiance - covered) * scale;
    hit_eval_pending[slot * GI_PEND_WORDS + 1u] = float4(cont_rgb, covered_emission);
}
#endif
[shader("compute")]
[numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void compute(uint3 gid : SV_DispatchThreadID) {gi_pixel<Unspecialized,NoPrograms>(gid);}
