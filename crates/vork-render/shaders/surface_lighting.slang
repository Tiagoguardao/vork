import loop_bound;
__exported import surface;
__exported import surface_albedo;
#ifdef VORK_FIBRE
import fibre_transport;
#endif
// Surface lighting independent of raster attachments.
// Raster and secondary transport supply the shadow/thickness query policy.
import hair_lighting;
import probe_visibility_policy;
import vork_constants;
import vork_prelude;
import openpbr_core;
import dielectric_interface;
import frame;
import closure;
import material_layout;
import material;
import stream;
import bsdf;
import emitter;
import light_tree;
// Shared scene-global slot, declared only by lighting consumers. Geometry-only
// programs use their own compact buffer ABI and do not read this tree.
#ifndef VORK_ANALYTIC_TREE_REGISTER
#define VORK_ANALYTIC_TREE_REGISTER t5
#endif
[[vk::binding(10,0)]] StructuredBuffer<LightTreeNode> analytic_light_nodes : register(VORK_ANALYTIC_TREE_REGISTER);
import vork_sampling;
import reflection_environment;
import bsdf_microfacet;
import reflection_bsdf;
#ifdef VORK_PROBES
// Queued camera work supplies completed incident irradiance before evaluating
// a nonlinear lit hook. Secondary hits never consume this camera-local input.
static bool camera_indirect_override=false;
static float3 camera_indirect_irradiance=float3(0.);
#endif
import subsurface_transport;
import variant;
#ifdef VORK_PROBES
import probes;
#endif
#ifndef VORK_NO_SPATIAL_LIGHTING
// Only the primary table-material evaluation enables capture. The two sums
// retain the directional response/visibility correlation of the existing MIS
// quadrature. Dividing gives this light’s response-weighted transmittance.
static bool capture_camera_visibility=false;
static float3 camera_direct_scale[REG_ANALYTIC_LIGHT_SAMPLES];
static float3 camera_shadowed[REG_ANALYTIC_LIGHT_SAMPLES];
#endif
// One closure's lighting and the responses replaced by screen passes.

// How a shading point queries triangle visibility, including a ray tracer's
// own visibility.
// Consumers own visibility and thickness queries, without raster bindings.
interface IShadows : IProbeVisibility {
#ifdef VORK_NATIVE_CURVES
    static float3 curve_origin(uint object,uint strand,float3 world,float3 error,float3 outward,float3 direction);
#endif
    static float glossy_visibility(float3 world,float3 face,float3 error,float3 direction,float2 footprint) {return 1.;}
    static const bool subsurface;
    static uint integration_count(uint index,out float3 normalization);
    static float3 integration_sample(uint tap,inout uint index,inout float3 world);
    static uint sample_count();
    static float3 visibility_direction(float3 world,float3 normal,LightValues record,uint light,float3 direction,float distance,float3 position_error,uint index,uint count,bool fibre=false);
    static RasterShadowVisibility visibility_by_lobe(float3 world,float3 normal,LightValues record,uint light,float3 direction,float distance,float3 position_error,uint index,uint count,bool fibre=false) {
        return RasterShadowVisibility(visibility_direction(world,normal,record,light,direction,distance,position_error,index,count,fibre));
    }
    static bool rough_sheet_direct() {return false;}
    static bool sample_glossy_world(Surface surface) {return false;}
    static bool defer_world(float3 world,float3 error,float3 direction,float3 weight,float3 radiance) {return false;}
    static void record_direct(float3 contribution) {}
    static float thickness(uint object,float3 world,float3 direction);
}

// sample_index selects one exposure-wide sample; the sentinel integrates a shared slot's quadrature.
struct LightSite { MaterialUv m; bool camera_clusters; bool secondary; float3 facet; uint2 pixel; float3 position_error; uint sample_index; float4 shadow_offset; bool exact_sources; };

// Analytic-source lighting shared by primary and secondary surfaces. The
// receiver owns its covered-sample quadrature and visibility; every source
// direction retains its exact BSDF response through that visibility query.
struct AnalyticRadiance {
    float2 glossy_footprint=float2(-1.);float3 hit_face=float3(0.);
    int selected_source=-1;float source_probability=1.;
    uint lobes;bool exposed;bool indirect_only;bool capture_endpoint;bool glossy_ambient;bool exact_sources;
    __init(uint lobes,bool exposed,bool indirect_only=false,bool capture_endpoint=false,bool glossy_ambient=true,bool exact_sources=false) {this.selected_source=-1;this.source_probability=1.;this.lobes=lobes;this.exposed=exposed;this.indirect_only=indirect_only;this.capture_endpoint=capture_endpoint;this.glossy_ambient=glossy_ambient;this.exact_sources=exact_sources;}
};

// One connection samples the complete emitter/visible-normal mixture. The
// light proposal retains support for diffuse, fuzz and transmitted response;
// the GGX proposal resolves narrow base/coat highlights without an energy cap.
#if defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))
[noinline]
#endif
LightConnection surface_light_sample<V:IVariant>(LightValues record,uint identity,float3 world,
    Layers layers,Closure closure,float3 view,bool hair,bool backside_response,uint mask,float2 u,uint index) {
    // Previs deliberately uses central quadrature, including the BRDF response:
    // fixing visibility alone leaves four-sample direct-light grain on lit surfaces.
#ifndef VORK_NO_CENTER_LIGHTING
    if((frame.integrator.w&REG_INTEGRATOR_PREVIS_CENTER)!=0u) {
        // A single front-hemisphere direction cannot integrate a transmitting sheet.
        let interior=emitter_two_sided_interior(record,world);
        if(interior && !backside_response) {
            // Cosine sampling integrates a constant diffuse field exactly, while
            // each tap still sees its own visibility, distance and profile.
            let cosine=sqrt(1.-u.x);
            let axis=emitter_cone_direction(normalize(layers.base.geometry_normal),1.,1.-cosine,u.y);
            let distance=emitter_exit_distance(record.position.xyz-world,record.params.y,axis);
            LightConnection sample={};sample.identity=identity;sample.sample_index=index;
            if(distance<=0.) return sample;
            sample.direction=axis;sample.distance=distance;sample.endpoint=world+axis*distance;
            sample.pdf=cosine/REG_PI;
            sample.radiance=local_emitter_radiance<V>(record,world,axis,distance,material_words);
            return sample;
        }
    }
    let center=(frame.integrator.w&REG_INTEGRATOR_PREVIS_CENTER)!=0u && !(record.falloff.y!=0. && record.params.y>0.);
#else
    let center=false;
#endif
    // A rear emitter transmits diffuse light through a thin sheet. Sample its
    // apparent area directly, including for sheets very close to a wide light.
    let backlit_sheet=!center && V.has_subsurface && closure.geometry_thin_walled && closure.subsurface_weight>0.
        && emitter_side(record,world,layers.base.geometry_normal)<0
        && (!V.has_coat || closure.coat_weight<=0. || emitter_side(record,world,closure.geometry_coat_normal)<0);
    let light_only=center || backlit_sheet || hair || (mask&REG_RAY_SPECULAR)==0u || emitter_delta(record)
        || (layers.base.specular_weight==0. && dielectric_ior(layers.base)==1. && layers.base.thin_film_weight==0. && layers.base.base_metalness==0. && closure.coat_weight==0.);
    LightConnection source={};source.identity=identity;source.sample_index=index;
    // One emitter sampling site serves the light-only and the mixture
    // proposals: each inlined copy carries every emitter shape. Light-only
    // samples return before the BSDF is built.
    let emitter_half=light_only || u.x<.5;
    if(emitter_half) {
        if(!light_only) u.x*=2.;
        let proposal=emitter_proposal(record,world,backlit_sheet);
        source=emitter_sample_li<V>(record,identity,world,u,index,proposal,center);
        if(light_only || (!source.delta && source.pdf<=0.) || all(source.radiance==float3(0.))) return source;
    }
    let coat=V.has_coat && closure.coat_weight>0.;
    let base_n=normalize(layers.base.geometry_normal);
    let base_r=layers.base.specular_roughness;
    let base_aniso=V.has_anisotropy ? layers.base.specular_roughness_anisotropy : 0.;
    let base_t=layers.base.geometry_tangent;
    if(!emitter_half) {
        u.x=2.*u.x-1.;
        let probability=coat ? .5 : 1.;
        let selected=coat && u.x>=probability;
        var su=u;
        su.x=selected ? (u.x-probability)/(1.-probability) : u.x/probability;
        if(selected) {
            let cn=normalize(closure.geometry_coat_normal);
            if(dot(cn,view)<=0.) {return source;}
            let caniso=V.has_coat_anisotropy ? closure.coat_roughness_anisotropy : 0.;
            source.direction=reflect(-view,microfacet_lobe_visible_normal(cn,closure.coat_roughness,closure.geometry_coat_tangent,caniso,view,su));
        } else {
            if(dot(base_n,view)<=0.) {return source;}
            source.direction=reflect(-view,microfacet_lobe_visible_normal(base_n,base_r,base_t,base_aniso,view,su));
        }
        if(dot(source.direction,source.direction)==0.) {return source;}
        let value=emitter_eval_li<V>(record,world,source.direction);
        source.radiance=value.radiance;source.pdf=value.pdf;source.distance=value.distance;
        source.endpoint=world+source.direction*source.distance;
        if((!source.delta && source.pdf<=0.) || all(source.radiance==float3(0.))) return source;
    }
    var pdf=0.;
    let half_sum=view+source.direction;
    if(dot(half_sum,half_sum)>0.) {
        let h=normalize(half_sum);
        let scale=.25*(coat ? .5 : 1.);
        if(dot(base_n,view)>0. && dot(base_n,h)>0.) {
            pdf+=microfacet_lobe_distribution(base_n,base_r,base_t,base_aniso,h)*microfacet_lobe_visible_scale(base_n,base_r,base_t,base_aniso,view)*scale;
        }
        if(coat) {
            let cn=normalize(closure.geometry_coat_normal);
            if(dot(cn,view)>0. && dot(cn,h)>0.) {
                let caniso=V.has_coat_anisotropy ? closure.coat_roughness_anisotropy : 0.;
                pdf+=microfacet_lobe_distribution(cn,closure.coat_roughness,closure.geometry_coat_tangent,caniso,h)*microfacet_lobe_visible_scale(cn,closure.coat_roughness,closure.geometry_coat_tangent,caniso,view)*scale;
            }
        }
    }
    source.pdf=.5*(source.pdf+pdf);
    return source;
}

#ifdef VORK_LIT_DIRECTION
// The estimate is the central connection's integrated incident RGB. Its PDF
// converts finite-source radiance to the same measure as delta lights.
struct DominantLight {
    uint index;
    float score;
};
void rank_light<V:IVariant>(inout DominantLight best, LightValues record, uint index, float3 world) {
    let source=emitter_center_li<V>(record,index,world);
    if(!source.delta && source.pdf<=0.) return;
    let estimate=source.radiance/select(source.delta,1.,source.pdf);
    let score=dot(estimate,REG_LUMINANCE);
    if(score>0. && (score>best.score || (score==best.score && index<best.index))) {
        best=DominantLight(index,score);
    }
}
float3 dominant_light_direction(DominantLight best,float3 world) {
    if(best.score<=0.) return float3(0.);
    let record=specialized_light<Unspecialized>(lights[best.index]);
    let delta=record.position.w==0. ? -record.direction.xyz : record.position.xyz-world;
    let squared=dot(delta,delta);
    return squared>0. ? delta*rsqrt(squared) : float3(0.);
}
#endif

float3 rough_sheet_direct_response(Closure c,float3 view,float3 geometric,float3 direction,
    bool connected,TransportPreparation prepared) {
    if(!connected || dot(geometric,direction)>=0.) {return float3(0.);}
    return transport_eval_mask(c,view,direction,REG_RAY_TRANSMISSION,prepared);
}

float3 direct_brdf_cached<V:IVariant>(Closure c,float3 view,float3 light,uint mask,float3 prepared_diffuse,float3 metal_compensation,float3 diffuse_albedo,float reflection_scale) {
    if (dot(c.geometry_normal,light)<0.) {
        return (V.has_subsurface && (mask&REG_RAY_DIFFUSE)!=0u) ? thin_diffuse<false>(c,view,diffuse_albedo,reflection_scale)*(-dot(c.geometry_normal,light)) : float3(0.);
    }
    return direct_brdf_prepared(c,view,light,mask,prepared_diffuse,metal_compensation,reflection_scale);
}

// Shared finite-light, ambient and emission evaluation for one closure.
Response shade_terms_at<V:IVariant, S:IShadows>(Varying v, Surface s, LightSite site, out float3 scattering, out float3 indirect_scattering,bool interior_transport=false,bool decode_table=true) {
    return analytic_radiance_at<V,S>(v,s,site,AnalyticRadiance(REG_RAY_DIFFUSE|REG_RAY_SPECULAR,true),scattering,indirect_scattering,interior_transport,decode_table);
}
// Shipped Vulkan surface entries retain one lighting graph through Slang, then restore
// driver inlining so closure payloads need not spill across a native call.
#if defined(VORK_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
Response analytic_radiance_at<V:IVariant, S:IShadows>(Varying v, Surface s, LightSite site, AnalyticRadiance policy, out float3 scattering, out float3 indirect_scattering,bool interior_transport=false,bool decode_table=true) {
#ifdef VORK_LIT_DIRECTION
    DominantLight best={};
    return analytic_radiance_at<V,S,false>(v,s,site,policy,scattering,indirect_scattering,interior_transport,decode_table,best,false);
}
Response analytic_radiance_at<V:IVariant, S:IShadows, let rank_direction:bool>(Varying v, Surface s, LightSite site, AnalyticRadiance policy, out float3 scattering, out float3 indirect_scattering,bool interior_transport,bool decode_table,inout DominantLight best,bool choose_direction) {
#endif
    let object_grey=object_grey_lighting();
#ifdef VORK_NO_STUDIO_LIGHTING
    let studio_fast=false;
#else
    let studio_fast=(frame.integrator.w & REG_INTEGRATOR_STUDIO_CLAY)!=0u;
#endif
    if (object_grey && studio_fast && analytic_light_count<V>(frame)==0u) {
        let normal=mul(float4(s.normal,0.),frame.view).xyz;
        let key=saturate(dot(normal,normalize(frame.clay_key.xyz)));
        let fill=saturate(.5+.5*dot(normal,normalize(frame.clay_fill.xyz)));
        Response result = {};
        result.normal = s.normal;
        result.roughness = 1.;
        result.color = float3(frame.clay_surface.x)*(frame.clay_surface.y+frame.clay_key.w*key+frame.clay_fill.w*fill);
        scattering = float3(0.);
        indirect_scattering = float3(0.);
        return result;
    }
    let exposure=select(policy.exposed,frame.radiance.w,1.);
    s=transmission_interface<V>(s,site.facet);
    // Interior continuation already transports the transmitting share of TIR.
    // Scale reflected response explicitly; changing specular_weight changes IOR.
    var reflection_scale=1.;
    if (V.has_solid_transmission && interior_transport && !s.front_facing && !s.closure.geometry_thin_walled) {
        let exit_direction=refract(-s.view,s.closure.geometry_normal,1./dielectric_ior(s.closure));
        if (dot(exit_direction,exit_direction)==0.) {reflection_scale=1.-s.closure.transmission_weight;}
    }
    var l=layers<V>(s.closure,s.view);
    let original=s.closure;
    // Finish deterministic material reads before shadow queries. Only the scalar
    // visibility, not its UV/filter payload, needs to survive the light loop.
    let material_visibility=material_occlusion<V>(v,site.m);
    let is_hair=V.has_hair && s.is_hair;
    var thickness=-1.;
    if (V.has_subsurface && S.subsurface && (frame.integrator.w&REG_INTEGRATOR_SUBSURFACE_THICKNESS)!=0u && thickness_active(original) && !is_hair) {
        thickness=S.thickness(v.object,v.world,-s.geometric);
        if (thickness>=0.) {s.closure.subsurface_color=subsurface_slab(original,thickness).reflection;l=layers<V>(s.closure,s.view);}
    }
    let spatial=V.has_subsurface && thickness>=0.;
    scattering=float3(0.);
    let sw=V.has_subsurface && !s.closure.geometry_thin_walled ? s.closure.subsurface_weight : 0.;
    let thin=V.has_subsurface && original.geometry_thin_walled && original.subsurface_weight>0.;
    let rough_sheet=S.rough_sheet_direct() && V.has_transmission && (policy.lobes&REG_RAY_SPECULAR)!=0u
        && original.geometry_thin_walled && original.transmission_weight>0. && original.base_metalness<1.
        && transport_rough_transmission(original);
    var c=s.closure;
    let base_color_only=base_color_lighting();
    if (object_grey) {
        c.base_color=float3(frame.clay_surface.x);
        c.emission_luminance=0.;
    }
    let geometric=s.geometric;let view=s.view;
    let sheet_active=rough_sheet && !base_color_only && !is_hair;
    TransportPreparation sheet_prepared={};
    if(sheet_active && !policy.indirect_only) {
        sheet_prepared=transport_prepare<V>(original,view,true,s.normal,geometric);
    }
    let specular=specular_response<V>(l.base,view);
    let diffuse_albedo=diffuse_quadrature(l.base) ? specular.directional_albedo : float3(-1.);
    let prepared_diffuse=(base_color_only || is_hair) ? float3(0.) : direct_diffuse<false>(l.base,view,diffuse_albedo,reflection_scale);
    let facet=site.facet;
    var direct=float3(0.);
    var list_base=0u;
    // Reconstructed camera receivers can leave their nominal pixel's ray on a
    // degenerate facet. Reproject the actual receiver and retain the complete
    // light list outside the camera frustum.
    // Directional-only variants have no spatially culled lights. Their complete
    // batch is already the exact cluster list, without a receiver lookup.
    // Source selection is a discrete outer proposal over the existing
    // emitter/GGX directional MIS. Small sets retain the exact traversal.
    let source_count=analytic_tree_sources<V>(analytic_light_nodes[0].links.w);
    let tree_nodes=source_count==0u ? 0u : 2u*source_count-1u;
    let sampled=V.has_analytic_light_tree && (frame.integrator.w&REG_INTEGRATOR_PREVIS_CENTER)==0u && !policy.exact_sources && !site.exact_sources && policy.selected_source<0
        && source_count>REG_ANALYTIC_LIGHT_SAMPLES;
    let clustered=!sampled && policy.selected_source<0 && V.light_types>1u && site.camera_clusters && camera_cluster_base(v.world,frame,clusters,list_base);
    // Cluster lists are counted and sorted by light kind at construction.
    let count=analytic_light_count<V>(frame);
    var covered_normalization=float3(1.);var covered_taps=0u;
    if(sampled && !policy.indirect_only) {covered_taps=S.integration_count(site.sample_index,covered_normalization);}
#ifdef VORK_LIT_DIRECTION
    // A pilot or secondary receiver can shade one selected source. A direction
    // reader still ranks the complete set while shading only that proposal.
    let selected_only=policy.selected_source>=0 && !(rank_direction && choose_direction);
#endif
    let visible_count=policy.indirect_only ? 0u : sampled ? covered_taps*REG_ANALYTIC_LIGHT_SAMPLES : clustered ? cluster_lights[list_base] : count;
    var next=0u;
    Sample2DSequence source_sequence;
    for(uint trips=0u;;trips++) {
    if(next>=visible_count) break;
    if(loop_exhausted(trips,visible_count,REG_LOOP_SITE_ANALYTIC_LIGHTS)) break;
    let pick_index=next%REG_ANALYTIC_LIGHT_SAMPLES;
    var covered_sample=site.sample_index;var covered_world=v.world;var covered_weight=float3(0.);
    var light_weight=policy.selected_source>=0 ? 1./policy.source_probability : 1.;
#ifdef VORK_LIT_DIRECTION
    var i=selected_only ? uint(policy.selected_source) : next;
#else
    var i=policy.selected_source>=0 ? uint(policy.selected_source) : next;
#endif
    if(sampled) {
        covered_weight=S.integration_sample(next/REG_ANALYTIC_LIGHT_SAMPLES,covered_sample,covered_world)/covered_normalization;
        next++;
        if(all(covered_weight==float3(0.))) {continue;}
        let source_seed=pixel_hash(asuint(frame.display.x));
        let source_key=site.pixel^uint2(source_seed,pixel_hash(source_seed));
        // Each covered tap owns contiguous source picks. Advance before any
        // per-light rejection so rejected connections keep their RNG identity.
        if(pick_index==0u) {
            source_sequence=sample_2d_sequence(source_key,covered_sample*REG_ANALYTIC_LIGHT_SAMPLES,
                S.sample_count()*REG_ANALYTIC_LIGHT_SAMPLES,REG_SAMPLING_STREAM_ANALYTIC_SOURCE);
        }
        var u=sample_2d_next(source_sequence);
        // Complete the source rotation with the remaining hash bits. A 16-bit
        // rotation alone cannot reach every leaf in larger balanced trees.
        let rotation_bits=screen_ray_hash(source_key,0u,REG_SAMPLING_STREAM_ANALYTIC_SOURCE);
        u.x=frac(u.x+(float(rotation_bits>>16u)+.5)*(1./4294967296.));
        let pick=thin ? light_tree_pick_stratum(analytic_light_nodes,tree_nodes,covered_world,u,pick_index,REG_ANALYTIC_LIGHT_SAMPLES)
            : light_tree_pick(analytic_light_nodes,tree_nodes,covered_world,u);
        // Rejected links stay zero; never redraw or condition this probability.
        i=pick.identity;light_weight=1./((thin ? 1. : float(REG_ANALYTIC_LIGHT_SAMPLES))*pick.probability);
    } else {
        if(clustered) {i=cluster_lights[list_base+REG_CLUSTER_LIST_HEADER+next];}
#ifdef VORK_LIT_DIRECTION
        next=selected_only ? visible_count : next+1u;
#else
        next=policy.selected_source>=0 ? visible_count : next+1u;
#endif
    }
    if (i>=count) { break; }
    let record=specialized_light<V>(lights[i]);
    var contribution_mask=REG_RAY_DIFFUSE|REG_RAY_SPECULAR|REG_RAY_TRANSMISSION;
    if (frame.shadow_links.z!=0u) {
        contribution_mask=lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
        if ((contribution_mask&(REG_RAY_DIFFUSE|REG_RAY_SPECULAR|REG_RAY_TRANSMISSION))==0u) {continue;}
        if (!light_receives(contribution_mask,lights[i].shadow_offsets[REG_LIGHT_LINK_WORD],objects[v.object].metadata.x)) {continue;}
    }
    let sheet_connection=sheet_active && (contribution_mask&REG_RAY_TRANSMISSION)!=0u;
    contribution_mask&=policy.lobes|select(sheet_connection,REG_RAY_TRANSMISSION,0u);
    if (contribution_mask==0u) {continue;}
    if (all(record.radiance.rgb==float3(0.))) { continue; }
#ifdef VORK_LIT_DIRECTION
    if(rank_direction && choose_direction) {
        rank_light<V>(best,record,i,v.world);
        if(policy.selected_source>=0 && i!=uint(policy.selected_source)) continue;
    }
#endif
    // Integrate response and visibility together, including each covered
    // camera sample's origin and front-to-back transmission weight.
    var normalization=covered_normalization;var taps=1u;
    if(!sampled) {taps=S.integration_count(site.sample_index,normalization);}
#ifndef VORK_NO_SPATIAL_LIGHTING
    // Normalize the finite-source estimate by a deterministic angular
    // response. The gather admits donors only within a factor of two in
    // each channel, including at the edge of a narrow highlight.
    if(capture_camera_visibility && !emitter_delta(record) && i<REG_ANALYTIC_LIGHT_SAMPLES) {
        // A fixed area quadrature follows the smooth unoccluded irradiance,
        // including source falloff and highlights that vary across the emitter.
        // Using the visibility samples themselves would reintroduce their noise.
        let local=record.position.w!=0.;
        let cells=local ? 4u : 1u;
        var guide=float3(0.);
        for(uint cell=0u;cell<cells;cell++) {
            let uv=(float2(cell&1u,cell>>1u)+.5)*.5;
            // Directional lights use the central sample at (0,0).
            let source=emitter_sample_li<V>(record,i,v.world,local ? uv : float2(0.));
            let axis=source.direction;
            let response=layered_direct<V>(l,c,direct_brdf_cached<V>(l.base,view,axis,contribution_mask,prepared_diffuse,specular.metal_compensation,diffuse_albedo,reflection_scale),view,axis,contribution_mask);
            let irradiance=local ? source.radiance/max(source.pdf,1e-30) : float3(1.);
            let transmitted=rough_sheet_direct_response(original,view,geometric,axis,sheet_connection,sheet_prepared);
            guide+=max(response+transmitted,.01*(c.base_color+float3(.04)))*irradiance;
        }
        camera_direct_scale[i]+=guide/float(cells);
    }
    // A finite emitter can subtend a tiny fraction of the glossy proposal.
    // Stratify the emitter/BSDF mixture at each covered point, so the number
    // of light-proposal samples does not fluctuate between neighboring pixels.
    let paired=capture_camera_visibility && record.position.w!=0. && !emitter_delta(record);
#else
    let paired=false;
#endif
    var proposals=paired ? 2u : 1u;
#ifndef VORK_NO_CENTER_LIGHTING
    let finite_quadrature=(frame.integrator.w&REG_INTEGRATOR_PREVIS_CENTER)!=0u && record.falloff.y!=0. && record.params.y>0.;
    if(finite_quadrature) proposals=4u;
#endif
    for(uint tap=0u;tap<taps*proposals;tap++) {
        var source_sample=sampled ? covered_sample : site.sample_index;var source_world=sampled ? covered_world : v.world;
        var sample_weight=covered_weight;
        if(!sampled) {sample_weight=S.integration_sample(tap/proposals,source_sample,source_world)/normalization;}
        if(all(sample_weight==float3(0.))) {continue;}
        if(record.position.w==3. && dot(record.direction.xyz,source_world-record.position.xyz)<=0.) {continue;}
        if(!is_hair && !thin && !sheet_connection && !spatial && (!V.has_fuzz || c.fuzz_weight<=0.)) {
            let normal_side=base_color_only ? emitter_side(record,source_world,s.normal) : emitter_side(record,source_world,l.base.geometry_normal);
            if(normal_side<0 && (base_color_only || !V.has_coat || c.coat_weight<=0. || emitter_side(record,source_world,c.geometry_coat_normal)<0)) {continue;}
        }
        // Source selection estimates the existing per-covered-sample sum.
        // Keep its conditional emitter coordinates, including repeated picks:
        // changing this quadrature would move another sampling dimension.
        let source_u=sample_2d(site.pixel,source_sample,S.sample_count(),REG_SAMPLING_STREAM_SECONDARY_EMITTER);
        let rotation=float2(float(pixel_hash(i)&65535u),float(pixel_hash(i^REG_SAMPLE_HASH_MIX)&65535u))/65536.;
        var u=frac(source_u+rotation);
        #ifndef VORK_NO_CENTER_LIGHTING
        if(finite_quadrature) {
            let cell=tap%proposals;
            u=(float2(cell&1u,cell>>1u)+u)*.5;
            sample_weight*=.25;
        } else
#endif
        if(paired) {u.x=.5*(u.x+float(tap&1u));sample_weight*=.5;}
        let source=surface_light_sample<V>(record,i,source_world,l,c,view,is_hair,sheet_connection || thin || spatial || is_hair,contribution_mask,u,source_sample);
        if ((!source.delta && source.pdf<=0.) || all(source.radiance==float3(0.))) {continue;}
        let axis=source.direction;
        let weight=light_weight*sample_weight*source.radiance/select(source.delta,1.,source.pdf);
        var response=float3(0.);
        var transmitted=float3(0.);
        if (base_color_only) {
            response = (contribution_mask & REG_RAY_DIFFUSE) != 0u ? c.base_color * max(dot(s.normal, axis), 0.) / REG_PI : float3(0.);
        } else if (is_hair) {
            float pdf;
            response=select((contribution_mask&REG_RAY_SPECULAR)!=0u,strand_direct(s.hair0,s.hair1,s.strand,geometric,view,axis,pdf),float3(0.));
#ifdef VORK_FIBRE
            let behind=fibre_neighbours(lights[i].shadow_offsets[REG_LIGHT_FIBRE_SLOT_WORD],v.world,record.position.xyz,v.object,uint(v.tangent_metadata.y));
            response+=select((contribution_mask&REG_RAY_SPECULAR)!=0u,strand_neighbours(s.hair0,s.hair1,s.strand,view,axis,behind),float3(0.));
#endif
        } else {
            response=layered_direct<V>(l,c,direct_brdf_cached<V>(l.base,view,axis,contribution_mask,prepared_diffuse,specular.metal_compensation,diffuse_albedo,reflection_scale),view,axis,contribution_mask);
            transmitted=rough_sheet_direct_response(original,view,geometric,axis,sheet_connection,sheet_prepared);
        }
        var scattered=float3(0.);
        if (V.has_subsurface && sw>0.) {
            var sb=l.base;sb.base_color=float3(1.);sb.subsurface_weight=0.;
            scattered=direct_brdf(sb,view,axis,contribution_mask&REG_RAY_DIFFUSE,diffuse_albedo,reflection_scale);
        }
        if (any(response!=float3(0.)) || any(scattered!=float3(0.)) || any(transmitted!=float3(0.))) {
            let internal_solid=!s.front_facing && !c.geometry_thin_walled && c.transmission_weight>0.;
            let offset=receiver_offset(site.shadow_offset,facet,geometric,axis,c.geometry_thin_walled,internal_solid);
            var shadow_world=source_world+select(is_hair,float3(0.),offset);
            var shadow_normal=geometric;
#ifdef VORK_METAL_CURVES
            let curve_receiver=is_hair || objects[v.object].padding.x==~0u;
#elif defined(VORK_NATIVE_CURVES)
            let curve_receiver=is_hair || (!site.secondary && objects[v.object].padding.x==~0u);
#else
            let curve_receiver=is_hair;
#endif
            if(curve_receiver) {
#ifdef VORK_NATIVE_CURVES
                if (objects[v.object].padding.x == ~0u) {
                    shadow_world=S.curve_origin(v.object,uint(v.tangent_metadata.y),source_world,site.position_error,facet,axis);
                } else
#endif
                {
                    shadow_world=surface_ray_origin(source_world,site.position_error,facet,axis);
                }
                shadow_normal=axis;
            }
            if ((thin || sheet_connection) && dot(geometric,axis)<0.) {shadow_normal=-geometric;}
            let connection=surface_ray_connection(shadow_world,source_world,axis,source.distance);
            let visibility=S.visibility_by_lobe(shadow_world,shadow_normal,record,i,connection.xyz,connection.w,site.position_error,source_sample,S.sample_count(),is_hair);
            var visible=(response+transmitted)*weight*visibility.glossy;
            if(any(visibility.diffuse!=visibility.glossy) && (contribution_mask&REG_RAY_DIFFUSE)!=0u
                && (base_color_only || !is_hair)) {
                let diffuse_mask=REG_RAY_DIFFUSE;
                let diffuse=base_color_only ? response : layered_direct<V>(l,c,
                    direct_brdf_cached<V>(l.base,view,axis,diffuse_mask,prepared_diffuse,specular.metal_compensation,diffuse_albedo,reflection_scale),view,axis,diffuse_mask);
                visible+=diffuse*weight*(visibility.diffuse-visibility.glossy);
            }
            S.record_direct((response+transmitted)*weight*s.weight);
#ifndef VORK_NO_SPATIAL_LIGHTING
            if(capture_camera_visibility && !source.delta && i<REG_ANALYTIC_LIGHT_SAMPLES) {
                camera_shadowed[i]+=visible;
            }
#endif
            direct+=visible;scattering+=scattered*weight*visibility.diffuse;
        }
        if (spatial && dot(geometric,axis)<0. && (contribution_mask&REG_RAY_DIFFUSE)!=0u) {
            let chord=S.thickness(v.object,source_world,axis);
            if (chord>=0. && chord<source.distance) {
                let boundary=source_world+axis*chord;
                let visibility=S.visibility_by_lobe(boundary,axis,record,i,axis,source.distance-chord,site.position_error,source_sample,S.sample_count());
                let transmission=subsurface_transmission(original,geometric,view,axis,thickness)*max(-dot(geometric,axis),0.)/REG_PI*l.throughput*l.crossing*weight;
                S.record_direct(transmission*s.weight);
                direct+=transmission*visibility.diffuse;
            }
        }
    }
    }
    if (spatial) {scattering*=s.closure.subsurface_color/max(original.subsurface_color,float3(1e-20));}
    scattering*=l.throughput*l.scale;
    var o=surface_radiance_at<V,S>(v,s,l,specular,material_visibility,policy,site.position_error,indirect_scattering,site.sample_index,site.secondary,reflection_scale,(base_color_only || is_hair) ? float3(-1.) : prepared_diffuse);
    if (spatial) {let ratio=s.closure.subsurface_color/max(original.subsurface_color,float3(1e-20));indirect_scattering*=ratio;o.missing_scattering*=ratio;}
    scattering=scattering*exposure+indirect_scattering;
    o.color+=direct;o.direct=direct;o.radiance.direct=direct;
    return o;
}

// Integrate the base or coat World response at the actual microfacet directions.
// Local providers stay in the immediate sum. A deferred World tap carries its
// final receiver weight through the shared visibility stages.
float3 glossy_quadrature<V:IVariant,S:IShadows>(Closure closure,float3 view,float3 normal,float3 world,
    float3 error,AnalyticRadiance policy,bool world_specular,bool sample_world,uint sample_index,float3 compensation,
    float3 scale,float3 receiver_weight,out float3 untraced_world) {
    let ordinary=reflection_quadrature_samples<V>(closure);
    let samples=sample_world ? (frame.environment.x>0. ? REG_SURFACE_QUADRATURE_SAMPLES
        : max(ordinary,REG_CONSTANT_WORLD_QUADRATURE_SAMPLES)) : ordinary;
    let rotations=quadrature_rotations(sample_index);
    let weight_scale=scale/float(samples*rotations);
    float3 integrated=0.;
    untraced_world=0.;
    for(uint j=0u;j<rotations;j++) {
        let rotation=quadrature_rotation(j,sample_index,S.sample_count());
        for(uint i=0u;i<samples;i++) {
            float3 direction;
            let weight=specular_quadrature_sample(closure,view,specular_quadrature_point(i,rotation,samples),direction,compensation);
            let provider=receiver_provider(world,normal,view,direction,policy.capture_endpoint ? 1. : 0.,frame,env_specular,env_sampler,policy.capture_endpoint,world_specular);
            var tap=weight_scale*weight*provider.radiance;
            if(!provider.local) {
                if(policy.glossy_footprint.x>=0.) {
                    if(any(tap!=float3(0.))) tap*=S.glossy_visibility(world,policy.hit_face,error,direction,policy.glossy_footprint);
                }
                else if(sample_world && S.defer_world(world,error,direction,weight_scale*weight*receiver_weight,provider.radiance)) continue;
                else untraced_world+=tap;
            }
            integrated+=tap;
        }
    }
    return integrated;
}

#if defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))
[noinline]
#endif
Response surface_radiance_at<V:IVariant,S:IShadows>(Varying v, Surface s, Layers l, SpecularResponse specular, float material_visibility, AnalyticRadiance policy, float3 position_error, out float3 scattering,uint quadrature_sample=0xffffffffu,bool secondary=false,float reflection_scale=1.,float3 prepared_diffuse=float3(-1.)) {
    let exposure=select(policy.exposed,frame.radiance.w,1.);
    var c=s.closure;
    let object_grey=object_grey_lighting();
    if (object_grey) {
        c.base_color=float3(frame.clay_surface.x);
        c.emission_luminance=0.;
    }
#ifdef VORK_NO_STUDIO_LIGHTING
    let studio=false;
#else
    let studio=(frame.integrator.w & REG_INTEGRATOR_STUDIO_CLAY)!=0u;
#endif
    if (base_color_lighting() || studio) {
        Response result = {};
        result.normal = s.normal;
        result.roughness = 1.;
        result.radiance.emission = c.emission_color * c.emission_luminance * exposure;
        result.color = result.radiance.emission;
        if (studio) {
            let normal=mul(float4(s.normal,0.),frame.view).xyz;
            let key=saturate(dot(normal,normalize(frame.clay_key.xyz)));
            let fill=saturate(.5+.5*dot(normal,normalize(frame.clay_fill.xyz)));
            if (object_grey) {
                result.color+=c.base_color*(frame.clay_surface.y+frame.clay_key.w*key+frame.clay_fill.w*fill);
            } else {
                let mask=REG_RAY_DIFFUSE|REG_RAY_SPECULAR;
                let key_dir=mul(float4(normalize(frame.clay_key.xyz),0.),transpose(frame.view)).xyz;
                let fill_dir=mul(float4(normalize(frame.clay_fill.xyz),0.),transpose(frame.view)).xyz;
                let key_response=layered_direct<V>(l,c,direct_brdf(l.base,s.view,key_dir,mask),s.view,key_dir,mask);
                let fill_response=layered_direct<V>(l,c,direct_brdf(l.base,s.view,fill_dir,mask),s.view,fill_dir,mask);
                result.color+=exposure*(frame.clay_surface.y*c.base_color*c.base_weight+
                    REG_PI*(frame.clay_key.w*key_response+frame.clay_fill.w*fill_response));
            }
        } else if (object_grey && !policy.indirect_only && (policy.lobes&frame.environment_links.x&REG_RAY_DIFFUSE)!=0u &&
                   light_receives(frame.environment_links.x,frame.environment_links.y,objects[v.object].metadata.x)) {
            var world=frame.radiance.xyz;
            if (frame.environment.x>0.) {
                world+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*
                    env_diffuse.SampleLevel(env_sampler,environment_uv(s.normal,frame.environment_rotation),0.).rgb;
            }
            result.color+=c.base_color*world*exposure;
        }
        scattering = float3(0.);
        return result;
    }
    let geometric=s.geometric;let n=c.geometry_normal;let view=s.view;
    // The base lobes under any coat use the layered closure (roughened, IOR ratio).
    let roughness=specular_roughness(l.base.specular_roughness);
    var packed_roughness=roughness;
    // A constant colour is a uniform world: its cosine integral is
    // independent of the surface normal (the constant-environment case).
    // Use the same material response for a constant world as for an HDR.
    // Dielectrics reflect the world too; metals have no diffuse lobe.
    // A cosine hemisphere integrates the same diffuse response used by direct
    // and path lighting. Reserve dielectric directional albedo only: the metal
    // mixture (and its compensation) belongs to glossy reflection, not to the
    // remaining dielectric substrate.
    let diffuse_albedo=diffuse_quadrature(l.base) ? specular.directional_albedo : float3(-1.);
    let base_response=base_albedo<V>(c,l,view,specular,diffuse_albedo,reflection_scale,prepared_diffuse);
    var diffuse=base_response.diffuse;
    var reflected=base_response.reflected;
    let linked=light_receives(frame.environment_links.x,frame.environment_links.y,objects[v.object].metadata.x);
    let world_diffuse=linked && (frame.environment_links.x&policy.lobes&REG_RAY_DIFFUSE)!=0u;
    let glossy_enabled=policy.glossy_ambient && (policy.lobes&REG_RAY_SPECULAR)!=0u && (secondary || frame.projection.z!=REG_REFLECTIONS_OFF);
    let layer=material_layers<V>(c,l,view,policy.glossy_ambient,glossy_enabled && !policy.indirect_only);
    let world_specular=linked && (frame.environment_links.x&REG_RAY_SPECULAR)!=0u && glossy_enabled;
    let world_response=select(world_diffuse,diffuse,float3(0.));
    let back_diffuse=V.has_subsurface ? thin_diffuse<false>(l.base,view,diffuse_albedo,reflection_scale)*REG_PI : float3(0.);
    let back_response=select(world_diffuse,back_diffuse,float3(0.));
    let world_reflected=select(world_specular && !policy.indirect_only,reflected,float3(0.));
    let indirect_reflected=select(glossy_enabled && !policy.indirect_only,reflected,float3(0.));
    var missing_diffuse=false;
    // Diffusion consumes irradiance before substrate colour, just as the
    // direct-light scattering closure does; do not divide by possibly black RGB.
    var scattering_consumer=float3(0.);
    if (V.has_subsurface && c.subsurface_weight>0.) {
        var scattering_closure=l.base;scattering_closure.base_color=float3(1.);scattering_closure.subsurface_weight=0.;
        scattering_consumer=direct_diffuse<false>(scattering_closure,view,diffuse_albedo,reflection_scale)*REG_PI*l.throughput*l.scale*material_visibility;
    }
    var irradiance=policy.indirect_only ? float3(0.) : frame.radiance.xyz;
    var ambient=(world_response+back_response+world_reflected)*irradiance;
    var back_ambient=back_response*irradiance;
    var reflection_environment=world_reflected*irradiance;
    if (frame.environment.x>0. && !policy.indirect_only) {
        let env_irradiance=env_diffuse.SampleLevel(env_sampler,environment_uv(n,frame.environment_rotation),0.).rgb;
        irradiance+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*env_irradiance;
        let radiance=env_specular.SampleLevel(env_sampler,environment_uv(reflect(-view,n),frame.environment_rotation),(policy.capture_endpoint ? 1. : roughness)*frame.environment.z).rgb;
        ambient+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*(world_response*env_irradiance+world_reflected*radiance);
        if (any(back_response>float3(0.))) {
            let back_irradiance=env_diffuse.SampleLevel(env_sampler,environment_uv(-n,frame.environment_rotation),0.).rgb;
            let received=frame.environment.x*frame.environment.y*frame.environment_color.rgb*back_response*back_irradiance;
            ambient+=received;back_ambient+=received;
        }
        reflection_environment+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*world_reflected*radiance;
    }
    var base_world_environment=reflection_environment;
#ifdef VORK_PROBES
    // World permission belongs to the source, not the material response to the
    // captured local lights, emission and bounce light. Only remove the World
    // baseline this receiver actually received, including at the volume edge.
    irradiance=select(world_diffuse,irradiance,float3(0.));
    var probed=irradiance;
    let diffuse_consumer=layer.active ? layer.base_scale*diffuse+layer.fuzz : diffuse;
    let diffusion_consumer=c.subsurface_weight>0. && any(c.subsurface_radius*c.subsurface_radius_scale>float3(0.)) && any(scattering_consumer!=float3(0.));
    if(any(diffuse_consumer!=float3(0.)) || diffusion_consumer || (V.has_hair && s.is_hair)) {
        if(camera_indirect_override && !secondary) {probed=camera_indirect_irradiance;}
        else {
            let field=probe_field_sample<S>(v.world,n,view,n,1.,geometric,position_error);
            probed=field.owned ? field.radiance : (policy.indirect_only ? float3(0.) : irradiance);
            // Uncovered computed/moving receivers use the same explicit
            // connection work as invalid owned stencils. Leave no World
            // baseline behind: the connection integrates its misses too.
            // Without an installed volume there is no probe work to replace
            // the baseline, exactly as in kernels compiled without probes.
            missing_diffuse=!secondary && probe_volume_installed() && !field.valid;
            if(missing_diffuse) {probed=float3(0.);}
        }
    }
    ambient+=diffuse*(probed-irradiance);irradiance=probed;
    if (any(back_diffuse>float3(0.))) {
        var back_world=policy.indirect_only ? float3(0.) : frame.radiance.xyz;
        if (frame.environment.x>0. && !policy.indirect_only) {back_world+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*env_diffuse.SampleLevel(env_sampler,environment_uv(-n,frame.environment_rotation),0.).rgb;}
        back_world=select(world_diffuse,back_world,float3(0.));
        let field=probe_field_sample<S>(v.world,-n,-view,-n,1.,-geometric,position_error);
        let back_probed=field.owned ? field.radiance : back_world;
        let received=back_diffuse*(back_probed-back_world);
        ambient+=received;back_ambient+=received;
    }
    if(probe_grid().field.x!=0u && glossy_enabled && !policy.indirect_only && any(reflected!=float3(0.))) {
        let mirror=reflect(-view,n);
        let provider=receiver_provider(v.world,n,view,mirror,policy.capture_endpoint ? 1. : roughness,frame,env_specular,env_sampler,policy.capture_endpoint,world_specular);
        if(provider.local) {
            var world_reflection=world_specular ? reflection_fallback(mirror,policy.capture_endpoint ? 1. : roughness,frame,env_specular,env_sampler) : float3(0.);
            let reflection_delta=indirect_reflected*provider.radiance-world_reflected*world_reflection;
            ambient+=reflection_delta;reflection_environment+=reflection_delta;
            base_world_environment=float3(0.);
        }
    }
#endif
    let sample_world=!s.is_hair && world_specular && !policy.indirect_only && S.sample_glossy_world(s);
    let receiver_weight=sample_world ? s.weight*material_visibility*exposure : 0.;
    if ((reflection_quadrature<V>(c) || (sample_world && any(reflected!=float3(0.)))) && glossy_enabled && !policy.indirect_only && receiver_reflection_active(frame,world_specular)) {
        float3 integrated_world;
        let integrated=glossy_quadrature<V,S>(l.base,view,n,v.world,position_error,policy,world_specular,sample_world,quadrature_sample,
            specular.metal_compensation,float3(reflection_scale),receiver_weight*(layer.active ? layer.base_scale : float3(1.)),integrated_world);
        let original_world=receiver_reflection(v.world,n,view,reflect(-view,n),policy.capture_endpoint ? 1. : roughness,frame,env_specular,env_sampler,policy.capture_endpoint,world_specular);
        let reflection_delta=integrated-indirect_reflected*original_world;
        ambient+=reflection_delta;reflection_environment+=reflection_delta;
        base_world_environment=integrated_world;
    }
    var coat_environment=float3(0.);
    var coat_world_environment=float3(0.);
    if (layer.active) {
        // Coat reflection and fuzz under the same constant or HDR world.
        let coat_reflected=layer.coat_reflected;var coat_ambient=float3(0.);
        if (layer.coat) {
            let cn=c.geometry_coat_normal;let coat_roughness=specular_roughness(c.coat_roughness);
            var received=world_specular;
            var local=false;
            var world=frame.radiance.xyz;
            if (frame.environment.x>0.) { world+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*env_specular.SampleLevel(env_sampler,environment_uv(reflect(-view,cn),frame.environment_rotation),(policy.capture_endpoint ? 1. : coat_roughness)*frame.environment.z).rgb; }
#ifdef VORK_PROBES
            if(probe_grid().field.x!=0u) {
                let provider=receiver_provider(v.world,cn,view,reflect(-view,cn),policy.capture_endpoint ? 1. : coat_roughness,frame,env_specular,env_sampler,policy.capture_endpoint,world_specular);
                if(provider.local) {world=provider.radiance;received=glossy_enabled && !policy.indirect_only;local=true;}
            }
#endif
            coat_ambient=select(received,layer.coat_moment*world,float3(0.));
            if(!local) {coat_world_environment=coat_ambient;}
            if(layer.anisotropic || sample_world) {
                coat_ambient=glossy_quadrature<V,S>(transport_coat_closure(c),view,cn,v.world,position_error,policy,world_specular,sample_world,quadrature_sample,
                    float3(0.),float3(l.throughput*c.coat_weight),receiver_weight,coat_world_environment);
            }
        }
        let fuzz=layer.fuzz;
        let back_ambient_received=back_ambient;
        var world_irradiance=frame.radiance.xyz;
        if (frame.environment.x>0.) { world_irradiance+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*env_diffuse.SampleLevel(env_sampler,environment_uv(n,frame.environment_rotation),0.).rgb; }
#ifdef VORK_PROBES
        world_irradiance=irradiance;
#endif
        // Light received through the back of a thin sheet crosses the coat once.
        back_ambient*=l.throughput*l.crossing;
        ambient=l.throughput*l.scale*(ambient-back_ambient_received)+back_ambient+coat_ambient;
#ifdef VORK_PROBES
        ambient+=fuzz*world_irradiance;
#else
        ambient+=select(world_diffuse,fuzz*world_irradiance,float3(0.));
#endif
        reflection_environment=l.throughput*l.scale*reflection_environment;
        base_world_environment=l.throughput*l.scale*base_world_environment;
        coat_environment=coat_ambient;
        // The packed roughness guides reconstruction and eligibility only.
        // Tracing samples both lobes; its guide must not switch at a dominant-lobe threshold.
        let base_reflected=l.throughput*l.scale*reflected;
        let base_strength=max(base_reflected.r,max(base_reflected.g,base_reflected.b));
        packed_roughness=(base_strength*roughness+coat_reflected*specular_roughness(c.coat_roughness))/max(base_strength+coat_reflected,REG_POSITIVE_EPSILON);
        let response=layer.apply(base_response);
        reflected=response.reflected;
        diffuse=response.diffuse;
    }
    if (V.has_hair && s.is_hair) {
        var world=frame.radiance.xyz;
        if (frame.environment.x>0.) {world+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*env_diffuse.SampleLevel(env_sampler,environment_uv(n,frame.environment_rotation),0.).rgb;}
#if defined(VORK_PROBES)
        world=irradiance;
#endif
        ambient=select(world_specular,strand_world(s.hair0,s.hair1,s.strand,geometric,view,world),float3(0.));
        reflection_environment=ambient;reflected=float3(0.);diffuse=float3(0.);packed_roughness=1.;
    }
    // glTF occlusion is linear red-channel visibility, applied to indirect light only.
    ambient *= material_visibility;back_ambient*=material_visibility;
    var diffuse_received=world_diffuse;
#ifdef VORK_PROBES
    diffuse_received=true;
#endif
    scattering=select(diffuse_received,scattering_consumer*irradiance*exposure,float3(0.));
    var emissive=policy.indirect_only ? float3(0.) : surface_emission(c,l);
    let glossy_environment=(reflection_environment+coat_environment)*material_visibility;
    Response r;
    if (V.has_reflections) {
        r.reflection=reflection_bsdf(l.base,c,l.scale*reflection_scale,l.throughput,material_visibility,specular.metal_compensation);
    } else {
        r.reflection=(ReflectionBsdf)0;
    }
    reflection_bsdf_set_environment(r.reflection,glossy_environment*exposure);
    r.radiance=RadianceTerms(float3(0.),emissive*exposure,(ambient-glossy_environment)*exposure,glossy_environment*exposure);
    // Front-hemisphere GI can replace only its own ambient estimate. The
    // sheet's opposite environment/probe response remains represented.
    r.baseline=ReplaceableBaselines(r.radiance.diffuse_indirect-back_ambient*exposure,
        base_world_environment*material_visibility*exposure,coat_world_environment*material_visibility*exposure);
    r.color=r.radiance.total();let visible=visible_albedo(SurfaceAlbedo(diffuse,reflected),material_visibility);r.reflected=visible.reflected;
    r.diffuse=visible.diffuse;r.missing_diffuse=missing_diffuse ? r.diffuse : float3(0.);r.missing_scattering=missing_diffuse ? scattering_consumer : float3(0.);r.missing_lit=false;r.roughness=packed_roughness;r.normal=n;r.direct=float3(0.);
    return r;
}
float reflects(Response r) {return max(r.reflected.r,max(r.reflected.g,r.reflected.b));}
Response weighted(Response r, float weight) {var o=r;o.color*=weight;o.reflected*=weight;o.reflection.data[8].xyz*=weight;reflection_bsdf_set_environment(o.reflection,reflection_bsdf_environment(r.reflection)*weight);o.diffuse*=weight;o.missing_diffuse*=weight;o.missing_scattering*=weight;o.direct*=weight;
    o.radiance.direct*=weight;o.radiance.emission*=weight;o.radiance.diffuse_indirect*=weight;o.radiance.glossy_indirect*=weight;
    o.baseline.diffuse*=weight;o.baseline.glossy_world_base*=weight;o.baseline.glossy_world_coat*=weight;return o;}

// Blender's Shader to RGB, shared by raster fragments and ray hits: a material's
// lit stage receives its surface's shared evaluation `r` (all lobes summed) and
// returns the closure shaded in its place; emission-only results skip the lights.
// Only the output closure can supply a receiver for scene reflections.
#ifdef VORK_LIT_DIRECTION
Response lit_terms<V:IVariant, S:IShadows, P:IProgram,let decode_table:bool=true>(Varying v, Surface s, Coordinates k, LightSite site, Response r,float3 direct_direction) {
    let lit=surface_response<V>(P.apply_lit(v,s,k,SurfaceLighting(r.color,s.closure.geometry_opacity,r.direct,direct_direction)));
#else
Response lit_terms<V:IVariant, S:IShadows, P:IProgram,let decode_table:bool=true>(Varying v, Surface s, Coordinates k, LightSite site, Response r) {
    let lit=surface_response<V>(P.apply_lit(v,s,k,SurfaceLighting(r.color,s.closure.geometry_opacity,r.direct)));
#endif
    var o=r;
    if (P.lit_reflects) {
        // The nonlinear hook has consumed its complete input. Its returned
        // physical closure can use the ordinary unbiased source estimator.
        site.exact_sources=false;
        float3 scattering;float3 indirect_scattering;
        o=shade_terms_at<V,S>(v,lit,site,scattering,indirect_scattering,false,decode_table);
    } else {
        o.color=lit.closure.emission_color*lit.closure.emission_luminance*frame.radiance.w;o.direct=float3(0.);o.radiance=RadianceTerms(float3(0.),o.color,float3(0.),float3(0.));
    }
    let pending=any(r.missing_diffuse!=float3(0.)) || any(r.missing_scattering!=float3(0.)) || any(o.missing_diffuse!=float3(0.)) || any(o.missing_scattering!=float3(0.));
    var result=unreplaced(o,r);
    if (P.lit_reflects) {
        result.reflected=o.reflected;
        result.normal=o.normal;
        result.roughness=o.roughness;
        result.baseline.glossy_world_base=o.baseline.glossy_world_base;
        result.baseline.glossy_world_coat=o.baseline.glossy_world_coat;
    }
    result.missing_lit=pending;return result;
}
// A lit result's control payloads: the surface's normal, nothing for screen passes to replace.
Response unreplaced(Response o, Response surface) {
    var r=o;r.baseline=ReplaceableBaselines(float3(0.),float3(0.),float3(0.));r.reflected=float3(0.);r.diffuse=float3(0.);r.missing_diffuse=float3(0.);r.missing_scattering=float3(0.);
    r.normal=surface.normal;r.roughness=surface.roughness;
    return r;
}
// A surface's subsurface diffusion inputs (subsurface.slang filters them): its
// scattered light and the ambient part of it, diffusion radius and albedo.

// Christensen/Burley, diffuse transmission MFP fit (Pixar technical memo 15-04);
// forward scattering increases transport distance (transport similarity).
float3 diffusion_radius(Closure c) {
    if (c.subsurface_weight<=0. || c.geometry_thin_walled || !(c.subsurface_radius>0.)) {return float3(0.);}
    let a=clamp(c.subsurface_color,float3(0.),float3(1.));
    let shape=1.9-a+3.5*(a-.8)*(a-.8);
    let denom=shape*max(1.-clamp(c.subsurface_scatter_anisotropy,-1.,1.),.001);
    let scale=max(c.subsurface_radius_scale,float3(0.));
    // Diffusion records pack radius in binary16; keep multi-lobe and
    // per-sample averages finite within its representable ceiling.
    let raw=(min(c.subsurface_radius,REG_FP32_MAX)*scale)/denom;
    return select(scale>float3(0.),min(raw,float3(65504.)),float3(0.));
}
// A hit surface's lighting over every lobe of a mixed surface (Blend
// programs), each weighted, then its program's lit stage: the decoupled shade.
// `first` is lobe 0, as hit reconstruction returns it.
// `d` gathers the lobes' diffusion: light, ambient and albedo weighted by each
// lobe, the radius averaged over their subsurface weight; a lit result is final.
Response surface_radiance<V:IVariant,S:IShadows,P:IProgram,let decode_table:bool=true>(Varying v, bool entering, Coordinates k, Surface first, LightSite site, out Diffusion d,bool interior_transport=false) {
    site.exact_sources=P.lit && P.lit_material(v);
#ifdef VORK_LIT_DIRECTION
    let choose_direction=lit_direction_material<P>(v);
    DominantLight best_light={};
    let policy=AnalyticRadiance(REG_RAY_DIFFUSE|REG_RAY_SPECULAR,true);
#endif
    Response r=(Response)0;d=(Diffusion)0;
    var best=0.;var radius=float3(0.);var total=0.;
    // One lighting call site, including the first lobe. Table materials have a
    // constant trip count of one; authored mixtures use the same loop as forward.
    for(uint i=0u;i<(P.lobes ? max(first.lobes,1u) : 1u);i++) {
        var lobe=first;
        if(i>0u) {lobe=surface_at<V,P,decode_table>(v,entering,first.view,k,Lobe(i,0.));}
        float3 scattering;float3 indirect_scattering;
#ifdef VORK_LIT_DIRECTION
        let response=analytic_radiance_at<V,S,P.lit_reads_direction>(v,lobe,site,policy,scattering,indirect_scattering,interior_transport,decode_table,best_light,choose_direction && i==0u);
#else
        let response=shade_terms_at<V,S>(v,lobe,site,scattering,indirect_scattering,interior_transport,decode_table);
#endif
        let lobe_radius=diffusion_radius(lobe.closure);
        let lobe_share=select(any(lobe_radius>0.),lobe.closure.subsurface_weight,0.);
        if(i==0u) {
            r=response;
            let albedo=lobe.closure.subsurface_color*lobe_share;
            d=Diffusion(scattering,indirect_scattering,lobe_radius,albedo,scattering*albedo,indirect_scattering*albedo,response.missing_scattering,response.missing_scattering*albedo);
            if(P.lobes) {
                r=weighted(r,lobe.weight);best=reflects(r);
                let share=lobe.weight*lobe_share;
                radius=d.radius*share;total=share;
                d.light*=share;d.ambient*=share;d.missing*=share;d.missing_albedo*=lobe.weight;d.albedo*=lobe.weight;d.light_albedo*=lobe.weight;d.ambient_albedo*=lobe.weight;
            }
        } else {
            let terms=weighted(response,lobe.weight);
            r.color+=terms.color;r.missing_diffuse+=terms.missing_diffuse;r.missing_scattering+=terms.missing_scattering;
            r.radiance.direct+=terms.radiance.direct;r.radiance.emission+=terms.radiance.emission;r.radiance.diffuse_indirect+=terms.radiance.diffuse_indirect;r.radiance.glossy_indirect+=terms.radiance.glossy_indirect;
            r.baseline.diffuse+=terms.baseline.diffuse;r.baseline.glossy_world_base+=terms.baseline.glossy_world_base;r.baseline.glossy_world_coat+=terms.baseline.glossy_world_coat;r.reflected+=terms.reflected;r.diffuse+=terms.diffuse;r.direct+=terms.direct;
            // Keep the retained BSDF and its weight with the selected reflective controls.
            if(reflects(terms)>best) {best=reflects(terms);r.roughness=terms.roughness;r.normal=terms.normal;r.reflection=terms.reflection;}
            let share=select(any(lobe_radius>0.),lobe.weight*lobe.closure.subsurface_weight,0.);
            let albedo=lobe.closure.subsurface_color*share;
            d.light_albedo+=scattering*albedo;d.ambient_albedo+=indirect_scattering*albedo;d.missing_albedo+=response.missing_scattering*albedo;
            d.light+=scattering*share;d.ambient+=indirect_scattering*share;d.missing+=response.missing_scattering*share;d.albedo+=albedo;
            radius+=lobe_radius*share;total+=share;
        }
    }
    if(P.lobes) {
        d.radius=select(total>0.,radius/max(total,1e-30),float3(0.));
        d.light/=max(total,1e-30);d.ambient/=max(total,1e-30);d.missing/=max(total,1e-30);
    }
#ifdef VORK_LIT_DIRECTION
    if (P.lit && P.lit_material(v)) {let emitted=r.radiance.emission;r.color-=emitted;r.radiance.emission=float3(0.);r=lit_terms<V,S,P,decode_table>(v,first,k,site,r,P.lit_reads_direction ? dominant_light_direction(best_light,v.world) : float3(0.));r.color+=emitted;r.radiance.emission+=emitted;d.radius=float3(0.);d.albedo=float3(0.);d.missing=float3(0.);d.missing_albedo=float3(0.);}
#else
    if (P.lit && P.lit_material(v)) {let emitted=r.radiance.emission;r.color-=emitted;r.radiance.emission=float3(0.);r=lit_terms<V,S,P,decode_table>(v,first,k,site,r);r.color+=emitted;r.radiance.emission+=emitted;d.radius=float3(0.);d.albedo=float3(0.);d.missing=float3(0.);d.missing_albedo=float3(0.);}
#endif
    return r;
}
// A ray hit's lit stage sees every lobe before replacing its chosen surface.
SurfaceLighting lit_input<V:IVariant,S:IShadows, P:IProgram,let first_is_indexed:bool=false,let decode_table:bool=true>(Varying v, bool entering, Coordinates k, Surface picked, LightSite site,out Surface first) {
    site.exact_sources=true;
    first=picked;
    if (P.lobes && !first_is_indexed) {first=surface_at<V,P,decode_table>(v,entering,picked.view,k,Lobe(0u,0.));}
    first.closure.emission_luminance=0.;
    float3 scattering;float3 indirect_scattering;
    Response r={};
#ifdef VORK_LIT_DIRECTION
    let choose_direction=lit_direction_material<P>(v);
    DominantLight best_light={};
    let policy=AnalyticRadiance(REG_RAY_DIFFUSE|REG_RAY_SPECULAR,true);
#endif
    // One call site for every lobe, including the first.
    for (uint i=0u;i<max(first.lobes,1u);i++) {
        var lobe=first;
        if (i>0u) {lobe=surface_at<V,P,decode_table>(v,entering,picked.view,k,Lobe(i,0.));}
        lobe.closure.emission_luminance=0.;
#ifdef VORK_LIT_DIRECTION
        let terms=weighted(analytic_radiance_at<V,S,P.lit_reads_direction>(v,lobe,site,policy,scattering,indirect_scattering,false,true,best_light,choose_direction && i==0u),lobe.weight);
#else
        let terms=weighted(shade_terms_at<V,S>(v,lobe,site,scattering,indirect_scattering),lobe.weight);
#endif
        if(i==0u) {r=terms;}
        else {
            r.color+=terms.color;r.missing_diffuse+=terms.missing_diffuse;r.missing_scattering+=terms.missing_scattering;r.direct+=terms.direct;
            r.radiance.direct+=terms.radiance.direct;r.radiance.emission+=terms.radiance.emission;
            r.radiance.diffuse_indirect+=terms.radiance.diffuse_indirect;r.radiance.glossy_indirect+=terms.radiance.glossy_indirect;
            r.baseline.diffuse+=terms.baseline.diffuse;r.baseline.glossy_world_base+=terms.baseline.glossy_world_base;r.baseline.glossy_world_coat+=terms.baseline.glossy_world_coat;
        }
    }
#ifdef VORK_LIT_DIRECTION
    return SurfaceLighting(r.color,first.closure.geometry_opacity,r.direct,P.lit_reads_direction ? dominant_light_direction(best_light,v.world) : float3(0.));
#else
    return SurfaceLighting(r.color,first.closure.geometry_opacity,r.direct);
#endif
}
Surface lit_surface<V:IVariant,S:IShadows, P:IProgram>(Varying v, bool entering, Coordinates k, Surface picked, LightSite site) {
    Surface first;
    let input=lit_input<V,S,P>(v,entering,k,picked,site,first);
    return surface_response<V>(P.apply_lit(v,first,k,input));
}
// A lighting site: its own footprint, its sample (~0: the exposure sample), whether it lights a
// secondary (ray) hit, and optional conservative camera clusters for reconstructed camera slots.
LightSite hit_site(Varying v, Coordinates k, float3 face, uint2 seed, uint sample_index=0xffffffffu, bool secondary=false, bool camera_clusters=false) {return LightSite(material_uv(v,k.uv_dx,k.uv_dy,k.uv1_dx,k.uv1_dy,k.material_filter),camera_clusters,secondary,face,seed,surface_position_error(v.object,v.world),sample_index,k.shadow_offset,false);}
