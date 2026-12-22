import loop_bound;
import curve_candidate;
import vork_visibility;
import hit_geometry;
import vork_constants;
import frame;
import vork_material_table;
import vork_prelude;
import vork_sampling;
import vork_ray_sampling;
import vork_ray_alpha;
import surface;
import ray_coverage;
import shadow_coverage;
import light_connection;
import emitter;
import variant;
#if defined(VORK_FIBRE) && defined(VORK_PROGRAM_COVERAGE)
import vork_fibre_ray;
#endif
import vork_ray_visibility;

// Unified raster shadow-ray transmittance for primary (forward/decoupled) and
// secondary (GI, reflections, probes, refraction) connections.
public RasterShadowVisibility shadow_connection_transmittance<P:IProgram,G:IHitGeometry,V:IVariant=Unspecialized,let TrackBlocker:bool=true,let RayMask:uint=REG_RAY_SHADOW>(
    G geometry,
    RaytracingAccelerationStructure scene,
    StructuredBuffer<uint> words,
    float3 world,
    float3 normal,
    float3 position_error,
    float3 direction,
    float distance,
    uint groups,
    bool all_casters,
    bool proven_opaque,
    uint sample_index,
    uint sample_count,
    float2 footprint,
    out float blocker,
    bool fibre=false)
{
    blocker=-1.;
    let origin=ray_origin(world,normal,direction,position_error);
#if defined(VORK_METAL) && !defined(VORK_NATIVE_CURVES)
    // Opaque BLAS/TLAS instances are proven raster shadow blockers (full
    // constant opacity, no transmission). On Metal, let hardware terminate
    // immediately on any opaque hit when all casters participate while
    // non-opaque and transmissive instances still run candidate evaluation.
    // On Vulkan, a dynamic RayFlags operand plus CommittedStatus adds register
    // pressure across RayQuery loops even when proven_opaque short-circuits;
    // keep constant RAY_FLAG_FORCE_NON_OPAQUE there.
    let ray_flags=all_casters ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_FORCE_NON_OPAQUE;
#else
    let ray_flags=RAY_FLAG_FORCE_NON_OPAQUE;
#endif
    RayDesc ray;ray.Origin=origin;ray.TMin=0.;ray.Direction=direction;
    ray.TMax=distance==REG_FP32_MAX ? REG_FP32_MAX : max(distance-finite_distance(origin,world),0.);
    // Candidate coverage decisions index the exposure's samples: its scene-time
    // strata times the visibility samples each integrates in decoupled colour
    // (sampling.w, 0 elsewhere), as sample_index does.
    let budget=sample_count;
#if defined(VORK_FIBRE) && defined(VORK_PROGRAM_COVERAGE)
    if (fibre) {
        var visibility=fibre_ray_visibility<P,G,V>(geometry,scene,words,ray,all_casters,groups,footprint,sample_index,budget);
        visibility.attenuate(RasterShadowVisibility(shadow_contained_transmittance<P,G,V>(geometry,scene,words,ray,all_casters,groups,footprint,sample_index)));
        return visibility;
    }
#endif
    var result=field_shadow_transmittance<P,G,V>(geometry,words,ray,groups,all_casters,sample_index);
    if(!any(result.diffuse>float3(0.))) return RasterShadowVisibility(float3(0.));
    // Use the installed opacity/link proof across primary and secondary connections.
    if (proven_opaque) {
        if (TrackBlocker) {
            blocker=opaque_shadow_distance(scene,origin,direction,ray.TMax,RayMask);
            return blocker>=0. ? RasterShadowVisibility(float3(0.)) : result;
        }
        return opaque_shadow_hit(scene,origin,direction,ray.TMax,RayMask) ? RasterShadowVisibility(float3(0.)) : result;
    }
#if defined(VORK_METAL) && !defined(VORK_NATIVE_CURVES) && defined(VORK_NO_PROCEDURAL_HITS)
    {
        let probe=opaque_shadow_probe(scene,origin,direction,ray.TMax,RayMask);
        if (probe.x==~0u) {
            result.attenuate(RasterShadowVisibility(shadow_contained_transmittance<P,G,V>(geometry,scene,words,ray,all_casters,groups,footprint,sample_index)));
            return result;
        }
        if (all_casters && (probe.z&2u)!=0u && (material_records[objects[probe.x].material_index].tag.z&REG_FLAG_RASTER_OPAQUE_BLOCKER)!=0u) {
            if (TrackBlocker) {blocker=asfloat(probe.w);}
            return RasterShadowVisibility(float3(0.));
        }
    }
#endif
    SurfaceQuery query;
    query.TraceRayInline(scene,ray_flags,RayMask,ray);
    var pending=curve_crossing_state();
    RayIntersection candidate;
    let crossing_limit=ray_query_crossing_allowance();
    var progress=ray_query_progress(crossing_limit);
    var edge_dedup=EdgeCrossingDedup();
    for(uint trips=0u;pending.pending>=0. || query.Proceed();trips++) {
        if(ray_query_exhausted(trips,crossing_limit,REG_LOOP_SITE_SURFACE_SHADOW,progress)) return RasterShadowVisibility(float3(0.));
        ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
        float candidate_distance;
        if (!next_surface_crossing(geometry,query,ray,pending,candidate,candidate_distance)) continue;
        if (!all_casters && !links_intersect(objects[candidate.instance_custom_data].metadata.x,groups)) {continue;}
        RasterShadowVisibility transmission;
#ifdef VORK_NO_CONNECTION_TRANSMISSION
        // Scalar coverage is sufficient once installed closure proofs exclude
        // transmission. Opaque blockers terminate immediately without hit-table
        // reads; fractional edge hits read the mesh connectivity.
#ifdef VORK_NATIVE_CURVES
        if (candidate.barycentrics.x == -2.) {
            transmission=shadow_candidate_transmittance<P,G,false,V>(geometry,scene,words,candidate,query.CandidateWorldToObject3x4(),ray,candidate_distance,footprint,sample_index);
        } else {
#endif
        let material=objects[candidate.instance_custom_data].material_index;
        if (material_blocks_connection(material)) {
            transmission=RasterShadowVisibility(float3(0.));
        } else {
            if (!edge_dedup.accept(geometry,candidate,query.CandidateTriangleFrontFace())) {continue;}
            transmission=RasterShadowVisibility(float3(1.-candidate_coverage<P,G,V>(geometry,words,candidate,query.CandidateWorldToObject3x4(),ray.Direction,footprint)));
        }
#ifdef VORK_NATIVE_CURVES
        }
#endif
#else
        if (candidate.barycentrics.x != -2.
            && (material_records[objects[candidate.instance_custom_data].material_index].tag.z & REG_FLAG_RASTER_OPAQUE_BLOCKER) == 0u
            && !edge_dedup.accept(geometry,candidate,query.CandidateTriangleFrontFace())) {
            continue;
        }
        transmission=shadow_candidate_transmittance<P,G,false,V>(geometry,scene,words,candidate,query.CandidateWorldToObject3x4(),ray,candidate_distance,footprint,sample_index);
#endif
        if(TrackBlocker && any(transmission.glossy<float3(1.))) {
            let t=candidate_distance;
            blocker=blocker<0. ? t : min(blocker,t);
        }
        result.attenuate(transmission);
        if (!any(result.diffuse>float3(0.))) {return RasterShadowVisibility(float3(0.));}
    }
#if defined(VORK_METAL) && !defined(VORK_NATIVE_CURVES)
    if (all_casters && query.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
        if (TrackBlocker) {
            let t=query.CommittedRayT();
            blocker=blocker<0. ? t : min(blocker,t);
        }
        return RasterShadowVisibility(float3(0.));
    }
#endif
    result.attenuate(RasterShadowVisibility(shadow_contained_transmittance<P,G,V>(geometry,scene,words,ray,all_casters,groups,footprint,sample_index)));
    return result;
}

public RasterShadowVisibility shadow_connection_transmittance<P:IProgram,G:IHitGeometry,V:IVariant=Unspecialized>(
    G geometry,
    RaytracingAccelerationStructure scene,
    StructuredBuffer<uint> words,
    Receiver receiver,
    LightConnection connection,
    ConnectionPolicy policy,
    float2 footprint,
    out float blocker,
    bool fibre=false)
{
    return shadow_connection_transmittance<P,G,V,true>(
        geometry,scene,words,
        receiver.world,receiver.normal,receiver.position_error,
        connection.direction,connection.distance,
        policy.groups,policy.all_casters,policy.proven_opaque,
        receiver.sample_index,receiver.sample_count,
        footprint,blocker,fibre);
}

#if defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))
[noinline]
#endif
public RasterShadowVisibility shadow_light_transmittance<P:IProgram,G:IHitGeometry,V:IVariant=Unspecialized>(
    G geometry,
    RaytracingAccelerationStructure scene,
    StructuredBuffer<uint> words,
    uint light,
    float3 world,
    float3 normal,
    float3 position_error,
    float3 direction,
    float distance,
    uint index,
    uint count,
    float2 footprint,
    out float blocker,
    bool fibre=false)
{
    blocker=-1.;
    let flags=lights[light].shadow_offsets[REG_LIGHT_RAY_WORD];
    if((flags&REG_LIGHT_RAY_SHADOWED)==0u) {return RasterShadowVisibility(float3(1.));}
    return shadow_connection_transmittance<P,G,V,true>(
        geometry,scene,words,world,normal,position_error,direction,distance,
        lights[light].shadow_offsets[REG_LIGHT_RAY_LINK_WORD],
        (flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u,
        (flags&REG_LIGHT_RAY_OPAQUE)!=0u,
        index,count,footprint,blocker,fibre);
}

#if defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))
[noinline]
#endif
public RasterShadowVisibility shadow_light_transmittance<P:IProgram,G:IHitGeometry,V:IVariant=Unspecialized>(
    G geometry,
    RaytracingAccelerationStructure scene,
    StructuredBuffer<uint> words,
    uint light,
    float3 world,
    float3 normal,
    float3 position_error,
    float3 direction,
    float distance,
    uint index,
    uint count,
    float2 footprint,
    bool fibre=false)
{
    let flags=lights[light].shadow_offsets[REG_LIGHT_RAY_WORD];
    if((flags&REG_LIGHT_RAY_SHADOWED)==0u) {return RasterShadowVisibility(float3(1.));}
    float ignored_blocker;
    return shadow_connection_transmittance<P,G,V,false>(
        geometry,scene,words,world,normal,position_error,direction,distance,
        lights[light].shadow_offsets[REG_LIGHT_RAY_LINK_WORD],
        (flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u,
        (flags&REG_LIGHT_RAY_OPAQUE)!=0u,
        index,count,footprint,ignored_blocker,fibre);
}
