import curve_candidate;
#ifdef VORK_NATIVE_CURVES
import dielectric_scene;
#endif
import dielectric_interface;
// Candidate coverage shares the hit-to-surface evaluator with committed hits.
// Built-in UV and vertex alpha use retained or evaluated corners. Named opacity
// and authored coverage use the consumer's existing full hit reconstruction.
import vork_constants;
import frame;
import vork_material_table;
import vork_shadow_coverage;
import vork_ray_alpha;
import hit;
import implicit_scene;
import surface;
import variant;
import bsdf;
import light_connection;
import vork_ray_sampling;
import loop_bound;
public float candidate_coverage<P:IProgram,G:IHitGeometry,V:IVariant=Unspecialized>(G g,StructuredBuffer<uint> words, RayIntersection hit, float3x4 world_to_object, float3 direction, float2 pixel) {
    // Installation unions the same coverage-mode fact this reader tests below.
    // Full scalar coverage still permits glass, solid exits and null interfaces.
    // Metal's reduced candidate loop misrenders solid glass on M5 (Slang
    // 2026.21). Retain the runtime reader there: its constant-one result is
    // semantically identical, but preserves the working native query graph.
#ifndef VORK_METAL
    if(!V.has_surface_coverage) return 1.;
#endif
    let r=objects[hit.instance_custom_data].material_index;
    if(material_blocks_connection(r)) return 1.;
    let record=material_records[r];
    // The installed bound capability erases this reader in ordinary attribute scenes.
#ifdef VORK_ATTRIBUTE_COVERAGE
    if (record.extra.y>0. && ((P.coverage && record.tag.x!=0u) || material_alpha_attribute(r))) {
#else
    if (P.coverage && record.tag.x!=0u && record.extra.y>0.) {
#endif
#ifdef VORK_QUEUED_PATH
        if (record.tag.x!=0u && !material_has_coverage_program(record)) {
            return candidate_scalar_opacity(r, 1.);
        }
#endif
        // Candidate masks sample a point, like the table path below. Keep
        // geometric derivatives for normal frames; only image LOD is zero.
        float4 answer;
        if(P.mesh_request(record.tag.x,hit.instance_index,hit.primitive_index,hit.instance_custom_data,float3(hit.barycentrics,0.),direction,pixel,(float3x3)world_to_object,false,answer)) {
            return candidate_scalar_opacity(r,answer.w);
        }
        let texture_scale=material_texture_scale;material_texture_scale=0.;
        float alpha;
#ifdef VORK_STAGED_CAMERA
        if(record.tag.x==0u) {
            let tri=hit_triangle<G>(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,world_to_object);
            let point=triangle_point(tri,hit.primitive_index,hit.barycentrics,direction,pixel);
            alpha=table_hit_opacity(point.v,point.k);
        } else
#endif
        {
#if defined(VORK_STAGED_CAMERA) && !defined(VORK_PROGRAM_TRACE) && !defined(VORK_DIRECT_COVERAGE) && defined(VORK_QUEUED_PATH) && defined(VORK_MESH_SURFACE_CALLS)
            // mesh_request has already handled any authored override.
            let tri=hit_triangle<G>(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,world_to_object);
            let v=triangle_varying(tri,hit.primitive_index,hit.barycentrics);
            alpha=authored_base_opacity(r,v.COLOR_0.a);
#elif defined(VORK_STAGED_CAMERA) && !defined(VORK_PROGRAM_TRACE) && !defined(VORK_DIRECT_COVERAGE)
            let h=hit_surface<Unspecialized,NoPrograms,G>(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,world_to_object,hit.barycentrics,direction,pixel,Lobe(0u,0.));
            alpha=h.s.closure.geometry_opacity;
#else
            let h=hit_surface<Unspecialized,P,G>(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,world_to_object,hit.barycentrics,direction,pixel,Lobe(LOBE_COVERAGE,0.));
            alpha=h.s.closure.geometry_opacity;
#endif
        }
        material_texture_scale=texture_scale;
        return candidate_scalar_opacity(r,alpha);
    }
    return ray_candidate_opacity<G>(g,words,hit,r);
}
// Nearest-surface queries must reject an uncovered side before committing it:
// discarding the shaded closest hit would hide the next visible surface.
// Solid transport still needs rear boundaries to leave an occupied medium.
public bool candidate_covers_side(uint object, bool front, bool solid_owner=false) {
    return material_covers_side<Unspecialized>(object,front) || solid_owner;
}
public bool candidate_accepts<P:IProgram,G:IHitGeometry,V:IVariant=Unspecialized>(G g,StructuredBuffer<uint> words, RayIntersection hit, bool front, float3x4 world_to_object, float3 direction, float2 pixel, bool solid_owner=false) {
    if (!candidate_covers_side(hit.instance_custom_data,front,solid_owner)) {return false;}
    return candidate_coverage<P,G,V>(g,words,hit,world_to_object,direction,pixel)>0.;
}
// Reflection rays integrate blended surface coverage. Keep the sequence fixed as camera samples
// move their hit point, so coverage remains stratified over the exposure.
public bool reflection_coverage_accepts(float opacity,RayIntersection hit,uint2 cell,uint index,uint count) {
    let seed=cell^uint2(pixel_hash(hit.primitive_index),pixel_hash(hit.instance_custom_data));
    return coverage_accepts(opacity,seed,index,count);
}
public bool reflection_candidate_accepts<P:IProgram,G:IHitGeometry>(G g,StructuredBuffer<uint> words, RayIntersection hit, bool front, float3x4 world_to_object, float3 direction, float2 pixel, uint2 cell, uint index, uint count) {
    if (!candidate_covers_side(hit.instance_custom_data,front)) {return false;}
    let opacity=candidate_coverage<P,G>(g,words,hit,world_to_object,direction,pixel);
    return reflection_coverage_accepts(opacity,hit,cell,index,count);
}


// An all-candidate ray query can report both triangles along a shared edge on
// non-watertight intersectors, while watertight hardware reports only one
// (using its own tie-breaker, which can disagree with any stateless rule).
// A ray intersects an indexed segment at most once. Use the unordered
// endpoints, or the single vertex at a corner. Rays::new gives each point
// row its own TLAS instance and alpha_table sets its index offset.
public struct EdgeCrossingDedup {
    uint3 k0, k1, k2, k3;

    public __init() {
        k0 = k1 = k2 = k3 = uint3(~0u);
    }

    [mutating]
    public bool accept<G:IHitGeometry>(G g, RayIntersection hit, bool front_face) {
        let uv = hit.barycentrics;
        let w = 1. - (uv.x + uv.y);
        if (w > 0. && uv.x > 0. && uv.y > 0.) return true;

        let record = instance_hit_record(g, hit.instance_index);
        let base = hit.primitive_index * 3u;
        // First and last strictly positive barycentric coordinates.
        let i = base + (w > 0. ? 0u : uv.x > 0. ? 1u : 2u);
        let j = base + (uv.y > 0. ? 2u : uv.x > 0. ? 1u : 0u);
        let a = hit_vertex_index(g, record, i);
        let b = hit_vertex_index(g, record, j);
        let key = uint3((hit.instance_index << 1u) | uint(front_face), min(a,b), max(a,b));
        if (all(k0 == key) || all(k1 == key) || all(k2 == key) || all(k3 == key)) return false;
        k3 = k2; k2 = k1; k1 = k0; k0 = key;
        return true;
    }
};

// All-candidate walks may report both triangles along a shared edge. A half-open edge
// owns that crossing once, so a sheet does not square its RGB transmission.
// Normalize projected winding before the top-left rule; separate coincident
// objects still each contribute their own crossing.
public bool connection_owns_hit<G:IHitGeometry>(G g,RayIntersection hit,float3x4 inverse,float3 direction) {
    let bary=float3(1.-hit.barycentrics.x-hit.barycentrics.y,hit.barycentrics);
    if (all(bary!=float3(0.))) {return true;}
    let positions=hit_positions<G>(g,hit.instance_index,hit.primitive_index,hit.instance_custom_data,inverse);
    let model=object_model(hit.instance_custom_data);
    let axis=abs(direction.x)>abs(direction.y) ? (abs(direction.x)>abs(direction.z) ? 0u : 2u) : (abs(direction.y)>abs(direction.z) ? 1u : 2u);
    float2 p[3];
    for(uint i=0u;i<3u;i++) {
        let world=mul(float4(positions[i],1.),model).xyz;
        p[i]=axis==0u ? world.yz : (axis==1u ? world.zx : world.xy);
    }
    let a=p[1]-p[0];let b=p[2]-p[0];let positive=a.x*b.y-a.y*b.x>0.;
    for(uint i=0u;i<3u;i++) {
        if(bary[i]!=0.) {continue;}
        let edge=(p[(i+2u)%3u]-p[(i+1u)%3u])*(positive ? 1. : -1.);
        if(!(edge.y>0. || (edge.y==0. && edge.x<0.))) {return false;}
    }
    return true;
}
// Only full coverage can terminate a diffuse visibility ray.
public bool candidate_fully_covered<P:IProgram,G:IHitGeometry>(G g,StructuredBuffer<uint> words,RayIntersection hit,float3x4 inverse,float3 direction,float2 pixel) {
    if (P.coverage && (material_records[objects[hit.instance_custom_data].material_index].tag.z & REG_FLAG_FRACTIONAL_COVERAGE)!=0u) return false;
    return candidate_coverage<P,G>(g,words,hit,inverse,direction,pixel)>=1.;
}

// Diffuse visibility follows raster material sidedness. Hardware rejects ordinary
// opaque back faces; solid exits and coverage still require candidate evaluation.
// Ray-query facing is in object space, matching the raster's material_front.
public bool diffuse_candidate_accepts<P:IProgram,G:IHitGeometry>(G g,StructuredBuffer<uint> words, RayIntersection hit, bool front, float3x4 world_to_object, float3 direction, float2 pixel) {
    if (!material_covers_side<Unspecialized>(hit.instance_custom_data,front)) {return false;}
    // Diffuse caches admit fully present points, including authored cutouts.
    // Fractional coverage is not an opaque GI occluder.
    return candidate_fully_covered<P,G>(g,words,hit,world_to_object,direction,pixel);
}

// Shared any-hit traversal for diffuse occlusion and finite probe connections.
#if defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))
[noinline]
#endif
public bool diffuse_ray_occluded<P:IProgram,G:IHitGeometry>(G g,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,RayDesc ray,uint mask,float2 pixel) {
    let fields=ray_fields(words);
    for(uint i=0u;i<fields.y;i++) {
        let at=fields.x+i*3u;let object=g.word(at+1u);
        if((objects[object].metadata.y&mask)==0u || collapsed_endpoint(objects[object].model)) continue;
        let descriptor=g.word(at+2u);
        if(mask==REG_RAY_DIFFUSE && !field_gi_occluder(g,descriptor)) continue;
        var minimum=ray.TMin;
        let limit=field_root_limit(g,descriptor);
        for(uint crossing=0u;;crossing++) {
            let root=field_intersection<G>(g,descriptor,object,ray.Origin,ray.Direction,minimum,ray.TMax);
            if(!root.found) break;
            if(loop_exhausted(crossing,limit,REG_LOOP_SITE_DIFFUSE_FIELD)) return true;
            let h=field_surface<Unspecialized,P>(object,root,ray.Direction,pixel,Lobe(0u,0.));
            if(!h.s.discarded && h.s.closure.geometry_opacity>=1. && material_covers_side<Unspecialized>(h.v,h.entering)) return true;
            minimum=root.t+REG_FP32_GAMMA7*max(1.,abs(root.t));if(minimum>=ray.TMax) break;
        }
    }
#ifdef VORK_NATIVE_CURVES
    SurfaceQuery query;
#else
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
#endif
    // Installed GI membership also filters the triangle traversal for diffuse connections.
    let equivalent=P.coverage && mask!=0u && (mask & ~frame.field_geometry.w)==0u;
    let traversal_mask=select(mask==REG_RAY_DIFFUSE || equivalent,REG_RAY_GI_OCCLUDER,mask);
    query.TraceRayInline(scene,RAY_FLAG_CULL_BACK_FACING_TRIANGLES,traversal_mask,ray);
    var pending=curve_crossing_state();
    RayIntersection c={};
    // Bounded walk (loop_bound.slang); advancing budget exhaustion retries across submissions.
    // Each delivered curve candidate can yield one deferred far crossing.
    // Budget both visits, saturating at the representable loop count.
#ifdef VORK_NATIVE_CURVES
    let visits_allowed=ray_query_crossing_allowance();
#else
    let visits_allowed=ray_query_candidate_allowance();
#endif
    var progress=ray_query_progress(visits_allowed);
    for(uint candidates=0u;pending.pending>=0. || query.Proceed();candidates++) {
        if(ray_query_exhausted(candidates,visits_allowed,REG_LOOP_SITE_DIFFUSE_CANDIDATES,progress)) break;
        ray_query_observe(progress,candidates,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
#ifdef VORK_NATIVE_CURVES
        if(query.CandidateType()==CANDIDATE_PROCEDURAL_PRIMITIVE) {
            float t;
            if(!next_surface_crossing(g,query,ray,pending,c,t)) continue;
            DielectricHit h={};
            h.object=c.instance_custom_data;h.instance=c.instance_index;h.primitive=c.primitive_index;
            h.world_to_object=query.CandidateWorldToObject3x4();h.barycentrics=c.barycentrics;
            h.gaussian_point=ray.Origin+t*ray.Direction;
            let point=dielectric_surface<Unspecialized,P,G>(g,h,ray.Direction,pixel,Lobe(0u,0.));
            if(!point.s.discarded && point.s.closure.geometry_opacity>=1. && material_covers_side<Unspecialized>(point.v,point.entering)) return true;
            continue;
        }
#endif
        let candidate=RayIntersection(query.CandidateInstanceIndex(),query.CandidateInstanceID(),query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics());
        if (diffuse_candidate_accepts<P,G>(g,words,candidate,query.CandidateTriangleFrontFace(),query.CandidateWorldToObject3x4(),ray.Direction,pixel)) {query.CommitNonOpaqueTriangleHit();}
    }
    return query.CommittedStatus()!=COMMITTED_NOTHING;
}

// A finite diffuse connection uses the same accepted geometry as probe capture.
// Offset into the receiver's front side even when the probe lies behind it:
// offsetting toward that probe would step across a thin wall before tracing.
public bool probe_connection_visible<P:IProgram,G:IHitGeometry>(G g,RaytracingAccelerationStructure scene,StructuredBuffer<uint> words,float3 world,float3 normal,float3 position_error,float3 probe) {
    let origin=surface_ray_origin(world,position_error,normal,normal);
    let segment=finite_ray_segment(origin,probe);
    if (segment.w<=0.) {return true;}
    RayDesc ray;ray.Origin=origin;ray.Direction=segment.xyz;ray.TMin=0.;ray.TMax=segment.w;
    return !diffuse_ray_occluded<P,G>(g,scene,words,ray,REG_RAY_DIFFUSE,float2(0.));
}
