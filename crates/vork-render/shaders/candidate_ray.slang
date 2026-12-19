// The current procedural candidate's object-space ray, which the point and
// curve decoders intersect. On Vulkan it is the query's world ray through the
// candidate's world-to-object transform, which is how the object-ray
// intrinsics are defined.
public struct CandidateObjectRay {
    public float3 origin;
    public float3 direction;
};

public CandidateObjectRay candidate_object_ray<let flags:uint>(inout RayQuery<flags> query) {
    CandidateObjectRay ray;
#ifdef VORK_METAL
    ray.origin = query.CandidateObjectRayOrigin();
    ray.direction = query.CandidateObjectRayDirection();
#else
    let to_object = query.CandidateWorldToObject3x4();
    ray.origin = mul(to_object, float4(query.WorldRayOrigin(), 1.));
    ray.direction = mul(to_object, float4(query.WorldRayDirection(), 0.));
#endif
    return ray;
}
