#ifdef VORK_PATH_CONTEXT
// The installed geometry capability removes the entire latent field graph,
// including auxiliary camera queries and emitter/containment consumers.
uint4 path_fields<V:IVariant>() {
    if (!V.has_implicit_geometry) {return uint4(0u);}
    return path_settings.implicit;
}

RayDesc path_ray(float3 origin,float3 direction,float distance) {
    RayDesc ray;ray.Origin=origin;ray.Direction=direction;ray.TMin=0.;ray.TMax=distance;
#ifdef VORK_PROPAGATION
    // Adjacent segments own their shared endpoint. Native triangle queries
    // may exclude TMax and reject a zero-distance hit in the following segment.
    ray.TMax=distance<REG_FP32_MAX ? asfloat(asuint(distance)+1u) : distance;
#endif
    return ray;
}

// Ray-query candidate handling shared by the closest, emission, blocker and
// shadow walks. Each walk keeps its own query flags, candidate filters and
// single material evaluation; these decode and commit candidates only.
// A point candidate's stochastic capture identity, read only for points.
// Conforming structs need constructors: -zero-initialize drops their
// memberwise initializer lists.
interface IPointSeed { uint seed(out uint2 source); }
struct FixedPointSeed : IPointSeed {
    uint value; uint2 source;
    __init(uint value,uint2 source) {this.value=value;this.source=source;}
    uint seed(out uint2 launch) {launch=source;return value;}
};
// A native curve span or a sphere or Gaussian point inside `clipped`. The
// caller fills instance, object and primitive; this sets t, the curve span,
// barycentrics (-2,parameter) or (-1,0) and gaussian_point. False skips it.
bool procedural_candidate<let flags:uint=0u,S:IPointSeed>(inout CandidateQuery<flags> query,PathGeometry g,RayDesc clipped,
    float3 origin,float3 direction,S seeds,inout CurveCrossingState crossings,inout DielectricHit c,bool hardware_interval=false) {
#ifdef VORK_NATIVE_CURVES
    uint record;
    if(curve_geometry_record<PathGeometry>(g,c.instance,record)) {
        if(!decode_curve_candidate(g,record,query,clipped,crossings,c.primitive,c.barycentrics,c.t,hardware_interval)) return false;
    } else
#endif
    {
#ifdef VORK_NO_PROCEDURAL_HITS
        return false;
#else
        uint2 source;
        let seed=seeds.seed(source);
        let object_ray=candidate_object_ray(query);
        if(!next_point_hit(g,c.instance,c.primitive,c.object,object_ray.origin,object_ray.direction,
            clipped.TMin,clipped.TMax,origin,direction,seed,source,crossings.pending,c.t)) return false;
        c.barycentrics=float2(-1.,0.);
#endif
    }
#if !defined(VORK_NO_PROCEDURAL_HITS) || defined(VORK_NATIVE_CURVES)
    c.gaussian_point=origin+direction*c.t;
    return true;
#endif
}
// Commit the current candidate. A procedural commit consumes the pending
// crossing and keeps the curve span and parameter for committed_hit.
void commit_candidate<let flags:uint=0u>(inout CandidateQuery<flags> query,bool triangle,DielectricHit c,inout CurveCrossingState crossings) {
    if(triangle) query.CommitNonOpaqueTriangleHit();
    else commit_procedural_candidate(query,c.primitive,c.barycentrics.y,c.t,crossings);
}
// Write the committed hit into `hit` after traversal ends; t is -1 when nothing
// was committed. In place: returning a fresh struct kept routing that the
// caller's facts about `hit` otherwise remove (closest-hit stage +2.5%).
void committed_hit<let flags:uint=0u>(inout CandidateQuery<flags> query,PathGeometry g,float3 origin,float3 direction,CurveCrossingState crossings,inout DielectricHit hit) {
    hit.t=-1.;
    if(query.CommittedStatus()!=COMMITTED_NOTHING) {
        hit.t=query.CommittedRayT();
        hit.instance=query.CommittedInstanceIndex();
        hit.object=query.CommittedInstanceID();
        hit.primitive=query.CommittedPrimitiveIndex();
        hit.world_to_object=query.CommittedWorldToObject3x4();
        if(query.CommittedStatus()==COMMITTED_TRIANGLE_HIT) hit.barycentrics=query.CommittedTriangleBarycentrics();
        else {
            hit.barycentrics=float2(-1.,0.);
#if !defined(VORK_NO_PROCEDURAL_HITS) || defined(VORK_NATIVE_CURVES)
            hit.gaussian_point=origin+direction*hit.t;
#endif
#ifdef VORK_NATIVE_CURVES
            uint record;
            if(curve_geometry_record<PathGeometry>(g,hit.instance,record)) {
                committed_curve_hit(query,crossings,hit.primitive,hit.barycentrics);
            }
#endif
        }
    }
}

float3 origin_offset(uint object,float3 world,float3 normal,float3 direction) {
    return surface_ray_origin(world,surface_position_error(object,world),normal,direction);
}
// The hit's surface through the raster surface evaluation (hit.slang). A mixed
// surface picks one lobe by `u`.
HitSurface evaluate_path_hit<V:IVariant,P:IProgram,let shared_material:bool=false,let separate_table:bool=false,let decode_table:bool=true>(DielectricHit hit, float3 direction, float u) {
    // One output pixel in clip units: the camera footprint hits are filtered with.
    uint width,height;path_output.GetDimensions(width,height);
    let pixel=float2(2./float(width),2./float(height));
    let lobe=Lobe(select(P.lobes,LOBE_PICK,0u),u);
    let geometry=PathGeometry(path_words,path_hit_buffers);
    HitSurface h;
    if(shared_material) {
        h=dielectric_point<P,PathGeometry>(geometry,hit,direction,pixel);
#if defined(VORK_QUEUED_PATH) && defined(VORK_MESH_SURFACE_CALLS)
        // Only table materials decode a material closure. An authored call
        // starts from defaults, including when it returns a hair response.
        if(separate_table) {
            if(material_records[material_record(h.v.object)].tag.x==0u)
                h.s=surface_at<V,NoPrograms>(h.v,h.entering,-direction,h.k,lobe);
            else
                h.s=surface_at<V,P,false>(h.v,h.entering,-direction,h.k,lobe);
        } else
#endif
            h.s=surface_at<V,P,decode_table>(h.v,h.entering,-direction,h.k,lobe);
        if(!h.entering) h.face=-h.face;
    } else h=dielectric_surface<V,P,PathGeometry>(geometry,hit,direction,pixel,lobe);
    return h;
}
float first_hit_visibility<V:IVariant>(HitSurface shading) {
    let uv=surface_material_context(shading.v,shading.k);
    return material_occlusion<V>(shading.v,uv);
}
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
void first_hit_guides_closure<V:IVariant>(Closure c, float3 direction, float3 surface_normal, float weight, float visibility,
    out float4 guide_albedo, out float4 guide_normal,
    float3 precomputed_albedo=float3(-1.), bool has_metal_compensation=false, float3 precomputed_metal=float3(0.), float3 precomputed_diffuse=float3(-1.)) {
#ifdef VORK_BASE_SURFACE
    c.coat_weight=0.; c.fuzz_weight=0.; c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.; c.transmission_weight=0.; c.subsurface_weight=0.;
#elif defined(VORK_NO_FILM)
    c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.;
#endif
    let view=-direction;
    let tl=transport_layers<V>(c,view,-1.);
    let guide_specular=specular_response<V>(c,view,precomputed_albedo,has_metal_compensation,precomputed_metal);
    float3 reflected_diffuse=0.;
    let color_view=base_color_lighting() || (frame.integrator.w&REG_INTEGRATOR_STUDIO_CLAY)!=0u;
    if(!color_view) {
        let diffuse_albedo=diffuse_quadrature(c) ? guide_specular.directional_albedo : float3(-1.);
        let roughness=specular_roughness(c.specular_roughness);
        let moments=brdf_moments(float2(max(dot(c.geometry_normal,view),.0001),roughness));
        let diffuse=(all(precomputed_diffuse>=float3(0.)) ? precomputed_diffuse : direct_diffuse<false>(c,view,diffuse_albedo,1.))*REG_PI;
        let reflected=specular_reflectance(guide_specular,moments,directional_dielectric_response<V>(c));
        var d=diffuse;
        var r=reflected;
#ifndef VORK_BASE_SURFACE
        if(V.layered && (c.coat_weight>0. || c.fuzz_weight>0.)) {
            let coat_scale_mean=c.coat_weight>0.
                ? tl.coat_energy*tl.darkening*coat_absorption(c.coat_color,c.coat_weight,tl.coat_path+coat_mean_path(c.coat_ior))
                : float3(1.);
            let base_scale=tl.throughput*coat_scale_mean;
            let fuzz=c.fuzz_weight*c.fuzz_color*tl.fuzz_albedo;
            var coat_reflected=0.;
            if(V.has_coat && c.coat_weight>0.) {
                if(V.has_coat_anisotropy && c.coat_roughness_anisotropy>0. && frame.projection.z!=REG_REFLECTIONS_OFF) {
                    coat_reflected=tl.throughput*c.coat_weight*coat_directional_albedo<V>(c,view);
                } else {
                    let cm=brdf_moments(float2(max(dot(c.geometry_coat_normal,view),.0001),specular_roughness(c.coat_roughness))).rg;
                    coat_reflected=tl.throughput*c.coat_weight*(fresnel(1.,c.coat_ior)*cm.x+cm.y);
                }
            }
            d=base_scale*d+fuzz;
            r=base_scale*r+float3(coat_reflected);
        }
#endif
        reflected_diffuse=(d+r)*visibility;
    }
    var transmitted=float3(0.);
#ifndef VORK_BASE_SURFACE
    if(c.transmission_weight>0. && c.base_metalness<1.) {
        let moments=brdf_moments(float2(max(dot(c.geometry_normal,view),DENOISE_GUIDE_COSINE_MIN),specular_roughness(c.specular_roughness)));
        let reflected=all(guide_specular.directional_albedo>=float3(0.)) ? guide_specular.directional_albedo : specular_reflectance(guide_specular,moments,internal_reflection_quadrature<V>(c));
        transmitted=tl.throughput*transport_coat_crossing(tl,c)*(float3(1.)-reflected)*c.transmission_weight*(1.-c.base_metalness);
    }
#endif
    let albedo=reflected_diffuse+transmitted;
    guide_albedo=float4(clamp(albedo*weight,float3(0.),float3(1.)),1.);
    guide_normal=float4(color_view ? surface_normal : c.geometry_normal,0.);
}
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
void first_hit_guides<V:IVariant>(HitSurface shading,float3 direction,float weight,bool prepared_visibility,float visibility,out float4 guide_albedo,out float4 guide_normal,
    float3 precomputed_albedo=float3(-1.),bool has_metal_compensation=false,float3 precomputed_metal=float3(0.),float3 precomputed_diffuse=float3(-1.)) {
    // Guides describe the RGB material, not the sampled wavelength.
    let view=-direction;
    let c=shading.s.closure;
    let guide_layers=layers<V,false>(c,view);
    let guide_specular=specular_response<V>(guide_layers.base,view,precomputed_albedo,has_metal_compensation,precomputed_metal);
    float3 reflected_diffuse=0.;
    let color_view=base_color_lighting() || (frame.integrator.w&REG_INTEGRATOR_STUDIO_CLAY)!=0u;
    if(!color_view && !shading.s.is_hair) {
        let diffuse_albedo=diffuse_quadrature(guide_layers.base) ? guide_specular.directional_albedo : float3(-1.);
        let lighting_view=shading.s.view;
        let base_response=base_albedo<V>(c,guide_layers,lighting_view,guide_specular,diffuse_albedo,1.,precomputed_diffuse);
        let layer=material_layers<V>(c,guide_layers,lighting_view,true,frame.projection.z!=REG_REFLECTIONS_OFF);
        if(!prepared_visibility) visibility=first_hit_visibility<V>(shading);
        let response=visible_albedo(layer.apply(base_response),visibility);
        reflected_diffuse=response.diffuse+response.reflected;
    }
    // Hair has no diffuse/reflected surface-response lobes. Its
    // first-hit albedo is the integral of the Chiang scattering
    // orders, already provided by the uniform-world evaluator.
    let base=guide_layers.base;
    // Dielectric albedo includes transmitted energy, which crosses
    // the coat once.
    var transmitted=float3(0.);
    if(base.transmission_weight>0. && base.base_metalness<1.) {
        let moments=brdf_moments(float2(max(dot(base.geometry_normal,-direction),DENOISE_GUIDE_COSINE_MIN),specular_roughness(base.specular_roughness)));
        let reflected=all(guide_specular.directional_albedo>=float3(0.)) ? guide_specular.directional_albedo : specular_reflectance(guide_specular,moments,internal_reflection_quadrature<V>(base));
        transmitted=guide_layers.throughput*guide_layers.crossing*(float3(1.)-reflected)*base.transmission_weight*(1.-base.base_metalness);
    }
    let albedo=shading.s.is_hair ? strand_world(shading.s.hair0,shading.s.hair1,shading.s.strand,shading.s.geometric,-direction,float3(1.)) : reflected_diffuse+transmitted;
    guide_albedo=float4(clamp(albedo*weight,float3(0.),float3(1.)),1.);
    guide_normal=float4(color_view ? shading.s.normal : c.geometry_normal,0.);
}

// Shared hit evaluation entry for unspecialized callers.
VORK_PATH_HELPER
HitSurface path_hit<V:IVariant,P:IProgram>(DielectricHit hit, float3 direction, float u) {
    return evaluate_path_hit<V,P>(hit,direction,u);
}
// A final-output proof: never apply it to the surface that feeds a lit stage.
Closure final_path_closure<V:IVariant>(Closure c) {
    if (!V.has_scattering) {
        c.base_weight=0.;c.specular_weight=0.;c.coat_weight=0.;
        c.fuzz_weight=0.;c.transmission_weight=0.;c.subsurface_weight=0.;
    }
    return c;
}
// Material evaluation produces RGB. Only prepared closures cross into transport.
struct RgbClosure { Closure value; };
struct SampledClosure { Closure value; };
float reflectance_at(float3 color,float3 basis) { return dot(max(color,float3(0.)),basis); }
Closure sampled_reflectance(Closure c,float3 basis) {
    c.base_color=reflectance_at(c.base_color,basis);
    c.specular_color=reflectance_at(c.specular_color,basis);
    c.transmission_color=reflectance_at(c.transmission_color,basis);
    c.subsurface_color=reflectance_at(c.subsurface_color,basis);
    c.coat_color=reflectance_at(c.coat_color,basis);
    c.fuzz_color=reflectance_at(c.fuzz_color,basis);
    return c;
}
SampledClosure prepare_for_wavelength(RgbClosure rgb) {
    var c=rgb.value;
#ifdef VORK_LIGHT_PATHS
    if(vork_path_wavelength>0.) {
#ifdef VORK_STAGED_CAMERA
        c=sampled_reflectance(c,spectral_factors(0u));
#else
        c=sampled_reflectance(c,spectral_basis(vork_path_wavelength));
#endif
        c.emission_color=path_spectrum(c.emission_color,true);
    }
#endif
    SampledClosure sampled={c};
    return sampled;
}
struct RgbFibre { float4 absorption_roughness; float4 parameters; };
struct SampledFibre { float4 absorption_roughness; float4 parameters; };
SampledFibre prepare_for_wavelength(RgbFibre rgb) {
    SampledFibre sampled={float4(path_spectrum(rgb.absorption_roughness.xyz),
        rgb.absorption_roughness.w),rgb.parameters};
    return sampled;
}
// The scattering vertex's closure; `weight` scales its radiance (Cycles' closure
// pick). Installed proofs are stated here on the transport side of
// `evaluate_path_hit`: every lobe, fibre and boundary branch below
// folds for a scene that installs none. Alpha-masked candidates were already
// rejected during traversal.
RgbClosure path_closure_from_point<V:IVariant,P:IProgram,let separate_table:bool=false,let decode_table:bool=true>(HitSurface h, float3 direction, float u, out float3 geometric, out bool entering, out float weight, out HitSurface shading) {
    let lobe=Lobe(select(P.lobes,LOBE_PICK,0u),u);
#if defined(VORK_QUEUED_PATH) && defined(VORK_MESH_SURFACE_CALLS)
    if(separate_table) {
        if(material_records[material_record(h.v.object)].tag.x==0u)
            h.s=surface_at<V,NoPrograms>(h.v,h.entering,-direction,h.k,lobe);
        else
            h.s=surface_at<V,P,false>(h.v,h.entering,-direction,h.k,lobe);
    } else
#endif
        h.s=surface_at<V,P,decode_table>(h.v,h.entering,-direction,h.k,lobe);
    h.s=installed_surface<V>(h.s);
    h.s.closure=final_path_closure<V>(h.s.closure);
    shading=h;geometric=h.face;entering=h.entering;weight=h.s.weight;
    RgbClosure rgb={h.s.closure};
    return rgb;
}
RgbClosure path_closure<V:IVariant,P:IProgram,let separate_table:bool=false,let decode_table:bool=true>(DielectricHit hit, float3 direction, float u, out float3 geometric, out bool entering, out float weight, out HitSurface shading) {
    // Surface can discard unused HitSurface fields before the helper returns.
    var h=evaluate_path_hit<V,P,true,separate_table,decode_table>(hit,direction,u);
    h.s=installed_surface<V>(h.s);
    h.s.closure=final_path_closure<V>(h.s.closure);
    shading=h;geometric=h.face;entering=h.entering;weight=h.s.weight;
    RgbClosure rgb={h.s.closure};
    return rgb;
}

// Compact non-hair surface point for scatter_surface and its NEE/origin helpers,
// avoiding carrying the 193-word HitSurface across lighting and continuation.
struct ScatterPoint {
    float2 uv;
    uint object;
    float3 world;
    float3 face;
    float3 smooth_normal;
    float4 shadow_offset;
    float3 surface_normal;
    float surface_weight;
    bool thin_walled;
};
float3 receiver_offset(ScatterPoint h,float3 direction) {
    return receiver_offset(h.shadow_offset,h.face,h.smooth_normal,direction,h.thin_walled);
}
float3 path_surface_origin(ScatterPoint h,float3 world,float3 error,float3 direction) {
    let reflection=dot(h.smooth_normal,direction)>0.;
    return surface_ray_origin(world+receiver_offset(h,direction),error,
        select(reflection,h.smooth_normal,h.face),direction);
}
bool path_origin_on_ray(ScatterPoint h,float3 direction) {
#ifdef VORK_METAL_CURVES
    if (objects[h.object].padding.x == ~0u) return false;
#endif
    return all(receiver_offset(h,direction)==float3(0.));
}
float3 path_origin(ScatterPoint h,float3 world,float3 error,float3 direction) {
#ifdef VORK_METAL_CURVES
    // Metal flat-ribbon self-hit filtering runs in CLOSEST_STAGE / SHADOW_STAGE
    // (where curve ray queries already live) so SURFACE_STAGE stays free of
    // inline ray queries (MetalCurveQuery) on every scene.
    if (objects[h.object].padding.x == ~0u) {
        return surface_ray_origin(world, error, direction, direction);
    }
#endif
    return path_surface_origin(h,world,error,direction);
}
float3 pass_through_origin(ScatterPoint h,float3 world,float3 error,float3 direction,bool strand_exit) {
#ifdef VORK_METAL_CURVES
    if (objects[h.object].padding.x == ~0u) return surface_ray_origin(world, error, direction, direction);
#endif
    return surface_ray_origin(world,error,h.face,direction);
}

// Straight pass-throughs use pass_through_origin instead.
float3 receiver_offset(HitSurface h,float3 direction) {
    let internal_solid=!h.entering && !h.s.closure.geometry_thin_walled && h.s.closure.transmission_weight>0.;
    return receiver_offset(h.k.shadow_offset,h.face,h.s.geometric,direction,h.s.closure.geometry_thin_walled,internal_solid);
}
float3 path_surface_origin(HitSurface h,float3 world,float3 error,float3 direction) {
    let reflection=dot(h.s.geometric,direction)>0.;
    return surface_ray_origin(world+receiver_offset(h,direction),error,
        select(reflection,h.s.geometric,h.face),direction);
}

// Whether path_origin leaves world along direction only within the position's
// rounding box: then a connection from that origin to a point on the ray from
// world, and the ray launched from it, test one visibility segment. A smooth-
// surface offset or a strand exit moves it further.
bool path_origin_on_ray(HitSurface h,float3 direction) {
#ifdef VORK_METAL_CURVES
    if (objects[h.v.object].padding.x == ~0u) return false;
#endif
    return !h.s.is_hair && all(receiver_offset(h,direction)==float3(0.));
}

// A fiber scatter is one event across its cross-section. Start the outgoing
// ray beyond this strand, preserving blockers from all other strands.
float3 path_origin(HitSurface h,float3 world,float3 error,float3 direction) {
#ifdef VORK_METAL_CURVES
    // Metal flat-ribbon self-hit filtering runs in CLOSEST_STAGE / SHADOW_STAGE
    // (where curve ray queries already live) so SURFACE_STAGE stays free of
    // inline ray queries (MetalCurveQuery) on every scene.
    if (objects[h.v.object].padding.x == ~0u) {
        return surface_ray_origin(world, error, direction, direction);
    }
#endif
    if (!h.s.is_hair) {
        return path_surface_origin(h,world,error,direction);
    }
    let outward=h.face*select(h.entering,1.,-1.);
#if defined(VORK_NATIVE_CURVES) && !defined(VORK_METAL_CURVES)
    if(objects[h.v.object].padding.x==~0u)
        return curve_strand_origin(path_scene,PathGeometry(path_words,path_hit_buffers),h.v.object,uint(h.v.tangent_metadata.y),world,error,outward,direction);
#endif
    return surface_ray_origin(world,error,outward,direction);
}

// A pass-through keeps the incident ray: a null or submerged crossing, a
// matched interior or a cutout continues along the direction it arrived with,
// from the actual facet by rounding alone. Moving it to a reconstructed surface
// would shift whatever is seen through it. A strand crossing still leaves
// beyond the strand when `strand_exit` (path_origin).
float3 pass_through_origin(HitSurface h,float3 world,float3 error,float3 direction,bool strand_exit) {
#ifdef VORK_METAL_CURVES
    if (objects[h.v.object].padding.x == ~0u) return surface_ray_origin(world, error, direction, direction);
#endif
    return strand_exit && h.s.is_hair ? path_origin(h,world,error,direction) : surface_ray_origin(world,error,h.face,direction);
}

#endif
