import vork_constants;
import openpbr_core;
import dielectric_interface;
import closure;
import variant;
import frame;
__exported import bsdf_microfacet;
__exported import reflection_bsdf;
__exported import bsdf_film;
__exported import bsdf_energy;
// Device lighting prepares view-dependent energy once. Resource-free reflection
// consumers receive the same prepared factor in their retained closure record.
#if (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
float3 transport_metal_compensation(Closure c,float3 view) {
    if(c.base_metalness<=0. || c.specular_roughness==0.) return float3(0.);
    let alpha=microfacet_alpha(c);
    let roughness=c.specular_roughness_anisotropy>0. ? sqrt(sqrt(alpha.x*alpha.y)) : c.specular_roughness;
    let moments=brdf_moments(float2(max(dot(c.geometry_normal,view),.0001),c.specular_roughness)).xy;
    return transport_metal_compensation(c,view,moments,brdf_average_albedo(roughness));
}
// Closure (generated, exactly OpenPBR 1.1.1) is prepended to this shader.
// Lighting consumes values only; texture and material-record reads stay outside the light loop.
// Specular reflectance from Fresnel moments m = (∫(1-f)g, ∫f·g, ∫μ(1-μ)^6·g), f=(1-μ)^5,
// μ = v·h: split-sum LUT entries for environments and finite emitters.
// Dielectric: Schlick, F0 from the modulated IOR, tinted by specular_color. Metal (OpenPBR 1.1.1 §metal): specular_weight × F82-tint Fresnel
// (Kutz et al. 2021) with F0 = base_weight·base_color and F82 tint = specular_color:
// F(μ) = Schlick(F0,μ) − b·μ(1−μ)^6, b = Schlick(F0,μ̄)(1−tint)/(μ̄(1−μ̄)^6), μ̄ = 1/7.
// Material-only Fresnel terms are prepared once, outside the emitter loop.
float3 substrate_color(Closure c) {return c.base_weight*substrate_albedo(c.base_color,c.subsurface_color,c.subsurface_weight,c.subsurface_scatter_anisotropy,c.geometry_thin_walled);}
struct SpecularResponse { float3 dielectric; float3 grazing; float3 metal; float3 correction; float weight; float metalness; float3 directional_albedo; float3 metal_compensation; };
bool internal_reflection_quadrature<V:IVariant>(Closure c) {
    return V.has_solid_transmission && c.transmission_weight>0. && dielectric_ior(c)<1.;
}
// A film can reflect even when the bare substrate is index matched. Its
// receiver and reconstruction guide need the coated directional response.
bool directional_dielectric_response<V:IVariant>(Closure c) {
    return internal_reflection_quadrature<V>(c)
        || (V.has_film && film_coverage(c)>0. && c.base_metalness<1.);
}
bool authored_reflection_quadrature<V:IVariant>(Closure c) {
    return V.has_anisotropy && c.specular_roughness_anisotropy>0.
        || V.has_film && c.thin_film_weight>0.;
}
bool reflection_quadrature<V:IVariant>(Closure c) {
    return internal_reflection_quadrature<V>(c) || authored_reflection_quadrature<V>(c)
        || (c.geometry_thin_walled && c.transmission_weight>0.);
}
// Isotropic internal GGX uses one world estimate or balanced emitter pair per
// camera sample. Complex authored lobes retain their existing local quadrature
// pending separate variance validation.
uint reflection_quadrature_samples<V:IVariant>(Closure c) {
    return authored_reflection_quadrature<V>(c) ? REG_SURFACE_QUADRATURE_SAMPLES : 1u;
}
SpecularResponse specular_response<V:IVariant>(Closure c, float3 view, float3 precomputed_albedo=float3(-1.), bool has_metal_compensation=false, float3 precomputed_metal=float3(0.)) {
    let ior=dielectric_ior(c);
    let f0=float3(fresnel(1.,ior));
    let gltf=dielectric_specular_only(c);
    let grazing=gltf ? float3(gltf_dielectric_grazing(c,ior)) : (any(f0!=float3(0.)) ? c.specular_color : float3(0.));
    var response=SpecularResponse(gltf ? gltf_dielectric_f0(c,ior) : f0*c.specular_color,grazing,
        float3(0.),float3(0.),metal_specular_weight(c),0.,float3(-1.),float3(0.));
    if (ior<1. && dot(refract(-view,c.geometry_normal,1./ior),refract(-view,c.geometry_normal,1./ior))==0.) {
        // At total internal reflection the dielectric reflects all incident energy;
        // Schlick's external-interface F0 cannot describe this boundary.
        response.dielectric=dielectric_reflection_tint(c);
        response.grazing=response.dielectric;
    }
    if (V.metal && c.base_metalness>0.) {
        response.metalness=c.base_metalness;
        response.metal_compensation=has_metal_compensation ? precomputed_metal : transport_metal_compensation(c,view);
        response.metal=c.base_weight*c.base_color;
        if (V.has_tint) {response.correction=metal_edge_correction(response.metal,metal_specular_color(c));}
    }
    if (directional_dielectric_response<V>(c) || (c.base_metalness<1. && c.transmission_weight<1. && c.base_weight>0. && reflection_quadrature<V>(c))) {
        response.directional_albedo=all(precomputed_albedo>=float3(0.)) ? precomputed_albedo : surface_directional_albedo(c,view);
    }
    return response;
}
float3 specular_reflectance(SpecularResponse r,float3 m,bool directional_dielectric) {
    let dielectric=directional_dielectric ? r.directional_albedo : r.dielectric*m.x+r.grazing*m.y;
    if (r.metalness<=0.) { return dielectric; }
    let metal=(1.+r.metal_compensation)*r.weight*max(r.metal*m.x+float3(m.y)-r.correction*m.z,float3(0.));
    return lerp(dielectric,metal,r.metalness);
}
// Exact std/oracle GGX and Lambert response for zero-size emitters. The moment
// response above is used only by approximate LTC/environment integrations.
// View-dependent substrate response, shared by every direction at a vertex.
bool diffuse_quadrature(Closure c) {
    return c.specular_roughness_anisotropy>0. || c.thin_film_weight>0. || (c.geometry_thin_walled && c.transmission_weight>0.);
}
#if (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
float3 direct_diffuse<let allow_quadrature:bool=true>(Closure c, float3 view, float3 directional_albedo=float3(-1.),float reflection_scale=1.) {
    var diffuse=float3(0.);
    if (c.base_weight>0. && c.base_metalness<1. && c.transmission_weight<1.) {
        var albedo=directional_albedo;
        if (any(albedo<float3(0.))) {
            if (allow_quadrature && diffuse_quadrature(c)) {
                albedo=surface_directional_albedo(c,view);
            } else {
                albedo=c.specular_color*dielectric_albedo(max(dot(c.geometry_normal,view),.0001),c.specular_roughness,dielectric_ior(c));
            }
        }
        if (dielectric_specular_only(c)) {
            if (any(directional_albedo<float3(0.)) && !diffuse_quadrature(c)) {
                let m=brdf_moments(float2(max(dot(c.geometry_normal,view),.0001),c.specular_roughness)).xy;
                let eta=dielectric_ior(c);
                albedo=gltf_dielectric_f0(c,eta)*m.x+gltf_dielectric_grazing(c,eta)*m.y;
            }
            albedo=float3(max(albedo.x,max(albedo.y,albedo.z)));
        }
        diffuse=diffuse_brdf(substrate_color(c),1.,c.base_metalness,c.transmission_weight,reflection_scale*albedo);
    }
    return diffuse;
}
#if (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
float3 thin_diffuse<let allow_quadrature:bool=true>(Closure c,float3 view,float3 directional_albedo=float3(-1.),float reflection_scale=1.) {
    if (!c.geometry_thin_walled || c.subsurface_weight<=0.) {return float3(0.);}
    var sheet=c;
    sheet.base_color=substrate_albedo(c.base_color,c.subsurface_color,c.subsurface_weight,c.subsurface_scatter_anisotropy,true,true);
    sheet.subsurface_weight=0.;
    return direct_diffuse<allow_quadrature>(sheet,view,directional_albedo,reflection_scale);
}
float thin_diffuse_probability(Closure c) {
    let substrate=(1.-c.base_metalness)*(1.-c.transmission_weight);
    let reflected=dot(substrate_color(c),REG_LUMINANCE)*substrate+c.fuzz_weight;
    let transmitted=c.geometry_thin_walled ? c.base_weight*dot(c.subsurface_color,REG_LUMINANCE)*c.subsurface_weight*.5*(1.+c.subsurface_scatter_anisotropy)*substrate : 0.;
    return transmitted/max(reflected+transmitted,1e-20);
}
#if (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
float3 direct_brdf_prepared(Closure c, float3 view, float3 light, uint mask, float3 diffuse, float3 metal_compensation,float reflection_scale,
    out float3 h,out float distribution) {
    // Reuse the reflected half vector and GGX distribution in the transport PDF.
    h=0.; distribution=0.;
    let n=c.geometry_normal;
    let nl=max(dot(n,light),0.);
    if (nl<=0.) {return float3(0.);}

    // The lobe mask is dynamic at shared hit-lighting call sites. Do not
    // evaluate Fresnel/GGX only to select it away for diffuse-only transport.
    var specular=float3(0.);
    if((mask&REG_RAY_SPECULAR)!=0u) {
        h=normalize(view+light);
        distribution=microfacet_distribution(c,h);
        let vh=max(dot(view,h),0.);
        let f=surface_reflection(c,vh,metal_compensation);
        specular=f*distribution*microfacet_visibility(c,view,light);
    }
    return (select((mask&REG_RAY_DIFFUSE)!=0u,diffuse,float3(0.))+select((mask&REG_RAY_SPECULAR)!=0u,reflection_scale*specular,float3(0.)))*nl;
}
float3 direct_brdf_prepared(Closure c, float3 view, float3 light, uint mask, float3 diffuse, float3 metal_compensation,float reflection_scale=1.) {
    float3 h; float distribution;
    return direct_brdf_prepared(c,view,light,mask,diffuse,metal_compensation,reflection_scale,h,distribution);
}
float2 specular_quadrature_point(uint i, float2 rotation, uint samples) {
    return frac(rotation+float2((float(i)+.5)/float(samples),float(reversebits(i)>>8u)*(1./16777216.)));
}

// OpenPBR's view-dependent substrate attenuation. Keep isotropic/no-film LUTs
// for the original closure; integrate new responses once before raster lights.
float3 direct_brdf(Closure c, float3 view, float3 light, uint mask, float3 directional_albedo=float3(-1.),float reflection_scale=1.) {
    if (dot(c.geometry_normal,light)<0.) {
        return (mask&REG_RAY_DIFFUSE)!=0u ? thin_diffuse(c,view,directional_albedo,reflection_scale)*(-dot(c.geometry_normal,light)) : float3(0.);
    }
    return direct_brdf_prepared(c,view,light,mask,(mask&REG_RAY_DIFFUSE)!=0u ? direct_diffuse(c,view,directional_albedo,reflection_scale) : float3(0.),(mask&REG_RAY_SPECULAR)!=0u ? transport_metal_compensation(c,view) : float3(0.),reflection_scale);
}

float3 interface_reflection<V:IVariant>(Closure c,float3 view) {
    let cosine=max(dot(c.geometry_normal,view),0.);
    if (V.has_film && c.thin_film_weight>0. && c.thin_film_thickness>0. && dielectric_ior(c)==1. && c.specular_roughness>0.) {
        return surface_directional_albedo(c,view,c.geometry_thin_walled);
    }
    if(c.geometry_thin_walled || dielectric_specular_only(c)) return dielectric_reflectance(c,cosine,c.geometry_thin_walled);
    return film_reflection(c,cosine,float3(fresnel(cosine,dielectric_ior(c))));
}
