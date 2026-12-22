// OpenPBR response for the raster integrator: Fresnel, GGX, coat and fuzz.
import vork_constants;
import openpbr_core;
import frame;
import vork_material_table;
import closure;
import dielectric_interface;
import vork_prelude;
import variant;
__exported import bsdf_response;
// LTC atlas coordinates for live coat and sheen response.
float2 ltc_uv(float2 coordinate, float size=REG_LTC_SIZE) {
    return (clamp(coordinate,float2(0.),float2(1.))*(size-1.)+.5)/size;
}
// World → local frame with X in the plane of the view and normal (LTC fits).
float3x3 ltc_basis(float3 n, float3 view) {
    let fallback=normalize(cross(n,select(abs(n.y)>.99,float3(0.,0.,1.),float3(0.,1.,0.))));
    // Project with the true cosine over |n|²: an interpolated normal a few ulps
    // short of unit length otherwise leaves a residual along n itself. Within
    // rounding of the normal (sin² < 1e-10) the view picks no tangent; the
    // isotropic fit at normal incidence takes any.
    let projected=view-n*(dot(view,n)/dot(n,n));
    let tangent=select(dot(projected,projected)>1e-10*dot(view,view),normalize(projected),fallback);
    return transpose(float3x3(tangent,cross(n,tangent),n));
}
// The quadrature's rotations of this exposure sample: its visibility samples
// (frame.sampling.w) of the render's, as the per-sample estimator rotated it.
// Centroid shading integrates the visibility budget. A receiver already traced
// per sample supplies its exposure-wide index and evaluates just that rotation.
uint quadrature_rotations(uint sample) {return sample==0xffffffffu ? max(frame.sampling.w,1u) : 1u;}
float2 quadrature_rotation(uint j,uint sample,uint count) {
    let rotations=max(frame.sampling.w,1u);
    let index=sample==0xffffffffu ? uint(frame.temporal.x)*rotations+j : sample;
    return sample_2d(uint2(0u),index,count,REG_SAMPLING_STREAM_SURFACE_QUADRATURE);
}
// OpenPBR layering (formulas from the specification's MaterialX reference graph,
// open_pbr_surface.mtlx): fuzz over coat over the base substrate. Evaluated once per
// shaded sample; zero-weight layers leave `base` as the material's own closure.
// The coat multiplies the base three ways. `scale` serves reflected light
// integrated over the hemisphere: the darkening and both crossings, the incident
// one at the mean path. `crossing` serves light from under the base: it crosses
// the coat once, toward the viewer, and none of it returns to the base, so it
// takes no darkening. coat_scale gives either product for one incident direction
// from the retained interface energy, darkening and outgoing path.
struct Layers { Closure base; float3 scale; float3 crossing; float3 darkening; float coat_energy; float coat_path; float transmittance; float throughput; float coat_f0; float fuzz_albedo; float3x3 fuzz_basis; float3x3 fuzz_matrix; bool coat_albedo; };
// OpenPBR 1.1.1 darkening estimates for the whole base under the coat. Its
// albedo is the normal-incidence albedos of its slabs blended by their mix
// weights; a transmitting slab returns none. Its roughness is
// lerp(r_d,r,metalness): an opaque dielectric is the rough substrate under its
// weighted normal reflectance ξF, r_d = lerp(1,r,ξF), and a transmitting one
// has only its interface, r.
float3 coat_base_darkening(Closure c,float exit_fresnel) {
    let amount=c.coat_weight*c.coat_darkening;
    if (amount<=0.) {return float3(1.);}
    let dielectric=(1.-c.transmission_weight)*substrate_color(c);
    let albedo=lerp(dielectric,metal_specular_weight(c)*c.base_weight*c.base_color,c.base_metalness);
    let reflectance=clamp(fresnel(1.,dielectric_ior(c)),0.,1.);
    let opaque=lerp(1.,c.specular_roughness,reflectance);
    let roughness=lerp(lerp(opaque,c.specular_roughness,c.transmission_weight),c.specular_roughness,c.base_metalness);
    return coat_darkening(albedo,roughness,exit_fresnel,c.coat_ior,amount);
}
#if (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
float coat_directional_albedo<V:IVariant=Unspecialized>(Closure c,float3 view) {
    if(!V.has_coat_anisotropy || c.coat_roughness_anisotropy==0.) return dielectric_albedo(max(dot(c.geometry_coat_normal,view),.0001),c.coat_roughness,c.coat_ior);
    let coat=transport_coat_closure(c);
    return bare_directional_albedo<false>(coat,view).x;
}
// The coat and fuzz layers are compiled in only for variants whose materials have them
// (V.layered); dielectric variants compile without the F82 metal path (V.metal).
Layers layers<V:IVariant, let need_fuzz_ltc:bool=true>(Closure c, float3 view, float coat_albedo=-1.) {
    let identity=float3x3(float3(1.,0.,0.),float3(0.,1.,0.),float3(0.,0.,1.));
    var l=Layers(c,float3(1.),float3(1.),float3(1.),1.,0.,1.,1.,0.,0.,identity,identity,coat_albedo>=0.);
    if (V.layered && V.has_coat && c.coat_weight>0.) {
        // Independent std GGX coat: keep the base roughness and IOR unchanged.
        l.coat_f0=fresnel(1.,c.coat_ior);
        let n=c.geometry_coat_normal;let nv=max(dot(n,view),.0001);
        let exit_fresnel=fresnel(nv,c.coat_ior);
        l.transmittance=1.-c.coat_weight*exit_fresnel;
        // Reserve the coat's integrated reflected energy before the substrate.
        // The retained independent method attenuates both external directions.
        l.coat_energy=coat_albedo>=0. ? 1.-coat_albedo : l.transmittance;
        l.coat_path=coat_path(nv,c.coat_ior);
        l.darkening=coat_base_darkening(c,exit_fresnel);
        l.crossing=l.coat_energy*coat_absorption(c.coat_color,c.coat_weight,l.coat_path);
        l.scale=l.coat_energy*l.darkening*coat_absorption(c.coat_color,c.coat_weight,l.coat_path+coat_mean_path(c.coat_ior));
    }
    if (V.layered && V.has_fuzz && c.fuzz_weight>0.) {
        let n=c.geometry_normal;let nv=clamp(dot(n,view),.0001,1.);
        l.fuzz_albedo=fuzz_albedo(nv,c.fuzz_roughness);
        if (need_fuzz_ltc) {
            l.fuzz_basis=ltc_basis(n,view);
            l.fuzz_matrix=fuzz_ltc(nv,c.fuzz_roughness);
            // Zero A marks an absent fit; keep its transform nonsingular.
            if (l.fuzz_matrix[0].x<=0.) {
                l.fuzz_albedo=0.;l.fuzz_matrix=identity;
            }
        }
        l.throughput=1.-c.fuzz_weight*l.fuzz_albedo;
    }
    return l;
}
float fuzz_throughput<V:IVariant>(Closure c, float3 view) {
    if (!V.layered || !V.has_fuzz || c.fuzz_weight<=0.) {return 1.;}
    let nv=clamp(dot(c.geometry_normal,view),.0001,1.);
    return 1.-c.fuzz_weight*fuzz_albedo(nv,c.fuzz_roughness);
}
// Compact layer weights for path transport and photon gather, avoiding
// Layers' embedded Closure copy and fuzz LTC matrices.
struct TransportLayers {
    float3 darkening;
    float coat_energy;
    float coat_path;
    float throughput;
    float fuzz_albedo;
    bool coat_albedo;
};
TransportLayers transport_layers<V:IVariant=Unspecialized, let check_fuzz_fit:bool=false>(Closure c, float3 view, float coat_albedo) {
    TransportLayers l={float3(1.),1.,0.,1.,0.,coat_albedo>=0.};
    if (V.layered && V.has_coat && c.coat_weight>0.) {
        let nv=max(dot(c.geometry_coat_normal,view),.0001);
        let exit_fresnel=fresnel(nv,c.coat_ior);
        let transmittance=1.-c.coat_weight*exit_fresnel;
        l.coat_energy=coat_albedo>=0. ? 1.-coat_albedo : transmittance;
        l.coat_path=coat_path(nv,c.coat_ior);
        l.darkening=coat_base_darkening(c,exit_fresnel);
    }
    if (V.layered && V.has_fuzz && c.fuzz_weight>0.) {
        let nv=clamp(dot(c.geometry_normal,view),.0001,1.);
        l.fuzz_albedo=fuzz_albedo(nv,c.fuzz_roughness);
        if (check_fuzz_fit && fuzz_coefficient(nv,c.fuzz_roughness,float2(0.,0.))<=0.) {
            l.fuzz_albedo=0.;
        }
        l.throughput=1.-c.fuzz_weight*l.fuzz_albedo;
    }
    return l;
}
float3 transport_coat_scale(TransportLayers l, Closure c, float3 direction, bool transmitted) {
    if (c.coat_weight<=0.) {return float3(1.);}
    let ni=dot(c.geometry_coat_normal,direction);
    let energy=l.coat_albedo ? l.coat_energy : l.coat_energy*coat_transmission(c.coat_weight,ni,c.coat_ior);
    if (transmitted) {return energy*coat_absorption(c.coat_color,c.coat_weight,l.coat_path);}
    return energy*l.darkening*coat_absorption(c.coat_color,c.coat_weight,l.coat_path+coat_path(max(ni,0.),c.coat_ior));
}
float3 transport_coat_crossing(TransportLayers l, Closure c) {
    if (c.coat_weight<=0.) {return float3(1.);}
    return l.coat_energy*coat_absorption(c.coat_color,c.coat_weight,l.coat_path);
}
// The base response multiplier for light arriving from `direction`. The base
// event decides the product: reflected light is `scale` with the incident
// crossing's own path, `transmitted` light (from under the base) is `crossing`.
// The coat normal only measures the path; it may disagree with the base normal
// about which side a direction is on.
float3 coat_scale(Layers l,Closure c,float3 direction,bool transmitted) {
    if (c.coat_weight<=0.) {return float3(1.);}
    let ni=dot(c.geometry_coat_normal,direction);
    let energy=l.coat_albedo ? l.coat_energy : l.coat_energy*coat_transmission(c.coat_weight,ni,c.coat_ior);
    if (transmitted) {return energy*coat_absorption(c.coat_color,c.coat_weight,l.coat_path);}
    return energy*l.darkening*coat_absorption(c.coat_color,c.coat_weight,l.coat_path+coat_path(max(ni,0.),c.coat_ior));
}
// OpenPBR emitted radiance, shared by visible surfaces and light samples. The
// reference graph tints emission under the coat by coat_color at normal
// incidence; the outgoing path carries that tint to other angles.
float3 surface_emission(Closure c,Layers l) {
    if (c.coat_weight>0. && c.coat_weight<1. && any(c.coat_color!=float3(1.))) {
        // Emission is a coverage mix: uncovered radiance plus covered radiance
        // after Fresnel loss and absorption. Multiplying two weighted factors
        // would charge the uncovered part for absorption as well.
        let uncovered=1.-c.coat_weight;
        let tint=coat_absorption(c.coat_color,1.,2.*l.coat_path);
        let transmission=uncovered+(l.transmittance-uncovered)*tint;
        return c.emission_color*c.emission_luminance*l.throughput*transmission;
    }
    return c.emission_color*c.emission_luminance*l.transmittance*l.throughput*coat_absorption(c.coat_color,c.coat_weight,2.*l.coat_path);
}
// Zeltner, Burley & Chiang 2022 LTC fit data, shared with Cycles (see
// src/ltc/README.md). Three 32² planes in the amplitude texture's blue channel.
float fuzz_coefficient(float nv, float roughness, float2 tile) {
    let uv=(ltc_uv(float2(nv,roughness),REG_LTC_SIZE*.5)+tile)*.5;
    return ltc_fit(uv).z;
}
float fuzz_albedo(float nv, float roughness) {
    return fuzz_coefficient(nv,roughness,float2(0.,1.));
}
float3x3 fuzz_ltc(float nv, float roughness) {
    let a=fuzz_coefficient(nv,roughness,float2(0.,0.));
    let b=fuzz_coefficient(nv,roughness,float2(1.,0.));
    return float3x3(float3(a,0.,0.),float3(0.,a,0.),float3(b,0.,1.));
}
// Coat (dielectric GGX reflection) and fuzz for one zero-size emitter.
float3 layer_direct<V:IVariant>(Layers l, Closure c, float3 view, float3 light, uint mask, float diffuse_scale=1.) {
    // Coat is a specular lobe; fuzz (sheen) is diffuse, as in Blender light linking.
    var result=float3(0.);
    if (V.has_coat && c.coat_weight>0. && (mask&REG_RAY_SPECULAR)!=0u) {
        let n=c.geometry_coat_normal;let h=normalize(view+light);
        let nl=max(dot(n,light),0.);
        if (nl>0.) {
            let coat=transport_coat_closure(c);
            result+=l.throughput*c.coat_weight*fresnel(max(dot(view,h),0.),c.coat_ior)
                *microfacet_distribution(coat,h)*microfacet_visibility(coat,view,light)*nl;
        }
    }
    if (V.has_fuzz && c.fuzz_weight>0. && (mask&REG_RAY_DIFFUSE)!=0u) {
        // The sheen LTC: D(ω) = D_o(M⁻¹ω)·|M⁻¹|/‖M⁻¹ω‖³ for a unit ω.
        let o=mul(mul(light,l.fuzz_basis),l.fuzz_matrix);let len2=dot(o,o);
        result+=diffuse_scale*c.fuzz_weight*c.fuzz_color*l.fuzz_albedo*max(o.z,0.)/REG_PI*pow(l.fuzz_matrix[0].x/len2,2.);
    }
    return result;
}
// Fuzz over (coat over base) for light from `direction`: base·scale·throughput
// + coat·throughput + fuzz, where `layer` already holds coat·throughput + fuzz.
// For a base response whose lobes share the shading normal (direct_brdf):
// below it the response is a thin sheet's transmitted diffuse light.
float3 layered(Layers l, Closure c, float3 direction, float3 base, float3 layer) {
    return l.throughput*coat_scale(l,c,direction,dot(c.geometry_normal,direction)<=0.)*base+layer;
}

// Transport interface shared by ray integrators. Values include the projected
// cosine; PDFs are solid-angle densities. Mixture sampling always evaluates the
// selected lobe with its selection probability, preserving per-event visibility.
struct BsdfSample { float3 direction; float3 weight; float pdf; uint event; float mass; };
bool transport_tir(Closure c, float3 view) {
    if (c.geometry_thin_walled) {return false;}
    let d=refract(-view,c.geometry_normal,1./dielectric_ior(c));
    return dot(d,d)==0.;
}
// The three base probabilities are conditional on not selecting the coat.
// Keep their interface Fresnel branching separate from the independent layer.
float3 transport_probabilities(Closure c, float3 view, out float coat_probability) {
    var diffuse=max(dot(c.base_color,REG_LUMINANCE)*c.base_weight*(1.-c.base_metalness)*(1.-c.transmission_weight)+c.fuzz_weight,0.);
    if (c.subsurface_weight>0.) {
        diffuse=max(dot(c.base_weight*lerp(c.base_color,c.subsurface_color,c.subsurface_weight),REG_LUMINANCE)*(1.-c.base_metalness)*(1.-c.transmission_weight)+c.fuzz_weight,0.);
    }
    let tir=c.specular_roughness==0. && transport_tir(c,view);
    let transmission=max(c.transmission_weight*(1.-c.base_metalness),0.);
    // Fresnel-weight transmitting surfaces without removing rough-interface
    // support across the macro-normal critical angle (microfacets may transmit).
    let cosine=max(dot(c.geometry_normal,view),0.);
    float3 single;
    let interface_f=dielectric_reflectance(c,cosine,c.geometry_thin_walled,single);
    var f=dot(interface_f,REG_LUMINANCE);
    let reflected=c.geometry_thin_walled ? dot(lerp(single,interface_f,c.transmission_weight),REG_LUMINANCE) : f;
    if (c.specular_roughness>0.) {f=clamp(f,.05,.95);}
    // Reserve samples in proportion to reflected energy for opaque dielectrics
    // too. Treating specular_weight=1 as unit reflectance wastes most paths on
    // the ~4% interface of ordinary paint/plastic. Metals retain full support
    // for the colored F82 lobe. The existing rough-transmission support floor
    // below is separate from this reflection-energy estimate.
    let dielectric=reflected*max(dot(dielectric_reflection_tint(c),REG_LUMINANCE),0.);
    let coat=c.coat_weight>0. ? c.coat_weight*fresnel(max(dot(c.geometry_coat_normal,view),0.),c.coat_ior) : 0.;
    let reflection=max(lerp(dielectric,metal_specular_weight(c),c.base_metalness),0.)+select(tir,transmission,0.);
    let refractive=select(tir,0.,transmission*(1.-f));
    let total=diffuse+reflection+refractive;
    coat_probability=coat/max(total+coat,1e-20);
    return select(total>0.,float3(diffuse,reflection,refractive)/max(total,1e-20),float3(0.));
}
float3 transport_probabilities(Closure c, float3 view) {
    float coat_probability;return transport_probabilities(c,view,coat_probability);
}
// Retain direction-independent transport work across sampling and both NEE
// strategies. Directional response and joint event PDFs stay with each query.
// Couple the unescaped flux on both sides with a separable reciprocal lobe.
// Optical phase space has measure n^2 cos(theta) dOmega. Consequently the
// opposite hemisphere contributes eta^2 times its mean deficit to the split.
struct GlassReturn { float probability; float reflect_probability; float3 sheet_reflectance; float3 normalization; };
float glass_deficit(Closure c,float3 direction,float eta) {
    if (c.specular_roughness_anisotropy>0.) {
        return brushed_directional_deficit(mul(direction,microfacet_frame(c)),c.specular_roughness,
            c.specular_roughness_anisotropy,eta,c.geometry_thin_walled);
    }
    let mu=abs(dot(c.geometry_normal,direction));
    let energy=dielectric_directional_terms(mu,c.specular_roughness,eta);
    return c.geometry_thin_walled ? energy.z : energy.y;
}
#ifndef VORK_NO_FILM
// Each atlas texel stores four coefficients of the loss on a GGX VNDF draw:
// D = E[1 - R] + E[(1 - F) (R - T)], with R/T the Smith escape weights.
// The bake integrates geometry against the linear Fresnel basis. Only the
// optical values at the knots depend on the film's index, thickness or colour.
float film_ior_knot(uint index) {
    let last=REG_COATED_FILM_IOR-1u;
    return index<REG_COATED_FILM_IOR_HALF
        ? REG_COATED_FILM_IOR_KNOTS[index] : 1.-REG_COATED_FILM_IOR_KNOTS[last-index];
}
void film_ior_weights(float eta,out uint first,out float4 weights) {
    let q=eta/(1.+eta);
    let low=min(q,1.-q);
    uint i=0u;
    [loop] while(i<REG_COATED_FILM_IOR_HALF-2u && low>REG_COATED_FILM_IOR_KNOTS[i+1u]) ++i;
    let interval=q<=.5 ? i : (REG_COATED_FILM_IOR-2u)-i;
    first=min(max(interval,1u)-1u,REG_COATED_FILM_IOR-4u);
    let knots=float4(film_ior_knot(first),film_ior_knot(first+1u),
        film_ior_knot(first+2u),film_ior_knot(first+3u));
    // Cubic interpolation resolves the change in masked transmission close
    // to index matching. These weights are shared by the directional and
    // mean lookups, so averaging commutes with IOR interpolation.
    let d=q-knots;
    let a=knots.x-knots.yzw;
    let b=knots.y-knots.xzw;
    let c=knots.z-knots.xyw;
    let e=knots.w-knots.xyz;
    weights=float4(d.y*d.z*d.w/(a.x*a.y*a.z),d.x*d.z*d.w/(b.x*b.y*b.z),
        d.x*d.y*d.w/(c.x*c.y*c.z),d.x*d.y*d.z/(e.x*e.y*e.z));
}
struct FilmDeficitLookup {
    float3 inverse_extent;
    float roughness;
    float anisotropy;
    float grazing_anisotropy;
    uint ior_first;
    float4 ior_weights;
    float mu;
    float grazing_mu;
    float grazing_mean_scale;
    float grazing_tail;
    float grazing_tail_mean;
    float azimuth;
};
FilmDeficitLookup film_deficit_lookup(Closure c, float3 direction) {
    let local=abs(mul(direction,microfacet_frame(c)));
    let azimuth=any(local.xy!=float2(0.)) ? atan2(local.y,local.x) : 0.;
    uint first;float4 weights;
    film_ior_weights(dielectric_ior(c),first,weights);
    let mu=saturate(local.z);
    let roughness=saturate(c.specular_roughness);
    let alpha=specular_alpha(roughness);
    let floor_alpha=specular_alpha(0.);
    let roughness_intervals=float(REG_COATED_FILM_ROUGHNESS-1u);
    let first_rough=1./roughness_intervals;
    let first_rough_alpha=first_rough*first_rough;
    let grazing_end=float(REG_COATED_FILM_GRAZING_END_ROW);
    let mu_intervals=float(REG_COATED_FILM_MU-1u);
    let anisotropy_intervals=float(REG_COATED_FILM_ANISOTROPY-1u);
    var row=roughness*roughness_intervals;
    var normalized_mu=mu;
    var grazing_anisotropy=0.;
    var grazing_mu=0.;
    var grazing_mean_scale=0.;
    var grazing_tail=1.;
    var grazing_tail_mean=0.;
    if(row<grazing_end) {
        if(alpha<first_rough_alpha) row=(alpha-floor_alpha)/(first_rough_alpha-floor_alpha);
        // Align narrow GGX lobes in x=mu/(25*alpha) before blending.
        // The fit at roughness .2 uses x=mu and the ordinary cosine grid.
        // The minor GGX axis can hit the alpha floor before the major
        // one. Use the actual axes so that changing the physical aspect
        // ratio does not shift or average away the grazing peak.
        let axes=microfacet_alpha(c);
        let grazing_limit=float(REG_COATED_FILM_GRAZING_LIMIT);
        let grazing_scale=float(REG_COATED_FILM_GRAZING_SCALE);
        let width=min(grazing_limit*sqrt(.5*dot(axes,axes)),1.);
        grazing_anisotropy=anisotropy_intervals*(1.-sqrt(saturate(axes.y/axes.x)));
        normalized_mu=saturate(mu/width);
        let scale=grazing_scale/grazing_limit;
        let ratio=scale/(scale+normalized_mu);
        let limit_ratio=grazing_scale/(grazing_scale+grazing_limit);
        grazing_mu=mu_intervals*saturate((1.-ratio*ratio)/(1.-limit_ratio*limit_ratio));
        // Use the inverse-square GGX tail beyond x=1. Its projected
        // integral is the last directional knot times 2*width^2*log(1/width).
        let tail_ratio=width/max(width,mu);
        grazing_tail=tail_ratio*tail_ratio;
        grazing_mean_scale=width*width;
        grazing_tail_mean=-2.*grazing_mean_scale*log(width);
    }
    return FilmDeficitLookup(1./scattering_fit_extent(),row,
        saturate(c.specular_roughness_anisotropy)*anisotropy_intervals,grazing_anisotropy,first,weights,
        pow(normalized_mu,2./float(REG_COATED_FILM_MU_MEASURE_POWER))*mu_intervals,grazing_mu,grazing_mean_scale,grazing_tail,grazing_tail_mean,azimuth*(2.*float(REG_COATED_FILM_AZIMUTH_SPANS)/REG_PI));
}
float3 film_deficit_tile(FilmDeficitLookup fit,uint ior,uint aniso,uint group) {
    let tile=(ior*REG_COATED_FILM_ANISOTROPY+aniso)*REG_COATED_FILM_GROUPS+group;
    return float3((tile%REG_COATED_FILM_COLUMNS)*REG_COATED_FILM_TILE_WIDTH,
        (tile/REG_COATED_FILM_COLUMNS%REG_COATED_FILM_ROWS)*REG_COATED_FILM_ROUGHNESS,
        REG_SCATTERING_FIT_BASE_DEPTH+(tile/REG_COATED_FILM_TILES_PER_SLAB)*REG_COATED_FILM_AZIMUTH)+.5;
}
float4 film_deficit_sample(FilmDeficitLookup fit,float3 tile,float column,float row,float plane) {
    return scattering_fits.SampleLevel(env_sampler,
        (tile+float3(column,row,plane))*fit.inverse_extent,0.);
}
float4 film_deficit_texel<let mean:bool,let grazing:bool>(FilmDeficitLookup fit,float3 tile,float plane) {
    let grazing_end=float(REG_COATED_FILM_GRAZING_END_ROW);
    let mean_column=float(REG_COATED_FILM_MU);
    let row=grazing ? min(fit.roughness,grazing_end-1.) : max(fit.roughness,grazing_end);
    let column=mean ? mean_column : (grazing ? fit.grazing_mu : fit.mu);
    let value=film_deficit_sample(fit,tile,column,row,plane);
    if(!grazing && fit.roughness>=grazing_end) return value;
    if(!mean) return value*fit.grazing_tail;
    let tail=film_deficit_sample(fit,tile,mean_column,row,float(REG_COATED_FILM_TAIL_PLANE));
    return value*fit.grazing_mean_scale+tail*fit.grazing_tail_mean;
}
// Mean terms integrate the same angular interpolant as directional terms.
[noinline]
float4 film_deficit_patch<let mean:bool,let grazing:bool>(FilmDeficitLookup fit,float3 tile) {
    let anisotropy=grazing ? fit.grazing_anisotropy : fit.anisotropy;
    if(mean || anisotropy==0.) return film_deficit_texel<mean,grazing>(fit,tile,0.);
    let sector=min(uint(fit.azimuth),REG_COATED_FILM_AZIMUTH_SPANS-1u);
    let t=saturate(fit.azimuth-float(sector));
    let s=1.-t;
    let plane=float(sector*3u);
    let a=film_deficit_texel<false,grazing>(fit,tile,plane);
    let b=film_deficit_texel<false,grazing>(fit,tile,plane+1.);
    let c=film_deficit_texel<false,grazing>(fit,tile,plane+2.);
    let d=film_deficit_texel<false,grazing>(fit,tile,plane+3.);
    return (s*s*s)*a+(3.*s*s*t)*b+(3.*s*t*t)*c+(t*t*t)*d;
}
float4 film_deficit_index<let mean:bool,let grazing:bool>(FilmDeficitLookup fit,uint ior,uint group) {
    let anisotropy=grazing ? fit.grazing_anisotropy : fit.anisotropy;
    let lo=min(uint(anisotropy),REG_COATED_FILM_ANISOTROPY-2u);
    let t=anisotropy-float(lo);
    let a=film_deficit_patch<mean,grazing>(fit,film_deficit_tile(fit,ior,lo,group));
    if(t==0.) return a;
    let b=film_deficit_patch<mean,grazing>(fit,film_deficit_tile(fit,ior,lo+1u,group));
    return lerp(a,b,t);
}
float4 film_deficit_ior_sum<let mean:bool,let grazing:bool>(FilmDeficitLookup fit,uint group) {
    var result=float4(0.);
    [loop] for(uint i=0u;i<4u;i++) {
        let weight=fit.ior_weights[i];
        if(abs(weight)>1e-6) result+=weight*film_deficit_index<mean,grazing>(fit,fit.ior_first+i,group);
    }
    return result;
}
float4 film_deficit_coefficients<let mean:bool>(FilmDeficitLookup fit,uint group) {
    let grazing_end=float(REG_COATED_FILM_GRAZING_END_ROW);
    if(fit.roughness>=grazing_end) return film_deficit_ior_sum<mean,false>(fit,group);
    let grazing=film_deficit_ior_sum<mean,true>(fit,group);
    let last_grazing=grazing_end-1.;
    if(fit.roughness<=last_grazing) return grazing;
    let rough=film_deficit_ior_sum<mean,false>(fit,group);
    return lerp(grazing,rough,fit.roughness-last_grazing);
}
float film_facet_cosine(float u,float eta) {
    let low=u*u;
    return eta<1. ? sqrt(max(1.-eta*eta*(1.-low*low),0.)) : low;
}
// Integral of the unit-mean Airy transmission over phase with fixed
// interface amplitudes. Reduce the end phase before evaluating atan.
float2 film_transmission_phase_integral(float phase,float2 product) {
    let periods=floor((phase+REG_PI)/REG_TAU);
    let reduced=phase-periods*REG_TAU;
    let angle=.5*reduced;
    return periods*REG_TAU+2.*atan2((1.-product)*sin(angle),(1.+product)*cos(angle));
}
[noinline]
float3 film_return_transmission(Closure c,float u,float eta) {
    let cosine=film_facet_cosine(u,eta);
    let transmission=1.-dielectric_reflectance(c,cosine,false);
    if(vork_path_wavelength<=0.) return transmission;

    // Monochromatic fringes can run faster than the angular knots. Average
    // the Airy transmission across the knot footprint, holding the slowly
    // varying interface amplitudes at the centre. The main lobes still use
    // exact point Fresnel. RGB already averages wavelengths in its observer.
    let lower=film_facet_cosine(max(0.,u-.65/15.),eta);
    let upper=film_facet_cosine(min(1.,u+.65/15.),eta);
    let film_ior2=c.thin_film_ior*c.thin_film_ior;
    let centre2=film_ior2-1.+cosine*cosine;
    if(centre2<=0.) return transmission;
    let lower2=max(0.,film_ior2-1.+lower*lower);
    let upper2=max(0.,film_ior2-1.+upper*upper);
    let scale=2.*REG_TAU*1000.*c.thin_film_thickness/vork_path_wavelength;
    let phase0=scale*sqrt(lower2);
    let phase1=scale*sqrt(upper2);
    let span=phase1-phase0;
    if(!(span>1.) || !isfinite(span)) return transmission;
    let cf=sqrt(centre2)/c.thin_film_ior;
    let cb=sqrt(max(0.,1.-(1.-cosine*cosine)/(eta*eta)));
    let f=film_interface(cosine,eta,c.thin_film_ior,cf,cb);
    let product=clamp(f.r12*f.r23,float2(-.999999),float2(.999999));
    let dc=(1.-f.r12*f.r12)*(1.-f.r23*f.r23)/(1.-product*product);
    let integral=film_transmission_phase_integral(phase1,product)
        -film_transmission_phase_integral(phase0,product);
    let filtered=.5*dot(dc,integral/span);
    let bare=1.-fresnel(cosine,eta);
    let coating=lerp(bare,saturate(filtered),film_coverage(c));
    return lerp(transmission,float3(coating),saturate((span-1.)*.5));
}
[noinline]
void film_glass_deficits(Closure c,float3 direction,bool directional,bool mean,
    out float3 deficit,out float3 average) {
    let eta=dielectric_ior(c);
    let fit=film_deficit_lookup(c,direction);
    deficit=float3(0.);
    average=float3(0.);
    [loop] for(uint group=0u;group<4u;group++) {
        let direction_loss=directional ? film_deficit_coefficients<false>(fit,group) : float4(0.);
        let mean_loss=mean ? film_deficit_coefficients<true>(fit,group) : float4(0.);
        [loop] for(uint i=0u;i<4u;i++) {
            let knot=group*4u+i;
            var transmission=float3(1.);
            if(knot!=0u) {
                // The angle in the lower-index medium resolves the
                // square-root cusp on the transmitting side of the TIR edge.
                transmission=film_return_transmission(c,float(knot)/15.,eta);
            }
            deficit+=direction_loss[i]*transmission;
            average+=mean_loss[i]*transmission;
        }
    }
    deficit=saturate(deficit);
    average=saturate(average);
}
#endif
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
GlassReturn glass_return(Closure c,float3 view) {
    GlassReturn result={};
    let eta=dielectric_ior(c);
    if (c.transmission_weight<=0. || c.base_metalness>=1. || c.specular_roughness==0. || eta==1.) return result;
#ifndef VORK_NO_FILM
    if (!c.geometry_thin_walled && film_coverage(c)>0.) {
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
        float3 deficit=float3(0.), same=float3(0.), other=float3(0.), budget=float3(0.);
        [loop] for(uint side=0u;side<2u;++side) {
            float3 d, a;
            let side_c=side==0u ? c : exiting_closure(c,-c.geometry_normal);
            film_glass_deficits(side_c,side==0u ? view : -view,side==0u,true,d,a);
            if (side==0u) {
                deficit=d; same=a;
                budget=c.transmission_weight*(1.-c.base_metalness)*deficit;
                result.probability=min(dot(budget,REG_LUMINANCE),.99);
                if (result.probability<=0.) return result;
            } else {
                other=a;
            }
        }
#else
        float3 deficit,same;
        film_glass_deficits(c,view,true,true,deficit,same);
        let budget=c.transmission_weight*(1.-c.base_metalness)*deficit;
        result.probability=min(dot(budget,REG_LUMINANCE),.99);
        if (result.probability<=0.) return result;
        float3 unused,other;
        let reverse=exiting_closure(c,-c.geometry_normal);
        film_glass_deficits(reverse,-view,false,true,unused,other);
#endif
        let total=same+eta*eta*other;
        result.normalization=budget/max(total,float3(1e-20));
        result.reflect_probability=saturate(dot(result.normalization*same,REG_LUMINANCE)/dot(budget,REG_LUMINANCE));
        return result;
    }
#endif
    let deficit=glass_deficit(c,view,eta);
    float same,other;
    if (c.specular_roughness_anisotropy>0.) {
        let means=brushed_mean_deficits(c.specular_roughness,c.specular_roughness_anisotropy,eta,c.geometry_thin_walled);
        same=means.x;other=means.y;
    } else {
        same=dielectric_mean_deficit(c.specular_roughness,eta,c.geometry_thin_walled);
        other=c.geometry_thin_walled ? same : dielectric_mean_deficit(c.specular_roughness,1./eta,false);
    }
    let budget=c.transmission_weight*(1.-c.base_metalness)*deficit;
    if (same<=0. || budget<=0.) return result;
    result.probability=min(budget,.99);
    if (c.geometry_thin_walled) {
        if (dielectric_specular_only(c)) {
            result.sheet_reflectance=dielectric_reflectance(c,2./3.,true);
            result.reflect_probability=dot(result.sheet_reflectance,REG_LUMINANCE);
        } else {
            result.reflect_probability=sheet_reflectance(fresnel(2./3.,eta));
            result.sheet_reflectance=result.reflect_probability;
        }
        result.normalization=budget/same;
    } else {
        let total=same+eta*eta*other;
        result.reflect_probability=same/total;
        result.normalization=budget/total;
    }
    return result;
}
struct TransportPreparation { GlassReturn glass; float3 probabilities; float coat_probability; float3 diffuse; float3 thin_diffuse; float3 directional_albedo; float coat_albedo; float3 metal_compensation; float3 smooth_normal; float bump_alpha_squared; float3 interface_normal; };
// Rotate an invalid mapped interface normal toward the incident face until
// its mirror ray is above that face (Cycles' geometric reflection criterion).
// In the face-normal plane R.z=Iz*cos(2 theta)+Ix*sin(2 theta). Solve the
// half-angle directly, avoiding an iterative blend or a material roughness floor.
float3 transport_valid_interface_normal(float3 normal,float3 geometric,float3 view) {
    let iz=dot(view,geometric);if (iz<=0.) {return normal;}
    // Reflection is invariant under n -> -n, but the visible-normal density
    // and refraction require the incident-facing orientation of that plane.
    if (dot(normal,geometric)<0.) {normal=-normal;}
    let threshold=min(.9*iz,.01);
    if (dot(normal,view)>0. && dot(reflect(-view,normal),geometric)>=threshold) {return normal;}
    let tangent=normal-geometric*dot(normal,geometric);let tangent_squared=dot(tangent,tangent);
    if (tangent_squared<=0.) {return geometric;}
    let axis=tangent*rsqrt(tangent_squared);let ix=dot(view,axis);let length_squared=ix*ix+iz*iz;
    let cosine_squared=clamp(.5*(1.+(iz*threshold-ix*sqrt(max(length_squared-threshold*threshold,0.)))/length_squared),0.,1.);
    return sqrt(1.-cosine_squared)*axis+sqrt(cosine_squared)*geometric;
}
Closure transport_interface_closure(Closure c, TransportPreparation prepared) {
    c.geometry_normal=prepared.interface_normal;return c;
}
#if (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
TransportPreparation transport_prepare<V:IVariant=Unspecialized>(Closure c, float3 view, bool coat_albedo, float3 smooth_normal, float3 geometric) {
#ifdef VORK_BASE_SURFACE
    c.coat_weight=0.; c.fuzz_weight=0.; c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.; c.transmission_weight=0.; c.subsurface_weight=0.;
#elif defined(VORK_NO_FILM)
    c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.;
#endif
    // Directional coat reflectance is view-local, just like the diffuse budget.
#ifdef VORK_BASE_SURFACE
    let coat=coat_albedo ? 0. : -1.;
#else
    let coat=coat_albedo ? (V.has_coat && c.coat_weight>0. ? c.coat_weight*coat_directional_albedo<V>(c,view) : 0.) : -1.;
#endif
    let shading_normal=c.geometry_normal;
    let deviation=abs(dot(smooth_normal,shading_normal));
    // Estevez, Lecocq & Stein (Ray Tracing Gems, ch. 12), Eq. 2.
    let bump_alpha_squared=clamp((1.-deviation*deviation)/max(8.*deviation*deviation,1e-20),0.,1.);
    c.geometry_normal=transport_valid_interface_normal(shading_normal,geometric,view);
    float coat_probability;let probabilities=transport_probabilities(c,view,coat_probability);
#ifdef VORK_BASE_SURFACE
    GlassReturn glass={};
#else
    let glass=glass_return(c,view);
#endif
    var directional_albedo=float3(-1.);
    if (diffuse_quadrature(c) && c.base_weight>0. && c.base_metalness<1. && c.transmission_weight<1.) {
        directional_albedo=surface_directional_albedo(c,view);
    }
    let diffuse=direct_diffuse<false>(c,view,directional_albedo);
#ifdef VORK_BASE_SURFACE
    let back_diffuse=float3(0.);
#else
    let back_diffuse=thin_diffuse<false>(c,view,directional_albedo);
#endif
    return TransportPreparation(glass,probabilities,coat_probability,diffuse,back_diffuse,directional_albedo,coat,transport_metal_compensation(c,view),smooth_normal,bump_alpha_squared,c.geometry_normal);
}
TransportPreparation transport_prepare<V:IVariant=Unspecialized>(Closure c, float3 view, bool coat_albedo=false) {
    // Closure-only queries have no separate face: retain the authored interface.
    return transport_prepare<V>(c,view,coat_albedo,c.geometry_normal,c.geometry_normal);
}
// Bump shadowing changes the diffuse response, not its cosine proposal/PDF.
// Use the original smooth normal, independently of the coat's authored normal.
float transport_bump_shadow(Closure c, float3 direction, TransportPreparation prepared) {
    let cosine=dot(prepared.smooth_normal,direction);
    // Prevent diffuse/fuzz energy leaking across disagreeing smooth/mapped hemispheres.
    if (cosine*dot(prepared.smooth_normal,c.geometry_normal)*dot(c.geometry_normal,direction)<0.) {return 0.;}
    // Unmapped surfaces have no bump shadowing, including the grazing limit.
    if (prepared.bump_alpha_squared==0.) {return 1.;}
    let mu=abs(cosine);
    return mu>0. ? 2.*mu/(mu+sqrt(prepared.bump_alpha_squared+(1.-prepared.bump_alpha_squared)*mu*mu)) : 0.;
}
// A rough interface shares one visible microfacet between Fresnel branches.
// Choosing the event before the microfacet wastes most grazing/exiting samples
// on total internal reflection and gives the remaining paths large weights.
bool transport_shared_interface(Closure c) {
    return transport_rough_transmission(c) && c.transmission_weight>0. && c.base_metalness<1.;
}
float transport_interface_reflection(Closure c,float3 view,float3 h) {
    let f=dot(dielectric_reflectance(c,max(dot(view,h),0.),c.geometry_thin_walled),REG_LUMINANCE);
    let reflection=max(lerp(f*max(dot(dielectric_reflection_tint(c),REG_LUMINANCE),0.),metal_specular_weight(c),c.base_metalness),0.);
    let transmission=max(c.transmission_weight*(1.-c.base_metalness)*(1.-f),0.);
    return reflection+transmission>0. ? reflection/(reflection+transmission) : 0.;
}
// Fold the reflected lobe through the sheet's tangent plane. This is its
// own inverse and preserves solid angle, so transmission uses the reflection
// Jacobian and the same visible microfacet. When h=n the ray continues at -view.
float3 transport_transmission_half(Closure c,float3 view,float3 direction) {
    let n=c.geometry_normal;
    let h=normalize(view+(c.geometry_thin_walled ? reflect(direction,n) : dielectric_ior(c)*direction));
    return dot(n,h)<0. ? -h : h;
}
float3 transport_transmission_direction(Closure c,float3 view,float3 h) {
    return c.geometry_thin_walled ? reflect(reflect(-view,h),c.geometry_normal) : refract(-view,h,1./dielectric_ior(c));
}
float transport_transmission_probability(Closure c,float3 view,float3 direction,float3 probabilities) {
    if (!transport_shared_interface(c)) {return probabilities.z;}
    let h=transport_transmission_half(c,view,direction);
    return (1.-probabilities.x)*(1.-transport_interface_reflection(c,view,h));
}
// Joint event/direction density. Path visibility and light contribution are
// event-specific, so MIS must compare the selected event's density rather
// than the sum of overlapping diffuse and glossy sampling distributions.
// The coat has its own normal, tangent and GGX distribution. Reuse the
// visible-normal machinery with a reflection-only closure, independent of base.
Closure transport_coat_closure(Closure c) {
    // Initialize an independent reflection-only interface. No substrate optics
    // (thin sheet, transmission, film, metal or weighted IOR) belong to the coat.
    Closure coat={};
    coat.geometry_normal=c.geometry_coat_normal;coat.geometry_tangent=c.geometry_coat_tangent;
    coat.specular_roughness=c.coat_roughness;coat.specular_roughness_anisotropy=c.coat_roughness_anisotropy;
    coat.specular_weight=1.;coat.specular_color=float3(1.);coat.specular_ior=c.coat_ior;
    return coat;
}
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
float transport_pdf_mask(Closure c, float3 view, float3 direction, uint mask, TransportPreparation prepared) {
#ifdef VORK_BASE_SURFACE
    c.coat_weight=0.; c.fuzz_weight=0.; c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.; c.transmission_weight=0.; c.subsurface_weight=0.;
#elif defined(VORK_NO_FILM)
    c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.;
#endif
    let p=prepared.probabilities;
    let q=prepared.coat_probability;
    let primary=(1.-q)*(1.-prepared.glass.probability);
    var pdf=primary*select((mask&REG_RAY_DIFFUSE)!=0u,p.x*(dot(c.geometry_normal,direction)>0. ? 1.-thin_diffuse_probability(c) : thin_diffuse_probability(c))*abs(dot(c.geometry_normal,direction))/REG_PI,0.);
    // A diffuse-only connection has no competing microfacet event.
    if (mask==REG_RAY_DIFFUSE) {return pdf;}
    let base=transport_interface_closure(c,prepared);let n=base.geometry_normal;let nl=dot(n,direction);
    if ((mask&REG_RAY_SPECULAR)!=0u && q>0. && c.coat_roughness>0. && dot(c.geometry_coat_normal,view)>0. && dot(c.geometry_coat_normal,direction)>0.) {
        let coat=transport_coat_closure(c);let h=normalize(view+direction);
        pdf+=q*microfacet_distribution(coat,h)*transport_visible_scale(coat,view)/4.;
    }
    if (prepared.glass.probability>0.) {
        let reflected=nl>0.;
        let event=reflected ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION;
        let branch=reflected ? prepared.glass.reflect_probability : 1.-prepared.glass.reflect_probability;
        if ((mask&event)!=0u) pdf+=(1.-q)*prepared.glass.probability*branch*abs(nl)/REG_PI;
    }
    if (nl<=0.) {
#ifndef VORK_BASE_SURFACE
        if ((mask&REG_RAY_TRANSMISSION)!=0u)
            pdf+=primary*transport_transmission_probability(base,view,direction,p)*transport_transmission_pdf(base,view,direction);
#endif
        return pdf;
    }
    if ((mask&REG_RAY_SPECULAR)!=0u) {
        let h=normalize(view+direction);
        let d=microfacet_distribution(base,h);
        let reflection=transport_shared_interface(base) ? (1.-p.x)*transport_interface_reflection(base,view,h) : p.y;
        pdf+=primary*reflection*(d*transport_visible_scale(base,view)/4.);
    }
    return pdf;
}
float transport_pdf_mask(Closure c, float3 view, float3 direction, uint mask) {
    return transport_pdf_mask(c,view,direction,mask,transport_prepare(c,view));
}
// Smooth and equal-IOR transmission retain the zero-density convention.
bool transport_rough_transmission(Closure c) {
    return c.specular_roughness>0. && dielectric_ior(c)!=1.;
}
float transport_transmission_pdf(Closure c, float3 view, float3 direction) {
    if (!transport_rough_transmission(c)) {return 0.;}
    let n=c.geometry_normal;
    let h=transport_transmission_half(c,view,direction);
    var pdf=0.;
    if (c.geometry_thin_walled) {ggx_sheet_transmission(dot(n,view),dot(n,direction),dot(n,h),dot(view,h),c.specular_roughness,dielectric_ior(c),microfacet_distribution(c,h),pdf);}
    else {ggx_transmission(dot(n,view),dot(n,direction),dot(n,h),dot(view,h),dot(direction,h),c.specular_roughness,dielectric_ior(c),microfacet_distribution(c,h),pdf);}
    if (pdf>0.) {pdf*=transport_visible_scale(c,view)*abs(dot(view,h))/dot(n,h);}
    return pdf;
}
struct TransmissionResponse {float3 value;float pdf;};
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
TransmissionResponse transport_transmission(Closure c, float3 view, float3 direction, TransportLayers l) {
    TransmissionResponse result={};
    if (!transport_rough_transmission(c)) {return result;}
    let n=c.geometry_normal;
    let h=transport_transmission_half(c,view,direction);
    var f=0.;
    if (c.geometry_thin_walled) {f=ggx_sheet_transmission(dot(n,view),dot(n,direction),dot(n,h),dot(view,h),c.specular_roughness,dielectric_ior(c),microfacet_distribution(c,h),result.pdf);}
    else {f=ggx_transmission(dot(n,view),dot(n,direction),dot(n,h),dot(view,h),dot(direction,h),c.specular_roughness,dielectric_ior(c),microfacet_distribution(c,h),result.pdf);}
    var transmission_scale=float3(1.);
    bool modified_fresnel=dielectric_specular_only(c);
#ifndef VORK_NO_FILM
    modified_fresnel=modified_fresnel || film_coverage(c)>0.;
#endif
    if (c.specular_roughness_anisotropy>0.) {
        let a=specular_alpha(c.specular_roughness);
        f*=microfacet_visibility(c,view,direction)/max(smith_visibility(max(dot(n,view),.0001),abs(dot(n,direction)),a,1e-20),1e-30);
    }
    if (modified_fresnel) {
        let cosine=abs(dot(view,h));
        let base_f=fresnel(cosine,dielectric_ior(c));
        let original_f=c.geometry_thin_walled ? sheet_reflectance(base_f) : base_f;
        let film_f=dielectric_reflectance(c,cosine,c.geometry_thin_walled);
        transmission_scale=(1.-film_f)/max(1.-original_f,1e-20);
    }
    if (result.pdf>0.) {
        result.pdf*=transport_visible_scale(c,view)*abs(dot(view,h))/dot(n,h);
    }
    let tint=transmission_scale*surface_transmission_tint(c);
    let base=l.throughput*tint*c.transmission_weight*(1.-c.base_metalness)*f*abs(dot(n,direction));
    result.value=transport_coat_scale(l,c,direction,true)*base;
    return result;
}
TransmissionResponse transport_transmission(Closure c, float3 view, float3 direction, Layers l) {
    TransmissionResponse result={};
    if (!transport_rough_transmission(c)) {return result;}
    let n=c.geometry_normal;
    let h=transport_transmission_half(c,view,direction);
    var f=0.;
    if (c.geometry_thin_walled) {f=ggx_sheet_transmission(dot(n,view),dot(n,direction),dot(n,h),dot(view,h),c.specular_roughness,dielectric_ior(c),microfacet_distribution(c,h),result.pdf);}
    else {f=ggx_transmission(dot(n,view),dot(n,direction),dot(n,h),dot(view,h),dot(direction,h),c.specular_roughness,dielectric_ior(c),microfacet_distribution(c,h),result.pdf);}
    var transmission_scale=float3(1.);
    bool modified_fresnel=dielectric_specular_only(c);
#ifndef VORK_NO_FILM
    modified_fresnel=modified_fresnel || film_coverage(c)>0.;
#endif
    if (c.specular_roughness_anisotropy>0.) {
        let a=specular_alpha(c.specular_roughness);
        f*=microfacet_visibility(c,view,direction)/max(smith_visibility(max(dot(n,view),.0001),abs(dot(n,direction)),a,1e-20),1e-30);
    }
    if (modified_fresnel) {
        let cosine=abs(dot(view,h));
        let base_f=fresnel(cosine,dielectric_ior(c));
        let original_f=c.geometry_thin_walled ? sheet_reflectance(base_f) : base_f;
        let film_f=dielectric_reflectance(c,cosine,c.geometry_thin_walled);
        transmission_scale=(1.-film_f)/max(1.-original_f,1e-20);
    }
    if (result.pdf>0.) {
        result.pdf*=transport_visible_scale(c,view)*abs(dot(view,h))/dot(n,h);
    }
    let tint=transmission_scale*surface_transmission_tint(c);
    let base=l.throughput*tint*c.transmission_weight*(1.-c.base_metalness)*f*abs(dot(n,direction));
    result.value=coat_scale(l,c,direction,true)*base;
    return result;
}
TransmissionResponse transport_transmission(Closure c, float3 view, float3 direction) {
    return transport_transmission(c,view,direction,layers<Unspecialized>(c,view));
}
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
float3 transport_eval_and_pdf_mask(Closure c, float3 view, float3 direction, uint mask, TransportPreparation prepared, bool need_pdf, out float pdf, bool always_pdf=false) {
#ifdef VORK_BASE_SURFACE
    c.coat_weight=0.; c.fuzz_weight=0.; c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.; c.transmission_weight=0.; c.subsurface_weight=0.;
#elif defined(VORK_NO_FILM)
    c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.;
#endif
    pdf=0.;
    let shading_normal=c.geometry_normal;
    let nd=dot(shading_normal,direction);
    if (mask==REG_RAY_DIFFUSE && c.coat_weight<=0. && c.fuzz_weight<=0.) {
        let response=nd<=0. ? prepared.thin_diffuse*transport_bump_shadow(c,-direction,prepared)*(-nd) : prepared.diffuse*transport_bump_shadow(c,direction,prepared)*nd;
        if (need_pdf && (always_pdf || any(response!=float3(0.)))) {
            let primary=(1.-prepared.coat_probability)*(1.-prepared.glass.probability);
            pdf=primary*prepared.probabilities.x*(nd>0. ? 1.-thin_diffuse_probability(c) : thin_diffuse_probability(c))*abs(nd)/REG_PI;
        }
        return response;
    }
    var interface_c=c;
    interface_c.geometry_normal=prepared.interface_normal;
    let ni=dot(prepared.interface_normal,direction);
    float3 reflection_half=0.; float reflection_distribution=0.;
    float3 specular=0.;
    if ((mask&REG_RAY_SPECULAR)!=0u) {
        specular=direct_brdf_prepared(interface_c,view,direction,REG_RAY_SPECULAR,float3(0.),prepared.metal_compensation,
            1.,reflection_half,reflection_distribution);
    }
    // With no layers or glass the reflection is the entire specular event.
    // The proposal has no coat selection or multiple-scattering branch.
    if (mask==REG_RAY_SPECULAR && c.coat_weight==0. && c.fuzz_weight==0. && c.transmission_weight==0.
            && prepared.coat_probability==0. && prepared.glass.probability==0.) {
        if (ni>0. && need_pdf && (always_pdf || any(specular!=float3(0.)))) {
            pdf=prepared.probabilities.y*(reflection_distribution*transport_visible_scale(interface_c,view)/4.);
        }
        return specular;
    }
    var l=transport_layers<Unspecialized>(c,view,prepared.coat_albedo);
    let bump=transport_bump_shadow(c,direction,prepared);
    let behind=nd<=0.;
    var diffuse=float3(0.);
    if ((mask&REG_RAY_DIFFUSE)!=0u) {diffuse=behind ? prepared.thin_diffuse*transport_bump_shadow(c,-direction,prepared)*(-nd) : prepared.diffuse*bump*nd;}
    var layer=float3(0.);
    var coat_pdf=0.;
    // A delta coat has mass only in continuation, never in an NEE density.
    if (c.coat_weight>0. && c.coat_roughness>0. && dot(c.geometry_coat_normal,view)>0. && (mask&REG_RAY_SPECULAR)!=0u) {
        let nl=dot(c.geometry_coat_normal,direction);
        if (nl>0.) {
            let coat=transport_coat_closure(c);
            let h=normalize(view+direction);
            let d=microfacet_distribution(coat,h);
            layer+=l.throughput*c.coat_weight*fresnel(max(dot(view,h),0.),c.coat_ior)*d*microfacet_visibility(coat,view,direction)*nl;
            if (need_pdf && prepared.coat_probability>0.) {
                coat_pdf=prepared.coat_probability*d*transport_visible_scale(coat,view)/4.;
            }
        }
    }
    if (c.fuzz_weight>0. && (mask&REG_RAY_DIFFUSE)!=0u && !behind) {
        let nv=clamp(dot(shading_normal,view),.0001,1.);
        let fuzz_basis=ltc_basis(shading_normal,view);
        let fuzz_matrix=fuzz_ltc(nv,c.fuzz_roughness);
        if (fuzz_matrix[0].x>0.) {
            let o=mul(mul(direction,fuzz_basis),fuzz_matrix);let len2=dot(o,o);
            layer+=bump*c.fuzz_weight*c.fuzz_color*l.fuzz_albedo*max(o.z,0.)/REG_PI*pow(fuzz_matrix[0].x/len2,2.);
        } else {
            l.fuzz_albedo=0.;
            l.throughput=1.;
        }
    }
    c=interface_c;
#ifdef VORK_BASE_SURFACE
    TransmissionResponse tr={};
#else
    TransmissionResponse tr={};
    if (ni<=0. && (mask&REG_RAY_TRANSMISSION)!=0u) {tr=transport_transmission(c,view,direction,l);}
#endif
    // Each lobe names its own event. The specular lobe reflects about the
    // corrected interface; the diffuse lobe keeps the authored normal, and
    // below it is a thin sheet's transmitted light.
    var multiple=float3(0.);
#ifndef VORK_BASE_SURFACE
    if ((mask&(REG_RAY_SPECULAR|REG_RAY_TRANSMISSION))!=0u && any(prepared.glass.normalization>float3(0.))) {
        let reflected=ni>0.;
        let event=reflected ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION;
        if ((mask&event)!=0u) {
            let eta=dielectric_ior(c);
            let reverse_eta=reflected || c.geometry_thin_walled ? eta : 1./eta;
            float3 exit_deficit;
#ifndef VORK_NO_FILM
            if (!c.geometry_thin_walled && film_coverage(c)>0.) {
                // Convert the film's index and thickness to the other medium's units.
                let exit_c=reflected ? c : exiting_closure(c,-c.geometry_normal);
                float3 unused;
                film_glass_deficits(exit_c,direction,true,false,exit_deficit,unused);
            } else
#endif
            {exit_deficit=glass_deficit(c,direction,reverse_eta);}
            let split=c.geometry_thin_walled ? (reflected ? prepared.glass.sheet_reflectance : 1.-prepared.glass.sheet_reflectance) : float3(1.);
            let tint=reflected ? dielectric_reflection_tint(c) : surface_transmission_tint(c);
            // In radiance mode eta^-2 cancels the transmission phase-space factor.
            multiple=l.throughput*transport_coat_scale(l,c,direction,!reflected)*tint*(prepared.glass.normalization*exit_deficit*split*abs(ni)/REG_PI);
        }
    }
#endif
    let response=multiple+tr.value+l.throughput*(transport_coat_scale(l,c,direction,false)*specular+transport_coat_scale(l,c,direction,behind)*diffuse)+layer;
    if (need_pdf && (always_pdf || any(response!=float3(0.)))) {
        let p=prepared.probabilities;
        let q=prepared.coat_probability;
        let primary=(1.-q)*(1.-prepared.glass.probability);
        if ((mask&REG_RAY_DIFFUSE)!=0u) {
            pdf+=primary*p.x*(nd>0. ? 1.-thin_diffuse_probability(c) : thin_diffuse_probability(c))*abs(nd)/REG_PI;
        }
        if (mask!=REG_RAY_DIFFUSE) {
            pdf+=coat_pdf;
            if (prepared.glass.probability>0.) {
                let reflected=ni>0.;
                let event=reflected ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION;
                let branch=reflected ? prepared.glass.reflect_probability : 1.-prepared.glass.reflect_probability;
                if ((mask&event)!=0u) pdf+=(1.-q)*prepared.glass.probability*branch*abs(ni)/REG_PI;
            }
            if (ni<=0.) {
#ifndef VORK_BASE_SURFACE
                if ((mask&REG_RAY_TRANSMISSION)!=0u)
                    pdf+=primary*transport_transmission_probability(c,view,direction,p)*tr.pdf;
#endif
            } else if ((mask&REG_RAY_SPECULAR)!=0u) {
                let reflection=transport_shared_interface(c) ? (1.-p.x)*transport_interface_reflection(c,view,reflection_half) : p.y;
                pdf+=primary*reflection*(reflection_distribution*transport_visible_scale(c,view)/4.);
            }
        }
    }
    return response;
}
float3 transport_eval_mask(Closure c, float3 view, float3 direction, uint mask, TransportPreparation prepared) {
    float unused_pdf;
    return transport_eval_and_pdf_mask(c,view,direction,mask,prepared,false,unused_pdf,false);
}
float3 transport_eval_mask(Closure c, float3 view, float3 direction, uint mask) {
    return transport_eval_mask(c,view,direction,mask,transport_prepare(c,view));
}
// Discrete straight-through sheet energy, shared by continuation and light connections.
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
float3 transport_delta_transmittance(Closure c,float3 view,TransportPreparation prepared) {
    let l=transport_layers<Unspecialized>(c,view,prepared.coat_albedo);
    let n=prepared.interface_normal;
    c.geometry_normal=n;
    var transmitted=1.-dielectric_reflectance(c,max(dot(n,view),0.),c.geometry_thin_walled);
#ifndef VORK_NO_FILM
    if (film_coverage(c)>0.) {
        // Equal exterior/substrate IOR is a direction delta even when the
        // reflecting film is rough. Reserve its integrated reflected energy.
        if (dielectric_ior(c)==1. && c.specular_roughness>0.) {transmitted=1.-surface_directional_albedo(c,view,c.geometry_thin_walled);}
    }
#endif
    return surface_transmission_tint(c)
        *c.transmission_weight*(1.-c.base_metalness)*transmitted*transport_coat_crossing(l,c)*l.throughput;
}
// Final's straight light connection transports the directional transmission
// integral, not the null-event mass. A rough sheet has no null delta, but its
// single-scatter GGX BTDF and multiple-scatter return lobe both carry light.
// Keep path NEE on transport_null_transmittance: it has a competing sampled
// continuation and must not count this approximation.
#if defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))
[noinline]
#endif
float3 transport_shadow_transmittance<V:IVariant=Unspecialized>(Closure c,float3 view,float3 smooth_normal,float3 geometric,float2 uv) {
    if(c.transmission_weight<=0. || c.base_metalness>=1.) return float3(0.);
    let prepared=transport_prepare<V>(c,view,true,smooth_normal,geometric);
    if(!c.geometry_thin_walled || !transport_rough_transmission(c))
        return transport_delta_transmittance(c,view,prepared);
    let base=transport_interface_closure(c,prepared);
    let l=layers<Unspecialized,false>(c,view,prepared.coat_albedo);
    // One complete-support VNDF draw per crossing for single-scatter GGX
    // transmission; rejected directions contribute zero to single scatter while
    // retaining the closed-form hemispherical integral of the multiple-scatter
    // glass return lobe (`prepared.glass`).
    var single=float3(0.);
    let h=transport_visible_normal(base,view,uv);
    let direction=transport_transmission_direction(base,view,h);
    if(dot(base.geometry_normal,direction)<0. && dot(view,h)>0.) {
        let response=transport_transmission(base,view,direction,l);
        if(response.pdf>0.) single=response.value/response.pdf;
    }
    var multiple=float3(0.);
#ifndef VORK_BASE_SURFACE
    if(any(prepared.glass.normalization>float3(0.))) {
        let budget=base.transmission_weight*(1.-base.base_metalness)*glass_deficit(base,view,dielectric_ior(base));
        multiple=l.throughput*l.crossing*surface_transmission_tint(base)*(budget*(1.-prepared.glass.sheet_reflectance));
    }
#endif
    return single+multiple;
}

// A nonabsorbing matched solid has the same straight delta as a sheet.
// This predicate consumes relative interface IOR, after optical preparation.
// Absorbing solids need an ordered segment/occupancy connection, not an
// all-candidate product of interface weights.
bool transport_null_interface(Closure c) {
    if(c.transmission_weight<=0.) return false;
    if(c.geometry_thin_walled) return !transport_rough_transmission(c);
    return dielectric_ior(c)==1. && (c.transmission_depth<=0. || all(c.transmission_color==float3(1.)));
}
bool transport_null_boundary(Closure c,float incident_ior,uint material,uint incident_owner) {
    // A straight shadow connection does not carry an ordered interior set.
    return transport_null_interface(c) && (c.geometry_thin_walled || (incident_ior==1. && incident_owner==~0u && !material_has_interior_medium(material)));
}
// A null event preserves the preceding scattering vertex and its source MIS.
// It cannot also own a new finite-source endpoint at this interface.
bool transport_null_event(Closure c,float incident_ior,BsdfSample sample,uint material,uint incident_owner) {
    return transport_null_boundary(c,incident_ior,material,incident_owner) && sample.event==REG_RAY_TRANSMISSION && sample.pdf==0.;
}
float3 transport_null_transmittance<V:IVariant=Unspecialized>(Closure c,float3 view,DielectricSegment incident,float3 smooth_normal,float3 geometric,uint material=~0u) {
    let transmitted=dielectric_material_ior(c,incident,vork_path_wavelength);
    c=dielectric_interface(c,incident.ior,c.specular_ior,transmitted/incident.ior);
    if(!transport_null_boundary(c,incident.ior,material,incident.object)) return float3(0.);
    return transport_delta_transmittance(c,view,transport_prepare<V>(c,view,true,smooth_normal,geometric));
}

// A discrete continuation keeps its proposal mass even when the closure is
// reevaluated at a different wavelength. Continuous densities stay in pdf.
float3 transport_delta_weight(Closure c,float3 view,BsdfSample sample,TransportPreparation prepared) {
    if(sample.event==REG_RAY_TRANSMISSION) {
        let base=transport_interface_closure(c,prepared);
        let eta=base.geometry_thin_walled ? 1. : 1./dielectric_ior(base);
        return transport_delta_transmittance(c,view,prepared)*eta*eta/sample.mass;
    }
    let coat=transport_coat_closure(c);
    return fuzz_throughput<Unspecialized>(c,view)*c.coat_weight
        *fresnel(dot(coat.geometry_normal,view),c.coat_ior)/sample.mass;
}

BsdfSample transport_continuous_weight(Closure c,float3 view,BsdfSample result,TransportPreparation prepared) {
    float pdf;
    let response=transport_eval_and_pdf_mask(c,view,result.direction,result.event,prepared,true,pdf,true);
    result.pdf=pdf;
    if (result.pdf>0.) {result.weight=response/result.pdf;}
    return result;
}

#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
BsdfSample transport_sample<let null_only:bool=false>(Closure c, float3 view, float3 random, TransportPreparation prepared,out bool continuous) {
#ifdef VORK_BASE_SURFACE
    c.coat_weight=0.; c.fuzz_weight=0.; c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.; c.transmission_weight=0.; c.subsurface_weight=0.;
#elif defined(VORK_NO_FILM)
    c.thin_film_weight=0.; c.thin_film_thickness=0.; c.thin_film_ior=0.;
#endif
    continuous=false;
    BsdfSample result={};let p=prepared.probabilities;let n=prepared.interface_normal;
    let q=prepared.coat_probability;
    let coat_selected=random.z<q;
    if (coat_selected) {
        if (null_only) return result;
        let coat=transport_coat_closure(c);
        if (dot(coat.geometry_normal,view)<=0.) {return result;}
        result.event=REG_RAY_SPECULAR;
        if (c.coat_roughness==0.) {
            result.direction=reflect(-view,coat.geometry_normal);
            result.mass=q;
            result.weight=fuzz_throughput<Unspecialized>(c,view)*c.coat_weight
                *fresnel(dot(coat.geometry_normal,view),c.coat_ior)/result.mass;
            result.pdf=0.;return result;
        }
        result.direction=reflect(-view,transport_visible_normal(coat,view,random.xy));
        if (dot(coat.geometry_normal,result.direction)<=0.) {return BsdfSample();}
    } else {
        let base=transport_interface_closure(c,prepared);
        random.z=(random.z-q)/max(1.-q,1e-20);
        // A null interface has zero glass-return probability and no rough BTDF.
        if (!null_only && random.z<prepared.glass.probability) {
            let reflected=random.z<prepared.glass.probability*prepared.glass.reflect_probability;
            let radius=sqrt(random.x);let phi=REG_TAU*random.y;
            result.direction=basis_direction(reflected ? n : -n,float3(radius*cos(phi),radius*sin(phi),sqrt(1.-random.x)));
            result.event=reflected ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION;
            continuous=true;return result;
        }
        if (!null_only) random.z=(random.z-prepared.glass.probability)/(1.-prepared.glass.probability);
        if (random.z<p.x) {
            if (null_only) return result;
            let radius=sqrt(random.x);let phi=REG_TAU*random.y;
            let back=thin_diffuse_probability(c);
            let selected=random.z/max(p.x,1e-20);
            let normal=selected<back ? -c.geometry_normal : c.geometry_normal;
            result.direction=basis_direction(normal,float3(radius*cos(phi),radius*sin(phi),sqrt(1.-random.x)));
            result.event=REG_RAY_DIFFUSE;
        } else if (!null_only && transport_shared_interface(base)) {
            let h=transport_visible_normal(base,view,random.xy);
            let reflection=transport_interface_reflection(base,view,h);
            if ((random.z-p.x)/(1.-p.x)<reflection) {
                result.direction=reflect(-view,h);result.event=REG_RAY_SPECULAR;
            } else {
                result.direction=transport_transmission_direction(base,view,h);
                result.event=REG_RAY_TRANSMISSION;
                if (dot(result.direction,result.direction)==0. || dot(n,result.direction)>=0.) {return BsdfSample();}
            }
        } else if (random.z<p.x+p.y) {
            if (null_only) return result;
            let h=transport_visible_normal(base,view,random.xy);
            result.direction=reflect(-view,h);result.event=REG_RAY_SPECULAR;
#ifndef VORK_BASE_SURFACE
        } else if (p.z>0.) {
            let eta=1./dielectric_ior(base);
            var direction=refract(-view,n,eta);
            if (base.geometry_thin_walled) {direction=-view;}
            // TIR is assigned to the reflection distribution above, never added
            // again as a second transmission-selected reflection event.
            result.direction=direction;result.event=REG_RAY_TRANSMISSION;
            result.mass=(1.-q)*p.z;
            result.weight=transport_delta_weight(c,view,result,prepared);
            result.pdf=0.;return result;
#endif
        } else {return result;}
    }
    if (!coat_selected && result.event==REG_RAY_SPECULAR && dot(n,result.direction)<=0.) {return BsdfSample();}
    continuous=true;
    return result;
}

BsdfSample transport_sample(Closure c,float3 view,float3 random,TransportPreparation prepared) {
    bool continuous;
    let proposal=transport_sample(c,view,random,prepared,continuous);
    return continuous ? transport_continuous_weight(c,view,proposal,prepared) : proposal;
}

BsdfSample transport_sample(Closure c, float3 view, float3 random) {
    return transport_sample(c,view,random,transport_prepare(c,view));
}

// Path albedo composition spends coat reflection once; the independent
// method retains the incoming/outgoing Fresnel product shared with std.
float3 layered_direct<V:IVariant>(Layers l, Closure c, float3 base, float3 view, float3 light, uint mask) {
    return layered(l,c,light,base,layer_direct<V>(l,c,view,light,mask));
}
