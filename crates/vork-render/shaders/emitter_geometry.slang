import orthonormal_basis;
// Physical analytic emitter geometry, independent of an integrator's random
// stream, visibility query, receiver BSDF and discrete source selection.
// PDFs are conditional solid-angle densities; radiance excludes visibility.
// Delta sources have no solid-angle density and retain their point evaluation
// in the consumer. No resources or retained tables are owned by this module.
import vork_constants;
import vork_prelude;
import variant;

// Frisvad/Duff orthonormal frame, independent of receiver shading.
float3 ies_bracket(StructuredBuffer<uint> words,uint base,uint count,float angle) {
    var low=0u;var high=count;
    // The half-open interval loses at least half its entries each comparison.
    for(uint comparisons=0u; comparisons<REG_U32_SEARCH_STEPS && low<high; comparisons++) {
        let middle=low+(high-low)/2u;if(asfloat(words[base+middle])<angle){low=middle+1u;}else{high=middle;}}
    let hi=min(low,count-1u);let lo=hi>0u ? hi-1u : 0u;
    let a=asfloat(words[base+lo]);let b=asfloat(words[base+hi]);
    return float3(float(lo),float(hi),hi==lo ? 0. : saturate((angle-a)/(b-a)));
}
// Refine the native atan2 with its sine/cosine residual. Native atan2's
// approximation error can exceed a narrow photometric knot interval even
// though the input direction still resolves it. Scaling avoids overflow and
// preserves poles without a scene/angular support threshold.
float emitter_angle(float y,float x) {
    let scale=max(abs(x),abs(y));if(scale==0.) {return 0.;}
    let sx=x/scale;let sy=y/scale;var angle=atan2(sy,sx);
    let sine=sin(angle);let cosine=cos(angle);
    angle+=fma(sy,cosine,-sx*sine)/(sx*cosine+sy*sine);
    return angle;
}
#ifdef VORK_FACE_IMAGES
// Within the fitted panel, mirrored repeat and clamp select the same
// outside neighbor. A repeating axis blends the opposite edge.
float3 panel_texel(StructuredBuffer<uint> words,uint base,int2 pixel,int2 size,uint flags) {
    let bounded=clamp(pixel,int2(0),size-1);
    let wrapped=select(pixel<0,size-1,select(pixel>=size,int2(0),pixel));
    let xy=int2((flags&2u)!=0u ? wrapped.x : bounded.x,(flags&4u)!=0u ? wrapped.y : bounded.y);
    let start=base+3u+3u*uint(xy.y*size.x+xy.x);
    return asfloat(uint3(words[start],words[start+1u],words[start+2u]));
}
float3 panel_blend(float3 a,float3 b,float weight) { return (1.-weight)*a+weight*b; }
// USD Lux RectLight places minimum file coordinates at local (+X,+Y).
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
float3 emitter_face<V:IVariant>(LightValues l,float3 relative,StructuredBuffer<uint> words) {
    if(!V.has_emitter_profiles) return float3(1.);
    let tag=asuint(l.radiance.w);
    if(tag==0u) return float3(1.);
    let base=(tag&0x7fffffffu)-1u;
    let u=(tag&0x80000000u)!=0u ? -l.emitter_u.xyz : l.emitter_u.xyz;
    let v=l.emitter_v.xyz;
    let uv=saturate(.5-float2(dot(relative,u)/dot(u,u),dot(relative,v)/dot(v,v)));
    let size=int2(words[base],words[base+1u]);
    let flags=words[base+2u];
    if((flags&1u)==0u) return panel_texel(words,base,int2(uv*float2(size)),size,flags);
    let p=uv*float2(size)-.5;
    let near=int2(floor(p));
    let t=frac(p);
    return panel_blend(panel_blend(panel_texel(words,base,near,size,flags),panel_texel(words,base,near+int2(1,0),size,flags),t.x),
                       panel_blend(panel_texel(words,base,near+int2(0,1),size,flags),panel_texel(words,base,near+int2(1,1),size,flags),t.x),t.y);
}

// Keep a panel endpoint relative to its center, including through reconnections.
float3 emitter_plane_endpoint(LightValues l,float3 world,float3 direction) {
    let center=l.position.xyz-world;
    let normal=cross(l.emitter_u.xyz,l.emitter_v.xyz);
    let distance=dot(normal,center)/dot(normal,direction);
    return distance*direction-center;
}

float3 emitter_endpoint_delta(LightValues l,float3 endpoint,float3 world) {
    return l.position.w==3. ? (l.position.xyz-world)+endpoint : endpoint-world;
}

float3 emitter_ray_face<V:IVariant>(LightValues l,float3 world,float3 direction,StructuredBuffer<uint> words) {
    if(!V.has_emitter_profiles || asuint(l.radiance.w)==0u) return float3(1.);
    return emitter_face<V>(l,emitter_plane_endpoint(l,world,direction),words);
}

#endif
// Original Type C angular knots, not a proposal texture or peak-normalized map.
float emitter_profile_words(LightValues l,float3 outgoing,StructuredBuffer<uint> words) {
    let base=asuint(l.emission.w);if(base==0u) {return 1.;}
    let q=l.emission.xyz;let qw=sqrt(max(1.-dot(q,q),0.));
    let local=outgoing+2.*cross(q,cross(q,outgoing)-qw*outgoing);
    let polar=emitter_angle(length(local.xy),-local.z)*(180./REG_PI);
    let nv=words[base];let nh=words[base+1u];let vb=base+2u;let hb=vb+nv;
    if(polar<asfloat(words[vb]) || polar>asfloat(words[vb+nv-1u])) {return 0.;}
    var azimuth=emitter_angle(local.y,local.x)*(180./REG_PI);if(azimuth<0.) {azimuth+=360.;}
    let end=asfloat(words[hb+nh-1u]);
    if(end==0.) {azimuth=0.;}
    else if(end==90.) {azimuth=fmod(azimuth,180.);if(azimuth>90.) {azimuth=180.-azimuth;}}
    else if(end==180. && azimuth>180.) {azimuth=360.-azimuth;}
    let v=ies_bracket(words,vb,nv,polar);let h=ies_bracket(words,hb,nh,azimuth);let values=hb+nh;
    let a=lerp(asfloat(words[values+uint(h.x)*nv+uint(v.x)]),asfloat(words[values+uint(h.x)*nv+uint(v.y)]),v.z);
    let b=lerp(asfloat(words[values+uint(h.y)*nv+uint(v.x)]),asfloat(words[values+uint(h.y)*nv+uint(v.y)]),v.z);
    return lerp(a,b,h.z);
}
float emitter_profile<V:IVariant>(LightValues l,float3 outgoing,StructuredBuffer<uint> words) {
    if(!V.has_emitter_profiles) {return 1.;}
    return emitter_profile_words(l,outgoing,words);
}
#ifdef VORK_FACE_IMAGES
// Keep the ordinary product fast. Recover representable products when an
// intermediate overflows or underflows despite a later compensating factor.
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
float panel_channel(float power,float face,float profile,float gain,float window=1.) {
    if(power==0. || face==0. || profile==0. || gain==0. || window==0.) return 0.;
    let polarity=sign(power);
    let magnitude=abs(power);
    if(face>0. && window>0.) {
        let angular=magnitude*profile;
        let scaled=angular*gain;
        let filtered=scaled*face;
        let result=filtered*window;
        if(min(min(angular,scaled),filtered)>=1.17549435e-38 && result>0. && isfinite(result)) return polarity*result;
    }
    let face_exponent=log2(face);
    let exponent=log2(magnitude)+log2(profile)+log2(gain)+log2(window)+face_exponent;
    return polarity*(exponent>=128. ? REG_FP32_MAX : exp2(exponent));
}
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
float3 panel_radiance(float3 power,float3 face,float profile,float gain,float window=1.) {
    return float3(panel_channel(power.x,face.x,profile,gain,window),
                  panel_channel(power.y,face.y,profile,gain,window),
                  panel_channel(power.z,face.z,profile,gain,window));
}
#endif
bool emitter_two_sided_interior(LightValues light,float3 world) {
    let delta=world-light.position.xyz;
    return light.falloff.y==REG_EMITTER_TWO_SIDED_SPHERE && light.params.y>0. && dot(delta,delta)<=light.params.y*light.params.y;
}
float emitter_distance_window(float smooth,float distance) {
    return smooth>0. ? 1./(1.+(smooth/distance)/distance) : 1.;
}
float emitter_disk_cap_height(float distance,float radius) {
    let hypotenuse=length(float2(distance,radius));
    return (radius/hypotenuse)*(radius/(hypotenuse+distance));
}
float emitter_window(LightValues l,float3 world,float3 direction,float distance) {
    var value=1.;
    if(l.position.w>0. && l.projection.y>0.) {
        let relative=(l.position.xyz-world)/l.projection.y;let ratio=dot(relative,relative);
        value=max(1.-ratio*ratio,0.);
    }
    value*=emitter_distance_window(l.falloff.x,distance);
    if(l.position.w==2. && !emitter_two_sided_interior(l,world)) {
        let cosine=dot(-direction,normalize(l.direction.xyz));let outer=l.direction.w;let inner=l.radiance.w;
        var cone=select(cosine>=outer,1.,0.);
        if(inner>outer) {let t=saturate((cosine-outer)/(inner-outer));cone=select(l.projection.z>0.,t*t,smoothstep(outer,inner,cosine));}
        value*=cone;
    }
    return value;
}

// Spread rectangles and ellipses. A receiver at height z sees emitter points
// whose offset from its projection onto the emitter is within the beam radius
// z tan(h). Footprint coordinates are metres along the emitter axes relative to
// that projection, so a narrow beam keeps its radius at any distance from the
// emitter centre; directions are formed from the offset, never by subtracting
// two world points.
struct SpreadFrame {
    float3 u;float3 v;float3 forward;
    // Receiver projection and half size, in emitter coordinates.
    float2 beam;float2 extent;
    float z;float radius;bool ellipse;
};
SpreadFrame spread_frame(LightValues l,float3 world) {
    SpreadFrame f;
    f.u=normalize(l.emitter_u.xyz);f.v=normalize(l.emitter_v.xyz);f.forward=normalize(l.direction.xyz);
    let relative=world-l.position.xyz;
    f.beam=float2(dot(relative,f.u),dot(relative,f.v));
    f.extent=.5*float2(length(l.emitter_u.xyz),length(l.emitter_v.xyz));
    f.z=dot(relative,f.forward);
    f.radius=max(0.,f.z*l.emitter_v.w);
    f.ellipse=l.emitter_u.w!=0.;
    return f;
}
bool spread_covers(SpreadFrame f,float2 offset) {
    let point=f.beam+offset;
    return f.ellipse ? dot(point/f.extent,point/f.extent)<=1. : all(abs(point)<=f.extent);
}
float spread_emitter_area(SpreadFrame f) {return 4.*f.extent.x*f.extent.y*(f.ellipse ? .25*REG_PI : 1.);}
float3 spread_offset_vector(SpreadFrame f,float2 offset) {return offset.x*f.u+offset.y*f.v-f.z*f.forward;}

// The smallest cover of the footprint: its clipped bounding box, the beam disk,
// or a whole ellipse. Samples outside the physical ellipse or beam have zero
// contribution and are never redrawn. The cover is centrally symmetric about
// `offset`, so reflecting a point through it keeps the proposal density.
struct SpreadRegion { float2 offset; float2 size; float area; bool disk; };
SpreadRegion spread_region(SpreadFrame f) {
    SpreadRegion region={};
    let lo=max(-f.extent-f.beam,-f.radius);
    let hi=min(f.extent-f.beam,f.radius);
    if(any(hi<=lo)) return region;
    region.offset=.5*(lo+hi);
    region.size=hi-lo;
    region.area=region.size.x*region.size.y;
    let circle=REG_PI*f.radius*f.radius;
    if(circle<region.area) {
        region.disk=true;region.offset=0.;region.size=2.*f.radius;region.area=circle;
    }
    if(f.ellipse) {
        let area=REG_PI*f.extent.x*f.extent.y;
        if(area<region.area) {region.disk=true;region.offset=-f.beam;region.size=2.*f.extent;region.area=area;}
    }
    return region;
}
// Whether any emitter point lies in the beam's bounding box, including the
// zero-radius parallel beam.
bool spread_reaches(SpreadFrame f) {
    return f.z>0. && all(max(-f.extent-f.beam,-f.radius)<=min(f.extent-f.beam,f.radius));
}
float2 spread_region_point(SpreadRegion region,float2 u) {
    let local=region.disk ? .5*sqrt(u.x)*float2(cos(REG_TAU*u.y),sin(REG_TAU*u.y)) : u-.5;
    return region.offset+region.size*local;
}

// Beam profile relative to the unspread emitter: (tan h - tan a)/(tan h - h)
// at angle a from the axis, which integrates against the cosine to pi and so
// preserves power. projection.w holds tan h/(tan h - h).
float spread_edge(LightValues l,float3 outgoing) {
    let cosine=dot(outgoing,l.direction.xyz);
    if(cosine<=0.) return 0.;
    return max(0.,1.-length(cross(outgoing,l.direction.xyz))/(cosine*l.emitter_v.w));
}

// Radiance and region density of the emitter point at `offset`.
EmitterEvaluation spread_eval_offset<V:IVariant>(LightValues l,float3 world,SpreadFrame f,SpreadRegion region,float2 offset,StructuredBuffer<uint> words) {
    EmitterEvaluation result={};
    if(region.area<=0. || f.radius<=0.) return result;
    let local=2.*(offset-region.offset)/region.size;
    if(region.disk ? dot(local,local)>1. : any(abs(local)>1.)) return result;
    let rho=length(offset);
    let edge=1.-rho/f.radius;
    let distance=length(float2(f.z,rho));
    let direction=spread_offset_vector(f,offset)/distance;
    result.distance=distance;
    result.pdf=distance*distance*distance/(region.area*f.z);
    if(!(edge>0.) || !spread_covers(f,offset)) return result;
#ifdef VORK_FACE_IMAGES
    let profile=emitter_profile<V>(l,-direction,words);
    let window=emitter_window(l,world,direction,distance);
    if(!V.has_emitter_profiles || asuint(l.radiance.w)==0u)
        result.radiance=l.radiance.rgb*profile*(l.projection.w*edge/(REG_PI*spread_emitter_area(f)))*window;
    else result.radiance=panel_radiance(l.radiance.rgb,emitter_ray_face<V>(l,world,direction,words),profile,l.projection.w*edge/(REG_PI*spread_emitter_area(f)),window);
#else
    result.radiance=l.radiance.rgb*emitter_profile<V>(l,-direction,words)*(l.projection.w*edge/(REG_PI*spread_emitter_area(f)))
        *emitter_window(l,world,direction,distance);
#endif
    return result;
}
EmitterEvaluation spread_eval_li<V:IVariant>(LightValues l,float3 world,float3 direction,StructuredBuffer<uint> words) {
    EmitterEvaluation result={};
    // A parallel beam is a delta in direction: it has no density to replay.
    if(l.emitter_v.w<0.) return result;
    let f=spread_frame(l,world);
    let cosine=-dot(direction,f.forward);
    if(cosine<=0. || f.z<=0.) return result;
    // Tangential components directly, without the cancellation of a cross product.
    let offset=f.z*float2(dot(direction,f.u),dot(direction,f.v))/cosine;
    return spread_eval_offset<V>(l,world,f,spread_region(f),offset,words);
}

// Irradiance weight of a spread footprint for a plane parallel to the emitter:
// the beam profile integrated over the footprint's solid angle with that
// plane's cosine. In tangent-plane coordinates t = offset/z this is
// W = integral of (1 - |t|/tan h)/(1 + |t|^2)^2 d^2t over the emitter. A whole
// beam gives pi (tan h - h)/tan h, so projection.w W = pi at every spread.
// Chords along v are integrated in closed form; Gauss-Legendre sums them over
// the angle atan(x) in two panels split at the beam axis, where the chord
// integral has its x^2 log|x| term.
// Avoid GPU SFU atan/tan absolute error (~1e-7) at narrow spread angles where
// spread_footprint_weight divides the O(tan^2 h) integral by tan^2 h.
float spread_atan(float t) {return abs(t)<1e-2 ? t*(1.-t*t*(1./3.)) : atan(t);}
float spread_tan(float t) {return abs(t)<1e-2 ? t*(1.+t*t*(1./3.)) : tan(t);}

float spread_chord(float x,float y,float tangent) {
    // Antiderivative along y of (1 - sqrt(x^2+y^2)/tan h)/(1+x^2+y^2)^2.
    let a=1.+x*x;
    let b=sqrt(a);
    let q=length(float2(x,y));
    let w=q>0. ? abs(y)/q : 0.;
    let flat=y/(2.*a*(a+y*y))+spread_atan(y/b)/(2.*a*b);
    // x^2 log((b+w)/(b-w)), without the cancellation in b-w = x^2(1+q^2)/(q^2(b+w)).
    let logarithm=x!=0. ? x*x*(2.*log(b+w)+2.*log(q/abs(x))-log(1.+q*q)) : 0.;
    let cone=y*q/(2.*a*(1.+q*q))+sign(y)*logarithm/(4.*a*b);
    return flat-cone/tangent;
}
// Four-point Gauss-Legendre abscissae (positive half) and weights.
static const float spread_nodes[2]={.3399810436,.8611363116};
static const float spread_weights[2]={.6521451549,.3478548451};
float spread_footprint_weight(SpreadFrame f,float tangent) {
    if(!(tangent>0.) || !(f.z>0.)) return 0.;
    var beam=f.beam/f.z;
    var extent=f.extent/f.z;
    // Integrate across the nearest edge. Subtracting chord primitives near
    // the tip of a grazing beam loses its small positive mass in f32.
    if(abs(beam.y)-extent.y>abs(beam.x)-extent.x && abs(beam.y)>extent.y) {
        beam=beam.yx;extent=extent.yx;
    }
    let y=max(0.,abs(beam.y)-extent.y);
    let reach=sqrt(max(0.,(tangent-y)*(tangent+y)));
    let lo=max(-reach,-extent.x-beam.x);
    let hi=min(reach,extent.x-beam.x);
    if(hi<=lo || abs(beam.y)>=extent.y+tangent) return 0.;
    let a=spread_atan(lo);
    let c=spread_atan(hi);
    let b=lo<0. && hi>0. ? 0. : .5*(a+c);
    var sum=0.;
    [unroll] for(uint k=0u;k<8u;k++) {
        let first=k<4u;
        let from=first ? a : b;
        let to=first ? b : c;
        let node=(k&3u)<2u ? -spread_nodes[k&1u] : spread_nodes[k&1u];
        let theta=.5*(from+to)+.5*(to-from)*node;
        let x=spread_tan(theta);
        let s=sqrt(max(0.,tangent*tangent-x*x));
        var half_height=extent.y;
        if(f.ellipse) {let u=(beam.x+x)/extent.x;half_height*=sqrt(max(0.,1.-u*u));}
        let bottom=clamp(-half_height-beam.y,-s,s);
        let top=clamp(half_height-beam.y,-s,s);
        let secant2=1.+x*x;
        sum+=spread_weights[k&1u]*.5*(to-from)*secant2*(spread_chord(x,top,tangent)-spread_chord(x,bottom,tangent));
    }
    return max(0.,sum);
}

// Photon emission from a point on a spread area light. The beam's own cone is
// sampled when it is the tighter proposal: tangent offsets t within tan h with
// density proportional to the profile 1 - |t|/tan h. The ratio returned is the
// emitted density cos(a) profile/pi over the proposal's solid-angle density,
// cos^4(a) tan^2(h) projection/3, which tends to one as the beam narrows.
float3 spread_cone_direction(LightValues l,float2 u,out float ratio) {
    let tangent=l.emitter_v.w;
    // Inverse of the radial cumulative 3x^2-2x^3.
    let x=.5-sin(asin(1.-2.*u.x)/3.);
    let t=tangent*x*float2(cos(REG_TAU*u.y),sin(REG_TAU*u.y));
    let cosine=rsqrt(1.+dot(t,t));
    ratio=cosine*cosine*cosine*cosine*tangent*tangent*l.projection.w/3.;
    return normalize(normalize(l.direction.xyz)+t.x*normalize(l.emitter_u.xyz)+t.y*normalize(l.emitter_v.xyz));
}
float spread_cone_solid_angle(LightValues l) {
    let t2=l.emitter_v.w*l.emitter_v.w;
    // 2 pi (1 - cos h) without cancellation.
    return REG_TAU*t2/(1.+t2+sqrt(1.+t2));
}

// The sampled direction to a light: area-uniform planes, solid-angle-uniform
// spheres and solar caps, with the corresponding first-emitter distance.
float3 emitter_cone_direction(float3 axis, float one_minus_cosine, float u, float v) {
    let height=u*one_minus_cosine;let radius=sqrt(max(height*(2.-height),0.));
    return basis_direction(axis,float3(radius*cos(REG_TAU*v),radius*sin(REG_TAU*v),1.-height));
}
// A receiver inside a two-sided sphere sees the exit along every direction.
float emitter_exit_distance(float3 delta,float radius,float3 direction) {
    let perpendicular=cross(delta,direction);
    return dot(delta,direction)+sqrt(max(0.,radius*radius-dot(perpendicular,perpendicular)));
}

float3 sample_local_emitter(LightValues l,float3 world,float2 u,out float distance,out float pdf) {
    let delta=l.position.xyz-world;
    let squared=dot(delta,delta);
    let radius=l.params.y;
    distance=sqrt(squared);
    pdf=0.;
    let axis=distance>0. ? delta/distance : float3(0.);
    if(radius==0.) return axis;
    if(l.falloff.y==REG_EMITTER_RECEIVER_DISK) {
        if(distance==0.) return axis;
        let height=emitter_disk_cap_height(distance,radius);
        let direction=emitter_cone_direction(axis,height,u.x,u.y);
        distance/=dot(axis,direction);
        pdf=1./(REG_TAU*height);
        return direction;
    }
    if(squared<=radius*radius) {
        if(l.falloff.y!=REG_EMITTER_TWO_SIDED_SPHERE) return axis;
        let direction=emitter_cone_direction(float3(0.,0.,1.),2.,u.x,u.y);
        distance=emitter_exit_distance(delta,radius,direction);
        if(distance>0.) pdf=1./(4.*REG_PI);
        return direction;
    }
    let ratio=radius*radius/squared;
    let cos_max=sqrt(max(1.-ratio,0.));
    let direction=emitter_cone_direction(axis,ratio/(1.+cos_max),u.x,u.y);
    let perpendicular=cross(delta,direction);
    distance=dot(delta,direction)-sqrt(max(radius*radius-dot(perpendicular,perpendicular),0.));
    pdf=(1.+cos_max)/(REG_TAU*ratio);
    return direction;
}
float3 emitter_direction(LightValues l, float3 world, float2 u, out float distance) {
    var axis=normalize(-l.direction.xyz);distance=REG_FP32_MAX;
    if (l.position.w==0. && l.params.y>0.) {
        let sine=sin(l.params.y*.5);
        axis=emitter_cone_direction(axis,2.*sine*sine,u.x,u.y);
    }
    if (l.position.w>0.) {
        var point=l.position.xyz;let delta=point-world;distance=length(delta);axis=distance>0. ? delta/distance : float3(0.);
        if (l.position.w==3.) {
            var sample=u.xy-.5;
            if (l.emitter_u.w>0.) {let r=sqrt(u.x)*.5;let phi=REG_TAU*u.y;sample=r*float2(cos(phi),sin(phi));}
            point+=sample.x*l.emitter_u.xyz+sample.y*l.emitter_v.xyz;
            distance=length(point-world);axis=distance>0. ? (point-world)/distance : float3(0.);
        } else {
            float pdf;
            axis=sample_local_emitter(l,world,u,distance,pdf);
        }
    }
    return axis;
}
// Photon emission direction from `origin` on a rectangle lamp: toward the
// caustic aperture's cap, over the cosine hemisphere (`disk` is its concentric
// sample), or within a spread beam's own cone when that is the tightest. A
// parallel beam leaves along the normal. `ratio` is the emitted density,
// cos(a) times the beam profile over pi, divided by the proposal's density.
float3 area_photon_direction(LightValues lamp,float3 origin,float4 aperture,float2 uv,float2 disk,out float ratio) {
    let normal=normalize(lamp.direction.xyz);
    ratio=1.;
#ifndef VORK_NO_AREA_SPREAD
    if(lamp.emitter_v.w<0.) return normal;
#endif
    let delta=aperture.xyz-origin;
    let distance2=dot(delta,delta);
    let aimed=distance2>aperture.w*aperture.w;
    var cap=1.;
    if(aimed) {
        let sin2=aperture.w*aperture.w/distance2;
        cap=sin2/(1.+sqrt(max(0.,1.-sin2)));
    }
#ifndef VORK_NO_AREA_SPREAD
    // Above tan(h)=sqrt(3), the tangent proposal has a larger peak
    // importance weight than cosine sampling (projection.w).
    if(lamp.emitter_v.w>0. && lamp.emitter_v.w*lamp.emitter_v.w<=3. && spread_cone_solid_angle(lamp)<REG_TAU*cap) return spread_cone_direction(lamp,uv,ratio);
#endif
    float3 direction;
    if(aimed) {
        direction=emitter_cone_direction(delta*rsqrt(distance2),cap,uv.x,uv.y);
        ratio=2.*cap*max(0.,dot(normal,direction));
    } else {
        direction=basis_direction(normal,float3(disk,sqrt(max(0.,1.-dot(disk,disk)))));
    }
#ifndef VORK_NO_AREA_SPREAD
    if(lamp.emitter_v.w>0.) ratio*=lamp.projection.w*spread_edge(lamp,direction);
#endif
    return direction;
}
// A light's conditional solid-angle PDF and emitted radiance. The virtual
// rectangle/ellipse is shared with raster LTC; points/spots are physical
// emitting spheres and suns have uniform radiance over their angular cap.
// Both direct strategies select the SAME light, so its discrete probability
// cancels in their heuristic; both estimates still divide by that probability.
struct EmitterEvaluation { float3 radiance; float pdf; float distance; };
// Bound the complete emitter against the interface plane. A straddling
// emitter retains both Fresnel branches, independently of its random point.
int emitter_side(LightValues l,float3 world,float3 normal) {
    float center,extent;
    if (l.position.w==0.) {
        if (l.params.y>=.5*REG_PI) {return 0;}
        center=dot(normal,normalize(-l.direction.xyz));
        extent=sin(l.params.y);
    } else {
        center=dot(normal,l.position.xyz-world);
        extent=l.position.w==3. ? .5*(abs(dot(normal,l.emitter_u.xyz))+abs(dot(normal,l.emitter_v.xyz))) : l.params.y;
    }
    return center>extent ? 1 : (center < -extent ? -1 : 0);
}
bool emitter_delta(LightValues l) {
#ifndef VORK_NO_AREA_SPREAD
    if(l.position.w==3. && l.emitter_v.w<0.) return true;
#endif
    return l.position.w!=3. && l.params.y==0.;
}
float3 local_emitter_radiance<V:IVariant>(LightValues l,float3 world,float3 direction,
    float distance,StructuredBuffer<uint> words) {
    let radius=l.params.y;
    return l.radiance.rgb/(4.*REG_PI*REG_PI*radius*radius)
        *emitter_window(l,world,direction,distance)*emitter_profile<V>(l,-direction,words);
}
EmitterEvaluation emitter_eval_li<V:IVariant>(LightValues l, float3 world, float3 direction, StructuredBuffer<uint> words,float minimum=0.) {
    EmitterEvaluation result={};if (emitter_delta(l)) {return result;}
    if (l.position.w==0.) {
        let axis=normalize(-l.direction.xyz);let sine=sin(l.params.y);
        let perpendicular=cross(axis,direction);
        if (dot(axis,direction)<=0. || dot(perpendicular,perpendicular)>sine*sine) {return result;}
        let half_sine=sin(l.params.y*.5);
        result.pdf=1./(4.*REG_PI*half_sine*half_sine);
        result.radiance=l.radiance.rgb*emitter_profile<V>(l,-direction,words)/(REG_PI*sine*sine);result.distance=REG_FP32_MAX;
        return result;
    }
    if (l.position.w<3.) {
        let delta=l.position.xyz-world;let squared=dot(delta,delta);let radius=l.params.y;
        let along=dot(delta,direction);
        if(l.falloff.y==REG_EMITTER_RECEIVER_DISK) {
            if(along<=0.) return result;
            result.distance=squared/along;
            let offset=result.distance*direction-delta;
            if(dot(offset,offset)>radius*radius) return result;
            let height=emitter_disk_cap_height(sqrt(squared),radius);
            result.pdf=1./(REG_TAU*height);
        } else {
            let perpendicular=cross(delta,direction);
            let discriminant=radius*radius-dot(perpendicular,perpendicular);
            if(discriminant<0.) return result;
            if(squared<=radius*radius) {
                if(l.falloff.y!=REG_EMITTER_TWO_SIDED_SPHERE) return result;
                result.distance=along+sqrt(discriminant);
                if(result.distance<=0.) return result;
                result.pdf=1./(4.*REG_PI);
            } else {
                if(along<=0.) return result;
                let ratio=radius*radius/squared;
                result.pdf=(1.+sqrt(1.-ratio))/(REG_TAU*ratio);
                let half_chord=sqrt(discriminant);
                result.distance=along-half_chord;
                // A clipped entry leaves the inner face visible on two-sided lamps.
                if(result.distance<minimum && l.falloff.y==REG_EMITTER_TWO_SIDED_SPHERE)
                    result.distance=along+half_chord;
            }
        }
        result.radiance=local_emitter_radiance<V>(l,world,direction,result.distance,words);
        return result;
    }
#ifndef VORK_NO_AREA_SPREAD
    if(l.emitter_v.w!=0.) return spread_eval_li<V>(l,world,direction,words);
#endif
    let center=l.position.xyz-world;
    if(dot(l.direction.xyz,-center)<=0.) {return result;}
    let u=l.emitter_u.xyz*.5;let v=l.emitter_v.xyz*.5;
    let ellipse=l.emitter_u.w>0.;
    let normal=cross(u,v);let square=dot(normal,normal);if (square<=0.) {return result;}
    let denominator=dot(normal,direction);if (denominator==0.) {return result;}
    let distance=dot(normal,center)/denominator;if (distance<=0.) {return result;}
    let q=distance*direction-center;
    let uu=dot(u,u);let uv=dot(u,v);let vv=dot(v,v);
    let qu=dot(q,u);let qv=dot(q,v);
    let coordinate=float2(qu*vv-qv*uv,qv*uu-qu*uv)/square;
    if (ellipse ? dot(coordinate,coordinate)>1. : any(abs(coordinate)>1.)) {return result;}
    let area=4.*sqrt(square)*(ellipse ? REG_PI*.25 : 1.);
    result.pdf=distance*distance/(area*abs(denominator)/sqrt(square));
#ifdef VORK_FACE_IMAGES
    let profile=emitter_profile<V>(l,-direction,words);
    let window=l.position.w>0. ? emitter_window(l,world,direction,distance) : 1.;
    if(!V.has_emitter_profiles || asuint(l.radiance.w)==0u)
        result.radiance=l.radiance.rgb*profile/(REG_PI*area)*window;
    else result.radiance=panel_radiance(l.radiance.rgb,emitter_face<V>(l,q,words),profile,1./(REG_PI*area),window);
#else
    result.radiance=l.radiance.rgb*emitter_profile<V>(l,-direction,words)/(REG_PI*area);
#endif
    result.distance=l.position.w>0. ? distance : REG_FP32_MAX;
#ifndef VORK_FACE_IMAGES
    if (l.position.w>0.) {result.radiance*=emitter_window(l,world,direction,distance);}
#endif
    return result;
}

// Spherical analytic sources are primary-camera endpoints independent of the
// diffuse, glossy and transmission proposals. Use their ordinary radiance.
EmitterEvaluation camera_local_emitter(Frame f,StructuredBuffer<Light> source_lights,StructuredBuffer<uint> words,
    float3 origin,float3 direction,float minimum,float maximum,out uint source) {
    EmitterEvaluation nearest={};
    nearest.distance=maximum;
    source=~0u;
    if(f.shadow_links.w==0u) return nearest;
    for(uint i=0u;i<uint(frame_light_count(f));i++) {
        let record=source_lights[i];
        if((record.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&REG_RAY_CAMERA)==0u) continue;
        let light=specialized_light<Unspecialized>(record);
        if(light.position.w!=1. && light.position.w!=2.) continue;
        let hit=emitter_eval_li<Unspecialized>(light,origin,direction,words,minimum);
        if(hit.distance>=minimum && hit.distance<nearest.distance && any(hit.radiance>0.)) {
            nearest=hit;
            source=i;
        }
    }
    return nearest;
}
