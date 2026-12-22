// Resolve, lens/shutter filtering and exact output controls. Native slots follow resolve_native.rs.
import orthonormal_basis;
import radiance_terms;
import receiver_hemisphere;
import vork_constants;
import output_diagnostics;
import vork_prelude;
import vork_sampling;
import vork_visibility;
[[vk::binding(67,0)]] StructuredBuffer<uint> sampling;

uint2 dimensions(Texture2D<float4> t) { uint w,h;t.GetDimensions(w,h);return uint2(w,h); }
uint2 dimensions(Texture2D<uint4> t) { uint w,h;t.GetDimensions(w,h);return uint2(w,h); }
uint3 dimensions(Texture3D<float4> t) { uint w,h,d;t.GetDimensions(w,h,d);return uint3(w,h,d); }
uint pack_unorm(float4 v) {uint4 q=uint4(round(saturate(v)*255.));return q.x|(q.y<<8u)|(q.z<<16u)|(q.w<<24u);}

[[vk::binding(0,0)]] Texture2D<float4> color;
[[vk::binding(1,0)]] Texture2D<float4> depth;
[[vk::binding(2,0)]] Texture2D<uint4> ids;
[[vk::binding(11,0)]] StructuredBuffer<float> diffuse_response;
[[vk::binding(0,1)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> output;
[[vk::binding(4,0)]] RWStructuredBuffer<uint> pixels;
[[vk::binding(47,0)]] RWStructuredBuffer<uint> nonfinite;
import loop_bound;
[[vk::binding(5,0)]] ConstantBuffer<Frame> frame;
[[vk::binding(6,0)]] Texture2D<float4> normals;
[[vk::binding(7,0)]] Texture2D<float4> ambient;
[[vk::binding(8,0)]] Texture2D<float4> ao_texture;
[[vk::binding(58,0)]] Texture2D<float4> ao_cell_receivers;
[[vk::binding(68,0)]] Texture2D<float4> ao_receivers;
[[vk::binding(69,0)]] Texture2D<float4> ao_normals;

[[vk::binding(9,0)]] Texture2D<float4> motion;
[[vk::binding(10,0)]] RWStructuredBuffer<float4> accumulation;
[[vk::binding(12,0)]] SamplerState env_sampler;
// The forward BRDF's prefiltered environment remains the miss radiance.
// Split-sum response follows the split-sum F0*energy.x + F90*energy.y approximation;
// screen marching is local to vork, with no imported scene/framegraph machinery.
[[vk::binding(16,0)]] Texture2D<float4> env_specular;

[[vk::binding(41,0)]] Texture2D<float4> indirect;
import vork_control_sample;
[[vk::binding(43,0)]] StructuredBuffer<uint> control_material_words;
[[vk::binding(44,0)]] StructuredBuffer<Light> control_lights;
#ifdef VORK_RESOLVE_SINGLE
[[vk::binding(51,0)]] Texture2D<float> raster_depth;
[[vk::binding(52,0)]] Texture2D<uint4> raster_ids;
[[vk::binding(53,0)]] Texture2D<float4> raster_normals;
[[vk::binding(54,0)]] Texture2D<float4> raster_ambient;
[[vk::binding(55,0)]] Texture2D<float4> raster_motion;
static const uint raster_samples=1;
#else
[[vk::binding(51,0)]] Texture2DMS<float> raster_depth;
[[vk::binding(52,0)]] Texture2DMS<uint4> raster_ids;
[[vk::binding(53,0)]] Texture2DMS<float4> raster_normals;
[[vk::binding(54,0)]] Texture2DMS<float4> raster_ambient;
[[vk::binding(55,0)]] Texture2DMS<float4> raster_motion;
static const uint raster_samples=4;
#endif
// EffectPlan::fuse_controls excludes GI, traced reflections, denoising and
// compositing. Keep that contract static so unused filters cannot inflate it.
#ifdef VORK_RESOLVE_FUSED
static const bool fused_controls=true;
#else
static const bool fused_controls=false;
#endif
static RasterControls raster_controls;
float4 control_depth(int2 p) {if(fused_controls) return raster_controls.depth;return depth.Load(int3(p,0));}
uint4 control_ids(int2 p) {if(fused_controls) return raster_controls.ids;return ids.Load(int3(p,0));}
float4 control_normals(int2 p) {if(fused_controls) return raster_controls.normals;return normals.Load(int3(p,0));}
float4 control_ambient(int2 p) {if(fused_controls) return raster_controls.ambient;return ambient.Load(int3(p,0));}
float4 control_motion(int2 p) {if(fused_controls) return raster_controls.motion;return motion.Load(int3(p,0));}
struct ResolveHemisphereGrid : IReceiverHemisphereGrid {
    static uint2 extent() { return dimensions(ao_texture); }
    static float4 load_ao(int2 q) { return ao_texture.Load(int3(q,0)); }
    static float4 load_cell_receiver(int2 q) { return ao_cell_receivers.Load(int3(q,0)); }
    static float3 load_indirect(int2 q) { return indirect.Load(int3(q,0)).rgb; }
}

float4 hemisphere(int2 p) {
    if(fused_controls || (frame.ao.y<=0. && frame.flags.w==0.)) {return float4(0.,0.,0.,1.);}
    let receiver=ao_receivers.Load(int3(p,0));
    if(receiver.w>=1.) {return float4(0.,0.,0.,1.);}
    if(frame.ao.w==1.) {
        var incident=float3(0.);
        if(frame.flags.w>0.) {incident=indirect.Load(int3(p,0)).rgb;}
        return float4(incident,ao_texture.Load(int3(p,0)).x);
    }
    let normal=ao_normals.Load(int3(p,0));
    return receiver_hemisphere<ResolveHemisphereGrid>(frame,p,receiver.xyz,normalize(normal.xyz),false,asuint(normal.w));
}

[[vk::binding(24,0)]] Texture2DArray<float4> reflections;
// Preserve per-pixel Monte Carlo estimates for the final denoiser. Filtering
// signed replacement terms here both moves the retained environment baseline
// across receivers and turns sampling noise into spatially coherent features.
float3 screen_reflection(int2 p) {
    if (fused_controls || frame.projection.z!=REG_REFLECTIONS_RAY || frame.sampling.w==0u) {return float3(0.);}
    var sum=float3(0.);
    for (uint c=0u;c<REG_REFLECTION_CLASSES;c++) {sum+=reflections.Load(int4(p,int(c),0)).rgb;}
    return sum;
}
bool colour_requires_controls() {
    return !fused_controls && (frame.flags.w>0. || (frame.projection.z==REG_REFLECTIONS_RAY && frame.sampling.w>0u));
}
[[vk::binding(46,0)]] StructuredBuffer<Object> studio_objects;
[[vk::binding(72,0)]] RWStructuredBuffer<float> studio_casters;
[[vk::binding(71,0)]] RWStructuredBuffer<float> studio_depth;
// Each workgroup writes shadow-visible depth plus the nearest depth in
// 4x4 and 32x32 blocks. Empty blocks have far depth, including partial
// blocks at the image edges. All three levels use the same caster decision.
groupshared float studio_minima[64];
#ifndef VORK_RESOLVE_SINGLE
float3 load_studio_normal(int2 p,int sample) {
#ifdef VORK_METAL
    return load_ms(raster_normals,p,sample).xyz;
#else
    return raster_normals.Load(p,sample).xyz;
#endif
}
#endif
struct StudioReceiver {
    float depth;
    uint object;
    float3 normal;
};

#ifdef VORK_RESOLVE_SINGLE
// Single-sample rasterization has already published exactly one receiver per
// pixel. Keep its guides in place and use the same depth for eligible casters.
StudioReceiver studio_receiver(int2 p, uint2 size) {
    StudioReceiver receiver;
    receiver.depth=raster_depth.Load(int3(p,0));
    receiver.object=0u;
    receiver.normal=float3(0.);
    if ((uint(frame.projection.w)&REG_OUTPUT_STUDIO_VISIBILITY_CONTROLS)!=0u) {
        if (receiver.depth<1.) {
            let guide=ao_normals.Load(int3(p,0));
            receiver.object=asuint(guide.w);
            receiver.normal=guide.xyz;
        }
    } else {
        receiver.object=raster_ids.Load(int3(p,0)).y;
        receiver.normal=raster_normals.Load(int3(p,0)).xyz;
    }
    return receiver;
}
float studio_caster_depth(int2 p, uint2 size) {
    let z=raster_depth.Load(int3(p,0));
    if (z>=1.) return 1.;
    uint object;
    if ((uint(frame.projection.w)&REG_OUTPUT_STUDIO_VISIBILITY_CONTROLS)!=0u) {
        object=asuint(ao_normals.Load(int3(p,0)).w);
    } else {
        object=raster_ids.Load(int3(p,0)).y;
    }
    return casts_shadow(studio_objects[object].metadata.y) ? z : 1.;
}
#else
// At a multisampled edge the closest receiver can hide an eligible sample.
StudioReceiver studio_receiver(int2 p, uint2 size) {
    let pixels=size.x*size.y;
    let index=uint(p.y)*size.x+uint(p.x);
    StudioReceiver receiver;
    receiver.depth=studio_depth[index];
    receiver.object=asuint(studio_depth[2u*pixels+index]);
    let oct=unpackHalf2x16ToFloat(asuint(studio_depth[pixels+index]));
    receiver.normal=oct.x>1. ? float3(0.) : decode_octahedron(oct);
    return receiver;
}
float store_studio_guides(int2 p, uint2 size) {
    let surface=sample_surface(p,raster_depth,raster_ids,raster_samples);
    let z=surface.depth.x;
    let object=surface.ids.y;
    let n=load_studio_normal(p,surface.nearest);
    var caster=1.;
    for (int s=0;s<int(raster_samples);s++) {
#ifdef VORK_METAL
        let d=load_ms(raster_depth,p,s);
        let id=load_ms(raster_ids,p,s).y;
#else
        let d=raster_depth.Load(p,s);
        let id=raster_ids.Load(p,s).y;
#endif
        if (d<caster && casts_shadow(studio_objects[id].metadata.y)) caster=d;
    }
    let pixels=size.x*size.y;
    let index=uint(p.y)*size.x+uint(p.x);
    studio_casters[index]=caster;
    studio_depth[index]=z;
    let oct=z<1. && dot(n,n)>0. ? encode_octahedron(n) : float2(2.,0.);
    studio_depth[pixels+index]=asfloat(packHalf2x16(oct));
    studio_depth[2u*pixels+index]=asfloat(object);
    return caster;
}
float studio_caster_depth(int2 p, uint2 size) {
    return studio_casters[uint(p.y)*size.x+uint(p.x)];
}
#endif
uint studio_observation_index(uint index, uint2 size) {
#ifdef VORK_RESOLVE_SINGLE
    return index;
#else
    return 3u*size.x*size.y+index;
#endif
}
uint studio_block_index(uint2 tile,uint level,uint2 size) {
    let fine=(size+3u)/4u;
#ifdef VORK_RESOLVE_SINGLE
    let start=0u;
#else
    let start=size.x*size.y;
#endif
    if (level==4u) return start+tile.y*fine.x+tile.x;
    return start+fine.x*fine.y+tile.y*((size.x+31u)/32u)+tile.x;
}
void build_studio_depth(uint2 tile,uint lane) {
    let size=uint2(frame.display.yz);
    var closest=1.;
    for (uint y=0u;y<4u;y++) for (uint x=0u;x<4u;x++) {
        let p=tile*4u+uint2(x,y);
        if (all(p<size)) {
#ifdef VORK_RESOLVE_SINGLE
            let z=studio_caster_depth(int2(p),size);
#else
            let z=store_studio_guides(int2(p),size);
#endif
            closest=min(closest,z);
        }
    }
    if (all(tile*4u<size)) studio_casters[studio_block_index(tile,4u,size)]=closest;
    studio_minima[lane]=closest;
    GroupMemoryBarrierWithGroupSync();
    if (lane==0u) {
        for (uint i=1u;i<64u;i++) closest=min(closest,studio_minima[i]);
        studio_casters[studio_block_index(tile/8u,32u,size)]=closest;
    }
}
[shader("compute")] [numthreads(8,8,1)]
void studio_bounds(uint3 gid:SV_DispatchThreadID,uint lane:SV_GroupIndex) {build_studio_depth(gid.xy,lane);}
[shader("compute")] [numthreads(8,8,1)]
void studio_bounds_single(uint3 gid:SV_DispatchThreadID,uint lane:SV_GroupIndex) {build_studio_depth(gid.xy,lane);}
float3 studio_position(int2 p,float z) {
    let ndc=(float2(p)+.5)/frame.display.yz*float2(2.,-2.)+float2(-1.,1.);
    let h=mul(float4(ndc,z,1.),frame.inverse_vp);
    return h.xyz/h.w;
}
// Preserve the native horizontal pixel footprint at the delivered row
// count. Grid rounding must not change the authored camera's contact reach.
float studio_pixel_width(int2 p,float z,float3 center) {
    let width=length(studio_position(p+int2(1,0),z)-center);
    if (frame.preview_film.x<=0.) return width;
    let grid_aspect=frame.display.y/frame.display.z;
    let film_aspect=frame.preview_film.x/frame.preview_film.y;
    return width*(grid_aspect/film_aspect);
}
// Trace a continuous segment towards the camera-relative studio key. A finite
// depth slab rejects unrelated foreground silhouettes and caps shadow length.
float studio_observation(int2 p,float z,float3 normal) {
    if (z>=1.) return 1.;
    let center=studio_position(p,z);
    let pixel_width=studio_pixel_width(p,z,center);
    let reach=max(1e-8,pixel_width*frame.display.z*frame.clay_surface.z);
    let jitter=screen_ray_hash(uint2(p),0u,0u);
    let phase=float2(jitter&65535u,jitter>>16u)/65536.;
    let axis=normalize(frame.clay_key.xyz);
    let basis=orthonormal_basis(axis);
    let spread=length(float2(.22,.12));
    let start=mul(float4(center,1.),frame.vp);
    // Each 5x5 reconstruction neighborhood visits every equal-area disk
    // stratum once. The two linear permutations are independent modulo 5.
    // Pixel-keyed jitter decorrelates observations within each stratum.
    let column=uint(p.x)+2u*uint(p.y);
    let row=2u*uint(p.x)+3u*uint(p.y);
    let angle=6.28318530718*(float(column%5u)+phase.x)/5.;
    let radius=sqrt((float(row%5u)+phase.y)/5.);
    let key=normalize(axis+radius*spread*(cos(angle)*basis[0]+sin(angle)*basis[1]));
    let direction=mul(frame.view,float4(key,0.)).xyz;
    let cosine=dot(normal,direction);
    if (!(cosine>0.)) return 1.;
    let travel=mul(float4(direction*reach,0.),frame.vp);
    // Clip against the near plane before projecting the endpoint.
    let limit=travel.z<0. ? min(1.,-start.z/travel.z) : 1.;
    let end=start+limit*travel;
    if (end.w<=0.) return 1.;
    let span=(end.xy/end.w-start.xy/start.w)*float2(.5,-.5)*frame.display.yz;
    let stride=1./max(abs(span),float2(1e-8));
    let step=int2(sign(span));
    let origin=float2(p)+.5;
    let size=uint2(frame.display.yz);
    let z0=start.z/start.w;
    let z1=end.z/end.w;
    var q=p;
    var entry=0.;
    var blocked=0.;
    // Spend the first part of the budget on contiguous hierarchy traversal:
    // a thin silhouette can fall entirely between two evenly spaced probes.
    // For long unresolved rays, distribute the remaining visits across the
    // visible tail. Clip that tail to the viewport before choosing a stride.
    let edge=select(step>0,float2(size)-origin,origin);
    let screen_end=min(1.,min(edge.x*stride.x,edge.y*stride.y));
    const uint contiguous=32u;
    const uint probes=16u;
    let offset=float(screen_ray_hash(uint2(p),1u,0u)&65535u)/65536.;
    var tail_start=0.;
    var spacing=0.;
    for (uint crossed=0u;crossed<contiguous+probes;crossed++) {
        if (crossed==contiguous) {
            tail_start=entry;
            spacing=max(screen_end-entry,0.)/float(probes);
        }
        if (crossed>=contiguous) {
            entry=max(entry,tail_start+(float(crossed-contiguous)+offset)*spacing);
            if (entry>=screen_end) break;
            q=int2(floor(origin+span*entry));
        }
        if (any(q<0) || any(q>=int2(size)) || !(entry<1.)) break;
        // Device depth is affine along the projected segment. If its
        // entire interval is nearer than the block minimum, no texel in
        // the block can intersect, even a one-pixel caster.
        var next=float2(0.);
        var boundary=int2(0);
        var other_depth=1.;
        [unroll]
        for (uint depth=0u;depth<3u;depth++) {
            let level=depth==0u ? 32 : (depth==1u ? 4 : 1);
            let tile=q/level;
            boundary=(tile+int2(step.x>0,step.y>0))*level;
            next=abs(float2(boundary)-origin)*stride;
            if (step.x==0) next.x=1e20;
            if (step.y==0) next.y=1e20;
            let leave=min(1.,min(next.x,next.y));
            if (level==1) {
                other_depth=studio_caster_depth(q,size);
                break;
            }
            let nearest=studio_casters[studio_block_index(uint2(tile),uint(level),size)];
            if (nearest>=max(lerp(z0,z1,entry),lerp(z0,z1,leave))+2e-7 || nearest>=1.) break;
        }
        let leave=max(entry,min(1.,min(next.x,next.y)));
        let here=q;
        let begin=entry;
        entry=leave;
        q=int2(floor(origin+span*leave));
        if (next.x<=leave) q.x=boundary.x-int(step.x<0);
        if (next.y<=leave) q.y=boundary.y-int(step.y<0);
        // The reconstructed minor coordinate can round back across a
        // corner just visited. Each axis must advance monotonically.
        q=select(step>0,max(q,here),min(q,here));
        if (other_depth>=1.) continue;
        let u=lerp(begin,leave,phase.y);
        let t=limit*u*start.w/lerp(end.w,start.w,u);
        let other=studio_position(here,other_depth);
        let front=mul(float4(other-center-direction*(reach*t),0.),frame.view).z;
        let above=dot(normal,other-center);
        if (above<=pixel_width || front<=pixel_width || front>=reach*.5) continue;
        let hit=smoothstep(pixel_width,3.*pixel_width,above)
            *smoothstep(pixel_width,4.*pixel_width,front)
            *saturate(1.-front/(reach*.5))*(1.-t);
        blocked=max(blocked,hit);
        // All remaining weights are bounded by their decreasing reach fade.
        if (blocked>=1.-t) break;
    }
    return 1.-frame.clay_surface.w*blocked*saturate(3.*cosine);
}
void trace_studio_visibility(uint3 gid) {
    let size=uint2(frame.display.yz);
    if (any(gid.xy>=size)) return;
    let i=gid.y*size.x+gid.x;
    let p=int2(gid.xy);
    let receiver=studio_receiver(p,size);
    studio_depth[studio_observation_index(i,size)]=studio_observation(p,receiver.depth,receiver.normal);
}
[shader("compute")] [numthreads(8,8,1)]
void studio_trace(uint3 gid:SV_DispatchThreadID) {trace_studio_visibility(gid);}
[shader("compute")] [numthreads(8,8,1)]
void studio_trace_single(uint3 gid:SV_DispatchThreadID) {trace_studio_visibility(gid);}

float studio_visibility(int2 p) {
    let size=uint2(frame.display.yz);
    let i=uint(p.y)*size.x+uint(p.x);
    let receiver=studio_receiver(p,size);
    let z=receiver.depth;
    if (z>=1.) return 1.;
    let normal=receiver.normal;
    let center=studio_position(p,z);
    let width=studio_pixel_width(p,z,center);
    var sum=0.;
    var weights=0.;
    for (int y=-2;y<=2;y++) for (int x=-2;x<=2;x++) {
        let q=p+int2(x,y);
        if (any(q<0) || any(q>=int2(size))) continue;
        let j=uint(q.y)*size.x+uint(q.x);
        let other=studio_receiver(q,size);
        if (other.depth>=1. || other.object!=receiver.object) continue;
        let position=studio_position(q,other.depth);
        let distance=abs(dot(normal,position-center));
        let weight=float((3-abs(x))*(3-abs(y)))
            *saturate(1.-distance/max(width,1e-8))*saturate((dot(normal,other.normal)-.8)*5.);
        sum+=weight*studio_depth[studio_observation_index(j,size)];
        weights+=weight;
    }
    return weights>0. ? sum/weights : studio_depth[studio_observation_index(i,size)];
}
float3 linear_color(int2 p) {
    if ((frame.integrator.w & REG_INTEGRATOR_STUDIO_CLAY)!=0u)
    {
        let studio=color.Load(int3(p,0)).rgb;
        if ((frame.integrator.w & REG_INTEGRATOR_STUDIO_CONTACT)==0u) return studio;
        return studio*studio_visibility(p);
    }
    // Spectral matching functions have signed RGB samples. Retain the signs
    // until exposure integration; clipping each sample biases their mean.
    if (!colour_requires_controls()) {return color.Load(int3(p,0)).rgb;}
    if(frame.flags.w==float(REG_CAMERA_INDIRECT_PER_SLOT)) {
        let size=dimensions(color);let pixels=size.x*size.y;
        let index=uint(p.y)*size.x+uint(p.x);
        let count=uint(diffuse_response[3u*pixels+index]);
        var resolved=color.Load(int3(p,0)).rgb+screen_reflection(p);
        for(uint slot=0u;slot<count;slot++) {
            let dst=4u*pixels+(index*frame.sampling.w+slot)*REG_CAMERA_HEMISPHERE_WORDS;
            let world=float3(diffuse_response[dst],diffuse_response[dst+1u],diffuse_response[dst+2u]);
            let normal=decode_octahedron(unpackHalf2x16ToFloat(asuint(diffuse_response[dst+3u])));
            let receiver_key=asuint(diffuse_response[dst+4u]);
            let baseline=float3(diffuse_response[dst+5u],diffuse_response[dst+6u],diffuse_response[dst+7u]);
            let response=float3(diffuse_response[dst+8u],diffuse_response[dst+9u],diffuse_response[dst+10u]);
            let estimate=receiver_hemisphere<ResolveHemisphereGrid>(frame,p,world,normal,true,receiver_key);
            resolved+=response*estimate.rgb-baseline*(1.-estimate.a);
        }
        return resolved;
    }
    let estimate=hemisphere(p);let visibility=estimate.a;
    // This attachment carries only the exact diffuse baseline. Glossy,
    // emission and direct light belong to independent providers.
    let fill=control_ambient(p).rgb;
    var response=float3(0.);
    // The decoupled receiver gates the estimate (hemisphere); pixels without opaque slots carry a zero response.
    if (!fused_controls && frame.flags.w>0.) {
        let at=(uint(p.y)*dimensions(color).x+uint(p.x))*3u;
        response=float3(diffuse_response[at],diffuse_response[at+1u],diffuse_response[at+2u]);
        // The shade's coverage- and transmittance-weighted response (decoupled.slang).

    }
    return compose_indirect(color.Load(int3(p,0)).rgb,fill,visibility,screen_reflection(p),response,estimate.rgb);
}
// One exposure sample as associated colour, the authority through
// accumulation, denoising and composition. Forward colour is premultiplied
// over transparent black, so a sample may carry radiance with no coverage (a
// glow in front of a transparent background). Its coverage is an estimate
// whose samples may lie outside [0,1]; it is clamped once, on the mean. An
// opaque film is fully covered.
float4 sample_associated(int2 p) {
    return float4(linear_color(p),select(frame.flags.z>0.,color.Load(int3(p,0)).a,max(frame.composite_optics.y,1.)));
}
// Display colour, derived once from the completed mean: straight colour under
// coverage. Without coverage there is no straight colour and the display takes
// the associated colour as it is, which alpha hides in a format that has it.
float3 display_color(float4 associated) {
    var color=associated.rgb;
    if (associated.a>0.) {color/=associated.a;}
    return color;
}
[[vk::binding(45,0)]] StructuredBuffer<float4> post_color;
uint2 output_size() {uint w,h;output.GetDimensions(w,h);return uint2(w,h);}
void store_color(float4 associated,float3 unassociated,float alpha,uint2 pixel,uint i,uint count,uint flags) {
    if (!all(isfinite(associated)) || !all(isfinite(unassociated)) || !isfinite(alpha)) {InterlockedMax(loop_errors[0],REG_RADIANCE_NONFINITE);}
    check_nonfinite(nonfinite,REG_NONFINITE_RESOLVE,associated);
    if ((flags&REG_OUTPUT_FLOAT_COLOR)!=0u) {
        // Keep signed matching lobes through integration and denoising.
        // Clamp only the published scene-linear beauty, after those consumers.
        if ((flags&REG_OUTPUT_CLAMP_SPECTRAL_BEAUTY)!=0u && (frame.camera_program.z&1u)!=0u) {
            associated.rgb=max(associated.rgb,0.);
        }
        for(var channel=0u;channel<4u;channel++) {
            pixels[(REG_FLOAT_COLOR_PLANE+channel)*count+i]=asuint(associated[channel]);
        }
    }
    if ((flags&(REG_OUTPUT_GPU_COLOR|REG_OUTPUT_COLOR_PLANE))!=0u) {
        let base=uint(frame.display.w);let value=float4(unassociated,alpha);
        for(uint channel=0u;channel<4u;channel++) {pixels[(base+channel)*count+i]=asuint(value[channel]);}
    }
}

void resolve_pixel(uint3 gid) {
    let size=uint2(frame.display.yz);if (gid.x>=size.x || gid.y>=size.y) {return;}
    let p=int2(gid.xy);let i=gid.y*size.x+gid.x;let count=size.x*size.y;
    let full_i=gid.y*size.x+gid.x;
    let batch_samples=max(frame.composite_optics.y,1.);
    let flags=uint(frame.projection.w);let final_sample=frame.integrator.x!=0u || frame.temporal.x+batch_samples>=frame.temporal.z;
    let controls=REG_OUTPUT_DEPTH_IDS|REG_OUTPUT_NORMALS|REG_OUTPUT_MOTION|REG_OUTPUT_FLOAT_DEPTH|REG_OUTPUT_FLOAT_NORMALS|REG_OUTPUT_FLOAT_MOTION;
    // Studio colour uses the completed shadow hierarchy. Only the final
    // control exports consume the fused raster samples here.
    if (fused_controls && final_sample && (flags&controls)!=0u) {
        raster_controls=sample_controls(p,raster_depth,raster_ids,raster_normals,raster_ambient,raster_motion,raster_samples);
        resolve_visible_controls(raster_controls,gid.xy,size,frame,control_lights,control_material_words);
    }
    if ((flags&(REG_OUTPUT_GPU_COLOR|REG_OUTPUT_COLOR_PLANE|REG_OUTPUT_FLOAT_COLOR|REG_OUTPUT_FLOAT_NOISY))!=0u) {
        float3 linear;float alpha;float4 associated;float4 noisy=float4(0.);
        if (!fused_controls && frame.post.x>0.) {
            if (!final_sample) {return;}
            associated=post_color[full_i];
            alpha=associated.a;
            linear=display_color(associated);
            if ((flags&REG_OUTPUT_FLOAT_NOISY)!=0u) {
                noisy=accumulation[full_i]/max(frame.temporal.y,1.);
                noisy.a=clamp(noisy.a,0.,1.);
            }
        } else {
            associated=sample_associated(p);
            if (frame.temporal.y>1.) {
                var total=associated;
                if (frame.temporal.x>0.) {total+=accumulation[full_i];}
                accumulation[full_i]=total;
                associated=total/(frame.temporal.x+batch_samples);
            }
            associated.a=clamp(associated.a,0.,1.);
            noisy=associated;
            alpha=associated.a;linear=display_color(associated);
        }
        if (!final_sample) {return;}
        if ((flags&REG_OUTPUT_FLOAT_NOISY)!=0u) {
            if (!all(isfinite(noisy))) {InterlockedMax(loop_errors[0],REG_RADIANCE_NONFINITE);}
            let noisy_base=uint(frame.flags.y);
            for(var channel=0u;channel<4u;channel++) {
                pixels[(noisy_base+channel)*count+i]=asuint(noisy[channel]);
            }
        }
        if ((flags&(REG_OUTPUT_GPU_COLOR|REG_OUTPUT_COLOR_PLANE|REG_OUTPUT_FLOAT_COLOR))!=0u) {
            store_color(associated,linear,alpha,gid.xy,i,count,flags);
        }
    }
    if (!final_sample || (flags&controls)==0u) {return;}
    // Analytic camera emitters have a finite depth without a mesh object ID.
    let z=control_depth(p).x;let has_depth=z<1.;var packed_ids=0u;
    if (has_depth) {packed_ids=control_ids(p).x;}
    let id=packed_ids&REG_INDIRECT_ID_MASK;
    if (frame.preview_film.w>0.) {
        pixels[uint(frame.preview_film.w)*count+i]=asuint(float(packed_ids>>16u));
    }
    let perspective=frame.params.x*frame.params.y/(frame.params.y-z*(frame.params.y-frame.params.x));
    let metric=select((frame.camera_program.z&2u)!=0u,z/(1.-z),select(frame.flags.x>0.5,lerp(frame.params.x,frame.params.y,z),perspective));
    var normal=float3(0.);var velocity=float2(0.);
    if (id!=0u && (flags&(REG_OUTPUT_NORMALS|REG_OUTPUT_FLOAT_NORMALS))!=0u) {
        normal=normalize((mul(float4(control_normals(p).xyz,0.),frame.view)).xyz);
    }
    if ((frame.camera_program.z&2u)==0u && id!=0u && (flags&(REG_OUTPUT_MOTION|REG_OUTPUT_FLOAT_MOTION))!=0u) {velocity=control_motion(p).xy;}
    if ((flags&REG_OUTPUT_FLOAT_DEPTH)!=0u) {pixels[REG_FLOAT_DEPTH_PLANE*count+i]=asuint(select(has_depth,metric,REG_EXR_BACKGROUND_DEPTH));}
    if ((flags&REG_OUTPUT_FLOAT_NORMALS)!=0u) {
        for(var channel=0u;channel<3u;channel++) {pixels[(REG_FLOAT_NORMAL_PLANE+channel)*count+i]=asuint(normal[channel]);}
    }
    if ((flags&REG_OUTPUT_FLOAT_MOTION)!=0u) {
        let pixel_motion=velocity*float2(size);
        for(var channel=0u;channel<2u;channel++) {pixels[(REG_FLOAT_MOTION_PLANE+channel)*count+i]=asuint(pixel_motion[channel]);}
    }
    if ((flags&REG_OUTPUT_DEPTH_IDS)!=0u) {
        let quantized=select(has_depth,uint(clamp(round(metric/frame.params.y*REG_UNORM16_MAX),1.,REG_UNORM16_MAX)),0u);
        pixels[count+i]=(min(id,REG_UNORM16_MAX_U32)<<16u)|quantized;
    }
    if ((flags&REG_OUTPUT_NORMALS)!=0u) {
        let encoded=select(id!=0u,normal*.5+.5,float3(0.));
        pixels[count*2u+i]=pack_unorm(float4(encoded,select(id!=0u,1.,0.)));
    }
    if ((flags&REG_OUTPUT_MOTION)!=0u) {
        let encoded=uint2(round(clamp(velocity*.5+.5,float2(0.),float2(1.))*REG_UNORM16_MAX));
        pixels[count*3u+i]=encoded.x|(encoded.y<<16u);
    }
}

// Resolve filtering and all shutter samples before any nonlinear highlight extraction.
void resolve_post_source(uint3 gid) {
    let size=dimensions(color);
    if (any(gid.xy>=size)) {return;}
    let p=int2(gid.xy);let i=gid.y*size.x+gid.x;
    var associated=sample_associated(p);
    let batch_samples=max(frame.composite_optics.y,1.);
    if (frame.temporal.x>0.) {associated+=accumulation[i];}
    // The completed sum is what the denoiser, the reconstruction and every
    // compositor read: its coverage is finalised here, once, on the mean.
    if (frame.temporal.x+batch_samples>=frame.temporal.y) {associated.a=clamp(associated.a,0.,frame.temporal.y);}
    if (!all(isfinite(associated))) {InterlockedMax(loop_errors[0],REG_RADIANCE_NONFINITE);}
    accumulation[i]=associated;
}

[shader("compute")] [numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void post_source(uint3 gid : SV_DispatchThreadID) {resolve_post_source(gid);}

[shader("compute")] [numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void post_source_single(uint3 gid : SV_DispatchThreadID) {resolve_post_source(gid);}

[shader("compute")] [numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void resolve_color(uint3 gid : SV_DispatchThreadID) {resolve_pixel(gid);}

[shader("compute")] [numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void resolve_color_single(uint3 gid : SV_DispatchThreadID) {resolve_pixel(gid);}

[shader("compute")] [numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void resolve_fused(uint3 gid : SV_DispatchThreadID) {resolve_pixel(gid);}

[shader("compute")] [numthreads(REG_COMPUTE_TILE,REG_COMPUTE_TILE,1)]
void resolve_fused_single(uint3 gid : SV_DispatchThreadID) {resolve_pixel(gid);}
