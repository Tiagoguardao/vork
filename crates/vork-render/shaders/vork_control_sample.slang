// Nearest-surface selection shared by native output/control consumers.
import vork_constants;
import vork_prelude;
import vork_visibility;
import emitter_geometry;
public struct RasterControls { public float4 depth; public uint4 ids; public float4 normals; public float4 ambient; public float4 motion; };

public void resolve_visible_controls(inout RasterControls controls,uint2 pixel,uint2 size,Frame f,
    StructuredBuffer<Light> lights,StructuredBuffer<uint> words) {
    // Both resolves carry two exact 16-bit indices through the R32Uint ID target.
    // The selected draw (y) distinguishes material ranges sharing an object ID.
    // An emitter in front clears both indices below.
    if(f.preview_film.w>0. && controls.depth.x<1.) {
        let table=words[asuint(f.preview_film.z)];
        controls.ids.x=(controls.ids.x & REG_INDIRECT_ID_MASK) | (words[table+controls.ids.y]<<16u);
    }
    if(f.shadow_links.w==0u) return;
    let ndc=(float2(pixel)+.5)/float2(size)*float2(2.,-2.)+float2(-1.,1.);
    float3 origin,direction;
    camera_ray_line(ndc,f,origin,direction);
    uint source;
    let hit=camera_local_emitter(f,lights,words,origin,direction,
        camera_clip_distance(f,origin,direction,f.params.x),camera_clip_distance(f,origin,direction,f.params.y),source);
    if(source==~0u) return;
    let clip=camera_world_clip(origin+hit.distance*direction,f);
    let depth=clip.z/clip.w;
    if(depth<controls.depth.x) {
        // The transport depth still refers to the rasterized mesh sample.
        controls.depth.x=depth;
        controls.ids=0u;
        controls.normals=0.;
        controls.motion=0.;
    }
}
// Slang emits the Load coordinate of a multisampled texture as int2 on Metal, whose
// texture2d_ms::read takes uint2. Metal calls the member with the cast.
#ifdef VORK_METAL
public float load_ms(Texture2DMS<float> t,int2 p,int s) { __intrinsic_asm "$0.read(uint2($1), uint($2)).x"; }
public float4 load_ms(Texture2DMS<float4> t,int2 p,int s) { __intrinsic_asm "$0.read(uint2($1), uint($2))"; }
public uint4 load_ms(Texture2DMS<uint4> t,int2 p,int s) { __intrinsic_asm "$0.read(uint2($1), uint($2))"; }
#define MS_LOAD(t,p,s) load_ms(t,p,s)
#else
#define MS_LOAD(t,p,s) t.Load(p,s)
#endif
public struct RasterSurface { public float2 depth; public int nearest; public uint4 ids; };
#define SURFACE_BODY \
    var z=1.;var nearest=0; \
    for(var s=0;s<int(samples);s++) { \
        let d=CONTROL_LOAD(depth,p,s);if (d<z) {z=d;nearest=s;} \
    } \
    /* Join a continuous crease within one pixel of depth slope, never a larger depth gap. */ \
    let transport=z; \
    let selected=CONTROL_LOAD(ids,p,nearest); \
    if (z<1.) { \
        var sum=0.;var covered=0u; \
        for(var s=0;s<int(samples);s++) { \
            let d=CONTROL_LOAD(depth,p,s); \
            let candidate=CONTROL_LOAD(ids,p,s); \
            let footprint=max(asfloat(candidate.w),asfloat(selected.w)); \
            let continuous=candidate.z==selected.z || abs(d-transport)<=footprint+4.*1.1920929e-7; \
            if (d<1. && candidate.y==selected.y && continuous) { \
                sum+=d;covered++; \
            } \
        } \
        z=sum/float(covered); \
    } \
    return RasterSurface(float2(z,transport),nearest,selected);
#define CONTROL_BODY \
    let surface=sample_surface(p,depth,ids,samples); \
    var fill=float3(0.); \
    for(var s=0;s<int(samples);s++) { \
        fill+=CONTROL_LOAD(ambient,p,s).rgb/float(samples); \
    } \
    let nearest=surface.nearest; \
    var normal=CONTROL_LOAD(normals,p,nearest); \
    let visibility=select(surface_visible_specular(normal.w),REG_RAY_SPECULAR,0u)|select(surface_visible_diffuse(normal.w),REG_RAY_DIFFUSE,0u); \
    normal.w=surface_encode_visibility(select(samples==1u,0.,float(nearest+1)),visibility); \
    return RasterControls(float4(surface.depth,0.,0.),surface.ids, \
        normal,float4(fill,CONTROL_LOAD(ambient,p,nearest).w), \
        CONTROL_LOAD(motion,p,nearest));
#define CONTROL_LOAD(t,p,s) MS_LOAD(t,p,s)
public RasterSurface sample_surface(int2 p,Texture2DMS<float> depth,Texture2DMS<uint4> ids,uint samples) {
    SURFACE_BODY
}
public RasterControls sample_controls(int2 p,Texture2DMS<float> depth,Texture2DMS<uint4> ids,Texture2DMS<float4> normals,Texture2DMS<float4> ambient,Texture2DMS<float4> motion,uint samples) {
    CONTROL_BODY
}
#undef CONTROL_LOAD
#define CONTROL_LOAD(t,p,s) t.Load(int3(p,0))
RasterSurface sample_surface(int2 p,Texture2D<float> depth,Texture2D<uint4> ids,uint samples) {
    SURFACE_BODY
}
public RasterControls sample_controls(int2 p,Texture2D<float> depth,Texture2D<uint4> ids,Texture2D<float4> normals,Texture2D<float4> ambient,Texture2D<float4> motion,uint samples) {
    CONTROL_BODY
}
#undef CONTROL_LOAD
#undef CONTROL_BODY
#undef SURFACE_BODY
