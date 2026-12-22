import loop_bound;
// Coverage-aware receivers for scene ray reflections.
import vork_constants;
import vork_prelude;
import vork_sampling;
import vork_visibility;
import decoupled_slots;
import reflection_bsdf;
import emitter_mesh_proposal;

uint reflection_guide_at(uint pixel,uint world_class) {
    return pixel*REG_REFLECTION_CLASSES+world_class;
}

struct ReflectionLobe { float3 reflected; float roughness; };
ReflectionLobe reflection_response(float2 payload) {
    let packed=float2(surface_specular_payload(payload.x),surface_reflection_payload(payload.y));
    let radix=REG_REFLECTION_PACK_BASE;let levels=REG_REFLECTION_PACK_LEVELS;
    let encoded=float3(packed.x%radix,floor(packed.x/radix),packed.y%radix)/levels;
    let reflected=encoded*encoded;let roughness=surface_reflection_roughness(payload.y);
    return ReflectionLobe(reflected,roughness);
}
struct ReflectionSelection { int2 pixel; float source_tag; bool eligible; };
ReflectionSelection reflection_receiver(StructuredBuffer<uint> guides,uint2 size,uint2 cell,uint world_class) {
    let pixel=min(int2(cell),int2(size)-1);
    let coverage=asfloat(guides[reflection_guide_at(uint(pixel.y)*size.x+uint(pixel.x),world_class)]);
    return ReflectionSelection(pixel,1.,coverage>0.);
}

// A traced receiver and its geometric ray origin.
struct ReflectionSite { ReflectionBsdf bsdf; ReflectionLobe receiver; float3 normal; float3 position; float3 geometric; float3 error; bool world_specular; };
// Frame-invariant camera ray basis. Plane intersections retain every valid
// positive distance without an anchor-dependent projective clamp.
struct ReflectionCamera {
    float3 right;
    float3 up;
    float3 forward;
    float2 center;
    float2 scale;
    bool ortho;
    __init(Frame frame) {
        right=float3(frame.view[0].x,frame.view[1].x,frame.view[2].x);
        up=float3(frame.view[0].y,frame.view[1].y,frame.view[2].y);
        forward=-float3(frame.view[0].z,frame.view[1].z,frame.view[2].z);
        ortho=frame.flags.x>.5;
        let clip=mul(float4(select(ortho,frame.eye.xyz,forward),select(ortho,1.,0.)),frame.vp);
        center=clip.xy/clip.w;scale=1./frame.projection.yx;
    }
    float3 point(float2 pixel,uint2 size,float3 normal,float distance) {
        let ndc=pixel/float2(size)*float2(2.,-2.)+float2(-1.,1.);
        let lateral=right*((ndc.x-center.x)*scale.x)+up*((ndc.y-center.y)*scale.y);
        let origin=select(ortho,lateral,float3(0.));let direction=forward+select(ortho,float3(0.),lateral);
        return origin+direction*((distance-dot(origin,normal))/dot(direction,normal));
    }
}
// Each full-resolution pixel supplies its own estimate.
// Decode a slot once, then visit only its covered indices. Overflow slots use
// exactly the same iterator, without a local list or another capacity bound.
struct ReflectionSlots {
    SlotLayout layout;
    uint pixel;
    int2 selected;
    uint2 size;
    uint dense;
    uint pool;
    uint slot_limit;
    uint at;
    uint word;
    uint bits;
    ReflectionSite site;
    float distance;
    ReflectionCamera camera;
    uint world_class;
    bool merged;
    // Each power-of-two batch divides a mask word. Spatial gather also
    // fits in one word, so a slot needs only one coverage read per batch.
    uint prior;
    uint mask;
    bool baseline_pending;
    __init(StructuredBuffer<uint> slots,uint2 size,int2 selected,Frame frame,uint world_class,uint begin=0u,uint end=0xffffffffu,bool merged=true,uint packet_pixels=0u,uint first_pixel=0u) {
        this.merged=merged;
        word=begin/32u;
        prior=(1u<<(begin%32u))-1u;
        mask=~prior & (0xffffffffu>>((32u-min(end,frame.sampling.w))%32u));
        this.layout=SlotLayout(size.x*size.y,frame.sampling.w,packet_pixels,first_pixel);
        this.pixel=uint(selected.y)*size.x+uint(selected.x);this.selected=selected;this.size=size;this.world_class=world_class;
        // Only opaque single-sample views omit the slot buffer. Transparent
        // views retain all merged receivers even with a single camera sample.
        dense=0u;pool=0u;slot_limit=1u;
        if (merged) {pool=slots[layout.head(pixel)];slot_limit=REG_VISIBILITY_SLOTS+layout.pool_size(slots);}at=0u;bits=0u;
        site=(ReflectionSite)0;distance=0.;camera=ReflectionCamera(frame);baseline_pending=false;
    }
    [mutating] bool consume_baseline() {let due=baseline_pending;baseline_pending=false;return due;}
    [mutating] bool next(StructuredBuffer<uint> slots,StructuredBuffer<uint> records[REG_VISIBILITY_REFLECTION_WORDS],StructuredBuffer<uint> sampling,Frame frame,out ReflectionSite receiver,out uint index) {
        receiver=(ReflectionSite)0;index=0u;
        // Find a covered receiver only when the previous slot is exhausted.
        // Finish the scan before loading the full BSDF or emitting a sample.
        if (bits==0u) {
            uint base;
            float2 payload;
            uint coverage;
            for(uint scanned=0u;;scanned++) {
                if(dense>=(merged ? REG_VISIBILITY_SLOTS : 1u) && pool==0u) return false;
                if(loop_exhausted(scanned,slot_limit,REG_LOOP_SITE_REFLECTION_SLOT_SCAN)) return false;
                if (dense<(merged ? REG_VISIBILITY_SLOTS : 1u)) {
                    at=layout.dense(pixel,dense++);
                    if (merged && slots[at]==0u) {dense=REG_VISIBILITY_SLOTS;continue;}
                } else if (pool!=0u) {
                    if(loop_invalid_index(pool-1u,slot_limit-REG_VISIBILITY_SLOTS,REG_LOOP_SITE_REFLECTION_SLOT_SCAN)) return false;
                    let entry=layout.entry(pool-1u);at=entry+1u;pool=slots[entry];
                } else {return false;}
                // Reject uncovered slots before loading their BSDF and prior masks.
                coverage=1u;
                if (merged) {coverage=slots[at+REG_VISIBILITY_KEY_WORDS+word];}
                if ((coverage&mask)==0u) {continue;}
                base=layout.reflection(at,!merged);
                payload=unpackHalf2x16ToFloat(records[5u][base]);
                if (surface_world_specular(payload.x)!=(world_class==0u) || !surface_reflection_traceable(payload)) {continue;}
                break;
            }
            site.receiver=reflection_response(payload);
            for(uint i=0u;i<REG_REFLECTION_BSDF_VECTORS-1u;i++) {site.bsdf.data[i]=float4(unpackHalf2x16ToFloat(records[6u+i*2u][base]),unpackHalf2x16ToFloat(records[7u+i*2u][base]));}
            site.bsdf.data[11]=float4(unpackHalf2x16ToFloat(records[28u][base]),site.bsdf.data[9].w,site.bsdf.data[10].w);
            site.bsdf.data[9].w=0.;site.bsdf.data[10].w=0.;
            reflection_bsdf_set_environment(site.bsdf,asfloat(uint3(records[29u][base],records[30u][base],records[31u][base])));
            site.geometric=asfloat(uint3(records[0u][base],records[1u][base],records[2u][base]));
            distance=asfloat(records[3u][base]);
            site.normal=decode_octahedron(unpackHalf2x16ToFloat(records[4u][base]));
            site.world_specular=world_class==0u;
            // Remove the baseline only in the first batch covering this slot.
            bits=coverage&mask;
            baseline_pending=(coverage&prior)==0u;
            for(uint w=0u;w<word;w++) {
                if (slots[at+REG_VISIBILITY_KEY_WORDS+w]!=0u) {baseline_pending=false;break;}
            }
        }
        let sample=word*32u+firstbitlow(bits);bits&=bits-1u;
        let at=frame.sampling.z+sample*2u;
        let offset=asfloat(uint2(sampling[at],sampling[at+1u]))*float2(-1.,1.);
        receiver=site;receiver.position=frame.eye.xyz+camera.point(float2(selected)+.5+offset,size,site.geometric,distance);
        receiver.error=screen_world_error(receiver.position,frame);
        index=uint(frame.temporal.x)*frame.sampling.w+sample;return true;
    }
}

interface IReflectionTrace {
    static bool sample_emitter(inout ReflectionSite site,uint2 cell,uint index,float3 incident,out EmitterTriangle selected,out float3 ray,out float pdf);
    static float3 direction(ReflectionSite site,uint2 cell,uint index,float3 incident,float3 ray,float pdf,bool connection,EmitterTriangle selected);
}
// Each sample selects one proposal. Both routes meet at one trace site so the
// ray query and hit material code are generated once.
float3 reflection_sample<T:IReflectionTrace>(ReflectionSite site,uint2 cell,uint index,float3 incident,float2 u,float probability) {
    let connection=u.x<probability;
    EmitterTriangle selected={};
    float3 ray;
    float pdf;
    if(connection) {
        if(!T.sample_emitter(site,cell,index,incident,selected,ray,pdf)) return float3(0.);
    } else {
        u.x=(u.x-probability)/(1.-probability);
        ray=reflection_bsdf_sample(site.bsdf,-incident,u);
        let response=reflection_bsdf_evaluate(site.bsdf,-incident,ray,pdf);
        let weight=pdf>0. ? response/pdf : float3(0.);
        if(dot(ray,site.geometric)<=0. || all(weight==float3(0.))) return float3(0.);
        site.receiver.reflected=weight/(1.-probability);
    }
    let value=T.direction(site,cell,index,incident,ray,pdf,connection,selected);
    return connection ? value/probability : value;
}
