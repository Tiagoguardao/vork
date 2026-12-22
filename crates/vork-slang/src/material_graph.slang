import vork;
import std.procedurals;
import std.vector;
import std.color;
struct Inputs {};
// Word zero is the resource directory offset. The versioned stream follows.
uint graph_load(uint i) { return graph_word(1u+i); }
float4 graph_vec(uint i) {
    return asfloat(uint4(graph_load(i),graph_load(i+1),graph_load(i+2),graph_load(i+3)));
}
void graph_field(inout Closure c, uint field, float4 v) {
    switch(field) { /*FIELDS*/ }
}
float4 graph_ramp(uint p, float x) {
    uint n=graph_load(p++);
    float4 lo=graph_vec(p);
    if (x<=lo.x) return float4(lo.yzw,0.);
    uint left=0, right=n-1;
    float4 hi=graph_vec(p+4*right);
    if(!(x<=hi.x)) return float4(hi.yzw,0.);
    // Estimate the interval directly for equally spaced samples. Check
    // against authored positions so rounding and uneven spacing stay exact.
    if(right>1) {
        float span=hi.x-lo.x;
        float t=isfinite(span)?saturate((x-lo.x)/span):0.;
        uint i=min(uint(t*float(right)),right-1);
        float4 a=graph_vec(p+4*i), b=graph_vec(p+4*(i+1));
        if(x<=a.x) { right=i; hi=a; }
        else if(x>b.x) { left=i+1; lo=b; }
        else { lo=a; hi=b; left=i; right=i+1; }
        [loop] while(right-left>1) {
            uint mid=left+(right-left)/2;
            float4 knot=graph_vec(p+4*mid);
            if(x<=knot.x) { right=mid; hi=knot; }
            else { left=mid; lo=knot; }
        }
    }
    return float4(lerp(lo.yzw,hi.yzw,(x-lo.x)/(hi.x-lo.x)),0.);
}
// All inputs are fetched before the destination can reuse their storage.
// Keep the scratch array local to the loop. Passing it by value to a
// helper can materialize an entire array copy for each operand.
#define GRAPH_READ(result, address) { \
    uint operand = (address); \
    if(operand<32u) result=slots[operand]; \
    else if(operand<160u) result=float4(slots[(operand-32u)>>2u][operand&3u]); \
    else result=graph_vec(payload+(operand-160u)*4u); \
}
Blend surface(ShadingContext ctx, Inputs inputs) {
    float4 slots[32];
    uint end=graph_load(1)*4+4, payload=graph_load(2);
    float4 previous=0.;
    uint i=4;
    [loop] for(;i<end;i+=4) {
        if((graph_load(i+1)&65535u)==65535u) break;
        uint header=graph_load(i), j=graph_load(i+1), k=graph_load(i+2);
        uint parameter=graph_load(i+3);
        uint op=header&255, dest=j&255, p=payload+parameter;
        float4 immediate=float4(asfloat(parameter));
        float4 a=(j&256u)!=0?immediate:previous;
        float4 b=(j&512u)!=0?immediate:previous;
        float4 c=(j&1024u)!=0?immediate:previous;
        // Absent sources and the forwarded result both encode as 0xffff.
        if((j>>16)!=65535u) GRAPH_READ(a,j>>16)
        if((k&65535u)!=65535u) GRAPH_READ(b,k&65535)
        if((k>>16)!=65535u) GRAPH_READ(c,k>>16)
        float4 v=0.;
        switch(op) {
        case 1: v=graph_vec(p); break;
        case 2: v=float4(ctx.rest_position+ctx.rest_position_dx*asfloat(graph_load(p))+ctx.rest_position_dy*asfloat(graph_load(p+1)),0.); break;
        case 3: v=float4(normalize(ctx.NORMAL+ctx.unperturbed_normal_dx*asfloat(graph_load(p))+ctx.unperturbed_normal_dy*asfloat(graph_load(p+1))),0.); break;
        case 4: {
            uint set=graph_load(p+2);
            float2 uv=set==0?ctx.TEXCOORD_0:ctx.TEXCOORD_1;
            v=float4(uv+ctx.duv_dx[set]*asfloat(graph_load(p))+ctx.duv_dy[set]*asfloat(graph_load(p+1)),0.,0.);
            break;
        }
        case 5: {
            let s=read_attribute(graph_attribute(graph_load(p+2)),ctx);
            v=s.value+s.dx*asfloat(graph_load(p))+s.dy*asfloat(graph_load(p+1));
            break;
        }
        case 6: {
            ShadingContext filtered=ctx;
            filtered.duv_dx[0]=b.xy-a.xy;
            filtered.duv_dy[0]=c.xy-a.xy;
            v=sample(graph_texture(graph_load(p+2)),a.xy,filtered);
            break;
        }
        case 7: {
            NoiseOptions options=NoiseOptions();
            options.scale=b.x;
            options.detail=asfloat(graph_load(p+1));
            options.roughness=asfloat(graph_load(p+2));
            options.lacunarity=asfloat(graph_load(p+3));
            options.distortion=asfloat(graph_load(p+4));
            options.dimensions=int(graph_load(p+5));
            options.w=c.x;
            if(graph_load(p)!=0) v=float4(noise_color(a.xyz,options),0.);
            else v=float4(noise(a.xyz,options));
            break;
        }
        case 8: v=graph_ramp(p,a.x); break;
        case 9: v=a+b; break;
        case 10: v=a-b; break;
        case 11: v=a*b; break;
        case 12: v=a/b; break;
        case 13: v=min(a,b); break;
        case 14: v=max(a,b); break;
        case 15: v=pow(a,b); break;
        case 16: v=lerp(a,b,c.x); break;
        case 17: v=float4(dot(a.xyz,float3(0.2126,0.7152,0.0722))); break;
        case 18: v=float4(normalize(a.xyz),0.); break;
        case 19: v=float4(dot(a.xyz,b.xyz)); break;
        case 20: {
            float4 d,e,f;
            GRAPH_READ(d,uint(asfloat(graph_load(p))))
            GRAPH_READ(e,uint(asfloat(graph_load(p+1))))
            GRAPH_READ(f,uint(asfloat(graph_load(p+2))))
            float delta=asfloat(graph_load(p+3));
            v=float4(bump(f.xyz,ctx.position_dx*delta,ctx.position_dy*delta,b.x-a.x,c.x-a.x,e.x,d.x),0.);
            break;
        }
        case 23: v=float4(ctx.incoming,0.); break;
        case 24: v=float4(white_noise(a.xyz,3,0.).value); break;
        case 25: {
            VoronoiOptions options=VoronoiOptions();
            options.feature=VoronoiFeature.Smooth_F1;
            options.scale=b.x;
            options.detail=asfloat(graph_load(p+1));
            options.roughness=asfloat(graph_load(p+2));
            options.lacunarity=asfloat(graph_load(p+3));
            options.smoothness=asfloat(graph_load(p+4));
            options.randomness=asfloat(graph_load(p+5));
            let cell=voronoi(a.xyz,options);
            v=graph_load(p)!=0?float4(cell.color,0.):float4(cell.distance);
            break;
        }
        case 26: v=float4(a[graph_load(p)]); break;
        case 27: v=float4(a.x,b.x,0.,0.); break;
        case 28: v=float4(a.x,b.x,c.x,0.); break;
        case 31: v=float4(length(a.xyz)); break;
        case 32: {
            float4 d;
            GRAPH_READ(d,uint(asfloat(graph_load(p))))
            float3 r=a.xyz-b.xyz;
            float len=length(c.xyz);
            if(len==0.) v=a;
            else {
                float3 axis=c.xyz/len;
                float cs=cos(d.x);
                v=float4(b.xyz+r*cs+cross(axis,r)*sin(d.x)+axis*dot(axis,r)*(1.-cs),0.);
            }
            break;
        }
        case 33: v=abs(a); break;
        case 34: v=sign(a); break;
        case 35: v=floor(a+0.5); break;
        case 36: v=frac(a); break;
        case 37: v=sin(a); break;
        case 38: v=saturate(a); break;
        case 39: v=smoothstep(0.,1.,a); break;
        case 40: { let t=saturate(a); v=t*t*t*(t*(t*6.-15.)+10.); break; }
        case 41: v=float4(a.x>b.x?1.:0.); break;
        case 42: v=float4(a.x<b.x?1.:0.); break;
        case 43: v=float4(b.x==0.?0.:abs(frac((a.x-b.x)/(2.*b.x))*2.*b.x-b.x)); break;
        case 44: v=float4(b.x==0.?0.:fmod(a.x,b.x)); break;
        case 45: {
            float t=0.;
            if(b.x==0.) t=1.;
            else if(a.x>0.) t=pow(a.x,b.x);
            else if(a.x<0. && b.x==trunc(b.x)) t=pow(-a.x,b.x)*(frac(abs(b.x)*.5)==0.?1.:-1.);
            v=float4(t);
            break;
        }
        case 46: v=float4(b.x==0.?0.:floor(a.x/b.x)*b.x); break;
        case 47: case 48: {
            float t=c.x>0.?saturate(1.-abs(a.x-b.x)/c.x):0.;
            float delta=t*t*t*c.x/6.;
            v=float4(op==47?min(a.x,b.x)-delta:max(a.x,b.x)+delta);
            break;
        }
        case 49: v=select(b!=0.,a/b,float4(0.)); break;
        case 50: v=float4(mix(a.xyz,b.xyz,1.,BlendMode.Overlay,true,false),0.); break;
        case 51: v=float4(mix(a.xyz,b.xyz,1.,BlendMode.Linear_Light,true,false),0.); break;
        case 52: v=float4(mix(a.xyz,b.xyz,1.,BlendMode.Soft_Light,true,false),0.); break;
        case 53: {
            float4 lo=graph_vec(p+1),hi=graph_vec(p+5);
            RampStop stops[2]={{lo.x,float4(lo.yzw,1.)},{hi.x,float4(hi.yzw,1.)}};
            v=color_ramp(a.x,stops,RampInterpolation.B_Spline,RampColorMode.RGB,HueInterpolation.Near);
            break;
        }
        }
        uint transform=(header>>8)&255u;
        if(transform==17u) v.x=dot(v.xyz,float3(0.2126,0.7152,0.0722));
        if(transform==33u) v.x=abs(v.x);
        if(transform==38u) v.x=saturate(v.x);
        if(dest<32u) slots[dest]=v;
        else if(dest<160u) slots[(dest-32u)>>2u][dest&3u]=v.x;
        previous=dest==161u?float4(v.x):v;
    }
    Closure bg={}, fg={};
    float cutoff0=-1., cutoff1=-1., weight=0.;
    bool mixed=false;
    [loop] for(;i<end;i+=4) {
        uint header=graph_load(i), n=header>>16, p=payload+graph_load(i+3);
        float4 a=0., v=0.;
        if(n!=0) GRAPH_READ(a,graph_load(i+1)>>16)
        switch(header&65535) {
        case 21: {
            uint side=graph_load(p), field=graph_load(p+1);
            v=n==0?graph_vec(p+2):a;
            if(field==CUTOFF_FIELD) {
                if(side==0) cutoff0=v.x; else cutoff1=v.x;
            } else if(side==0) graph_field(bg,field,v);
            else graph_field(fg,field,v);
            break;
        }
        case 22: weight=n==0?asfloat(graph_load(p)):a.x; mixed=true; break;
        }
    }
    if(cutoff0>=0.) bg.geometry_opacity=step(cutoff0,bg.geometry_opacity);
    if(cutoff1>=0.) fg.geometry_opacity=step(cutoff1,fg.geometry_opacity);
    if(mixed) return blend(bg,fg,weight);
    return blend(bg);
}
#undef GRAPH_READ
