// High-bit primitive keys name field crossings only in field-capable kernels.
public bool field_primitive(uint primitive) {
#if defined(VORK_NO_IMPLICIT)
    return false;
#else
    return (primitive&0x80000000u)!=0u;
#endif
}
// Shared current-pose hit geometry; no material or surface evaluation.
import vork_constants;
import geometry_scale;
import frame;
import curve_raster;
import stream;
import point_disc;
#include "shadow_terminator_layout.slang"

// Metal binds a pass's hit buffer array through an argument buffer of this type.
public struct RayHitBuffersTable { public StructuredBuffer<uint> buffers[REG_RAY_HIT_BUFFERS]; };
#if defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)
[[vk::binding(0,3)]] public ParameterBlock<RayHitBuffersTable> staged_hit_buffers : register(VORK_HIT_REGISTER);
#elif defined(VORK_PACKED_SECONDARY_HITS) || defined(VORK_CAMERA_ATTRIBUTE_TABLE)
[[vk::binding(0,3)]] public StructuredBuffer<uint> staged_hit_buffers[REG_RAY_HIT_BUFFERS];
#endif
// The consuming pass's ray table and hit buffer array (rt::hit_buffers_entry).
public interface IHitGeometry {
    uint word(uint index);
    uint load(uint buffer, uint index);
}
public struct RayIntersection {
    public uint instance_index;
    public uint instance_custom_data;
    public uint primitive_index;
    public float2 barycentrics;
};
public uint hit_geometry_kind<G:IHitGeometry>(G g,uint record) {
    return g.word(record+REG_HIT_GEOMETRY_KIND)&REG_HIT_KIND_MASK;
}
// A triangle record's fields (registry HIT_TRIANGLE_*).
public bool hit_deformed<G:IHitGeometry>(G g,uint record) {
    return (g.word(record+REG_HIT_GEOMETRY_KIND)&REG_HIT_TRIANGLE_DEFORMED)!=0u;
}
public bool hit_point_row<G:IHitGeometry>(G g,uint record) {
    return (g.word(record+REG_HIT_GEOMETRY_KIND)&REG_HIT_TRIANGLE_POINT_ROW)!=0u;
}
// REG_HIT_TRIANGLE_POINTS_NONE, _COMPACT or _SHARED.
public uint hit_points<G:IHitGeometry>(G g,uint record) {
    return g.word(record+REG_HIT_GEOMETRY_KIND)&REG_HIT_TRIANGLE_POINTS_MASK;
}
// A whole pulled draw: one shape's connectivity serves every live row, and
// HIT_TRIANGLE_ADDRESS is that shape's index count.
public bool hit_shared_shape<G:IHitGeometry>(G g,uint record) {
    return hit_points<G>(g,record)==REG_HIT_TRIANGLE_POINTS_SHARED && !hit_point_row<G>(g,record);
}
// Mesh material callables reconstruct a tangent plane for native surfaces.
public uint callable_instance(uint instance,uint kind) {
    if(kind==REG_HIT_KIND_CURVE) return instance|0x40000000u;
    if(kind==REG_HIT_KIND_SPHERE || kind==REG_HIT_KIND_DISC || kind==REG_HIT_KIND_GAUSSIAN) return instance|0x80000000u;
    return instance;
}
public uint instance_hit_record<G:IHitGeometry>(G g,uint instance) {
    return g.word(instance*REG_RAY_SLOT_WORDS+2u);
}
// Entry-owned immutable geometry snapshot, forwarded through every reader.
public struct RayGeometry : IHitGeometry {
    public StructuredBuffer<uint> words;
#ifdef VORK_METAL
    public ParameterBlock<RayHitBuffersTable> buffers;
    public __init(StructuredBuffer<uint> words,ParameterBlock<RayHitBuffersTable> buffers) {this.words=words;this.buffers=buffers;}
#else
    public StructuredBuffer<uint> buffers[REG_RAY_HIT_BUFFERS];
    public __init(StructuredBuffer<uint> words,StructuredBuffer<uint> buffers[REG_RAY_HIT_BUFFERS]) {this.words=words;this.buffers=buffers;}
#endif
    public uint word(uint index) {return words[index];}
    public uint load(uint buffer,uint index) {
#ifdef VORK_METAL
        return buffers.buffers[buffer][index];
#else
        return buffers[NonUniformResourceIndex(buffer)][index];
#endif
    }
};
// Named geometry attributes (stream.slang); per-scene hit kernels define the count.
#ifndef VORK_ATTRIBUTES
#define VORK_ATTRIBUTES 0
#endif
// POSITION, NORMAL and TANGENT are the current pose; `rest` is the installed position.
public struct HitCorner {
    public float3 POSITION; public float3 rest; public float3 NORMAL; public float2 TEXCOORD_0; public float2 TEXCOORD_1; public float4 COLOR_0; public float4 TANGENT;
#if VORK_ATTRIBUTES > 0
    public float4 attributes[VORK_ATTRIBUTES];
#endif
};
// Object-space corners, the instancing object and its normal transform (the
// ray query's world-to-object rows).
public struct HitTriangle {
#ifdef VORK_HIT_ATTRIBUTE_TABLE
    public uint attribute_buffer, attribute_count;
    public uint3 attribute_corner;
#endif
#ifdef VORK_MESH_SURFACE_CALLS
    public uint instance;
#endif
    public HitCorner c[3]; public float3 face; public uint object; public uint primitive_offset; public float3x3 normal_matrix; };
float hit_float<G:IHitGeometry>(G g,uint buffer, uint i) {return asfloat(g.load(buffer,i));}
public float3 hit_vec3<G:IHitGeometry>(G g,uint buffer, uint i) {return float3(hit_float<G>(g,buffer,i),hit_float<G>(g,buffer,i+1u),hit_float<G>(g,buffer,i+2u));}
public float4 hit_vec4<G:IHitGeometry>(G g,uint buffer, uint i) {return float4(hit_vec3<G>(g,buffer,i),hit_float<G>(g,buffer,i+3u));}
// Current rows may be packed point attributes, gathered poses, or a displaced page.
public float4 point_pose<G:IHitGeometry>(G g,uint record,uint primitive) {
    let row=g.word(record+REG_HIT_POINT_BASE)+primitive*g.word(record+REG_HIT_POINT_STRIDE);
    return hit_vec4<G>(g,g.word(record+REG_HIT_POINT_POSE),row);
}
public float4 sphere_rest_pose<G:IHitGeometry>(G g,uint record,uint primitive) {
    return hit_vec4<G>(g,g.word(record+REG_HIT_POINT_REST),primitive*g.word(record+REG_HIT_POINT_ATTRIBUTE_STRIDE));
}
// A disc row's unit normal: authored, so every pose shares it.
public float3 point_disc_normal<G:IHitGeometry>(G g,uint record,uint primitive) {
    return hit_vec3<G>(g,g.word(record+REG_HIT_POINT_REST),primitive*g.word(record+REG_HIT_POINT_ATTRIBUTE_STRIDE)+4u);
}
// Spheres and discs: analytic surfaces with one row per primitive.
public bool point_surface_kind(uint kind) {return kind==REG_HIT_KIND_SPHERE || kind==REG_HIT_KIND_DISC;}
// An optional attribute: 0xff offsets read the raster default stream's value.
float2 hit_attribute2<G:IHitGeometry>(G g,uint buffer, uint vertex, uint offset) {
    return offset==0xffu ? float2(0.) : float2(hit_float<G>(g,buffer,vertex+offset),hit_float<G>(g,buffer,vertex+offset+1u));
}
float4 hit_attribute4<G:IHitGeometry>(G g,uint buffer, uint vertex, uint offset, float4 fallback) {
    return offset==0xffu ? fallback : hit_vec4<G>(g,buffer,vertex+offset);
}
// Packed compact-point layout words in the positions buffer:
// [count, shape_vertices, rows (count * 10u), shape vertices (shape_vertices * 5u), optional LOD table].
static const uint HIT_POINT_HEADER_WORDS = 2u;
static const uint HIT_POINT_ROW_WORDS = 10u;
static const uint HIT_POINT_SHAPE_WORDS = 5u;

// A pulled raster draw addresses one copy of the sphere connectivity (or six
// adaptive LOD copies when HIT_TRIANGLE_ADDRESS is 0xffffffff). Returns
// uint2(row, shape_vertex) without overflowing row * shape_vertices.
public uint2 hit_point_row_vertex<G:IHitGeometry>(G g, uint record, uint index) {
    let positions = g.word(record);
    let base = g.word(record + 1u);
    let indices = g.word(record + 3u);
    let count = g.load(positions, base);
    let shape_vertices = g.load(positions, base + 1u);
    if (hit_shared_shape<G>(g, record)) {
        let shape_indices = g.word(record + REG_HIT_TRIANGLE_ADDRESS);
        if (shape_indices == 0xffffffffu) {
            let lod_base = base + HIT_POINT_HEADER_WORDS + count * HIT_POINT_ROW_WORDS + shape_vertices * HIT_POINT_SHAPE_WORDS;
            let tri = index / 3u;
            let corner = index % 3u;
            uint lod = 0u;
            uint tri_base = 0u;
            [ForceUnroll] for (uint l = 0u; l < 5u; l++) {
                let end = g.load(positions, lod_base + l);
                if (tri >= end) { lod = l + 1u; tri_base = end; }
            }
            let tris = max(g.load(positions, lod_base + 12u + lod), 1u);
            let local_tri = tri - tri_base;
            let row = g.load(positions, lod_base + 32u + g.load(positions, lod_base + 6u + lod) + local_tri / tris);
            let idx_start = g.load(positions, lod_base + 18u + lod);
            let vtx_start = g.load(positions, lod_base + 24u + lod);
            let shape_vertex = vtx_start + g.load(indices, idx_start + (local_tri % tris) * 3u + corner);
            return uint2(row, shape_vertex);
        }
        return uint2(index / shape_indices, g.load(indices, index % shape_indices));
    }
    let v = g.load(indices, g.word(record + 4u) + index);
    return uint2(v / shape_vertices, v % shape_vertices);
}
public uint hit_vertex_index<G:IHitGeometry>(G g,uint record,uint index) {
    let indices=g.word(record+3u);
    return g.load(indices,g.word(record+4u)+index);
}

// Shared packed triangle record header (ordinary meshes and compact points).
public struct TriangleRecord {
    public uint positions;
    public uint base;
    public uint stride;
    public uint attributes;
    public uint attribute_base;
    public uint attribute_stride;
    public uint fields;
    public bool deformed;
    public uint surface;
};
public TriangleRecord hit_triangle_record<G:IHitGeometry>(G g, uint record) {
    let positions = g.word(record);
    let base = g.word(record + 1u);
    let stride = g.word(record + REG_HIT_TRIANGLE_ADDRESS);
    let attributes = g.word(record + 5u);
    let attribute_base = g.word(record + 6u);
    let attribute_stride = g.word(record + 7u);
    let fields = g.word(record + REG_HIT_GEOMETRY_KIND);
    // Deformed draws read normals/tangents from the pose, static ones from attributes.
    let deformed = (fields & REG_HIT_TRIANGLE_DEFORMED) != 0u;
    return TriangleRecord(positions, base, stride, attributes, attribute_base, attribute_stride,
        fields, deformed, deformed ? positions : attributes);
}

// Shared ordinary-triangle corner offsets and narrow field readers.
public struct TriangleCornerAddress {
    public uint position;
    public uint attribute;
    public uint surface;
};
public TriangleCornerAddress hit_ordinary_corner_address<G:IHitGeometry>(
        G g, uint record, TriangleRecord tr, uint primitive, uint corner) {
    let index = hit_vertex_index<G>(g, record, primitive * 3u + corner);
    let p = tr.base + index * tr.stride;
    let a = tr.attribute_base + index * tr.attribute_stride;
    return TriangleCornerAddress(p, a, tr.deformed ? p : a);
}
public float3 hit_ordinary_position<G:IHitGeometry>(G g, TriangleRecord tr, TriangleCornerAddress ca) {
    return hit_vec3<G>(g, tr.positions, ca.position);
}
public float3 hit_ordinary_rest<G:IHitGeometry>(G g, TriangleRecord tr, TriangleCornerAddress ca, float3 position) {
    return tr.deformed ? hit_vec3<G>(g, tr.attributes, ca.attribute + ((tr.fields >> 16u) & 0xffu)) : position;
}
public float3 hit_ordinary_normal<G:IHitGeometry>(G g, TriangleRecord tr, TriangleCornerAddress ca) {
    return hit_vec3<G>(g, tr.surface, ca.surface + (tr.fields & 0xffu));
}
public float4 hit_ordinary_tangent<G:IHitGeometry>(G g, TriangleRecord tr, TriangleCornerAddress ca) {
    return hit_attribute4<G>(g, tr.surface, ca.surface, (tr.fields >> 8u) & 0xffu, float4(0.));
}

// Lean ordinary-triangle position, rest and normal decode for direct emitters
// and other narrow callers that skip UV, tangent, color and custom attributes.
public struct OrdinaryTriangleSurface {
    public float3 p[3];
    public float3 n[3];
    public float3 rest[3];
};
public OrdinaryTriangleSurface hit_ordinary_triangle_surface<G:IHitGeometry>(
        G g, uint record, uint primitive) {
    let tr = hit_triangle_record<G>(g, record);
    OrdinaryTriangleSurface s;
    [ForceUnroll] for (uint corner = 0u; corner < 3u; corner++) {
        let ca = hit_ordinary_corner_address<G>(g, record, tr, primitive, corner);
        s.p[corner] = hit_ordinary_position<G>(g, tr, ca);
        s.rest[corner] = hit_ordinary_rest<G>(g, tr, ca, s.p[corner]);
        s.n[corner] = hit_ordinary_normal<G>(g, tr, ca);
    }
    return s;
}

// Shared compact-point corner addressing and shell reconstruction.
public struct CompactPointAddress {
    public uint pose;
    public uint shape;
    public uint attribute;
};
public CompactPointAddress hit_compact_point_address<G:IHitGeometry>(
        G g, uint record, TriangleRecord tr, uint primitive, uint corner) {
    // The ray hit table already selects the point instance. Only a whole
    // raster draw has to recover the row from the repeated vertex index.
    // A row record's HIT_TRIANGLE_ADDRESS is its shape address.
#ifndef VORK_QUEUED_PATH
    if (!hit_point_row<G>(g, record)) {
        let count = g.load(tr.positions, tr.base);
        let rv = hit_point_row_vertex<G>(g, record, primitive * 3u + corner);
        let pose = tr.base + HIT_POINT_HEADER_WORDS + rv.x * HIT_POINT_ROW_WORDS;
        let shape = tr.base + HIT_POINT_HEADER_WORDS + count * HIT_POINT_ROW_WORDS + rv.y * HIT_POINT_SHAPE_WORDS;
        let attribute = tr.attribute_base + rv.x * tr.attribute_stride;
        return CompactPointAddress(pose, shape, attribute);
    }
#endif
    let index = hit_vertex_index<G>(g, record, primitive * 3u + corner);
    return CompactPointAddress(tr.base, tr.stride + index * HIT_POINT_SHAPE_WORDS, tr.attribute_base);
}
public struct CompactPointCorner {
    public float3 position;
    public float3 offset;
    public float3 normal;
};
float3 hit_point_shell_position<G:IHitGeometry>(G g, uint buffer, uint row_addr, float3 offset) {
    return hit_vec3<G>(g, buffer, row_addr) + offset * hit_float<G>(g, buffer, row_addr + 3u) * 0.5;
}
public CompactPointCorner hit_compact_point_corner<G:IHitGeometry>(
        G g, TriangleRecord tr, CompactPointAddress ca) {
    let unit = hit_vec3<G>(g, tr.positions, ca.shape);
    let row_normal = hit_vec3<G>(g, tr.attributes, ca.attribute + 4u);
    let offset = point_shape_offset(row_normal, unit);
    let position = hit_point_shell_position<G>(g, tr.positions, ca.pose, offset);
    let normal = point_shape_normal(row_normal, unit);
    return CompactPointCorner(position, offset, normal);
}

// Let Metal callers discard unused triangle fields before returning the record.
#if defined(VORK_METAL) && defined(VORK_QUEUED_PATH)
[ForceInline]
#endif
HitTriangle decode_triangle<G:IHitGeometry, let points:bool, let need_tangent:bool=true, let load_attributes:bool=true>(G g,uint instance, uint primitive, uint object, float3x4 world_to_object) {
    let r=g.word(instance*REG_RAY_SLOT_WORDS+2u);
    let tr=hit_triangle_record<G>(g,r);
    let channels=g.word(r+9u);
    HitTriangle t;t.object=object;
#ifdef VORK_MESH_SURFACE_CALLS
    t.instance=instance;
#endif
#ifdef VORK_HIT_ATTRIBUTE_TABLE
    let table_start=channels>>24u;
    t.attribute_buffer=tr.attributes;
    t.attribute_count=table_start==0xffu || tr.attribute_stride<table_start ? 0u : (tr.attribute_stride-table_start)/4u;
#endif
    t.primitive_offset=points ? g.word(r+10u) : 0u;
    // Disc corners already contain the point frame. Only the draw transform
    // remains. A sphere's placement adds uniform scale, which normalization removes.
    t.normal_matrix=(float3x3)world_to_object;
    if(points && (tr.fields&REG_HIT_TRIANGLE_DISC_FRAME)!=0u) {
        t.normal_matrix=(float3x3)object_normal(object);
    }
    let compact=points && hit_points<G>(g,r)!=REG_HIT_TRIANGLE_POINTS_NONE;
    [ForceUnroll] for (uint corner=0u;corner<3u;corner++) {
        var c:HitCorner;
        var a=tr.attribute_base;
        if(compact) {
            let ca=hit_compact_point_address<G>(g,r,tr,primitive,corner);
            a=ca.attribute;
            let pc=hit_compact_point_corner<G>(g,tr,ca);
            c.NORMAL=pc.normal;c.TANGENT=float4(0.);
            c.POSITION=pc.position;
            c.rest=hit_point_shell_position<G>(g,tr.attributes,a,pc.offset);
            c.TEXCOORD_0=hit_attribute2<G>(g,tr.positions,ca.shape,3u);c.TEXCOORD_1=float2(0.);
        } else {
            let ca=hit_ordinary_corner_address<G>(g,r,tr,primitive,corner);
            a=ca.attribute;
            c.POSITION=hit_ordinary_position<G>(g,tr,ca);
            c.rest=hit_ordinary_rest<G>(g,tr,ca,c.POSITION);
            c.NORMAL=hit_ordinary_normal<G>(g,tr,ca);
            if(need_tangent || load_attributes) {
                c.TANGENT=hit_ordinary_tangent<G>(g,tr,ca);
            } else {
                c.TANGENT=float4(0.);
            }
            if(load_attributes) {
                c.TEXCOORD_0=hit_attribute2<G>(g,tr.attributes,a,channels&0xffu);
                c.TEXCOORD_1=hit_attribute2<G>(g,tr.attributes,a,(channels>>8u)&0xffu);
            } else {
                c.TEXCOORD_0=float2(0.);
                c.TEXCOORD_1=abs(c.TANGENT.w)>=2. ? hit_attribute2<G>(g,tr.attributes,a,(channels>>8u)&0xffu) : float2(0.);
            }
        }
        if(load_attributes) {
            c.COLOR_0=hit_attribute4<G>(g,tr.attributes,a,(channels>>16u)&0xffu,float4(1.));
#if VORK_ATTRIBUTES > 0
            // Named attributes follow colour, one float4 each (VertexLayout::pack).
            let custom=channels>>24u;
            [ForceUnroll] for (uint k=0u;k<VORK_ATTRIBUTES;k++) {
                c.attributes[k]=custom==0xffu || custom+4u*k+4u>tr.attribute_stride ? float4(0.) : hit_vec4<G>(g,tr.attributes,a+custom+4u*k);
            }
#endif
        } else {
            c.COLOR_0=float4(1.);
#if VORK_ATTRIBUTES > 0
            [ForceUnroll] for (uint k=0u;k<VORK_ATTRIBUTES;k++) c.attributes[k]=float4(0.);
#endif
        }
#ifdef VORK_HIT_ATTRIBUTE_TABLE
        t.attribute_corner[corner]=a+table_start;
#endif
        t.c[corner]=c;
    }
    // The BLAS winding: object-space corners in index order.
    let face=cross(t.c[1].POSITION-t.c[0].POSITION,t.c[2].POSITION-t.c[0].POSITION);
    t.face=finite_unit_normal(face,t.c[0].NORMAL);
    return t;
}
// A compact point has a different vertex address calculation. Keep it out of
// the ordinary triangle loop in the fixed engine, including on mixed scenes.
#if defined(VORK_QUEUED_PATH) && !defined(VORK_NO_POINTS)
[noinline]
HitTriangle decode_point_triangle<G:IHitGeometry>(G g,uint instance,uint primitive,uint object,float3x4 inverse) {
    return decode_triangle<G,true>(g,instance,primitive,object,inverse);
}
#endif
#if defined(VORK_METAL) && defined(VORK_QUEUED_PATH)
[ForceInline]
#elif (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
public HitTriangle hit_triangle<G:IHitGeometry, let need_tangent:bool=true, let load_attributes:bool=true>(G g,uint instance,uint primitive,uint object,float3x4 inverse) {
#if defined(VORK_QUEUED_PATH) && !defined(VORK_NO_POINTS)
    let record=g.word(instance*REG_RAY_SLOT_WORDS+2u);
    if (hit_point_row<G>(g,record) || hit_points<G>(g,record)!=REG_HIT_TRIANGLE_POINTS_NONE)
        return decode_point_triangle<G>(g,instance,primitive,object,inverse);
    return decode_triangle<G,false,need_tangent,load_attributes>(g,instance,primitive,object,inverse);
#elif defined(VORK_NO_POINTS)
    return decode_triangle<G,false,need_tangent,load_attributes>(g,instance,primitive,object,inverse);
#else
    return decode_triangle<G,true,need_tangent,load_attributes>(g,instance,primitive,object,inverse);
#endif
}
public float3x3 hit_triangle_positions<G:IHitGeometry>(G g,uint instance,uint primitive,uint object,float3x4 inverse) {
    let r=g.word(instance*REG_RAY_SLOT_WORDS+2u);
#ifndef VORK_NO_POINTS
    if(hit_point_row<G>(g,r) || hit_points<G>(g,r)!=REG_HIT_TRIANGLE_POINTS_NONE) {
        let t=hit_triangle<G>(g,instance,primitive,object,inverse);
        return float3x3(t.c[0].POSITION,t.c[1].POSITION,t.c[2].POSITION);
    }
#endif
    let tr=hit_triangle_record<G>(g,r);
    float3 p[3];
    [ForceUnroll] for(uint corner=0u;corner<3u;corner++) {
        let ca=hit_ordinary_corner_address<G>(g,r,tr,primitive,corner);
        p[corner]=hit_ordinary_position<G>(g,tr,ca);
    }
    return float3x3(p[0],p[1],p[2]);
}
public float3x3 hit_positions<G:IHitGeometry>(G g,uint instance,uint primitive,uint object,float3x4 inverse) {
    return hit_triangle_positions<G>(g,instance,primitive,object,inverse);
}
// Finite barycentric weights on the triangle simplex. Some software/hardware
// ray-triangle intersectors (e.g. lavapipe on ~1e38 triangles) overflow the
// determinant and numerator to Inf/Inf = NaN; fall back to the finite anchor
// corner rather than poisoning downstream hit positions and ray origins.
public float3 finite_barycentrics(float2 uv) {
    if (!all(isfinite(uv))) {return float3(1.,0.,0.);}
    let u=clamp(uv.x,0.,1.);
    let v=clamp(uv.y,0.,1.-u);
    return float3(1.-u-v,u,v);
}
// stream.slang varying() at barycentrics `b`: the same object transforms.
public float3 finite_triangle_world(float3 p0, float3 p1, float3 p2, float3 b, float4x4 model) {
    // Inlining the material can change which barycentric product the driver
    // contracts with the first add. Keep the call payload invariant.
#ifdef VORK_PRECISE_HIT_POSITION
    precise float3 raw_p=p0*b.x+p1*b.y+p2*b.z;
#else
    let raw_p=p0*b.x+p1*b.y+p2*b.z;
#endif
    let p=select(isfinite(raw_p),raw_p,p0);
    let world=mul(float4(p,1.),model).xyz;
    return select(isfinite(world),world,select(world>0.,float3(REG_FP32_MAX),select(world<0.,float3(-REG_FP32_MAX),float3(0.))));
}
public float3 hit_point(HitTriangle t, float3 b) {
    return finite_triangle_world(t.c[0].POSITION,t.c[1].POSITION,t.c[2].POSITION,b,object_model(t.object));
}
public Varying hit_varying<let load_attributes:bool=true>(HitTriangle t, float3 b) {
    let model=object_model(t.object);
    Varying o={};
    let tangent=t.c[0].TANGENT.xyz*b.x+t.c[1].TANGENT.xyz*b.y+t.c[2].TANGENT.xyz*b.z;
    let tag=t.c[0].TANGENT.w;
    o.world=hit_point(t,b);
    o.rest=t.c[0].rest*b.x+t.c[1].rest*b.y+t.c[2].rest*b.z;
    o.NORMAL=mul(t.c[0].NORMAL*b.x+t.c[1].NORMAL*b.y+t.c[2].NORMAL*b.z,t.normal_matrix);
    o.NORMAL=winding_normal(o.NORMAL,mul(t.face,t.normal_matrix));
    o.TANGENT=mul(float4(tangent.xyz,0.),model).xyz;
    o.object=t.object;o.position=float4(0.,0.,0.,1.);o.previous_clip=float4(0.,0.,0.,1.);
    // stream.slang: curve strands carry their strand index in TEXCOORD_1 (tangent w flag).
    o.tangent_metadata=float2(tag*sign(dot(cross(model[0].xyz,model[1].xyz),model[2].xyz)),abs(tag)>=2. ? t.c[0].TEXCOORD_1.x : 0.);
    if(load_attributes) {
        o.TEXCOORD_0=t.c[0].TEXCOORD_0*b.x+t.c[1].TEXCOORD_0*b.y+t.c[2].TEXCOORD_0*b.z;
        o.TEXCOORD_1=abs(tag)>=2. ? float2(0.) : t.c[0].TEXCOORD_1*b.x+t.c[1].TEXCOORD_1*b.y+t.c[2].TEXCOORD_1*b.z;
        o.COLOR_0=t.c[0].COLOR_0*b.x+t.c[1].COLOR_0*b.y+t.c[2].COLOR_0*b.z;
#if VORK_ATTRIBUTES > 0
        o.attr0=t.c[0].attributes[0]*b.x+t.c[1].attributes[0]*b.y+t.c[2].attributes[0]*b.z;
#endif
#if VORK_ATTRIBUTES > 1
        o.attr1=t.c[0].attributes[1]*b.x+t.c[1].attributes[1]*b.y+t.c[2].attributes[1]*b.z;
#endif
#if VORK_ATTRIBUTES > 2
        o.attr2=t.c[0].attributes[2]*b.x+t.c[1].attributes[2]*b.y+t.c[2].attributes[2]*b.z;
#endif
#if VORK_ATTRIBUTES > 3
        o.attr3=t.c[0].attributes[3]*b.x+t.c[1].attributes[3]*b.y+t.c[2].attributes[3]*b.z;
#endif
#if VORK_ATTRIBUTES > 4
        o.attr4=t.c[0].attributes[4]*b.x+t.c[1].attributes[4]*b.y+t.c[2].attributes[4]*b.z;
#endif
#if VORK_ATTRIBUTES > 5
        o.attr5=t.c[0].attributes[5]*b.x+t.c[1].attributes[5]*b.y+t.c[2].attributes[5]*b.z;
#endif
#if VORK_ATTRIBUTES > 6
        o.attr6=t.c[0].attributes[6]*b.x+t.c[1].attributes[6]*b.y+t.c[2].attributes[6]*b.z;
#endif
#if VORK_ATTRIBUTES > 7
        o.attr7=t.c[0].attributes[7]*b.x+t.c[1].attributes[7]*b.y+t.c[2].attributes[7]*b.z;
#endif
#if VORK_ATTRIBUTES > 8
#ifdef VORK_STAGE_SCALARS
        [unroll] for(uint i=8u;i<VORK_ATTRIBUTES;i++) set_attribute_extra(o,i-8u,t.c[0].attributes[i]*b.x+t.c[1].attributes[i]*b.y+t.c[2].attributes[i]*b.z);
#else
        [unroll] for(uint i=8u;i<VORK_ATTRIBUTES;i++) o.attr_extra[i-8u]=t.c[0].attributes[i]*b.x+t.c[1].attributes[i]*b.y+t.c[2].attributes[i]*b.z;
#endif
#endif
    }
    return o;
}
// A local smooth receiver envelope on each side of the triangle. The quadratic
// normal variation estimates curvature; the supporting planes also cover
// concave triangles. All positions are relative to one corner, so world
// translation does not enter the products. Both heights are along the unit
// interpolated normal. The far-side envelope uses the reversed normals.
public float4 shadow_terminator_geometry(float3 p[3],float3 n[3],float3 face,float3 b) {
    var smooth=n[0]*b.x+n[1]*b.y+n[2]*b.z;
    if(dot(smooth,face)<0.) {
        [unroll] for(uint i=0u;i<3u;i++) n[i]=-n[i];
        smooth=-smooth;
    }
    let point=p[0]*b.x+p[1]*b.y+p[2]*b.z;
    var front=0.;var back=0.;var quadratic=0.;var cone=0.;
    [unroll] for(uint i=0u;i<3u;i++) {
        var above=0.;var below=0.;
        [unroll] for(uint j=0u;j<3u;j++) {
            let height=dot(p[j]-point,n[i]);
            above=max(above,height);below=max(below,-height);
        }
        front=i==0u ? above : min(front,above);
        back=i==0u ? below : min(back,below);
        cone=max(cone,length(n[i]-face));
        [unroll] for(uint j=i+1u;j<3u;j++)
            quadratic+=b[i]*b[j]*dot(n[j]-n[i],p[j]-p[i]);
    }
    let scale=length(smooth);
    let face_height=scale*max(front,.5*quadratic);
    let far_height=scale*max(back,-.5*quadratic);
    if(!isfinite(face_height) || !isfinite(far_height) || !isfinite(cone)) return float4(0.);
    return ShadowTerminatorLayout.pack(face_height,far_height,cone);
}
public float4 hit_shadow_offset(HitTriangle t,float3 b,bool front) {
    let model=object_model(t.object);let side=select(front,1.,-1.);
    let face=hit_face(t)*side;
    float3 p[3];float3 n[3];
    [unroll] for(uint i=0u;i<3u;i++) {
        p[i]=mul(float4(t.c[i].POSITION-t.c[0].POSITION,0.),model).xyz;
        let raw=mul(t.c[i].NORMAL,t.normal_matrix);
        n[i]=finite_unit_normal(raw*side,face);
    }
    return shadow_terminator_geometry(p,n,face,b);
}
public struct SolidExit { public float distance; public float3 normal; public bool found; };
// Normalize geometry before products so equivalent object/local scales do not
// overflow or underflow a boundary normal.
public float3 exit_unit(float3 v) {
    let scale=geometry_component_scale(v);
    return scale>0. ? normalize(v/scale) : float3(0.);
}
public float3 exit_edge(float3 a,float3 b) {
    let edge=b-a;
    // Opposite finite endpoints overflow by at most a factor of two. Halving
    // both endpoints is exact here and preserves the edge direction.
    return all(isfinite(edge)) ? edge : b*.5-a*.5;
}
public float3 exit_face(float3 a,float3 b,float3 c,float3x3 model) {
    // Transform differences before normalization: a tiny local component can
    // become significant under nonuniform scale. Translation never enters it.
    let x=mul(exit_edge(a,b),model);let y=mul(exit_edge(a,c),model);
    let raw=cross(x,y);
    let face=all(isfinite(raw)) && any(raw!=float3(0.)) ? exit_unit(raw) : exit_unit(cross(exit_unit(x),exit_unit(y)));
    // Exit queries already establish an outward crossing. Transport orients
    // this unoriented world plane against its ray, including mirrored objects.
    return face;
}
// Both exit queries use smooth raster normals when their chosen transport
// event crosses the geometric boundary in the right direction. A tilted smooth
// normal must not reflect a TIR ray outside, or refract an escaped ray inside.
public float3 solid_exit_normal(float3 shading,float3 geometric,float3 direction,float eta) {
    let face=select(dot(geometric,direction)<0.,geometric,-geometric);
    let n=select(dot(shading,direction)<0.,shading,-shading);
    let transmitted=refract(direction,n,eta);
    let escapes=dot(transmitted,transmitted)>0.;
    let valid=escapes ? dot(transmitted,face)<0. : dot(reflect(direction,n),face)>0.;
    return valid ? n : face;
}
public float3 solid_exit_normal(float3 interpolated,float3 world_face,float3x3 matrix,float3 direction,float eta) {
    let geometric=exit_unit(world_face);
    let transformed=mul(interpolated,matrix);
    let normal=all(isfinite(transformed)) ? transformed : mul(exit_unit(interpolated),matrix);
    let shading=any(interpolated!=float3(0.)) ? exit_unit(normal) : geometric;
    return solid_exit_normal(shading,geometric,direction,eta);
}
// The world face normal on the object's front (winding) side.
public float3 hit_face(HitTriangle t) {return finite_unit_normal(mul(t.face,t.normal_matrix),float3(0.,0.,1.));}

// Current emitter geometry shares the same transformed/deformed corners as hits.
public struct HitEmitterGeometry { public float3 point; public float3 face; public float area; };
// Uniform object-space solid angle maps to world-space surface area with
// r² |det M| |M^-T n|. Both proposal generation and hit MIS use this Jacobian.
public float sphere_emitter_area(float radius,float3 normal,float3x3 model,float3x3 inverse) {
    return 4.*REG_PI*radius*radius*abs(determinant(model))*length(mul(normal,inverse));
}
// A disc's uniform object-space area maps by the same Jacobian.
public float disc_emitter_area(float radius,float3 normal,float3x3 model,float3x3 inverse) {
    return REG_PI*radius*radius*abs(determinant(model))*length(mul(normal,inverse));
}
// World-space triangle anchor and transformed local edges, keeping area,
// angular geometry and point reconstruction stable under large translations.
public struct TriangleWorldEdges {
    public float3 origin;
    public float3 edge1;
    public float3 edge2;
    public float area() {return length(cross(edge1,edge2))*.5;}
    public float3 point(float2 barycentrics) {return origin+(edge1*barycentrics.x+edge2*barycentrics.y);}
};
public TriangleWorldEdges triangle_world_edges(float3 c0, float3 c1, float3 c2, float4x4 model) {
    return TriangleWorldEdges(
        mul(float4(c0,1.),model).xyz,
        mul(float4(c1-c0,0.),model).xyz,
        mul(float4(c2-c0,0.),model).xyz);
}
public TriangleWorldEdges hit_triangle_world_edges<G:IHitGeometry>(G g, uint instance, uint primitive, uint object, float3x4 inverse, out float3 face) {
    let corners=hit_triangle_positions<G>(g,instance,primitive,object,inverse);
    let local_face=finite_unit_normal(cross(corners[1]-corners[0],corners[2]-corners[0]),float3(0.,0.,1.));
    face=finite_unit_normal(mul(local_face,(float3x3)inverse),float3(0.,0.,1.));
    return triangle_world_edges(corners[0],corners[1],corners[2],object_model(object));
}
public TriangleWorldEdges hit_triangle_world_edges<G:IHitGeometry>(G g, uint instance, uint primitive, uint object, float3x4 inverse) {
    let corners=hit_triangle_positions<G>(g,instance,primitive,object,inverse);
    return triangle_world_edges(corners[0],corners[1],corners[2],object_model(object));
}
public float triangle_emitter_area(HitTriangle t) {
    return triangle_world_edges(t.c[0].POSITION,t.c[1].POSITION,t.c[2].POSITION,object_model(t.object)).area();
}
public HitEmitterGeometry hit_emitter<G:IHitGeometry>(G g,uint instance, uint primitive, uint object, float3x4 inverse, float2 barycentrics) {
    let record=instance_hit_record<G>(g,instance);
    let kind=hit_geometry_kind<G>(g,record);
    if(kind==REG_HIT_KIND_DISC) {
        // The shared triangle warp's radius and angle are already uniform over the disc.
        let sum=barycentrics.x+barycentrics.y;
        let azimuth=sum>0. ? REG_TAU*barycentrics.y/sum : 0.;
        let pose=point_pose<G>(g,record,primitive);
        let normal=point_disc_normal<G>(g,record,primitive);
        float3 u,v;
        point_disc_frame(normal,u,v);
        let model=object_model(object);
        let local=pose.xyz+pose.w*sum*(cos(azimuth)*u+sin(azimuth)*v);
        let world=mul(float4(local,1.),model).xyz;
        let face=finite_unit_normal(mul(normal,(float3x3)inverse),float3(0.,1.,0.));
        return HitEmitterGeometry(world,face,disc_emitter_area(pose.w,normal,(float3x3)model,(float3x3)inverse));
    }
    if(kind==REG_HIT_KIND_SPHERE) {
        // Invert the shared triangle warp to recover the two uniform variates.
        let sum=barycentrics.x+barycentrics.y;
        let y=1.-2.*sum*sum;
        let azimuth=sum>0. ? REG_TAU*barycentrics.y/sum : 0.;
        let radial=sqrt(max(0.,1.-y*y));
        let normal=float3(radial*cos(azimuth),y,radial*sin(azimuth));
        let pose=point_pose<G>(g,record,primitive);
        let model=object_model(object);
        let world=mul(float4(pose.xyz+pose.w*normal,1.),model).xyz;
        let face=finite_unit_normal(mul(normal,(float3x3)inverse),float3(0.,1.,0.));
        return HitEmitterGeometry(world,face,sphere_emitter_area(pose.w,normal,(float3x3)model,(float3x3)inverse));
    }
    float3 face;
    let triangle=hit_triangle_world_edges<G>(g,instance,primitive,object,inverse,face);
    return HitEmitterGeometry(triangle.point(barycentrics),face,triangle.area());
}

static const uint RASTER_CURVE_TRIANGLES_PER_SPAN = 144u;
static const uint RASTER_CURVE_MAP_WORDS = 5u;
static const uint RASTER_CURVE_CONTROL_WORDS = 4u;

public struct RasterCurveSpan {
    public uint local_triangle;
    public uint first_control;
    public uint key;
    public uint strand;
    public uint left;
    public float inverse_count;
};
public RasterCurveSpan raster_curve_span<G:IHitGeometry>(G g, uint record, uint primitive) {
    let span = primitive / RASTER_CURVE_TRIANGLES_PER_SPAN;
    let map = g.word(record + 1u);
    let row = span * RASTER_CURVE_MAP_WORDS;
    return RasterCurveSpan(
        primitive % RASTER_CURVE_TRIANGLES_PER_SPAN,
        g.load(map, row),
        g.load(map, row + 1u),
        g.load(map, row + 2u),
        g.load(map, row + 3u),
        asfloat(g.load(map, row + 4u)));
}

struct RasterCurveAttributes {
    uint buffer;
    uint offset;
    uint stride;
};
RasterCurveAttributes raster_curve_attributes<G:IHitGeometry>(G g, uint record, RasterCurveSpan span) {
    let stride = g.word(record + 4u);
    return RasterCurveAttributes(g.word(record + 3u), span.key * stride, stride);
}

void raster_curve_neighbours<G:IHitGeometry>(G g, uint buffer, uint stride, uint first,
        uint left, float inv, float3 start, float3 end, out float3 preceding, out float3 following) {
    preceding=start;
    following=end;
    if(left>0u) {
        preceding=hit_vec4<G>(g,buffer,first-stride).xyz;
        if(all(preceding==start)) preceding=hit_vec4<G>(g,buffer,first-3u*stride).xyz;
    }
    if(float(left+1u)*inv<0.99999994) {
        following=hit_vec4<G>(g,buffer,first+4u*stride).xyz;
        if(all(following==end)) following=hit_vec4<G>(g,buffer,first+6u*stride).xyz;
    }
}

public struct RasterCurveControls {
    public float4 a, b, c, d;
    public float3 preceding, following;
};
public RasterCurveControls raster_curve_controls<G:IHitGeometry>(
        G g, RasterCurveSpan span, uint buffer, uint stride, uint offset) {
    let first = span.first_control * stride + offset;
    let a = hit_vec4<G>(g, buffer, first);
    let b = hit_vec4<G>(g, buffer, first + stride);
    let c = hit_vec4<G>(g, buffer, first + 2u * stride);
    let d = hit_vec4<G>(g, buffer, first + 3u * stride);
    float3 preceding, following;
    raster_curve_neighbours<G>(g, buffer, stride, first, span.left, span.inverse_count, a.xyz, d.xyz, preceding, following);
    return RasterCurveControls(a, b, c, d, preceding, following);
}
public CurveRasterVertex raster_curve_corner(RasterCurveSpan span, RasterCurveControls ctrl, uint corner) {
    return curve_raster_vertex(ctrl.a, ctrl.b, ctrl.c, ctrl.d, ctrl.preceding, ctrl.following,
        span.left, span.inverse_count, span.local_triangle, corner);
}

public float3 raster_curve_pose<G:IHitGeometry>(G g, uint record, uint primitive, uint corner,
        uint buffer, uint stride, uint offset) {
    let span = raster_curve_span<G>(g, record, primitive);
    let ctrl = raster_curve_controls<G>(g, span, buffer, stride, offset);
    return raster_curve_corner(span, ctrl, corner).position;
}

HitTriangle raster_curve_triangle<G:IHitGeometry>(G g,uint r,uint draw,uint primitive,uint object,float3x4 inverse) {
    let span=raster_curve_span<G>(g,r,primitive);
    let ctrl=raster_curve_controls<G>(g,span,g.word(r),RASTER_CURVE_CONTROL_WORDS,0u);
    let ca=raster_curve_attributes<G>(g,r,span);
    HitTriangle tri={};
    tri.object=object;tri.normal_matrix=(float3x3)inverse;
    tri.primitive_offset=span.strand-primitive;
#ifdef VORK_MESH_SURFACE_CALLS
    tri.instance=draw;
#endif
    for(uint i=0u;i<3u;i++) {
        let v=raster_curve_corner(span,ctrl,i);
        HitCorner h={};
        h.POSITION=v.position;
        h.rest=g.word(r+7u)!=0u ? raster_curve_pose<G>(g,r,primitive,i,g.word(r+6u),RASTER_CURVE_CONTROL_WORDS,0u) : v.position;
        h.NORMAL=v.normal;h.TANGENT=float4(v.tangent,2.);
        h.TEXCOORD_0=v.uv;h.TEXCOORD_1=float2(float(span.strand),0.);
        h.COLOR_0=lerp(hit_vec4<G>(g,ca.buffer,ca.offset),hit_vec4<G>(g,ca.buffer,ca.offset+ca.stride),v.t);
#if VORK_ATTRIBUTES > 0
        for(uint k=0u;k<VORK_ATTRIBUTES;k++) {
            let start=ca.offset+4u+4u*k;
            h.attributes[k]=ca.stride==0u ? float4(0.) : lerp(hit_vec4<G>(g,ca.buffer,start),hit_vec4<G>(g,ca.buffer,start+ca.stride),v.t);
        }
#endif
        tri.c[i]=h;
    }
    tri.face=finite_unit_normal(cross(tri.c[1].POSITION-tri.c[0].POSITION,tri.c[2].POSITION-tri.c[0].POSITION),tri.c[0].NORMAL);
    return tri;
}

// A camera triangle and its world-space corners, shared by retained evaluation
// and the collector's zero-opacity proof.
public struct SurfaceTriangle { public HitTriangle t; public uint primitive; public float3 p0; public float3 p1; public float3 p2; };
public SurfaceTriangle surface_triangle<G:IHitGeometry>(G g,uint draw, uint primitive, uint object) {
    if(field_primitive(primitive)) {
        SurfaceTriangle st={};st.t.object=object;st.primitive=primitive;
        for(uint i=0u;i<3u;i++) st.t.c[i].COLOR_0=float4(1.);
        return st;
    }
    let normal=object_normal(object);
    let r=g.word(draw*REG_RAY_SLOT_WORDS+2u);
    let inverse=float3x4(normal[0],normal[1],normal[2]);
    HitTriangle t;
    // A scene without curves has no curve hit records: leave the ring rebuild out.
#ifndef VORK_NO_CURVES
    if(hit_geometry_kind<G>(g,r)==REG_HIT_KIND_CURVE) t=raster_curve_triangle<G>(g,r,draw,primitive,object,inverse);
    else
#endif
    t=hit_triangle<G>(g,draw,primitive,object,inverse);
    let model=object_model(object);
    return SurfaceTriangle(t,primitive,mul(float4(t.c[0].POSITION,1.),model).xyz,mul(float4(t.c[1].POSITION,1.),model).xyz,mul(float4(t.c[2].POSITION,1.),model).xyz);
}

// Lightweight object-space corners and world winding normal for camera slot
// ordering and barycentric reconstruction without loading full vertex attributes.
public struct SurfacePositions { public float3 c0; public float3 c1; public float3 c2; public float3 face; public uint object; public uint primitive; };
public SurfacePositions surface_positions<G:IHitGeometry>(G g, uint draw, uint primitive, uint object) {
    if(field_primitive(primitive)) {
        SurfacePositions sp={}; sp.object=object; sp.primitive=primitive; return sp;
    }
    let normal=object_normal(object);
    let r=g.word(draw*REG_RAY_SLOT_WORDS+2u);
    let inverse=(float3x3)float3x4(normal[0],normal[1],normal[2]);
    float3 p[3]; float3 n0=float3(0.,0.,1.);
#ifndef VORK_NO_CURVES
    if(hit_geometry_kind<G>(g,r)==REG_HIT_KIND_CURVE) {
        let span=raster_curve_span<G>(g,r,primitive);
        let ctrl=raster_curve_controls<G>(g,span,g.word(r),RASTER_CURVE_CONTROL_WORDS,0u);
        for(uint i=0u;i<3u;i++) {
            let v=raster_curve_corner(span,ctrl,i);
            p[i]=v.position; if(i==0u) n0=v.normal;
        }
    } else
#endif
    {
        let tr=hit_triangle_record<G>(g,r);
#ifndef VORK_NO_POINTS
        let compact=hit_points<G>(g,r)!=REG_HIT_TRIANGLE_POINTS_NONE;
#else
        let compact=false;
#endif
        for(uint corner=0u;corner<3u;corner++) {
            if(compact) {
                let ca=hit_compact_point_address<G>(g,r,tr,primitive,corner);
                let pc=hit_compact_point_corner<G>(g,tr,ca);
                p[corner]=pc.position;
                if(corner==0u) n0=pc.normal;
            } else {
                let ca=hit_ordinary_corner_address<G>(g,r,tr,primitive,corner);
                p[corner]=hit_ordinary_position<G>(g,tr,ca);
                if(corner==0u) n0=hit_ordinary_normal<G>(g,tr,ca);
            }
        }
    }
    let local_face=finite_unit_normal(cross(p[1]-p[0],p[2]-p[0]),n0);
    let world_face=finite_unit_normal(mul(local_face,inverse),float3(0.,0.,1.));
    return SurfacePositions(p[0],p[1],p[2],world_face,object,primitive);
}

// Corner COLOR_0 alphas for varying-opacity classification without full triangle decode.
public float3 surface_vertex_alphas<G:IHitGeometry>(G g, uint draw, uint primitive) {
    if(field_primitive(primitive)) return float3(1.);
    let r=g.word(draw*REG_RAY_SLOT_WORDS+2u);
#ifndef VORK_NO_CURVES
    if(hit_geometry_kind<G>(g,r)==REG_HIT_KIND_CURVE) {
        let span=raster_curve_span<G>(g,r,primitive);
        let ca=raster_curve_attributes<G>(g,r,span);
        let a0=hit_float<G>(g,ca.buffer,ca.offset+3u);
        let a1=hit_float<G>(g,ca.buffer,ca.offset+ca.stride+3u);
        float3 alphas;
        for(uint i=0u;i<3u;i++) {
            alphas[i]=lerp(a0,a1,curve_raster_t(span.local_triangle,i));
        }
        return alphas;
    }
#endif
    let channels=g.word(r+9u);
    let color_off=(channels>>16u)&0xffu;
    if(color_off==0xffu) return float3(1.);
    let tr=hit_triangle_record<G>(g,r);
#ifndef VORK_NO_POINTS
    let compact=hit_points<G>(g,r)!=REG_HIT_TRIANGLE_POINTS_NONE;
#else
    let compact=false;
#endif
    float3 alphas;
    for(uint corner=0u;corner<3u;corner++) {
        let a=compact
            ? hit_compact_point_address<G>(g,r,tr,primitive,corner).attribute
            : hit_ordinary_corner_address<G>(g,r,tr,primitive,corner).attribute;
        alphas[corner]=hit_float<G>(g,tr.attributes,a+color_off+3u);
    }
    return alphas;
}
