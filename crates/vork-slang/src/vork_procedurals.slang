// Shared procedural noise and Voronoi kernels for `std.procedurals`.
// `reject_reserved` forbids authored programs and user-imported modules from
// naming `vork_*` identifiers or importing this module directly.
//
// Independent implementations of the node definitions documented in Blender's
// manual; no Blender implementation source is incorporated.
// Integer mixing uses Bob Jenkins' public-domain lookup3 finalizer.

uint vork_tex_rot(uint x, uint k) { return (x << k) | (x >> (32u - k)); }

public uint vork_tex_hash(uint x, uint y, uint z) {
    uint a = 0xdeadbeefu + 13u + x, b = 0xdeadbeefu + 13u + y, c = 0xdeadbeefu + 13u + z;
    c ^= b; c -= vork_tex_rot(b, 14u); a ^= c; a -= vork_tex_rot(c, 11u);
    b ^= a; b -= vork_tex_rot(a, 25u); c ^= b; c -= vork_tex_rot(b, 16u);
    a ^= c; a -= vork_tex_rot(c, 4u); b ^= a; b -= vork_tex_rot(a, 14u);
    c ^= b; c -= vork_tex_rot(b, 24u); return c;
}

public float vork_tex_random(int3 p) {
    return float(vork_tex_hash(uint(p.x), uint(p.y), uint(p.z))) / 4294967295.0;
}

public float3 vork_tex_random3(int3 p) {
    return float3(
        vork_tex_random(p),
        vork_tex_random(p.yzx + int3(19, 47, 101)),
        vork_tex_random(p.zxy + int3(73, 11, 29))
    );
}

// Keep the gradient branchless when Slang inlines all eight corners.
// Masking off bit 1 matches both 12 and 14 in the low nibble.
float vork_tex_grad(uint h, float3 p) {
    h &= 15u;
    float u = select(h < 8u, p.x, p.y);
    float v = select(h < 4u, p.y, select((h & 13u) == 12u, p.x, p.z));
    return select((h & 1u) != 0u, -u, u) + select((h & 2u) != 0u, -v, v);
}

// Improved Perlin noise, signed, with quintic interpolation.
public float vork_std_perlin_3d(float3 p) {
    int3 cell = int3(floor(p));
    float3 f = frac(p), t = f * f * f * (f * (f * 6. - 15.) + 10.);
    uint x0 = uint(cell.x), x1 = uint(cell.x + 1);
    uint y0 = uint(cell.y), y1 = uint(cell.y + 1);
    uint z0 = uint(cell.z), z1 = uint(cell.z + 1);
    float c00 = lerp(vork_tex_grad(vork_tex_hash(x0, y0, z0), f),
                     vork_tex_grad(vork_tex_hash(x1, y0, z0), f - float3(1., 0., 0.)), t.x);
    float c10 = lerp(vork_tex_grad(vork_tex_hash(x0, y1, z0), f - float3(0., 1., 0.)),
                     vork_tex_grad(vork_tex_hash(x1, y1, z0), f - float3(1., 1., 0.)), t.x);
    float c0 = lerp(c00, c10, t.y);
    float c01 = lerp(vork_tex_grad(vork_tex_hash(x0, y0, z1), f - float3(0., 0., 1.)),
                     vork_tex_grad(vork_tex_hash(x1, y0, z1), f - float3(1., 0., 1.)), t.x);
    float c11 = lerp(vork_tex_grad(vork_tex_hash(x0, y1, z1), f - float3(0., 1., 1.)),
                     vork_tex_grad(vork_tex_hash(x1, y1, z1), f - float3(1., 1., 1.)), t.x);
    float c1 = lerp(c01, c11, t.y);
    return 0.982 * lerp(c0, c1, t.z);
}

// Improved gradient noise in 1D--4D. Unused coordinates do not affect a sample.
public uint vork_tex_hash4(int4 p) {
    return vork_tex_hash(vork_tex_hash(uint(p.x), uint(p.y), uint(p.z)), uint(p.w), 0u);
}

public float4 vork_tex_random4(int4 p) {
    return float4(
        float(vork_tex_hash4(p)) / 4294967295.,
        float(vork_tex_hash4(p + int4(19, 47, 101, 73))) / 4294967295.,
        float(vork_tex_hash4(p + int4(73, 11, 29, 53))) / 4294967295.,
        float(vork_tex_hash4(p + int4(31, 67, 7, 97))) / 4294967295.
    );
}

public float vork_tex_perlin_nd(float4 p, int dimensions) {
    dimensions = clamp(dimensions, 1, 4);
    if (dimensions == 3) return vork_std_perlin_3d(p.xyz);
    for (int lane = 0; lane < 4; lane++) {
        int axis = dimensions + lane;
        if (axis >= 4) break;
        p[axis] = 0.;
    }
    int4 cell = int4(floor(p));
    float4 f = frac(p), t = f * f * f * (f * (f * 6. - 15.) + 10.);
    float sum = 0.;
    for (int corner = 0; corner < 16; corner++) {
        if (corner >= (1 << dimensions)) break;
        int4 delta = int4(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1, (corner >> 3) & 1);
        uint h = vork_tex_hash4(cell + delta);
        float weight = 1., gradient = 0.;
        for (int axis = 0; axis < 4; axis++) {
            if (axis >= dimensions) break;
            weight *= delta[axis] != 0 ? t[axis] : 1. - t[axis];
            gradient += ((h & (1u << axis)) != 0u ? 1. : -1.) * (f[axis] - float(delta[axis]));
        }
        sum += gradient * weight;
    }
    // Each signed-gradient component contributes at most 1/2 after interpolation.
    return sum * (2. / float(dimensions));
}

public float vork_std_fbm_3d(float3 p, float detail, float roughness, float lacunarity, bool normalize) {
    detail = clamp(detail, 0., 15.);
    roughness = max(roughness, 0.);
    int whole = int(floor(detail));
    float rem = frac(detail);
    int last = whole + int(rem > 0.);
    float sum = 0., amplitude = 1., amplitude_sum = 0.;
    [loop] for (int i = 0; i < 16; i++) {
        if (i > last) break;
        float n = vork_std_perlin_3d(p);
        if (i > whole) {
            float next = sum + n * amplitude;
            if (normalize)
                return lerp(0.5 + 0.5 * sum / amplitude_sum, 0.5 + 0.5 * next / (amplitude_sum + amplitude), rem);
            return lerp(sum, next, rem);
        }
        sum += n * amplitude;
        amplitude_sum += amplitude;
        amplitude *= roughness;
        p *= lacunarity;
    }
    return normalize ? 0.5 + 0.5 * sum / amplitude_sum : sum;
}

public float vork_std_fractal(
    float4 p, int dimensions, float detail, float roughness,
    float lacunarity, bool normalize, int type, float offset, float gain
) {
    if (dimensions == 3 && type == 0)
        return vork_std_fbm_3d(p.xyz, detail, roughness, lacunarity, normalize);
    detail = clamp(detail, 0., 15.);
    roughness = max(roughness, 0.);
    float sum = type == 1 ? 1. : 0., amplitude = 1., amplitude_sum = 0., previous = 1., weight = 1.;
    int whole = int(floor(detail));
    float rem = frac(detail);
    [loop] for (int i = 0; i < 17; i++) {
        if (i > whole + 1) break;
        if (i == whole + 1 && rem == 0.) {
            if (type == 0 && normalize)
                return 0.5 + 0.5 * sum / amplitude_sum;
            return sum;
        }
        float n = vork_tex_perlin_nd(p, dimensions), next = sum;
        if (type == 0) next = sum + n * amplitude;
        else if (type == 1) next = sum * (1. + n * amplitude);
        else if (type == 4) next = i == 0 ? offset + n : sum + (offset + n) * amplitude * sum;
        else if (type == 2) {
            float signal = (n + offset) * amplitude;
            if (i == 0) { next = signal; weight = gain * signal; }
            else { weight = saturate(weight); next = sum + weight * signal; weight *= gain * signal; }
        } else {
            float signal = offset - abs(n);
            signal *= signal;
            if (i > 0) signal *= saturate(previous * gain);
            next = sum + signal * amplitude;
            previous = signal;
        }
        if (i == whole + 1) {
            if (type == 0 && normalize)
                return lerp(0.5 + 0.5 * sum / amplitude_sum, 0.5 + 0.5 * next / (amplitude_sum + amplitude), rem);
            return lerp(sum, next, rem);
        }
        sum = next;
        amplitude_sum += amplitude;
        amplitude *= roughness;
        p *= lacunarity;
    }
    return sum;
}

public struct VorkVoronoiRaw {
    public float distance;
    public float3 color;
    public float3 position;
    public float w;
    public float radius;
};

float4 vork_tex_point_random(int4 p, int dimensions) {
    // Preserve the existing 3D point process.
    return dimensions == 3 ? float4(vork_tex_random3(p.xyz), 0.) : vork_tex_random4(p);
}

float vork_tex_distance_nd(float4 v, int dimensions, int metric, float exponent) {
    float sum = 0., hi = 0.;
    for (int i = 0; i < 4; i++) {
        if (i >= dimensions) break;
        float a = abs(v[i]);
        hi = max(hi, a);
        sum += metric == 1 ? a : (metric == 3 ? pow(a, exponent) : a * a);
    }
    if (metric == 2) return hi;
    if (metric == 1) return sum;
    if (metric == 3) return pow(sum, 1. / exponent);
    return sqrt(sum);
}

public VorkVoronoiRaw vork_std_voronoi(
    float4 p, float scale, int dimensions, float randomness,
    int feature, int metric, float smoothness, float exponent
) {
    int4 cell = int4(floor(p));
    float4 local = frac(p);
    float d1 = 1.e20, d2 = 1.e20;
    float4 pos1 = 0., pos2 = 0.;
    float3 col1 = 0., col2 = 0.;
    int extent = feature == 2 ? 2 : 1;
    int ey = dimensions > 1 ? extent : 0, ez = dimensions > 2 ? extent : 0, ew = dimensions > 3 ? extent : 0;
    [loop] for (int iw = 0; iw < 5; iw++) {
        if (iw > 2 * ew) break;
        [loop] for (int iz = 0; iz < 5; iz++) {
            if (iz > 2 * ez) break;
            [loop] for (int iy = 0; iy < 5; iy++) {
                if (iy > 2 * ey) break;
                [loop] for (int ix = 0; ix < 5; ix++) {
                    if (ix > 2 * extent) break;
                    int4 offset = int4(ix - extent, iy - ey, iz - ez, iw - ew);
                    float4 rnd = vork_tex_point_random(cell + offset, dimensions);
                    float4 point = float4(offset) + randomness * rnd;
                    for (int lane = 0; lane < 4; lane++) {
                        int axis = dimensions + lane;
                        if (axis >= 4) break;
                        point[axis] = 0.;
                    }
                    float d = vork_tex_distance_nd(point - local, dimensions, metric, max(exponent, 0.000001));
                    float3 color = rnd.xyz;
                    if (feature == 2 && smoothness > 0.) {
                        // d1 starts as a sentinel, not a distance, so it never enters lerp.
                        if (d1 == 1.e20) { d1 = d; pos1 = point; col1 = color; continue; }
                        float h = smoothstep(0., 1., 0.5 + 0.5 * (d1 - d) / smoothness), correction = smoothness * h * (1. - h);
                        d1 = lerp(d1, d, h) - correction;
                        correction /= 1. + 3. * smoothness;
                        col1 = lerp(col1, color, h) - correction;
                        pos1 = lerp(pos1, point, h) - correction;
                    } else if (d < d1) { d2 = d1; pos2 = pos1; col2 = col1; d1 = d; pos1 = point; col1 = color; }
                    else if (d < d2) { d2 = d; pos2 = point; col2 = color; }
                }
            }
        }
    }
    VorkVoronoiRaw result;
    result.distance = d1;
    result.color = col1;
    result.radius = 0.;
    if (feature == 1) { result.distance = d2; result.color = col2; pos1 = pos2; }
    float4 position = scale == 0. ? float4(0.) : (pos1 + float4(cell)) / scale;
    result.position = position.xyz;
    result.w = dimensions == 1 ? position.x : position.w;
    if (dimensions == 1) result.position = float3(0.);
    if (feature == 3 || feature == 4) {
        float edge = 1.e20, radius = 1.e20;
        int4 nearest = int4(floor(pos1));
        int ry = dimensions > 1 ? 1 : 0, rz = dimensions > 2 ? 1 : 0, rw = dimensions > 3 ? 1 : 0;
        [loop] for (int iw = 0; iw < 3; iw++) {
            if (iw > 2 * rw) break;
            [loop] for (int iz = 0; iz < 3; iz++) {
                if (iz > 2 * rz) break;
                [loop] for (int iy = 0; iy < 3; iy++) {
                    if (iy > 2 * ry) break;
                    [loop] for (int x = -1; x <= 1; x++) {
                        int4 offset = nearest + int4(x, iy - ry, iz - rz, iw - rw);
                        float4 rnd = vork_tex_point_random(cell + offset, dimensions);
                        float4 point = float4(offset) + randomness * rnd;
                        for (int lane = 0; lane < 4; lane++) {
                            int axis = dimensions + lane;
                            if (axis >= 4) break;
                            point[axis] = 0.;
                        }
                        float4 between = point - pos1;
                        float len = length(between);
                        if (len > 0.0001) {
                            radius = min(radius, len * 0.5);
                            edge = min(edge, dot((point + pos1) * 0.5 - local, between / len));
                        }
                    }
                }
            }
        }
        result.radius = radius;
        if (feature == 3) result.distance = edge;
    }
    return result;
}
