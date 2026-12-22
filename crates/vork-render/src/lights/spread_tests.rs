//! Spread rectangle and ellipse lights against independent references: the
//! production records from `LightPlan`, the production shader estimators, and
//! f64 integrals of the authored beam profile (tan h - tan a)/(tan h - h).
use super::*;
use crate::*;
use glam::DVec3;
use std::f64::consts::PI;

const WIDTH: f64 = 4.;
const HEIGHT: f64 = 2.;

/// An emitter at the origin facing -Z, as `LightPlan` publishes it.
fn spread_light(shape: &str, spread: f32) -> Light {
    let input = serde_json::json!({"type":"light","shape":shape,"spread":spread,"size":WIDTH,"size_y":HEIGHT});
    let nodes = [EvalNode {
        camera: None,
        node: vork_scene::v2::from_test_value(input).unwrap(),
        parent: None,
        world: Mat4::IDENTITY,
        dynamic: false,
        embedded: None,
    }];
    let links = links::Links::new(&nodes).unwrap();
    let plan = LightPlan::logical(&nodes, &wgpu::Limits::default(), false, &Default::default(), None).unwrap();
    let light = plan.evaluate(&nodes, &[Mat4::IDENTITY], &links).unwrap().remove(0);
    assert_eq!(light.direction[..3], [0., 0., -1.]);
    light
}

fn literal(l: &Light) -> String {
    let v = |a: [f32; 4]| format!("float4({:?},{:?},{:?},{:?})", a[0], a[1], a[2], a[3]);
    format!(
        "{{{},{},{},{},{},{},{},{},{}}}",
        v(l.position), v(l.direction), v(l.radiance), v(l.params),
        v(l.emitter_u), v(l.emitter_v), v(l.emission), v(l.falloff), v(l.projection)
    )
}

/// The authored beam, independent of the record encoding.
#[derive(Clone, Copy)]
struct Beam {
    ellipse: bool,
    /// Lambertian base radiance: power / (pi area).
    base: f64,
    /// tan h; zero for a parallel beam.
    tangent: f64,
    /// tan h / (tan h - h).
    projection: f64,
}
impl Beam {
    fn new(shape: &str, spread: f64, light: &Light) -> Self {
        let ellipse = shape == "ellipse";
        let area = WIDTH * HEIGHT * if ellipse { PI / 4. } else { 1. };
        let h = spread * 0.5;
        // A full spread (pi, or its f32 rounding) is the unspread emitter.
        if spread >= f64::from(std::f32::consts::PI) {
            return Self { ellipse, base: f64::from(light.radiance[0]) / (PI * area), tangent: f64::INFINITY, projection: 1. };
        }
        let tangent = if h <= 8. * f64::from(f32::EPSILON) { 0. } else { h.tan() };
        // tan h - h by its series where the difference cancels.
        let excess = if h < 1e-2 { h.powi(3) / 3. + 2. * h.powi(5) / 15. + 17. * h.powi(7) / 315. } else { tangent - h };
        Self { ellipse, base: f64::from(light.radiance[0]) / (PI * area), tangent, projection: tangent / excess }
    }
    fn covers(&self, x: f64, y: f64) -> bool {
        let (a, b) = (x / (WIDTH / 2.), y / (HEIGHT / 2.));
        if self.ellipse { a * a + b * b <= 1. } else { a.abs() <= 1. && b.abs() <= 1. }
    }
    /// Integral over the emitter of radiance(w) g(w) dw for a receiver below it,
    /// on a midpoint grid over the footprint's bounding box.
    fn integral(&self, receiver: DVec3, g: impl Fn(DVec3) -> f64) -> f64 {
        let height = -receiver.z;
        assert!(height > 0.);
        if self.tangent == 0. {
            return if self.covers(receiver.x, receiver.y) { self.base * PI * g(DVec3::Z) } else { 0. };
        }
        let r = height * self.tangent;
        let x0 = (receiver.x - r).max(-WIDTH / 2.);
        let x1 = (receiver.x + r).min(WIDTH / 2.);
        let y0 = (receiver.y - r).max(-HEIGHT / 2.);
        let y1 = (receiver.y + r).min(HEIGHT / 2.);
        if x1 <= x0 || y1 <= y0 {
            return 0.;
        }
        let n = 1200;
        let (dx, dy) = ((x1 - x0) / n as f64, (y1 - y0) / n as f64);
        let mut sum = 0.;
        for i in 0..n {
            for j in 0..n {
                let (x, y) = (x0 + (i as f64 + 0.5) * dx, y0 + (j as f64 + 0.5) * dy);
                let offset = DVec3::new(x - receiver.x, y - receiver.y, height);
                let rho = offset.truncate().length();
                if rho >= r || !self.covers(x, y) {
                    continue;
                }
                let distance2 = offset.length_squared();
                let w = offset / distance2.sqrt();
                // dw = cos_e dA / d^2, with cos_e = w.z.
                sum += (1. - rho / r) * g(w) * w.z / distance2;
            }
        }
        self.base * self.projection * sum * dx * dy
    }
}

fn numerical(source: &str, results: u32) -> Result<Vec<[f32; 4]>> {
    numerical_emitter(source, results, None, false)
}

/// With `profiles`, the kernel's `Key` evaluates authored emitter profiles and
/// binding 1 holds their words (word 0 unused, as in the material table).
fn numerical_emitter(source: &str, results: u32, profiles: Option<&[u32]>, face_images: bool) -> Result<Vec<[f32; 4]>> {
    let r = crate::test_renderer()?;
    let source = crate::forward_variant::variant_module(0, false, false, profiles.is_some(), None, source);
    let mut entries = vec![pipelines::buffer_entry(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false })];
    if profiles.is_some() {
        entries.push(pipelines::buffer_entry(1, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }));
    }
    let pipeline = crate::medium::test_pipeline_defines(&r, &source, &crate::medium::Native::default(), &entries, (1, 1, 1),
        if face_images { &["-DVORK_FACE_IMAGES"] } else { &[] })?;
    let size = u64::from(results) * 16;
    let output = crate::init(&r.device, "spread results", &vec![0u8; size as usize],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let readback = r.device.create_buffer(&wgpu::BufferDescriptor { label: None, size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let words = profiles.map(|w| crate::init(&r.device, "spread profile words", bytemuck::cast_slice(w), wgpu::BufferUsages::STORAGE));
    let mut bindings = vec![wgpu::BindGroupEntry { binding: 0, resource: output.as_entire_binding() }];
    if let Some(words) = &words {
        bindings.push(wgpu::BindGroupEntry { binding: 1, resource: words.as_entire_binding() });
    }
    let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0),
        entries: &bindings });
    let mut encoder = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(results, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    let submission = r.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |v| { let _ = tx.send(v); });
    r.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None })?;
    rx.recv()??;
    let values = bytemuck::cast_slice(&readback.get_mapped_range(..)).to_vec();
    readback.unmap();
    r.errors.check()?;
    Ok(values)
}

/// One light per case, selected by index, plus per-case float4 constants.
fn case_table(lights: &[Light], rows: &[(usize, [f64; 4], [f64; 4])]) -> String {
    let mut s = String::from("LightValues spread_case_light(uint i) {\n");
    for (i, l) in lights.iter().enumerate() {
        s += &format!("    if(i=={i}u) {{LightValues l={};return l;}}\n", literal(l));
    }
    s += "    return (LightValues)0;\n}\n";
    let row = |v: [f64; 4]| format!("float4({:?},{:?},{:?},{:?})", v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32);
    let n = rows.len();
    s += &format!("static const uint spread_case_lights[{n}]={{{}}};\n",
        rows.iter().map(|r| format!("{}u", r.0)).collect::<Vec<_>>().join(","));
    s += &format!("static const float4 spread_case_a[{n}]={{{}}};\n", rows.iter().map(|r| row(r.1)).collect::<Vec<_>>().join(","));
    s += &format!("static const float4 spread_case_b[{n}]={{{}}};\n", rows.iter().map(|r| row(r.2)).collect::<Vec<_>>().join(","));
    s
}

const SPREADS: [(&str, f64); 9] = [
    ("rectangle", 1.2), ("rectangle", 0.02), ("rectangle", 2e-4), ("rectangle", 2e-5),
    // Just wider than the parallel cutoff (half angle eight f32 ulps).
    ("rectangle", 3e-6), ("rectangle", 0.),
    ("ellipse", 1.2), ("ellipse", 0.02), ("ellipse", 0.),
];

/// Irradiance from a spread light on a receiver: emitter NEE, the BSDF-hit
/// (cosine) strategy, their MIS sum and the previs central connection, against
/// an f64 integral of the authored profile. Covers wide, narrow and parallel
/// beams, continuity as the spread closes, the emitter rim, a receiver beyond the
/// rim that a wide beam still reaches, and a narrow beam 1 cm from the emitter
/// whose footprint radius is below one f32 ulp of its emitter coordinate.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn spread_irradiance_matches_the_profile_integral() -> Result<()> {
    let lights: Vec<Light> = SPREADS.iter().map(|&(shape, spread)| spread_light(shape, spread as f32)).collect();
    let facing = [0., 0., 1., 0.];
    let tilted = DVec3::new(0.5, 0., 1.).normalize();
    let tilted = [tilted.x, tilted.y, tilted.z, 0.];
    let receivers: [([f64; 4], [f64; 4]); 7] = [
        ([0.3, 0.2, -1., 0.], facing),
        ([0.3, 0.2, -1., 0.], tilted),
        ([1.995, 0.2, -1., 0.], facing),
        ([2.3, 0.2, -1., 0.], facing),
        ([1.5, 0.7, -0.01, 0.], facing),
        ([1.5, 0., -0.01, 0.], facing),
        ([0., 0., -0.01, 0.], facing),
    ];
    let mut rows = Vec::new();
    for light in 0..lights.len() {
        for &(position, normal) in &receivers {
            rows.push((light, position, normal));
        }
    }
    let source = format!(r#"
import emitter;
import orthonormal_basis;
import vork_constants;
import vork_prelude;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
{}
static const uint SIDE=64u;
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {{
    let c=id.x;
    let l=spread_case_light(spread_case_lights[c]);
    let world=spread_case_a[c].xyz;
    let n=spread_case_b[c].xyz;
    float nee=0.,bsdf=0.,mis=0.;
    for(uint j=0u;j<SIDE*SIDE;j++) {{
        let u=(float2(j%SIDE,j/SIDE)+.5)/float(SIDE);
        let s=emitter_sample_li<Key>(l,0u,world,u);
        let cs=max(0.,dot(n,s.direction));
        if(s.delta) {{nee+=s.radiance.x*cs;mis+=s.radiance.x*cs;}}
        else if(s.pdf>0.) {{
            let v=s.radiance.x*cs/s.pdf;
            let other=cs/REG_PI;
            nee+=v;mis+=v*s.pdf*s.pdf/(s.pdf*s.pdf+other*other);
        }}
        let d=basis_direction(n,float3(sqrt(u.x)*cos(REG_TAU*u.y),sqrt(u.x)*sin(REG_TAU*u.y),sqrt(max(0.,1.-u.x))));
        let pb=max(0.,dot(n,d))/REG_PI;
        if(pb>0.) {{
            let e=emitter_eval_li<Key>(l,world,d);
            let v=e.radiance.x*dot(n,d)/pb;
            bsdf+=v;
            mis+=e.pdf>0. ? v*pb*pb/(pb*pb+e.pdf*e.pdf) : v;
        }}
    }}
    let center=emitter_center_li<Key>(l,0u,world);
    let cc=max(0.,dot(n,center.direction));
    let previs=center.delta ? center.radiance.x*cc : (center.pdf>0. ? center.radiance.x*cc/center.pdf : 0.);
    result[c]=float4(nee,bsdf,mis,0.)/float(SIDE*SIDE)+float4(0.,0.,0.,previs);
}}
"#, case_table(&lights, &rows));
    let values = numerical(&source, rows.len() as u32)?;
    let mut failures = Vec::new();
    for ((light, position, normal), v) in rows.iter().zip(&values) {
        let (shape, spread) = SPREADS[*light];
        let beam = Beam::new(shape, spread, &lights[*light]);
        let receiver = DVec3::new(position[0], position[1], position[2]);
        let n = DVec3::new(normal[0], normal[1], normal[2]);
        let reference = beam.integral(receiver, |w| w.dot(n).max(0.));
        // The parallel beam's interior irradiance sets the scale of absolute slack.
        let scale = beam.base * PI;
        let close = |x: f32, tolerance: f64| (f64::from(x) - reference).abs() <= tolerance * reference.max(0.05 * scale);
        let label = format!("{shape} spread {spread} receiver {position:?} normal {normal:?}: \
            nee {} bsdf {} mis {} previs {} reference {reference}", v[0], v[1], v[2], v[3]);
        eprintln!("{label}");
        if !close(v[0], 0.015) { failures.push(format!("NEE {label}")); }
        if !close(v[2], 0.015) { failures.push(format!("MIS {label}")); }
        // A cosine proposal only finds wide beams.
        if spread > 0.5 && !close(v[1], 0.05) { failures.push(format!("BSDF hit {label}")); }
        // Previs is exact for receivers parallel to the emitter; tilted
        // receivers keep the central direction's cosine.
        let previs = if normal == &facing { 0.01 } else if spread < 0.1 { 0.02 } else { 0.25 };
        if !close(v[3], previs) { failures.push(format!("previs {label}")); }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    Ok(())
}

/// Axially symmetric Type C profile words: one horizontal angle, `knots` as
/// (polar degrees from the emitter's forward axis, value).
fn profile_words(knots: &[(f64, f64)]) -> Vec<u32> {
    let mut words = vec![knots.len() as u32, 1];
    words.extend(knots.iter().map(|k| (k.0 as f32).to_bits()));
    words.push(0f32.to_bits());
    words.extend(knots.iter().map(|k| (k.1 as f32).to_bits()));
    words
}
/// The same profile in f64 for a direction from a receiver toward the emitter.
fn profile_value(knots: &[(f64, f64)], toward_emitter: DVec3) -> f64 {
    let polar = toward_emitter.truncate().length().atan2(toward_emitter.z).to_degrees();
    if polar < knots[0].0 || polar > knots[knots.len() - 1].0 {
        return 0.;
    }
    let i = knots.iter().position(|k| k.0 >= polar).unwrap().max(1);
    let (a, b) = (knots[i - 1], knots[i]);
    a.1 + (b.1 - a.1) * (polar - a.0) / (b.0 - a.0)
}

/// An authored photometric profile on a spread light multiplies the beam once.
/// The spread tent belongs to the beam, the profile to the authored photometry:
/// NEE, the cosine-hit strategy and their MIS sum must match an f64 integral of
/// profile x tent, and the previs/final central connection, whose footprint
/// weight already integrates the tent, must equal the profile at its one
/// direction times the tent-only irradiance. A tent counted twice shows at the
/// rim and beyond it, where the central direction leaves the beam axis.
/// Profile A is flat inside the widest beam (non-uniform only outside it), so
/// the central connection is also exact there; profile B falls by 3.3x across
/// the wide beam, where one direction cannot carry the variation.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn authored_profiles_multiply_the_spread_beam_once() -> Result<()> {
    let flat: &[(f64, f64)] = &[(0., 2.), (40., 2.), (60., 0.5), (90., 0.25), (180., 0.)];
    let falling: &[(f64, f64)] = &[(0., 2.), (10., 1.6), (20., 1.1), (30., 0.8), (40., 0.6), (90., 0.3), (180., 0.)];
    let mut words = vec![0u32];
    let flat_base = words.len();
    words.extend(profile_words(flat));
    let falling_base = words.len();
    words.extend(profile_words(falling));
    let bases = [flat_base, falling_base];
    let profiles = [flat, falling];
    let specs = [("rectangle", 1.2), ("rectangle", 0.02), ("rectangle", 0.), ("ellipse", 1.2)];
    let lights: Vec<Light> = specs.iter().map(|&(shape, spread)| spread_light(shape, spread as f32)).collect();
    let receivers: [[f64; 4]; 5] = [
        [0.3, 0.2, -1., 0.], [1.995, 0.2, -1., 0.], [2.3, 0.2, -1., 0.], [1.5, 0.7, -0.01, 0.], [0.9, -0.95, -0.4, 0.],
    ];
    let mut rows = Vec::new();
    for light in 0..lights.len() {
        for position in receivers {
            for base in bases {
                rows.push((light, position, [0., 0., 1., base as f64]));
            }
        }
    }
    let source = format!(r#"
import emitter;
import orthonormal_basis;
import vork_constants;
import vork_prelude;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[[vk::binding(1,0)]] StructuredBuffer<uint> profile_words;
{}
static const uint SIDE=64u;
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {{
    let c=id.x;
    var l=spread_case_light(spread_case_lights[c]);
    l.emission=float4(0.,0.,0.,asfloat(uint(spread_case_b[c].w)));
    let world=spread_case_a[c].xyz;
    let n=spread_case_b[c].xyz;
    LightConnection empty={{}};empty.delta=emitter_delta(l);
    let center=l.emitter_v.w<0. ? spread_parallel_li<Key>(l,world,empty,profile_words)
                                : spread_center_li<Key>(l,world,empty,profile_words);
    let cc=max(0.,dot(n,center.direction));
    let previs=center.delta ? center.radiance.x*cc : (center.pdf>0. ? center.radiance.x*cc/center.pdf : 0.);
    float nee=0.,bsdf=0.,mis=0.;
    if(center.delta) {{nee=previs*float(SIDE*SIDE);mis=nee;}}
    else {{
        // The emitter sampler's own steps (emitter_sample_li), with these words.
        let f=spread_frame(l,world);
        let region=spread_region(f);
        for(uint j=0u;j<SIDE*SIDE;j++) {{
            let u=(float2(j%SIDE,j/SIDE)+.5)/float(SIDE);
            if(region.area>0.) {{
                let offset=spread_region_point(region,u);
                let e=spread_eval_offset<Key>(l,world,f,region,offset,profile_words);
                let d=spread_offset_vector(f,offset)/length(float2(f.z,length(offset)));
                let cs=max(0.,dot(n,d));
                if(e.pdf>0.) {{
                    let v=e.radiance.x*cs/e.pdf;
                    let other=cs/REG_PI;
                    nee+=v;mis+=v*e.pdf*e.pdf/(e.pdf*e.pdf+other*other);
                }}
            }}
            let d=basis_direction(n,float3(sqrt(u.x)*cos(REG_TAU*u.y),sqrt(u.x)*sin(REG_TAU*u.y),sqrt(max(0.,1.-u.x))));
            let pb=max(0.,dot(n,d))/REG_PI;
            if(pb>0.) {{
                let e=spread_eval_li<Key>(l,world,d,profile_words);
                let v=e.radiance.x*dot(n,d)/pb;
                bsdf+=v;
                mis+=e.pdf>0. ? v*pb*pb/(pb*pb+e.pdf*e.pdf) : v;
            }}
        }}
    }}
    result[2u*c]=float4(nee,bsdf,mis,0.)/float(SIDE*SIDE)+float4(0.,0.,0.,previs);
    result[2u*c+1u]=float4(center.direction,0.);
}}
"#, case_table(&lights, &rows));
    let values = numerical_emitter(&source, 2 * rows.len() as u32, Some(&words), false)?;
    let mut failures = Vec::new();
    for (i, (light, position, normal)) in rows.iter().enumerate() {
        let (v, d) = (values[2 * i], values[2 * i + 1]);
        let (shape, spread) = specs[*light];
        let knots = profiles[bases.iter().position(|&b| b as f64 == normal[3]).unwrap()];
        let beam = Beam::new(shape, spread, &lights[*light]);
        let receiver = DVec3::new(position[0], position[1], position[2]);
        let n = DVec3::new(normal[0], normal[1], normal[2]);
        let reference = beam.integral(receiver, |w| profile_value(knots, w) * w.dot(n).max(0.));
        let tent_only = beam.integral(receiver, |w| w.dot(n).max(0.));
        let direction = DVec3::new(f64::from(d[0]), f64::from(d[1]), f64::from(d[2]));
        let one_direction = if tent_only > 0. { profile_value(knots, direction) * tent_only } else { 0. };
        let scale = beam.base * PI * 2.;
        let close = |x: f32, expected: f64, tolerance: f64| (f64::from(x) - expected).abs() <= tolerance * expected.max(0.05 * scale);
        let label = format!("{shape} spread {spread} profile {} receiver {position:?}: nee {} bsdf {} mis {} previs {} \
            reference {reference} (previs/reference {:.4}); profile at the central direction x tent-only {one_direction}",
            if knots == flat { "A" } else { "B" }, v[0], v[1], v[2], v[3], f64::from(v[3]) / reference.max(1e-30));
        eprintln!("{label}");
        if !close(v[0], reference, 0.015) { failures.push(format!("NEE {label}")); }
        if !close(v[2], reference, 0.015) { failures.push(format!("MIS {label}")); }
        if spread > 0.5 && !close(v[1], reference, 0.05) { failures.push(format!("BSDF hit {label}")); }
        if !close(v[3], one_direction, 0.01) { failures.push(format!("previs profile x weight {label}")); }
        if knots == flat && !close(v[3], reference, 0.01) { failures.push(format!("previs energy {label}")); }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    Ok(())
}

/// A parallel beam is a delta in direction: its explicit connection carries the
/// whole irradiance, so no continuous density or radiance may reach a BSDF or
/// fibre endpoint, even exactly along the axis.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn parallel_beam_has_no_continuous_density() -> Result<()> {
    let lights = [spread_light("rectangle", 0.), spread_light("rectangle", 1e-6)];
    let rows: Vec<_> = (0..2).map(|i| (i, [0.3, 0.2, -1., 0.], [0.; 4])).collect();
    let source = format!(r#"
import emitter;
import vork_constants;
import vork_prelude;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
{}
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {{
    let l=spread_case_light(spread_case_lights[id.x]);
    let world=spread_case_a[id.x].xyz;
    let axis=emitter_eval_li<Key>(l,world,float3(0.,0.,1.));
    let near=emitter_eval_li<Key>(l,world,normalize(float3(1e-6,0.,1.)));
    let s=emitter_sample_li<Key>(l,0u,world,float2(.5));
    result[id.x]=float4(axis.pdf+near.pdf,axis.radiance.x+near.radiance.x,float(s.delta),s.radiance.x);
}}
"#, case_table(&lights, &rows));
    let values = numerical(&source, 2)?;
    for (light, v) in lights.iter().zip(&values) {
        let expected = Beam::new("rectangle", 0., light).base * PI;
        assert_eq!([v[0], v[1], v[2]], [0., 0., 1.], "parallel beam leaked a continuous density: {v:?}");
        assert!((f64::from(v[3]) / expected - 1.).abs() < 1e-5, "parallel beam irradiance {v:?} vs {expected}");
    }
    Ok(())
}

/// Compare both connection strategies with the analytic measures for a receiver
/// inside a sphere and a receiver-facing disk closer than its radius.
#[test]
#[ignore = "requires supported GPU and pinned Slang"]
fn finite_local_shapes_agree_on_distance_radiance_and_pdf() -> Result<()> {
    let source = r#"
import emitter;
import vork_constants;
import vork_prelude;
import variant;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {
    LightValues l={};
    l.position=float4(0.,0.,.5,2.);
    l.direction=float4(0.,0.,1.,.9);
    l.radiance=float4(1.);
    l.params.y=1.;
    l.falloff=float4(.75,float(id.x%3u+1u),0.,0.);
    if(id.x%3u==2u) l.position.w=1.;
    let sample=emitter_sample_li<Key>(l,0u,float3(0.),float2(.25,.35));
    let replay=emitter_eval_li<Key>(l,float3(0.),sample.direction);
    if(id.x>=3u) {
        result[id.x]=float4(sample.distance,replay.distance,0.,0.);
        return;
    }
    let d2=sample.distance*sample.distance;
    let expected=d2/(d2+.75)/(4.*REG_PI*REG_PI);
    result[id.x]=float4(sample.pdf,replay.pdf,sample.radiance.x-expected,replay.radiance.x-sample.radiance.x);
}
"#;
    let rows = numerical(source, 6)?;
    // u=.25 gives cos(theta)=.5 on the sphere and 1-.25*(1-cos_max)
    // on the disk. Solve the far sphere root and the plane hit independently.
    let sphere = 0.25 + 0.8125_f64.sqrt();
    let disk = 0.5 / (1. - 0.25 * (1. - 0.5 / 1.25_f64.sqrt()));
    for (row, distance) in rows[4..].iter().zip([sphere, disk]) {
        for &d in &row[..2] {
            assert!((f64::from(d) - distance).abs() < 1e-6, "{row:?} vs {distance}");
        }
    }
    assert_eq!(rows[0][0], 0.);
    for (row, density) in rows[1..].iter().zip([
        1. / (4. * PI), 1. / (2. * PI * (1. - 0.5 / 1.25_f64.sqrt())),
    ]) {
        assert!((f64::from(row[0]) - density).abs() < 1e-6, "{row:?}");
        assert!((row[0] - row[1]).abs() < 1e-6 && row[2].abs() < 1e-6 && row[3].abs() < 1e-6, "{row:?}");
    }
    Ok(())
}

/// Hair pairs a light sample with its reflection through the proposal region's
/// centre. The density it reports must be the density the continuation replays
/// for the same direction, and the paired estimate, the unpaired NEE, the
/// cosine-hit strategy and their MIS sum must all integrate the same lobe.
/// Cases: a wide beam clipped by the emitter edge (box region off the lamp
/// centre), a narrow beam (disk region), and an unspread rectangle.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn paired_light_samples_replay_their_density() -> Result<()> {
    let specs: [(f32, [f64; 4]); 4] = [
        (1.2, [1.6, 0.3, -0.5, 0.]),
        (1.2, [-1.8, -0.7, -0.4, 0.]),
        (0.05, [0.3, 0.2, -0.5, 0.]),
        (std::f32::consts::PI, [0.5, 0.3, -1., 0.]),
    ];
    let lights: Vec<Light> = specs.iter().map(|s| spread_light("rectangle", s.0)).collect();
    let lobe = DVec3::new(1., 0.3, 1.).normalize();
    let rows: Vec<_> = specs.iter().enumerate().map(|(i, s)| (i, s.1, [lobe.x, lobe.y, lobe.z, 0.])).collect();
    let source = format!(r#"
import emitter;
import orthonormal_basis;
import vork_constants;
import vork_prelude;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
{}
struct SpreadTestLobe : IPairDensity {{
    float3 axis;
    float density(float3 direction) {{return pow(.05+max(0.,dot(direction,axis)),6.);}}
}};
static const uint SIDE=64u;
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {{
    let l=spread_case_light(spread_case_lights[id.x]);
    let world=spread_case_a[id.x].xyz;
    SpreadTestLobe lobe;lobe.axis=spread_case_b[id.x].xyz;
    float unpaired=0.,paired=0.,hit=0.,mis=0.,replay=0.;
    for(uint j=0u;j<SIDE*SIDE;j++) {{
        let u=(float2(j%SIDE,j/SIDE)+.5)/float(SIDE);
        let choice=frac(float(j)*.6180339887+.5/float(SIDE*SIDE));
        let s=emitter_sample_li<Key>(l,0u,world,u);
        if(s.pdf>0.) {{
            unpaired+=s.radiance.x*lobe.density(s.direction)/s.pdf;
            let p=emitter_pair_sample<Key>(lobe,l,world,s,choice);
            if(p.pdf>0. && p.radiance.x>0.) {{
                let f=p.radiance.x*lobe.density(p.direction);
                paired+=f/p.pdf;
                let pb=max(0.,p.direction.z)/REG_PI;
                mis+=f*p.pdf/(p.pdf*p.pdf+pb*pb);
                let again=emitter_pair_pdf(lobe,l,world,p.direction,p.distance,emitter_eval_li<Key>(l,world,p.direction).pdf);
                replay=max(replay,abs(again/p.pdf-1.));
            }}
        }}
        let d=basis_direction(float3(0.,0.,1.),float3(sqrt(u.x)*cos(REG_TAU*u.y),sqrt(u.x)*sin(REG_TAU*u.y),sqrt(max(0.,1.-u.x))));
        let pb=max(0.,d.z)/REG_PI;
        let e=emitter_eval_li<Key>(l,world,d);
        if(pb>0. && e.pdf>0.) {{
            let f=e.radiance.x*lobe.density(d);
            hit+=f/pb;
            let pp=emitter_pair_pdf(lobe,l,world,d,e.distance,e.pdf);
            mis+=f*pb/(pb*pb+pp*pp);
        }}
    }}
    result[2u*id.x]=float4(unpaired,paired,hit,mis)/float(SIDE*SIDE);
    result[2u*id.x+1u]=float4(replay,0.,0.,0.);
}}
"#, case_table(&lights, &rows));
    let values = numerical(&source, 2 * rows.len() as u32)?;
    let mut failures = Vec::new();
    for (i, (spread, position)) in specs.iter().enumerate() {
        let (v, replay) = (values[2 * i], values[2 * i + 1][0]);
        let beam = Beam::new("rectangle", f64::from(*spread), &lights[i]);
        let reference = beam.integral(DVec3::new(position[0], position[1], position[2]),
            |w| (0.05 + w.dot(lobe).max(0.)).powi(6));
        let label = format!("spread {spread} receiver {position:?}: unpaired {} paired {} hit {} mis {} \
            replay error {replay} reference {reference}", v[0], v[1], v[2], v[3]);
        eprintln!("{label}");
        let close = |x: f32, t: f64| (f64::from(x) / reference - 1.).abs() <= t;
        if !(replay < 1e-3) { failures.push(format!("replayed density {label}")); }
        if !close(v[0], 0.02) { failures.push(format!("unpaired {label}")); }
        if !close(v[1], 0.02) { failures.push(format!("paired {label}")); }
        if !close(v[3], 0.02) { failures.push(format!("MIS {label}")); }
        if *spread > 1. && !close(v[2], 0.06) { failures.push(format!("hit {label}")); }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    Ok(())
}

/// Photons from a narrow spread rectangle: nearly all must leave inside the
/// beam, and the flux they carry toward a caustic aperture must match the
/// emitted profile integrated over the aperture's cap.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn narrow_spread_photons_survive_and_carry_their_flux() -> Result<()> {
    let spreads = [0.001, 0.02, 1.0, 3e-6, 0., 3.14];
    let lights: Vec<Light> = spreads.iter().map(|&s| spread_light("rectangle", s as f32)).collect();
    let origin = DVec3::new(0.3, 0.2, 0.);
    // An aperture around the lamp (hemisphere proposal) and a far one on the
    // beam axis whose cap is wider than the narrow beams.
    let apertures = [[0.3, 0.2, -0.5, 10.], [0.3, 0.2, -20., 0.5]];
    let mut rows = Vec::new();
    for light in 0..lights.len() {
        for aperture in apertures {
            rows.push((light, [origin.x, origin.y, origin.z, 0.], aperture));
        }
    }
    let source = format!(r#"
import emitter;
import vork_constants;
import vork_prelude;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
{}
static const uint SIDE=128u;
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {{
    let l=spread_case_light(spread_case_lights[id.x]);
    let origin=spread_case_a[id.x].xyz;
    let aperture=spread_case_b[id.x];
    let toward=aperture.xyz-origin;
    let cosine_cap=sqrt(max(0.,1.-aperture.w*aperture.w/dot(toward,toward)));
    float alive=0.,total=0.,inside=0.,core=0.;
    for(uint j=0u;j<SIDE*SIDE;j++) {{
        let u=(float2(j%SIDE,j/SIDE)+.5)/float(SIDE);
        let disk=sqrt(u.x)*float2(cos(REG_TAU*u.y),sin(REG_TAU*u.y));
        float ratio;
        let d=area_photon_direction(l,origin,aperture,u,disk,ratio);
        if(ratio>0.) alive+=1.;
        total+=ratio;
        if(-d.z>=sqrt(.5)) core+=ratio;
        if(dot(d,normalize(toward))>=cosine_cap) inside+=ratio;
    }}
    result[id.x]=float4(alive,total,inside,core)/float(SIDE*SIDE);
}}
"#, case_table(&lights, &rows));
    let values = numerical(&source, rows.len() as u32)?;
    let mut failures = Vec::new();
    for ((light, _, aperture), v) in rows.iter().zip(&values) {
        let spread = spreads[*light];
        let beam = Beam::new("rectangle", spread, &lights[*light]);
        let toward = DVec3::new(aperture[0], aperture[1], aperture[2]) - origin;
        let cap = (1. - aperture[3] * aperture[3] / toward.length_squared()).max(0.).sqrt();
        // Emitted density over directions: cos(a) profile / pi, unit total.
        let axis = toward.normalize();
        let profile = |w: DVec3| {
            let c = -w.z;
            if c <= 0. { return 0.; }
            if beam.tangent == 0. { return 0.; }
            let edge = (1. - (1. - c * c).max(0.).sqrt() / c / beam.tangent).max(0.);
            c * beam.projection * edge / PI
        };
        // A beam wholly inside the cap delivers all its flux there.
        let inside = cap > 0. && beam.tangent.atan() + axis.angle_between(-DVec3::Z) <= cap.acos();
        let expected = if beam.tangent == 0. {
            f64::from(u8::from(-axis.z >= cap))
        } else if cap <= 0. || inside {
            1.
        } else {
            // Polar quadrature over the cap about its axis.
            let (n, m) = (2000, 512);
            let basis_u = axis.cross(DVec3::X).normalize();
            let basis_v = axis.cross(basis_u);
            let mut sum = 0.;
            for i in 0..n {
                let c = 1. - (1. - cap) * (i as f64 + 0.5) / n as f64;
                let s = (1. - c * c).sqrt();
                for k in 0..m {
                    let phi = 2. * PI * (k as f64 + 0.5) / m as f64;
                    sum += profile(axis * c + (basis_u * phi.cos() + basis_v * phi.sin()) * s);
                }
            }
            sum * (1. - cap) * 2. * PI / (n * m) as f64
        };
        let label = format!("spread {spread} aperture {aperture:?}: alive {} total {} toward aperture {} expected {expected}",
            v[0], v[1], v[2]);
        eprintln!("{label}");
        assert!(v.iter().all(|x| x.is_finite()));
        if spread == 3.14 && cap == 0. {
            let core = (0..4096).map(|i| {
                let c = 1. - (1. - 0.5_f64.sqrt()) * (i as f64 + 0.5) / 4096.;
                profile(DVec3::new((1. - c*c).sqrt(), 0., -c))
            }).sum::<f64>() * 2. * PI * (1. - 0.5_f64.sqrt()) / 4096.;
            assert!((f64::from(v[3]) - core).abs() < 0.01, "45 degree cone: {} vs {core}", v[3]);
        }
        if spread < 0.05 && v[0] < 0.5 { failures.push(format!("photons lost {label}")); }
        if (f64::from(v[2]) - expected).abs() > 0.02 * expected.max(0.05) { failures.push(format!("flux {label}")); }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang"]
fn spread_cover_grazing_and_rim() -> Result<()> {
    let source = r#"
import emitter;
import frame;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {
    LightValues l={};
    l.position=float4(0,0,0,3);l.direction=float4(0,0,-1,0);l.radiance=float4(1.);
    l.emitter_u=float4(4,0,0,0);l.emitter_v=float4(0,2,0,1);l.projection.w=1./(1.-atan(1.));
    if(id.x==0) {
        let world=float3(2,1,-1);
        let s=emitter_sample_li<Key>(l,0u,world,float2(.1));
        let replay=emitter_eval_li<Key>(l,world,s.direction);
        let outside=emitter_eval_li<Key>(l,world,normalize(float3(.1,.1,1.)));
        // Cross the dark cover, turn back through the one-sided lamp, then
        // approach its bright face along the normal. Use the flight's hit
        // decision on every segment, including the dark in-range crossing.
        var origin=world;
        var received=float3(0.);
        for(uint i=0;i<3;i++) {
            let dir=i==0 ? s.direction : float3(0.,0.,i==1 ? -1. : 1.);
            var distance=i==0 ? 1.25*s.distance : 1.;
            float3 radiance;
            if(emitter_segment_hit<Key>(l,origin,dir,distance,radiance)) {
                received=radiance;
                break;
            }
            origin+=distance*dir;
        }
        result[0]=float4(s.pdf,replay.pdf,received.x,replay.radiance.x+outside.pdf);
    } else if(id.x==1) {
        let a=emitter_center_li<Key>(l,0u,float3(0,1.999,-1));
        let b=emitter_center_li<Key>(l,0u,float3(2.999,0,-1));
        result[1]=float4(a.radiance.x*a.direction.z/a.pdf,b.radiance.x*b.direction.z/b.pdf,0.,0.);
    } else {
        l.emitter_u.w=1.;l.emitter_v.w=.1;l.projection.w=.1/(.1-atan(.1));
        let s=emitter_center_li<Key>(l,0u,float3(-1.-.001*float(id.x-2),-.5,-4.));
        result[id.x]=float4(s.endpoint.xy,s.radiance.x,s.pdf);
    }
}"#;
    let values = numerical(source, 1003)?;
    // Unit square cover, offset (-0.9,-0.9), unit height. The beam misses
    // this launch direction but propagation may subsequently bend it.
    let pdf = (1.0_f64 + 2. * 0.9_f64.powi(2)).powf(1.5);
    for &p in &values[0][..2] { assert!((f64::from(p) / pdf - 1.).abs() < 1e-5); }
    // Normal incidence on a 4 x 2 emitter with unit power and tan(h)=1.
    let normal_radiance = 1. / (8. * PI * (1. - PI / 4.));
    assert!((f64::from(values[0][2]) / normal_radiance - 1.).abs() < 1e-5,
        "bent flight returned {}, expected {normal_radiance}", values[0][2]);
    assert_eq!(values[0][3], 0.);
    let [a,b,_,_] = values[1];
    assert!(a > 0. && b > 0. && (a/b-1.).abs()<0.1, "grazing irradiance {a} vs {b}");
    for row in &values[2..] { assert!(row.iter().all(|x| x.is_finite()) && row[2]>0. && row[3]>0.); }
    for pair in values[2..].windows(2) {
        assert!((pair[0][0]-pair[1][0]).hypot(pair[0][1]-pair[1][1]) <= 0.002);
    }
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang"]
fn single_spread_root_scores_the_reflection_lobe() -> Result<()> {
    let v = numerical(r#"
import emitter_mesh_proposal;
import light_tree;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {
    LightTreeNode root={};root.upper_infinite.w=-.5;
    FamilyLobes l={};l.weights.y=1.;l.roughness=.1;
    let receiver=float3(0.,0.,1.);
    l.reflected=receiver;
    let away=l.analytic_response(root,receiver);
    l.reflected=-receiver;
    result[0]=float4(away,l.analytic_response(root,receiver),0.,0.);
}"#, 1)?;
    // With unit incident estimates for the lamp and environment, the 95%
    // dominance criterion must pick different families for these two lobes.
    assert!(v[0][0] < 1./19. && v[0][1] > 19.);
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang"]
fn panel_filters_preserve_representable_hdr_radiance() -> Result<()> {
    let rows = numerical_emitter(r#"
import emitter_geometry;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {
    let power=float3(2.e38,2.e38,2.e38);
    let radiance=panel_radiance(power,float3(2.,0.,1.),2.,1./(10000.*3.14159265));
    result[0]=float4(radiance/1.e34,panel_channel(1.e35,1.,.01,1./(.00001*3.14159265))/1.e37);
}"#, 1, None, true)?;
    for (got, expected) in rows[0].into_iter().zip([2.54648,0.,1.27324,3.18310]) {
        assert!((got-expected).abs()<1e-4, "{got} vs {expected}");
    }
    Ok(())
}

/// Shared glossy continuation traverses the tree before evaluating the face.
#[test]
fn translated_rectangle_tree_encloses_both_face_edges() -> Result<()> {
    let mut light = spread_light("rectangle", std::f32::consts::PI);
    light.position[0] = 262144.;
    light.emitter_u[0] = 0.03125;
    let sources = tree::analytic_sources(&[light]);
    let tree = tree::Tree::build(&sources)?;
    let root = tree.nodes[0];
    let x = f64::from(light.position[0]);
    let half_width = 0.5 * f64::from(light.emitter_u[0]);
    assert!(f64::from(root.lower_power[0]) <= x - half_width);
    assert!(f64::from(root.upper_infinite[0]) >= x + half_width);
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang"]
fn translated_rectangle_survives_slab_roundoff() -> Result<()> {
    let mut light = spread_light("rectangle", std::f32::consts::PI);
    light.position[0] = 262144.;
    light.emitter_u[0] = 0.03125;
    let tree = tree::Tree::build(&tree::analytic_sources(&[light]))?;
    let root = tree.nodes[0];
    let origin = -277029.78125_f32;
    let dx = 0.6873227358_f32;
    let dz = 0.7263521552_f32;
    let x = -f64::from(origin) * f64::from(dx) / f64::from(dz);
    assert!((x - f64::from(light.position[0])).abs() < f64::from(light.emitter_u[0]) / 2.);
    let source = format!(r#"
import light_tree;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {{
    let origin=float3(0.,0.,{origin:?});
    let inverse=1./float3({dx:?},1.,{dz:?});
    let lower=float3({:?},{:?},{:?});
    let upper=float3({:?},{:?},{:?});
    let parallel=bool3(false,true,false);
    let in_range=lamp_bounds_hit(origin,inverse,parallel,lower,upper,400000.);
    let too_short=lamp_bounds_hit(origin,inverse,parallel,lower,upper,300000.);
    result[0]=float4(float(in_range),float(too_short),0.,0.);
}}"#, root.lower_power[0],root.lower_power[1],root.lower_power[2],
        root.upper_infinite[0],root.upper_infinite[1],root.upper_infinite[2]);
    assert_eq!(numerical(&source, 1)?[0], [1.,0.,0.,0.]);
    Ok(())
}

/// At this translation the entire emitter is one world-space float ULP wide.
/// Each geometric proposal must resolve both columns and replay the same texel.
#[test]
#[ignore = "requires supported GPU and pinned Slang"]
fn far_rectangle_face_samples_and_hits_agree() -> Result<()> {
    let words = [2, 1, 0, 1f32.to_bits(), 0, 0, 0, 0, 0];
    let source = r#"
import emitter;
import vork_prelude;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[[vk::binding(1,0)]] StructuredBuffer<uint> face;
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id:SV_DispatchThreadID) {
    LightValues l={};
    l.position=float4(262144.,0.,0.,3.);
    l.direction=float4(0.,0.,-1.,0.);
    l.emitter_u.x=.03125;l.emitter_v.y=.03125;
    l.radiance=float4(1.);l.radiance.w=asfloat(1u);
    let world=float3(l.position.x,0.,-.0625);
    let proposal=emitter_proposal(l,world,id.x!=0u);
    uint bright=0u,dark=0u,mismatch=0u;
    for(uint i=0u;i<8u;++i) {
        LightConnection empty={};
        let u=float2((float(i)+.5)/8.,.5);
        let s=emitter_sample_li_no_spread<Key>(l,empty,world,u,proposal,face);
        let hit=emitter_eval_li<Key>(l,world,s.direction,face);
        let sheet_world=world+float3(0.,0.,.015625);
        let endpoint=emitter_plane_endpoint(l,world,s.direction);
        let sheet_axis=normalize(emitter_endpoint_delta(l,endpoint,sheet_world));
        let sheet_hit=emitter_eval_li<Key>(l,sheet_world,sheet_axis,face);
        if((s.radiance.r>0.)!=(sheet_hit.radiance.r>0.)) mismatch++;
        if(s.radiance.r>0.) bright++; else dark++;
        if(s.pdf<=0. || hit.pdf<=0. || (s.radiance.r>0.)!=(hit.radiance.r>0.)) mismatch++;
    }
    result[id.x]=float4(bright,dark,mismatch,proposal.rectangle.solid_angle);
}"#;
    let rows = numerical_emitter(source, 2, Some(&words), true)?;
    for row in &rows { assert_eq!(&row[..3], &[4.,4.,0.], "{row:?}"); }
    assert!(rows[1][3] > 0.);
    Ok(())
}
