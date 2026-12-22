//! Full-resolution reflections through the installed TLAS.
use crate::*;
#[cfg(test)]
use crate::constants::{VISIBILITY_KEY_WORDS,VISIBILITY_SLOTS,VISIBILITY_REFLECTION_WORDS};
pub(crate) const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// One binding per packed word: every field retains the original slot index.
pub(crate) fn record_fields_entry(binding:u32, read_only:bool)->wgpu::BindGroupLayoutEntry {
    let mut entry=pipelines::buffer_entry(binding,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only});
    entry.count=std::num::NonZeroU32::new(constants::VISIBILITY_REFLECTION_WORDS);
    entry
}
/// One binding per record field. Fields are packed `per_buffer` at a time, so the
/// complete array may exceed the device's single-allocation limit.
pub(crate) fn record_fields(buffers:&[wgpu::Buffer], bytes:u64, per_buffer:u32)->Vec<wgpu::BufferBinding<'_>> {
    (0..constants::VISIBILITY_REFLECTION_WORDS).map(|field|{
        let chunk=(field/per_buffer) as usize;
        let offset=u64::from(field%per_buffer)*bytes;
        wgpu::BufferBinding {buffer:&buffers[chunk],offset,size:std::num::NonZeroU64::new(bytes)}
    }).collect()
}

// A cold pass measures single samples. Size the next batch for a full
// dispatch at the measured rate. The pacer can still cut pixels and bounds
// the combined cost when several dispatches share one submission.
fn reflection_batch(ms_per_group_sample: f64, dispatch_groups: u32) -> u32 {
    let sample_ms = ms_per_group_sample * f64::from(dispatch_groups);
    if sample_ms <= 0. { return 1; }
    ((crate::raster_budget::PACED_CHUNK_TARGET_MS / sample_ms) as u32)
        .clamp(1, constants::REFLECTION_BATCH_SAMPLES)
}

#[test]
fn reflection_batches_follow_measured_dispatch_cost() {
    assert_eq!(reflection_batch(0., 1024), 1);
    let rate = crate::raster_budget::PACED_CHUNK_TARGET_MS / 1024.;
    assert_eq!(reflection_batch(rate, 2048), 1);
    assert_eq!(reflection_batch(rate, 128), 8);
    assert_eq!(reflection_batch(rate, 1), constants::REFLECTION_BATCH_SAMPLES);
}

pub(crate) struct Resources {
    pub(crate) output: wgpu::TextureView,
}
impl Resources {
    pub(crate) fn new(
        d: &wgpu::Device,
        s: &InstalledScene,
        w: u32,
        h: u32,
        decoupled: Option<&crate::passes::decoupled::View>,
        ambient: &wgpu::TextureView,
        color: &wgpu::TextureView,
        uniform: &wgpu::Buffer,
        lights: &wgpu::Buffer,
        light_tree: &wgpu::Buffer,
        objects: &wgpu::Buffer,
        cluster_config: &wgpu::Buffer,
        cluster_lights: &wgpu::Buffer,
        rays: Option<&crate::rt::FrameRays>,
        material: &wgpu::BindGroup,
        shader_errors: &wgpu::Buffer,
        enabled: bool,
        retain_budget: bool,
        recorder: &mut crate::graph::Recorder,
    ) -> Result<Self> {
        let enabled = enabled && s.plan.effects.reflections;
        let (rw,rh)=if enabled {(w,h)} else {(1,1)};
        let output=s.transients.texture(d,&wgpu::TextureDescriptor {
            label:Some("full-resolution reflection estimates"),size:wgpu::Extent3d {width:rw,height:rh,depth_or_array_layers:constants::REFLECTION_CLASSES},
            mip_level_count:1,sample_count:1,dimension:wgpu::TextureDimension::D2,format:OUTPUT_FORMAT,
            usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::STORAGE_BINDING,view_formats:&[],
        }).create_view(&wgpu::TextureViewDescriptor {dimension:Some(wgpu::TextureViewDimension::D2Array),..Default::default()});
        if !enabled {
            return Ok(Self { output });
        }
        let v=decoupled.context("reflections need decoupled receiver guides")?;
        let (slots,reflection_records,reflection_guides)=(&v.slots,&v.reflection_records,&v.reflection_guides);
        let record_fields=record_fields(reflection_records,v.reflection_field_bytes,v.reflection_fields_per_buffer);
        let wavefront_max_hits = s.reflections_wavefront.as_ref().map(|_| crate::rt::secondary_wavefront_max_hits(d));
        let classes = constants::REFLECTION_CLASSES;
        let samples=v.samples();
        let packet_pixels=v.packet_storage_pixels;
        let packet_count=if v.packets {v.bands} else {1};
        let threads = crate::native::REFLECTIONS_HITS_COMPUTE.threads.0;
        let stride = d.limits().min_uniform_buffer_offset_alignment.max(32);
        let budget = if retain_budget { s.reflection_budget.clone() } else { Default::default() };
        let paced_samples = v.is_metal && !v.spatial_lighting;
        // ReflectionSlots reads one coverage word per aligned batch.
        const _: () = assert!(constants::REFLECTION_BATCH_SAMPLES == u32::BITS);
        let batch = constants::REFLECTION_BATCH_SAMPLES;
        let chunks = if paced_samples { samples } else { samples.div_ceil(batch) };
        let granule = crate::raster_budget::MIN_GROUPS / classes * threads;
        // Retained views reuse these uniforms. Store power-of-two partitions
        // (a geometric series) and select one at encode time from live feedback.
        let levels = if paced_samples { samples.min(batch).next_power_of_two().ilog2() } else { 0 };
        let mut ranges = Vec::<u32>::new();
        let mut packets = Vec::new();
        let emitters = s.rays.as_ref().map_or(0, |r| r.emitters);
        for packet in 0..packet_count {
            let work = if v.packets { v.work_rows(packet) } else { 0..h };
            let core = if v.packets { v.core_rows(packet) } else { 0..h };
            let mut partitions = Vec::new();
            for level in 0..=levels {
                let batch = if paced_samples { 1 << level } else { batch };
                let phases = if v.spatial_lighting { 2 } else { samples.div_ceil(batch) };
                let mut dispatch_ranges = Vec::new();
                for phase in 0..phases {
                    // Trace donors in the halo before resolving only the owned rows.
                    let rows = if v.spatial_lighting && phase == 1 { &core } else { &work };
                    let pixels = rows.start * w..rows.end * w;
                    let sample_start = phase * batch;
                    let sample_end = ((phase + 1) * batch).min(samples);
                    dispatch_ranges.push((u32::try_from(ranges.len() * 4)?, pixels.clone(), phase, sample_start, sample_end));
                    for pixel in pixels.step_by(granule as usize) {
                        let at = ranges.len();
                        ranges.resize(at + stride as usize/4, 0);
                        ranges[at..at+8].copy_from_slice(&[
                            sample_start, sample_end, emitters,
                            pixel | if v.direct_keys { 0 } else { constants::REFLECTION_MERGED_SLOTS },
                            packet_pixels, rows.end*w, work.start*w, if v.spatial_lighting { phase+1 } else { 0 },
                        ]);
                    }
                }
                partitions.push(dispatch_ranges);
            }
            packets.push(partitions);
        }
        let bytes = u64::try_from(ranges.len())? * 4;
        ensure!(bytes <= d.limits().max_buffer_size && bytes <= u64::from(u32::MAX),
            "reflection dispatch parameters exceed the device buffer limit");
        let ranges = crate::init(d, "reflection sample ranges", bytemuck::cast_slice(&ranges), wgpu::BufferUsages::UNIFORM);
        let range = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &ranges, offset: 0, size: std::num::NonZeroU64::new(32),
        });
        // Only intermediate sample batches need to survive until the next dispatch.
        let accumulation_bytes=if v.spatial_lighting {v.reflection_field_bytes*4} else if chunks>1 {
            u64::from(w)*u64::from(h)*u64::from(constants::REFLECTION_CLASSES)*16
        } else {16};
        gpu_memory::storage_binding(&d.limits(), "reflection accumulation", accumulation_bytes,
            "reduce resolution or request fewer samples")?;
        let accumulation=s.transients.buffer(d,"reflection accumulation",accumulation_bytes,wgpu::BufferUsages::STORAGE);

        let (receivers,normals)=(&v.receivers,&v.normals);
        let frame_rays = rays.context("ray reflections need the scene TLAS")?;
        let tlas = &frame_rays.tlas;
        let installed_rays = s
            .rays
            .as_ref()
            .context("ray reflections need the scene TLAS")?;
        let alpha = &installed_rays.alpha;
        let weights = frame_rays.emitter_weights_binding(installed_rays)?;
        let pipeline = s.reflections_wavefront.as_ref().map(|wf| wf.trace.current(false))
            .or_else(|| s.reflections.as_ref().map(|pipeline|pipeline.current(false)))
            .context("incomplete installed ray reflection plan")?;
        let geometry=frame_rays.hit_bindings();
        let field_entries=vec![entry(0,wgpu::BindingResource::BufferArray(&geometry)),entry(1,wgpu::BindingResource::BufferArray(&record_fields))];
        let field_bind=d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("reflection fields, geometry and medium"),layout:&pipeline.get_bind_group_layout(3),entries:&field_entries});
        // rt::reflections_hits_entries: the scene globals, then the trace's images and rays.
        let entries = vec![
            entry(10, light_tree.as_entire_binding()),
            entry(0, uniform.as_entire_binding()),
            entry(1, objects.as_entire_binding()),
            entry(2, lights.as_entire_binding()),
            entry(3, wgpu::BindingResource::TextureView(&s.environment.specular)),
            entry(4, wgpu::BindingResource::Sampler(&s.environment.sampler)),
            entry(5, wgpu::BindingResource::TextureView(&s.environment.diffuse)),
            entry(6, wgpu::BindingResource::TextureView(&s.environment.brdf)),
            entry(7, cluster_config.as_entire_binding()),
            entry(8, cluster_lights.as_entire_binding()),
            entry(9, wgpu::BindingResource::TextureView(&s.scattering_fits)),
            entry(11, wgpu::BindingResource::TextureView(color)),
            entry(12, wgpu::BindingResource::TextureView(receivers)),
            entry(13, wgpu::BindingResource::TextureView(normals)),
            entry(14, wgpu::BindingResource::TextureView(ambient)),
            entry(15, wgpu::BindingResource::TextureView(&output)),
            entry(16, tlas.as_binding()),
            entry(17, alpha.as_entire_binding()),
            entry(18, s.sampling.buffer.as_entire_binding()),
            entry(19, slots.as_entire_binding()),
            entry(20,reflection_guides.as_entire_binding()),
            entry(21,range),entry(22,accumulation.as_entire_binding()),
            entry(23,weights.as_entire_binding()),
        ];
        let trace = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ray reflection resources"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        // Allocate pixel slots for the widest dispatch. Hit storage is shared
        // across samples, so only the actual batch narrows a wavefront tile.
        let cap = if v.is_metal { constants::REFLECTION_DISPATCH_PIXELS } else { 65_536 };
        let pixels_for_batch = move |count: u32| {
            wavefront_max_hits.map_or(constants::REFLECTION_DISPATCH_PIXELS, |hits| {
                let pixels = (hits / (classes * count)).clamp(granule, cap);
                pixels / granule * granule
            })
        };
        let fixed_samples = if paced_samples { 1 } else { samples.min(batch).max(1) };
        let max_pixels = pixels_for_batch(fixed_samples);
        let refl_wavefront = if let Some(refl_wf) = &s.reflections_wavefront {
            let max_hits = wavefront_max_hits.unwrap();
            let pixel_slots = max_pixels * classes;
            let has_continue = refl_wf.continue_trace.is_some();
            let bufs = crate::rt::secondary_wavefront_buffers(
                d,
                s,
                frame_rays,
                uniform,
                objects,
                lights,
                cluster_config,
                cluster_lights,
                light_tree,
                max_hits,
                pixel_slots,
                7,
                pixel_slots,
                has_continue,
            )?;
            let prepare_continue = has_continue
                .then(|| s.pipelines.hit_eval_prepare_continue_pipeline.get().context("secondary hit wavefront continue reset pipeline").cloned())
                .transpose()?;
            let resolve_params = crate::init(
                d,
                "secondary hit wavefront reflections resolve params",
                bytemuck::cast_slice(&[samples.max(1), 0u32, 0u32, 0u32]),
                wgpu::BufferUsages::UNIFORM,
            );
            let resolve_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("secondary hit wavefront reflections resolve"),
                layout: &crate::rt::hit_eval_refl_resolve_layout(d),
                entries: &[
                    entry(0, wgpu::BindingResource::TextureView(&output)),
                    entry(1, wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ranges,
                        offset: 0,
                        size: std::num::NonZeroU64::new(32),
                    })),
                    entry(2, accumulation.as_entire_binding()),
                    entry(3, wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &bufs.config,
                        offset: 0,
                        size: std::num::NonZeroU64::new(16),
                    })),
                    entry(4, bufs.bins.as_entire_binding()),
                    entry(5, bufs.pending.as_entire_binding()),
                    entry(6, resolve_params.as_entire_binding()),
                    entry(7, shader_errors.as_entire_binding()),
                ],
            });
            Some((
                std::sync::Arc::new(crate::graph::SecondaryWavefront {
                    reset: s.pipelines.hit_eval_reset_pipeline.get().context("secondary hit wavefront reset pipeline")?.clone(),
                    prefix: s.pipelines.hit_eval_prefix_pipeline.get().context("secondary hit wavefront prefix pipeline")?.clone(),
                    scatter: s.pipelines.hit_eval_scatter_pipeline.get().context("secondary hit wavefront scatter pipeline")?.clone(),
                    prepare_continue,
                    eval_globals: bufs.eval_globals,
                    eval_hits: bufs.eval_hits,
                    eval_units: s.hit_eval_units.clone(),
                    shade: refl_wf.shade.clone(),
                    continue_trace: refl_wf.continue_trace.clone(),
                    resolve: s.pipelines.hit_eval_refl_resolve_pipeline.get().context("secondary hit wavefront reflections resolve pipeline")?.clone(),
                    prefix_bind: bufs.prefix_bind,
                    wf_bind: bufs.wf_bind,
                    args: bufs.args,
                    config_stride: bufs.config_stride,
                    max_continue_rounds: if has_continue { vork_slang::registry::REFLECTION_WAVEFRONT_CONTINUE_ROUNDS } else { 0 },
                }),
                refl_wf.trace.clone(),
                resolve_bind,
            ))
        } else {
            None
        };
        let probes = s.probes.as_ref().map(|p| p.read_bind(d));
        let spatial = v.spatial_lighting;
        let weight = move |start: u32, end: u32| if paced_samples { end - start } else { 1 };
        let max_weight = weight(0, samples.min(batch));
        let cold_ms = crate::raster_budget::reflection_cold_ms(fixed_samples);
        let works = packets.into_iter().map(|partitions| {
            let ranges = &partitions[0];
            let dispatch_groups = max_pixels / threads * classes;
            let trace = trace.clone();
            let pipeline = pipeline.clone();
            let variant = refl_wavefront.as_ref().map(|(_, trace, _)| trace.clone()).unwrap_or_else(|| s.reflections.as_ref().unwrap().clone());
            let wavefront = refl_wavefront.as_ref().map(|(wf, _, _)| wf.clone());
            let resolve_bind = refl_wavefront.as_ref().map(|(_, _, bind)| bind.clone());
            let material = material.clone();
            let field_bind = field_bind.clone();
            let probes = probes.clone();
            let total_groups: u32 = ranges
                .iter()
                .map(|(_, range, _, start, end)| (range.end - range.start).div_ceil(threads).saturating_mul(classes * weight(*start, *end)))
                .fold(0u32, u32::saturating_add);
            crate::raster_budget::Work::adaptive(
                pixels_for_batch(fixed_samples * max_weight) / threads * classes * max_weight,
                total_groups,
                budget.clone(),
                cold_ms,
                !v.packets,
                move |mut range_index, mut pixel_offset, chunk_groups, rate| {
                    let level = reflection_batch(rate.unwrap_or(0.), dispatch_groups).ilog2().min(levels);
                    let ranges = &partitions[level as usize];
                    while let Some((offset, range, phase, sample_start, sample_end)) = ranges.get(range_index) {
                        let span = range.end.saturating_sub(range.start);
                        if pixel_offset >= span {
                            range_index += 1;
                            pixel_offset = 0;
                            continue;
                        }
                        let weight = weight(*sample_start, *sample_end);
                        let max_pixels = pixels_for_batch(fixed_samples * weight);
                        let pixels = ((chunk_groups / weight / classes).max(1) * threads).clamp(granule, max_pixels);
                        // Keep every dispatch start aligned to `granule` so the prebuilt uniform table indexes directly.
                        let pixels = (pixels / granule).max(1) * granule;
                        let pixel = range.start + pixel_offset;
                        let end_pixel = (pixel + pixels).min(range.end);
                        let at = offset + (pixel_offset / granule) * stride;
                        let groups = (end_pixel - pixel).div_ceil(threads);
                        let phase_boundary = range_index > 0 && pixel_offset == 0;
                        let (next_range, next_offset) = if end_pixel < range.end {
                            (range_index, end_pixel - range.start)
                        } else {
                            (range_index + 1, 0)
                        };
                        let dispatch = crate::graph::Dispatch::new(&pipeline, trace.clone(), [groups, 1, classes])
                            .with_offset(at).with_pipeline(variant.clone())
                            .with_material(&material).with_hits(field_bind.clone()).with_read_table(probes.clone())
                            .with_label(format!(
                                "reflections phase={phase} samples={sample_start}..{sample_end} pixels={pixel}..{end_pixel} ({}px) groups={groups}x{classes} spatial={spatial}",
                                end_pixel - pixel
                            ));
                        let dispatch = if let (Some(wf), Some(res_bind)) = (&wavefront, &resolve_bind) {
                            dispatch.with_wavefront(wf.clone()).with_resolve_bind(res_bind.clone(), at)
                        } else {
                            dispatch
                        };
                        return Some(crate::raster_budget::AdaptiveChunk {
                            weight,
                            dispatch,
                            next_range,
                            next_offset,
                            phase_boundary,
                            repeats_pixels: !spatial,
                        });
                    }
                    None
                },
            )
        }).collect::<Vec<_>>();
        if v.packets {
            ensure!(v.packet_reflections.set(works).is_ok(), "camera packet reflections installed twice");
        } else {
            recorder.compute_raster(crate::graph::Pass::Reflections, "hardware reflections", "reflections", works.into_iter().next().unwrap());
        }
        Ok(Self { output })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compute_vec4(r: &Renderer, pipeline: &wgpu::ComputePipeline, bind: &wgpu::BindGroup,
        output: &wgpu::Buffer, groups: u32) -> Result<Vec<[f32;4]>> {
        compute_vec4_count(r,pipeline,bind,output,groups,groups)
    }

    fn compute_vec4_count(r: &Renderer, pipeline: &wgpu::ComputePipeline, bind: &wgpu::BindGroup,
        output: &wgpu::Buffer, groups: u32, values: u32) -> Result<Vec<[f32;4]>> {
        let size=u64::from(values)*std::mem::size_of::<[f32;4]>() as u64;
        let readback=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:None,size,
            usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
        let mut encoder=r.device.create_command_encoder(&Default::default());
        {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(pipeline);pass.set_bind_group(0,bind,&[]);pass.dispatch_workgroups(groups,1,1);}
        encoder.copy_buffer_to_buffer(output,0,&readback,0,size);
        let submission=r.queue.submit([encoder.finish()]);
        let(tx,rx)=std::sync::mpsc::channel();readback.map_async(wgpu::MapMode::Read,..,move|v|{let _=tx.send(v);});
        r.device.poll(wgpu::PollType::Wait{submission_index:Some(submission),timeout:None})?;rx.recv()??;
        let values=bytemuck::cast_slice(&readback.get_mapped_range(..)).to_vec();
        readback.unmap();r.errors.check()?;Ok(values)
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn reflection_reconstruction_preserves_hdr_and_boundary_energy() -> Result<()> {
        let r = crate::test_renderer()?;
        let source = r#"
import reflection_reconstruction;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result : register(u0);
[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 gid : SV_DispatchThreadID) {
    let weak = reflection_reconstruction_response(float3(.04));
    let bright = float3(4000., 4001., 4002.) / weak;
    let edge_mass = weak * 2.;
    let inside_mass = float3(.045) * 8.;
    let dim = float3(100.);
    // The edge has one donor, while the interior also has a second donor
    // with the same radiance as itself. Neither end renormalizes its taps.
    let edge = bright * edge_mass + reflection_exchange(bright, dim, edge_mass, inside_mass, 1, 1.);
    let inside = dim * inside_mass + reflection_exchange(dim, bright, inside_mass, edge_mass, 1, 1.)
        + reflection_exchange(dim, dim, inside_mass, inside_mass, 1, 1.);
    let constant = reflection_exchange(bright, bright, edge_mass, inside_mass, 1, 1.);
    result[0] = float4(bright, 0.);
    result[1] = float4((edge+inside) - (bright*edge_mass+dim*inside_mass), 0.);
    result[2] = float4(constant, 0.);
    result[3] = float4(edge/2., inside.r/8.);
}
"#;
        let entries = [pipelines::buffer_entry(
            0,
            wgpu::ShaderStages::COMPUTE,
            wgpu::BufferBindingType::Storage { read_only: false },
        )];
        let pipeline = crate::medium::test_pipeline(
            &r, source, &crate::medium::Native::default(), &entries, (1, 1, 1),
        )?;
        let output = crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some("reflection HDR and boundary energy"),
            size: 64,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[entry(0, output.as_entire_binding())],
        });
        let values = compute_vec4_count(&r, &pipeline, &bind, &output, 1, 4)?;
        assert!(values[0][..3].iter().all(|v| v.is_finite() && *v > 65_504.));
        assert!(values[1].iter().all(|v| v.abs() < 0.002), "{values:?}");
        assert_eq!(values[2], [0.; 4]);
        assert!((values[3][0] - 3800.2).abs() < 0.002, "{values:?}");
        assert!((values[3][3] - 54.45).abs() < 0.002, "{values:?}");
        Ok(())
    }

    fn evaluation_storage_test_source() -> String {
        // Exercise the production codec with diffusion/AOV offsets and two adjacent
        // records. Values differ below FP16 precision, so early quantization fails.
        let generated=crate::camera_native::evaluation_source("// EVALUATION_STORAGE");
        let codec=generated[generated.find("float4 evaluation_load").unwrap()..]
            .replace("evaluation_pages.buffers[page][at]","fixture_storage[at]")
            .replace("evaluation_pages[NonUniformResourceIndex(page)][at]","fixture_storage[at]");
        format!(r#"
import vork_constants;
#define VORK_CAMERA_DIFFUSION 1u
#define VORK_CAMERA_AOVS 2u
#define VORK_AOV_CHANNELS 1u
#define VORK_CAMERA_TRANSPARENT 1u
interface IVariant {{static const bool has_reflections;static const bool has_indirect_controls;static const bool has_camera_receivers;static const bool subsurface;}};
struct Variant:IVariant {{static const bool has_reflections=true;static const bool has_indirect_controls=true;static const bool has_camera_receivers=false;static const bool subsurface=true;}};
struct Bsdf {{float4 data[REG_REFLECTION_BSDF_VECTORS];}};
struct Baseline {{float3 diffuse;}};
struct Response {{float3 color;float roughness;Baseline baseline;float3 reflected;float3 diffuse;float3 normal;Bsdf reflection;}};
struct Diffusion {{float3 light;float3 ambient;float3 radius;float3 albedo;float3 light_albedo;float3 ambient_albedo;}};
struct EvaluatedSlot {{Response response;float ray_distance;float3 world;float3 geometric;float2 barycentrics;float4 alpha;Diffusion diffusion;float4 aovs[VORK_CAMERA_AOVS];}};
struct Config {{uint capacity;uint words;uint diffusion;}};
static const Config camera_config={{2u,8u+6u+2u+REG_REFLECTION_EVALUATION_VECTORS,1u}};
[[vk::binding(0,0)]] RWStructuredBuffer<float4> fixture_storage;
[[vk::binding(1,0)]] RWStructuredBuffer<float4> result;
{codec}
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {{
    var e=(EvaluatedSlot)0;
    for(uint i=0u;i<REG_REFLECTION_BSDF_VECTORS;i++) {{e.response.reflection.data[i]=asfloat(uint4(0x3f000001u+id.x*1000u+i*7u)+uint4(0u,1u,2u,3u));}}
    e.response.reflection.data[9].w=0.;e.response.reflection.data[10].w=0.;
    e.response.reflected=float3(2.,3.,4.);e.response.normal=float3(5.,6.,7.);
    e.world=float3(8.,9.,10.);e.geometric=float3(11.,12.,13.);e.barycentrics=float2(.25,.75);
    e.alpha=float4(.1,.2,.3,.4);e.diffusion.ambient_albedo=float3(.5,.6,.7);
    e.aovs[0]=float4(1.,2.,3.,4.);e.aovs[1]=float4(5.,6.,7.,8.);
    evaluation_write<Variant>(id.x,e);let actual=evaluation_read<Variant>(id.x);
    var errors=0u;
    for(uint i=0u;i<REG_REFLECTION_BSDF_VECTORS;i++) {{errors+=uint(any(asuint(actual.response.reflection.data[i])!=asuint(e.response.reflection.data[i])));}}
    errors+=uint(any(actual.response.reflected!=e.response.reflected))+uint(any(actual.response.normal!=e.response.normal));
    errors+=uint(any(actual.world!=e.world))+uint(any(actual.geometric!=e.geometric))+uint(any(actual.barycentrics!=e.barycentrics));
    errors+=uint(any(actual.alpha!=e.alpha))+uint(any(actual.diffusion.ambient_albedo!=e.diffusion.ambient_albedo));
    for(uint i=0u;i<VORK_CAMERA_AOVS;i++) {{errors+=uint(any(actual.aovs[i]!=e.aovs[i]));}}
    result[id.x]=float4(float(errors),0.,0.,0.);
}}
"#)
    }

    #[test]
    fn evaluation_storage_codec_compiles_standalone_with_and_without_outlining() -> Result<()> {
        let source = evaluation_storage_test_source();
        let vork_constants = crate::native::SOURCES
            .iter()
            .find(|&&(name, _)| name == "vork_constants")
            .expect("vork_constants runtime module")
            .1;
        let modules = [
            ("vork_constants", vork_constants),
            ("evaluation_storage_test", source.as_str()),
        ];
        let compiler = vork_slang::Compiler::discover();
        let (_, target, flags) = crate::forward_variant::SPIRV_TARGET;
        for extra in [&[][..], &["-DVORK_CAMERA_SLANG_OUTLINE"][..]] {
            let args: Vec<_> = ["-target", target]
                .into_iter()
                .chain(flags.iter().copied())
                .chain(extra.iter().copied())
                .collect();
            let spirv = compiler.compile_modules(
                &modules,
                "evaluation_storage_test",
                &[("numerical_test", "compute")],
                &args,
            )?;
            assert!(!spirv.is_empty());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn evaluation_storage_preserves_full_precision_coat_and_adjacent_fields() -> Result<()> {
        let r = crate::test_renderer()?;
        let source = evaluation_storage_test_source();
        let entries=[0,1].map(|binding|pipelines::buffer_entry(binding,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage{read_only:false}));
        let pipeline=crate::medium::test_pipeline(&r,&source,&crate::medium::Native::default(),&entries,(1,1,1))?;
        let words=8+6+2+vork_slang::registry::REFLECTION_EVALUATION_VECTORS;
        let storage=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:None,size:u64::from(words)*16*2,
            usage:wgpu::BufferUsages::STORAGE,mapped_at_creation:false});
        let output=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:None,size:32,
            usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
        let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[
            entry(0,storage.as_entire_binding()),entry(1,output.as_entire_binding())]});
        assert_eq!(compute_vec4(&r,&pipeline,&bind,&output,2)?,vec![[0.;4];2]);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn reflection_mixture_keeps_energy_with_one_query_per_sample() -> Result<()> {
        let r = crate::test_renderer()?;
        let source=r#"
import vork_prelude;
import reflection_receiver;
import reflection_bsdf;
import closure;
import vork_constants;
import emitter_mesh_proposal;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> calls;
struct MockTrace : IReflectionTrace {
    static bool sample_emitter(inout ReflectionSite site,uint2 cell,uint index,float3 incident,out EmitterTriangle selected,out float3 ray,out float pdf) {
        selected={};ray=float3(0.,0.,1.);pdf=1.;return true;
    }
    static float3 direction(ReflectionSite site,uint2 cell,uint index,float3 incident,float3 ray,float pdf,bool connection,EmitterTriangle selected) {
        calls[0]++;
        return connection ? float3(.3) : site.receiver.reflected;
    }
};
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 gid:SV_DispatchThreadID) {
    Closure c={};c.base_color=float3(1.);c.base_weight=1.;c.base_metalness=1.;c.specular_weight=1.;c.specular_color=float3(1.);c.specular_ior=1.5;
    c.geometry_normal=float3(0.,0.,1.);c.geometry_tangent=float3(1.,0.,0.);c.specular_roughness=.5;
    ReflectionSite site={};site.bsdf=reflection_bsdf(c,c,float3(1.),1.,1.,float3(0.));site.geometric=c.geometry_normal;
    const uint count=32768u;var reference=float3(0.);var actual=float3(0.);
    for(uint i=0u;i<count;i++) {
        let u=float2((float(i)+.5)/float(count),float(reversebits(i))*REG_RADICAL_INVERSE_SCALE);
        reference+=reflection_sample<MockTrace>(site,uint2(0u),i,float3(0.,0.,-1.),u,0.);
    }
    calls[0]=0u;
    for(uint i=0u;i<count;i++) {
        let u=float2((float(i)+.5)/float(count),float(reversebits(i))*REG_RADICAL_INVERSE_SCALE);
        actual+=reflection_sample<MockTrace>(site,uint2(0u),i,float3(0.,0.,-1.),u,.5);
    }
    result[0]=float4(actual.r/float(count),reference.r/float(count)+.3,float(calls[0]),float(count));
}
"#;
        let entries=[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false}),
            pipelines::buffer_entry(1,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false})];
        let pipeline=crate::medium::test_pipeline(&r,source,&crate::medium::Native::default(),&entries,(1,1,1))?;
        let calls=crate::init(&r.device,"reflection query count",bytemuck::cast_slice(&[0u32]),wgpu::BufferUsages::STORAGE);
        let output=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:None,size:16,mapped_at_creation:false,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC});
        let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[
            entry(0,output.as_entire_binding()),entry(1,calls.as_entire_binding())]});
        let value=compute_vec4(&r,&pipeline,&bind,&output,1)?[0];
        assert!(value[0]>0.5 && (value[0]-value[1]).abs()<0.01,"mixture changed reflected/source energy: {value:?}");
        assert!(value[2]<=value[3],"one camera sample spent multiple reflection queries: {value:?}");
        r.errors.check()?;Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn decoupled_reflections_keep_lobes_with_covered_samples() -> Result<()> {
        let r = crate::test_renderer()?;
        let d=&r.device;
        let source=r#"
import vork_prelude;
import vork_sampling;
import reflection_receiver;
import vork_visibility;
import vork_constants;
[[vk::binding(0,0)]] StructuredBuffer<uint> slots : register(t0);
[[vk::binding(1,0)]] RWStructuredBuffer<float4> result : register(u1);
[[vk::binding(2,0)]] StructuredBuffer<uint> guides : register(t2);
#ifdef VORK_METAL
struct TestReflectionFields {StructuredBuffer<uint> buffers[REG_VISIBILITY_REFLECTION_WORDS];};
[[vk::binding(3,0)]] ParameterBlock<TestReflectionFields> record_fields : register(b3);
#define records record_fields.buffers
#else
[[vk::binding(3,0)]] StructuredBuffer<uint> record_fields[REG_VISIBILITY_REFLECTION_WORDS] : register(t3);
#define records record_fields
#endif
[[vk::binding(4,0)]] StructuredBuffer<uint> film : register(t4);
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    Frame f={};f.flags.x=1.;f.sampling.w=7u;f.post.z=1.;f.projection.xy=1.;
    f.vp=float4x4(1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.);f.inverse_vp=f.vp;f.view=f.vp;
    if (id.x>=23u) {
        let start=id.x-23u;
        var phase=ReflectionSlots(slots,uint2(2u),int2(0),f,0u,start,start+1u);
        ReflectionSite site;uint index;
        var counts=float4(0.);
        while (phase.next(slots,records,film,f,site,index)) {
            counts+=float4(1.,float(index),float(phase.consume_baseline()),0.);
        }
        result[id.x]=counts;return;
    }
    if (id.x>=17u) {
        f.sampling.w=1u;
        var direct=ReflectionSlots(slots,uint2(2u),int2(1),f,0u,0u,1u,false);
        ReflectionSite site;uint index;
        let found=direct.next(slots,records,film,f,site,index);
        result[id.x]=id.x==17u ? float4(site.receiver.roughness,site.receiver.reflected.r,site.position.z,float(found))
            : id.x==22u ? float4(site.bsdf.data[0].w,site.bsdf.data[7].w,site.bsdf.data[8].w,float(direct.consume_baseline()))
            : site.bsdf.data[id.x==18u ? REG_REFLECTION_BSDF_VECTORS-1u : (id.x>=20u ? id.x-11u : 0u)];return;
    }
    if (id.x==16u) {let selected=reflection_receiver(guides,uint2(2u),uint2(0u),0u);result[id.x]=float4(float2(selected.pixel),selected.source_tag,float(selected.eligible));return;}
    if (id.x>=14u) {
        let c=id.x-14u;var samples=ReflectionSlots(slots,uint2(2u),int2(0),f,c);
        ReflectionSite site;uint index;var correction=0.;
        while(samples.next(slots,records,film,f,site,index)) {correction+=select(site.world_specular,-1.,0.);}
        let coverage=asfloat(guides[reflection_guide_at(0u,c)]);
        result[id.x]=float4(correction/(float(f.sampling.w)*coverage),0.,0.,0.);return;
    }
    if (id.x==13u) {result[id.x]=float4(0.,0.,0.,asfloat(guides[reflection_guide_at(0u,1u)]));return;}
    if (id.x>=10u) {
        let payload=float2(select(id.x==11u,0.,31.),select(id.x==12u,16.,15.)*32.);
        result[id.x]=float4(float(surface_reflection_traceable(payload)),0.,0.,0.);return;
    }
    if (id.x==9u) {
        let selected=reflection_receiver(guides,uint2(2u),uint2(0u),1u);
        result[id.x]=float4(float2(selected.pixel),selected.source_tag,float(selected.eligible));return;
    }
    if (id.x>=7u) {
        f.flags.x=0.;f.vp=float4x4(1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,-1.,-1.,0.,0.,-.1,0.);
        let pixel=select(id.x==7u,float2(.75,.25),float2(.25,.75));
        let camera=ReflectionCamera(f);let point=camera.point(pixel,uint2(1u),float3(1499.,0.,-750.5),1500.);
        result[id.x]=float4(0.,0.,-point.z,1.);return;
    }
    var iterator=ReflectionSlots(slots,uint2(2u),int2(0),f,select(id.x==5u,1u,0u));
    ReflectionSite receiver;uint index;ReflectionSite site={};
    while (iterator.next(slots,records,film,f,receiver,index)) {if (index==id.x) {site=receiver;}}
    result[id.x]=float4(site.receiver.roughness,site.receiver.reflected.r,site.position.z,float(any(site.receiver.reflected>float3(0.))));
}
"#;
        let entries=[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage{read_only:true}),
            pipelines::buffer_entry(1,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage{read_only:false}),
            pipelines::buffer_entry(2,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage{read_only:true}),
            record_fields_entry(3,true),
            pipelines::buffer_entry(4,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage{read_only:true})];
        let (pipeline,errors)=crate::medium::test_loop_pipeline(&r,source,&crate::medium::Native::default(),&entries,(1,1,1))?;
        let stride=(VISIBILITY_KEY_WORDS+1) as usize;
        let pixels=4usize;
        let keys=VISIBILITY_KEY_WORDS as usize;
        let mut words=vec![0u32;1+pixels*((VISIBILITY_SLOTS as usize+1)*stride+2)];
        let mut records=vec![0u32;pixels*(VISIBILITY_SLOTS as usize+1)*VISIBILITY_REFLECTION_WORDS as usize];
        let half2=|a,b|u32::from(half::f16::from_f32(a).to_bits())|(u32::from(half::f16::from_f32(b).to_bits())<<16);
        // Rough and smooth lobes, a neighboring pixel filling only this
        // pixel's uncovered sample, and one World-excluded overflow entry.
        let capacity_word=pixels*(VISIBILITY_SLOTS as usize*stride+1);
        words[capacity_word]=pixels as u32;
        let pool=capacity_word+1;
        words[pixels*VISIBILITY_SLOTS as usize*stride]=1;
        for (record,at,mask,z,roughness) in [(0,0,7,0.5f32,992f32),(1,stride,8,0.75f32,0f32),
            (VISIBILITY_SLOTS as usize,VISIBILITY_SLOTS as usize*stride,127,0.5f32,0f32),
            (pixels*VISIBILITY_SLOTS as usize,pool+1,32,0.875f32,0f32)] {
            words[at]=1;words[at+keys]=mask;
            let base=record*VISIBILITY_REFLECTION_WORDS as usize;
            records[base+2]=1f32.to_bits();records[base+3]=z.to_bits();records[base+5]=half2(if at==pool+1 {-33.} else {31.},roughness);
        }
        // A near-tangent geometric normal must retain its nonzero Z. Half
        // octahedral packing rounded this plane to (1,0,0) and produced NaNs.
        words[2*stride]=1;words[2*stride+keys]=64;
        let grazing=2*VISIBILITY_REFLECTION_WORDS as usize;
        records[grazing]=1f32.to_bits();records[grazing+2]=1e-5f32.to_bits();
        records[grazing+3]=(-0.5f32-crate::sampling::offset(6,7)[0]+1e-5*0.625).to_bits();records[grazing+5]=half2(31.,0.);
        let classes=constants::REFLECTION_CLASSES as usize;
        let mut guide_words=vec![0u32;pixels*classes];
        // The final pixel's direct record is index 3, not dense-slot index 12.
        // Do not add a slot key: the merged fixture must keep its original coverage.
        let compact=records[..VISIBILITY_REFLECTION_WORDS as usize].to_vec();
        records[3*VISIBILITY_REFLECTION_WORDS as usize..4*VISIBILITY_REFLECTION_WORDS as usize].copy_from_slice(&compact);
        let direct=3*VISIBILITY_REFLECTION_WORDS as usize;
        records[direct+6]=half2(6.,7.);records[direct+7]=half2(8.,0.);
        records[direct+25]=half2(10.,4.);
        records[direct+27]=half2(11.,5.);
        records[direct+28]=half2(2.,3.);
        records[direct+29]=9f32.to_bits();
        records[direct+30]=100000.25f32.to_bits();
        records[direct+31]=123456.5f32.to_bits();
        for (pixel,c,coverage) in [(0,0,5f32/7.),(0,1,1./7.),(1,0,1.),(1,1,0.)] {
            guide_words[pixel*classes+c]=coverage.to_bits();
        }
        let guides=crate::init(d,"reflection guide fixture",bytemuck::cast_slice(&guide_words),wgpu::BufferUsages::STORAGE);
        let input=crate::init(d,"reflection slot fixture",bytemuck::cast_slice(&words),wgpu::BufferUsages::STORAGE);
        let count=records.len()/VISIBILITY_REFLECTION_WORDS as usize;
        let field_bytes=(count as u64*4).div_ceil(u64::from(d.limits().min_storage_buffer_offset_alignment))*u64::from(d.limits().min_storage_buffer_offset_alignment);
        let mut fields=vec![0u32;field_bytes as usize/4*VISIBILITY_REFLECTION_WORDS as usize];
        for record in 0..count {for word in 0..VISIBILITY_REFLECTION_WORDS as usize {fields[word*field_bytes as usize/4+record]=records[record*VISIBILITY_REFLECTION_WORDS as usize+word];}}
        // Cross several allocation boundaries, including a partial last allocation.
        let per_buffer=7;
        let records:Vec<_>=fields.chunks(field_bytes as usize/4*per_buffer as usize).map(|chunk|
            crate::init(d,"reflection record fixture",bytemuck::cast_slice(chunk),wgpu::BufferUsages::STORAGE)).collect();
        let record_fields=record_fields(&records,field_bytes,per_buffer);
        let film:Vec<u32>=(0..7).flat_map(|i|crate::sampling::offset(i,7).map(f32::to_bits)).collect();
        let film=crate::init(d,"reflection film fixture",bytemuck::cast_slice(&film),wgpu::BufferUsages::STORAGE);
        let groups=28u32;
        let output=crate::gpu_memory::buffer(d,&wgpu::BufferDescriptor {label:None,size:u64::from(groups)*16,
            usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
        let bind=d.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[
            entry(0,input.as_entire_binding()),entry(1,output.as_entire_binding()),entry(2,guides.as_entire_binding()),entry(3,wgpu::BindingResource::BufferArray(&record_fields)),entry(4,film.as_entire_binding()),entry(5,errors.as_entire_binding())]});
        let values=compute_vec4(&r,&pipeline,&bind,&output,groups)?;
        for value in &values[..3] {
            // Packed response reconstruction can round one ULP below unity on NVIDIA.
            assert!((value[0]-1.).abs()<1e-6);assert!((value[1]-1.).abs()<1e-6);assert_eq!(value[3],1.);
        }
        assert_eq!(values[3][0],0.);assert!((values[3][1]-1.).abs()<1e-6);assert_eq!(values[3][2],0.75);assert_eq!(values[3][3],1.);
        assert_eq!(values[4][3],0.,"uncovered sample traced an extended receiver plane");
        assert_eq!(values[5][0],0.);assert!((values[5][1]-1.).abs()<1e-6);
        assert_eq!([values[5][2],values[5][3]],[0.875,1.],"overflow reflection record was lost");
        assert!(values[6].iter().all(|x|x.is_finite()),"grazing receiver produced nonfinite data: {:?}",values[6]);
        assert_eq!(values[6][3],1.);assert!((0.5..0.75).contains(&values[6][2]));
        assert_eq!(values[7][2],1.);assert_eq!(values[8][2],1500.,"valid far sample was clamped to its near anchor");
        assert_eq!(values[9],[0.,0.,1.,1.],"zero-coverage foreground canceled the reflective pixel");
        assert_eq!(values[10][0],1.,"nonzero packed response must be traced and counted");
        assert_eq!(values[11][0],0.,"zero packed response must not contribute reflective coverage");
        assert_eq!(values[12][0],1.,"rough response remains traceable without a roughness cutoff");
        assert_eq!(values[13][3],1./7.,"World-excluded coverage was lost");
        // Samples 0..3 share a slot. Sample 3 starts a new one and 4 is uncovered.
        assert_eq!(&values[23..28], &[
            [1.,0.,1.,0.], [1.,1.,0.,0.], [1.,2.,0.,0.], [1.,3.,1.,0.], [0.;4],
        ]);
        assert_eq!(values[14][0],-1.,"World-enabled correction was diluted by an excluded slot");
        assert_eq!(values[15][0],0.,"World-excluded black hit subtracted World radiance");
        assert!((values[17][0]-1.).abs()<1e-6 && (values[17][1]-1.).abs()<1e-6);
        assert_eq!([values[17][2],values[17][3]],[0.5,1.],"direct receivers must read the compact final pixel record");
        assert_eq!(values[18],[2.,3.,4.,5.],"final BSDF fields crossed an allocation incorrectly");
        assert_eq!(values[19],[6.,7.,8.,9.],"BSDF vector straddling allocations was corrupted");
        assert_eq!(values[20],[0.,0.,10.,0.],"optical IOR was corrupted by the shared coat word");
        assert_eq!(values[21],[0.,0.,11.,0.],"compensation was corrupted by the shared coat word");
        assert_eq!(values[22],[9.,100000.25,123456.5,1.],"FP32 environment baseline was quantized or corrupted");
        assert_eq!(values[16],[0.,0.,1.,1.],"reflection receiver borrowed a neighbouring pixel instead of retaining its own coverage");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn ggx_reflection_estimator_matches_hemisphere_integral() -> Result<()> {
        let r = crate::test_renderer()?;
        let source=r#"
import reflection_bsdf;
import reflection_receiver;
import bsdf_microfacet;
import bsdf_film;
import closure;
import openpbr_core;
import vork_constants;
import vork_sampling;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
float3 evaluate(Closure c,float3 view,float3 light) {
    let h=normalize(view+light);let vh=max(dot(view,h),0.);
    let fresnel_=reflection_fresnel(c.base_color,c.base_weight,c.base_metalness,c.specular_weight,c.specular_color,vh,c.specular_ior);
    return film_reflection(c,vh,fresnel_)*microfacet_distribution(c,h)*microfacet_visibility(c,view,light)*max(dot(c.geometry_normal,light),0.);
}
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    var c=(Closure)0;c.base_color=float3(.7,.4,.2);c.base_weight=1.;c.base_metalness=float(id.x%2u);
    c.specular_weight=1.;c.specular_color=float3(1.);c.specular_ior=1.5;
    c.geometry_normal=float3(0.,0.,1.);c.geometry_tangent=float3(1.,0.,0.);
    c.specular_roughness=id.x/2u==2u ? .5 : .2+.1*float(id.x/2u);
    c.geometry_coat_normal=c.geometry_normal;c.coat_roughness=.25;c.coat_ior=1.4;
    if(id.x==6u) {c.specular_roughness=.3;c.coat_weight=.7;c.specular_roughness_anisotropy=.5;}
    let view=normalize(float3(.95,0.,.3));let mirror=reflect(-view,c.geometry_normal);
    let state=reflection_bsdf(c,c,float3(.8),.9,.7,float3(0.));
    var estimate=float3(0.);var tail=0.;
    for(uint i=0u;i<65536u;i++) {
        float3 direction;
        direction=reflection_bsdf_sample(state,view,sample_2d(uint2(id.x,0u),i,65536u,REG_SAMPLING_STREAM_REFLECTION));
        float pdf;let response=reflection_bsdf_evaluate(state,view,direction,pdf);
        let weight=pdf>0. ? response/pdf : float3(0.);
        estimate+=weight/65536.;
        if(dot(direction,mirror)<rsqrt(1.+pow(c.specular_roughness,4.))) {tail+=1./65536.;}
    }
    var reference=float3(0.);
    for(uint z=0u;z<512u;z++) {for(uint p=0u;p<1024u;p++) {
        let cosine=(float(z)+.5)/512.;let phi=REG_TAU*(float(p)+.5)/1024.;
        let light=float3(sqrt(1.-cosine*cosine)*float2(cos(phi),sin(phi)),cosine);
        var value=evaluate(c,view,light)*.8*.9*.7;
        if(c.coat_weight>0.) {
            value*=coat_transmission(c.coat_weight,dot(c.geometry_coat_normal,light),c.coat_ior);
            var coat=(Closure)0;coat.geometry_normal=c.geometry_coat_normal;coat.specular_roughness=c.coat_roughness;
            // The coat amount scales a unit-weight interface, as it does in
            // coat_transmission: a dielectric specular weight would instead
            // modulate the coat's IOR.
            coat.specular_ior=c.coat_ior;coat.specular_color=float3(1.);coat.specular_weight=1.;
            value+=c.coat_weight*evaluate(coat,view,light)*.9*.7;
        }
        reference+=value*(REG_TAU/(512.*1024.));
    }}
    result[id.x]=float4(estimate.r,reference.r,tail,estimate.g-reference.g);
}
"#;
        let entries=[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage{read_only:false})];
        let pipeline=crate::medium::test_pipeline(&r,source,&crate::medium::Native::default(),&entries,(1,1,1))?;
        let output=crate::init(&r.device,"GGX integral results",&[0u8;7*16],wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC);
        let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,output.as_entire_binding())]});
        let values=compute_vec4(&r,&pipeline,&bind,&output,7)?;
        for (case,v) in values.iter().enumerate() {
            assert!((v[0]-v[1]).abs()<0.002+v[1]*0.02,"GGX BSDF/PDF integral case {case}: {v:?}");
            assert!(v[3].abs()<0.004,"GGX green integral case {case}: {v:?}");
            assert!(v[2]>0.1,"bounded mirror disk lost GGX tail in case {case}: {v:?}");
        }
        Ok(())
    }



    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn rectangle_proposal_matches_directional_integral_and_replay_pdf() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let source = r#"
import emitter;
import vork_prelude;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;

[shader("compute")][numthreads(1,1,1)]
void numerical_test(uint3 id : SV_DispatchThreadID) {
    let grazing = id.x < 2u;
    let swap = id.x == 1u;
    let world = float3(0.);
    LightValues light = {};
    light.position = grazing ? float4(3750.,2500.,-1.,3.) : float4(1.,.5,-2.,3.);
    light.direction = float4(0.,0.,1.,0.);
    light.radiance = float4(1.);
    light.emitter_u = swap ? float4(0.,5000.,0.,0.) : float4(grazing ? 2500. : 2.,0.,0.,0.);
    light.emitter_v = swap ? float4(2500.,0.,0.,0.) : float4(0.,grazing ? 5000. : 2.,0.,0.);
    let proposal = emitter_proposal(light,world,true);
    float4 counts = float4(0.);
    float4 measure = float4(0.);
    uint invalid = 0u;
    for (uint y = 0u; y < 64u; ++y) {
        for (uint x = 0u; x < 64u; ++x) {
            let u = (float2(x,y)+.5)/64.;
            let sample = emitter_sample_li<Key>(light,0u,world,u,0u,proposal);
            let replay = emitter_eval_proposal_li<Key>(light,world,sample.direction,proposal);
            if (grazing) {
                result[9u + id.x*4096u + y*64u + x] =
                    float4(sample.endpoint.xy, sample.pdf, replay.pdf);
            }
            if (!(sample.pdf > 0. && replay.pdf > 0.) || !isfinite(sample.pdf)
                || !isfinite(replay.pdf) || (!grazing && sample.pdf != replay.pdf)) {
                ++invalid;
                continue;
            }
            let point = sample.direction * sample.distance;
            let bin = uint(point.x > light.position.x) + 2u * uint(point.y > light.position.y);
            counts[bin] += 1./4096.;
            measure[bin] += 1./(4096.*sample.pdf);
        }
    }
    result[3u*id.x] = float4(proposal.rectangle.solid_angle,float(invalid),0.,0.);
    result[3u*id.x+1u] = counts;
    result[3u*id.x+2u] = measure;
}
"#;
        let source = crate::forward_variant::variant_module(0, false, false, false, None, source);
        let entries = [pipelines::buffer_entry(
            0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false },
        )];
        let pipeline = crate::medium::test_pipeline(
            &renderer, &source, &crate::medium::Native::default(), &entries, (1, 1, 1),
        )?;
        let output = crate::init(&renderer.device, "rectangle proposal distribution", &vec![0u8; (9 + 2 * 4096) * 16],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let bind = renderer.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[entry(0, output.as_entire_binding())],
        });
        let values = compute_vec4_count(&renderer, &pipeline, &bind, &output, 3, 9 + 2 * 4096)?;
        let (values, planar) = values.split_at(9);
        // Uniform area on z = -1 gives dOmega = dA / r³. Compute r from
        // the endpoint in f64, independent of both float distance paths.
        // For replay r = 1/|direction.z|, so relative direction error is
        // amplified threefold in the PDF. Allow four float epsilons for
        // normalization and another eight for projection, squaring and division.
        let bound = (3. * 4. + 8.) * f64::from(f32::EPSILON);
        for (i, row) in planar.iter().enumerate() {
            let [x, y, sample, replay] = row.map(f64::from);
            let expected = (x*x + y*y + 1.).powf(1.5) / (2500. * 5000.);
            for pdf in [sample, replay] {
                assert!((pdf / expected - 1.).abs() <= bound, "planar {i}: {row:?} vs {expected}");
            }
        }
        let solid_angle = |x0: f64, x1: f64, y0: f64, y1: f64, z: f64| {
            let corner = |x: f64, y: f64| (x * y).atan2(z * (x * x + y * y + z * z).sqrt());
            corner(x1, y1) - corner(x0, y1) - corner(x1, y0) + corner(x0, y0)
        };
        for (case, output) in values.chunks_exact(3).enumerate() {
            let grazing = case < 2;
            let (xs, ys, z) = if grazing {
                ([2500., 3750., 5000.], [0., 2500., 5000.], 1.)
            } else {
                ([0., 1., 2.], [-0.5, 0.5, 1.5], 2.)
            };
            let whole = solid_angle(xs[0], xs[2], ys[0], ys[2], z);
            assert_eq!(output[0][1], 0., "case {case}: invalid sample or mismatched replay");
            let omega = f64::from(output[0][0]);
            if grazing {
                assert_eq!(omega, 0., "case {case}: spherical PDF used for {whole} sr");
            } else {
                assert!((omega / whole - 1.).abs() < 0.001, "case {case}: {omega} vs {whole}");
            }
            for bin in 0..4 {
                let (x, y) = (bin % 2, bin / 2);
                let expected = solid_angle(xs[x], xs[x + 1], ys[y], ys[y + 1], z);
                let expected_count = if grazing { 0.25 } else { expected / whole };
                let count = f64::from(output[1][bin]);
                assert!((count - expected_count).abs() < 0.02, "case {case}, bin {bin}: {count} vs {expected_count}");
                let measured = f64::from(output[2][bin]);
                assert!((measured / expected - 1.).abs() < 0.05, "case {case}, bin {bin}: {measured} vs {expected}");
            }
        }
        Ok(())
    }

    /// A tiny bright source must be integrated by both proposals, without a
    /// radiance clamp or a persistent bias when its guide is much broader.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn sampled_hit_emitters_preserve_energy_and_partial_visibility() -> Result<()> {
        let r = crate::test_renderer()?;
        let source=r#"
import surface_lighting;
import subsurface_transport;
import closure;
import vork_prelude;
import reflection_bsdf;
import bsdf;
import emitter;
import variant;
import vork_sampling;
import vork_constants;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
// The path direct estimator integrates these same physical responses with
// emitter NEE. Independent area quadrature supplies its converged energy.
float response(uint test,Closure c,ReflectionBsdf state,float3 view,float3 direction) {
    if(test==5u) {return direct_brdf(c,view,direction,REG_RAY_DIFFUSE|REG_RAY_SPECULAR).r;}
    if(test==6u) {return subsurface_transmission(c,c.geometry_normal,view,direction,.2).r*max(-direction.z,0.)/REG_PI;}
    float pdf;return reflection_bsdf_evaluate(state,view,direction,pdf).r;
}
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    Closure c={};c.base_color=float3(.7);c.base_weight=1.;c.base_metalness=1.;
    c.specular_weight=1.;c.specular_color=float3(1.);c.specular_ior=1.5;
    c.geometry_normal=float3(0.,0.,1.);c.geometry_tangent=float3(1.,0.,0.);
    c.specular_roughness=id.x==0u ? .2 : .6;
    c.geometry_coat_normal=c.geometry_normal;c.coat_roughness=.2;c.coat_ior=1.4;
    if(id.x==2u) {c.coat_weight=.7;}
    if(id.x==5u || id.x==6u) {
        c.base_metalness=0.;c.specular_roughness=1.;c.subsurface_weight=1.;
        c.geometry_thin_walled=id.x==5u;c.subsurface_color=float3(.8);
        c.subsurface_radius=1.;c.subsurface_radius_scale=float3(1.);
    }
    // Each lobe sees directions below the other lobe's horizon.
    if(id.x==7u || id.x==8u) {
        c.coat_weight=.7;c.specular_roughness=.9;c.coat_roughness=.9;
        c.geometry_coat_normal=normalize(float3(.9,0.,.3));
        if(id.x==8u) {c.geometry_normal=normalize(float3(-.9,0.,.3));}
    }
    Layers l={};l.base=c;l.scale=float3(1.);l.throughput=1.;
    let state=reflection_bsdf(c,c,float3(1.),1.,1.,float3(0.));let view=float3(0.,0.,1.);
    LightValues light={};light.position=float4(0.,0.,2.,3.);
    light.direction=float4(0.,0.,-1.,0.);light.radiance=float4(1.);
    light.emitter_u=float4(2.,0.,0.,0.);light.emitter_v=float4(0.,2.,0.,0.);
    if(id.x==3u) {light.position.w=0.;light.params.y=.3;}
    if(id.x==4u) {light.position.w=1.;light.params.y=.5;}
    if(id.x==5u || id.x==6u) {light.position.z=-2.;light.direction.z=1.;}
    if(id.x==7u || id.x==8u) {light.position.xyz=float3(2.,0.,.2);light.direction.xyz=normalize(-light.position.xyz);
        light.emitter_u.xyz=float3(0.,2.,0.);light.emitter_v.xyz=cross(light.direction.xyz,float3(0.,2.,0.));}
    var reference=0.;
    for(uint y=0u;y<512u;y++) {for(uint x=0u;x<512u;x++) {
        let source=emitter_sample_li<Key>(light,0u,float3(0.),(float2(x,y)+.5)/512.);
        let f=response(id.x,c,state,view,source.direction);
        reference+=f*source.radiance.r/source.pdf/(512.*512.);
    }}
    var estimate=0.;var visible=0.;
    for(uint i=0u;i<65536u;i++) {
        let u=sample_2d(uint2(id.x,0u),i,65536u,REG_SAMPLING_STREAM_SECONDARY_EMITTER);
        let source=surface_light_sample<Key>(light,0u,float3(0.),l,c,view,false,false,REG_RAY_DIFFUSE|REG_RAY_SPECULAR,u,i);
        if(source.pdf<=0.) {continue;}
        let f=response(id.x,c,state,view,source.direction);
        let value=f*source.radiance.r/source.pdf/65536.;
        estimate+=value;
        // A straight blocker hides half of this symmetric finite emitter.
        // Visibility belongs to the sampled endpoint, never its centre.
        if(source.direction.x>0.) {visible+=value;}
    }
    result[id.x]=float4(estimate,reference,visible,0.);
}
"#;
        // direct_brdf's diffuse response reads the production dielectric-albedo
        // LUT. Native passthrough requires every reachable resource explicitly.
        let scene=vork_scene::v2::from_test_value(serde_json::json!({"version":2,"nodes":[]}))?;
        let environment=crate::environment::Environment::new(&r,
            crate::environment_node::Settings::from_scene(&scene)?,&scene,Path::new("."))?;
        let compute=wgpu::ShaderStages::COMPUTE;
        let mut entries=vec![pipelines::buffer_entry(0,compute,wgpu::BufferBindingType::Storage {read_only:false})];
        for binding in [1,2] {entries.push(pipelines::buffer_entry(binding,compute,wgpu::BufferBindingType::Storage {read_only:true}));}
        // Keep Vulkan bindings dense and Metal's three frame texture slots in
        // their production order: specular, diffuse, BRDF; sampler is slot zero.
        for binding in [3,5,6] {
            let mut entry=pipelines::texture_entry(binding,wgpu::TextureSampleType::Float {filterable:true},false);
            entry.visibility=compute;entries.push(entry);
        }
        let mut sampler=pipelines::sampler_entry(4,false);sampler.visibility=compute;entries.push(sampler);
        // No photometric profile is installed in these geometric emitter oracles.
        let source=crate::forward_variant::variant_module(0,false,false,false,None,source);
        let pipeline=crate::medium::test_pipeline(&r,&source,&crate::medium::Native::default(),&entries,(1,1,1))?;
        let output=crate::init(&r.device,"sampled emitter integrals",&[0u8;9*16],wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC);
        let unused=crate::init(&r.device,"unused emitter frame slots",&[0u8;16],wgpu::BufferUsages::STORAGE);
        let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[
            entry(0,output.as_entire_binding()),entry(1,unused.as_entire_binding()),entry(2,unused.as_entire_binding()),
            entry(3,wgpu::BindingResource::TextureView(&environment.specular)),
            entry(4,wgpu::BindingResource::Sampler(&environment.sampler)),
            entry(5,wgpu::BindingResource::TextureView(&environment.diffuse)),
            entry(6,wgpu::BindingResource::TextureView(&environment.brdf))]});
        for (case,value) in compute_vec4(&r,&pipeline,&bind,&output,9)?.into_iter().enumerate() {
            eprintln!("finite-emitter case {case}: {value:?}");
            assert!(value[1]>0. && (value[0]/value[1]-1.).abs()<0.03,"emitter/BSDF mixture changed energy: {value:?}");
            if case<7 {assert!((value[2]/value[1]-0.5).abs()<0.02,"partial emitter visibility became a centre test: {value:?}");}
        }
        Ok(())
    }

    /// Compare finite-source energy to the independent path direct estimator,
    /// including the transmission domain and non-coincident lobe horizons.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn sampled_hit_backlighting_and_normals_match_path() -> Result<()> {
        let r = crate::test_renderer()?;
        if !r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY | crate::rt::HIT_BUFFER_FEATURES) {return Ok(());}
        for backlight in [true,false] {
            let mut document:serde_json::Value=serde_json::from_str(include_str!("../../tests/fixtures/sampled-hit-energy.json"))?;
            if !backlight {
                document["programs"]["receiver"]["source"]="struct Inputs {}; Closure surface(ShadingContext ctx,Inputs i) {Closure c={}; c.base_color=float3(0.7); c.specular_roughness=0.9; c.coat_weight=0.7; c.coat_ior=1.; c.coat_roughness=0.9; c.geometry_coat_normal=normalize(float3(0.8660254,0.,-0.5)); return c;}".into();
                document["nodes"][3]["translation"]=serde_json::json!([-2.5,0,2]);
                // An index-matched coat has zero response but still supplies a
                // proposal. This isolates PDF support from path-only conductor
                // multiscatter compensation and rough-coat attenuation policies.
                document["nodes"][3]["size"]=4.into();document["nodes"][3]["size_y"]=4.into();
                // The source faces the receiver and spans both lobe horizons.
                document["nodes"][3]["rotation"]=serde_json::json!([0,1,0,0]);
            }
            let mut energies=Vec::new();
            for profile in ["std/final","std/path"] {
                let mut scene=crate::test_scene(document.clone(),Path::new("."))?;
                let settings=vork_scene::Profile::load(profile)?.resolve(&Default::default())?;
                let mut overrides=serde_json::json!({"samples":4096,"denoiser":null});
                if profile=="std/final" {
                    overrides["shadow_method"]="ray".into();overrides["fast_gi"]=serde_json::Value::Null;
                    overrides["reflections"]="ray".into();
                }
                scene.render.settings=vork_scene::test_settings(&settings,overrides.as_object().unwrap())?;
                let mut installed=r.install(scene,Path::new("."))?;
                let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
                let frame=installed.render_frame(&r,&mut slot,0.)?;
                let pixels=frame.linear_rgba.as_ref().context("float camera energy")?;
                energies.push(pixels.iter().map(|p|p[0] as f64).sum::<f64>()/(16.*16.));
            }
            eprintln!("backlight={backlight}: raster/path energy {energies:?}");
            assert!(energies[1]>0. && (energies[0]/energies[1]-1.).abs()<0.03,"backlight={backlight}: raster/path energy {energies:?}");
        }
        Ok(())
    }

    // Equal flux from sources differing by 100x in area must remain stable
    // even when the tiny source is outside the camera-colour guide domain.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn hardware_reflections_discover_subpixel_offscreen_emitters() -> Result<()> {
        let r = crate::test_renderer()?;
        if !r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY | crate::rt::HIT_BUFFER_FEATURES) {return Ok(());}
        let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-reflection-emitter.json");
        let tiny=crate::load_test_fixture(&path, include_str!("../../tests/presets/tiny-reflection-emitter-25918a49.json"))?;
        let mut value:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        for position in value["nodes"][1]["geometry"]["attributes"]["POSITION"]["data"].as_array_mut().unwrap() {
            for axis in [0,2] { position[axis]=serde_json::json!(position[axis].as_f64().unwrap().signum()*0.1); }
        }
        value["materials"]["source"]["inputs"]["emission_luminance"]=serde_json::json!(30);
        let mut broad=crate::test_scene(value.clone(), std::path::Path::new("."))?;
        broad.apply_settings(tiny.render.settings.clone())?;
        let render=|scene:Scene| -> Result<Vec<[f32;4]>> {
            let mut installed=r.install(scene,path.parent().unwrap())?;
            assert!(installed.rays.as_ref().unwrap().emitter_weights.is_some(), "ray reflections need the mesh emitter distribution");
            let mut frame=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            Ok(installed.render_frame(&r, &mut frame, 0.)?.linear_rgba.context("linear reflection regression")?)
        };
        let reference=render(broad)?;
        let actual=render(tiny)?;
        let mut error=0.;let mut energy=0.;let mut peak=0f32;
        for y in 10..22 {for x in 4..28 {
            let at=y*32+x;let a=actual[at][0];let b=reference[at][0];
            assert!(a.is_finite() && b.is_finite());
            error+=(a-b).abs();energy+=b;peak=peak.max((a-b).abs());
        }}
        assert!(energy>0.1,"source failed to illuminate the reflection: {energy}");
        assert!(error/energy<0.06 && peak<0.01,"subpixel emission remains noisy: relative error {}, peak {peak}, energy {energy}",error/energy);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn installed_reflection_specialization_matches_the_full_evaluator() -> Result<()> {
        let r = crate::test_renderer()?;
        let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hit-layers.json");
        let mut scene=crate::load_test_fixture(&path, include_str!("../../tests/presets/hit-layers-3bd1f7c2.json"))?;
        scene.render.resolution=[96,64];
        scene.render.settings.samples=8;
        let mut installed=r.install(scene,path.parent().unwrap())?;
        let mut specialized=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
        let specialized=installed.render_frame(&r, &mut specialized, 0.)?;
        // No specialized bit: retain every texture, lobe and light capability.
        let full=crate::forward_variant::FeatureMask::from(crate::materials::SHADING_LAYERS | crate::materials::SHADING_METAL);
        let mode = pipelines::VariantCompile::Inline;
        let kernel = pipelines::ProgramKernel::Reflections {
            features: full, emitter_profiles: !installed.emitter_profiles.is_empty(),
        };
        let recipe = pipelines::KernelRecipe::declare(
            &r, &installed.pipelines, kernel, &Default::default(), &mode, "hardware reflections",
        );
        installed.reflections = Some(installed.pipelines.install_hit(&r, recipe, &mode)?);
        let mut generic=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
        let generic=installed.render_frame(&r, &mut generic, 0.)?;
        crate::test_linear::assert_linear_eq(specialized.linear_rgba.as_ref().expect("linear readback"), generic.linear_rgba.as_ref().expect("linear readback"));
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn transport_controls_keep_nearest_sample_and_exported_depth() -> Result<()> {
        let r = crate::test_renderer()?;
        let d=&r.device;
        // Shared pass IDs cannot join disconnected primitives at different depths.
        let module=d.create_shader_module(wgpu::ShaderModuleDescriptor {label:None,source:wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(r#"
struct Out { @builtin(position) p:vec4f };
@vertex fn vs(@builtin(vertex_index) i:u32)->Out {
    var p=array<vec2f,3>(vec2f(-1.,-1.),vec2f(3.,-1.),vec2f(-1.,3.));
    var o:Out;o.p=vec4f(p[i],0.,1.);return o;
}
struct Pixel { @location(0) ids:vec4u,@location(1) normal:vec4f,@builtin(frag_depth) depth:f32 };
@fragment fn fs(@builtin(sample_index) sample:u32,@builtin(position) p:vec4f)->Pixel {
    let near=sample<2u;var o:Pixel;
    o.ids=vec4u(7u,0u,select(1u,0u,near),bitcast<u32>(.02));
    o.normal=select(vec4f(0.,1.,0.,-2.),vec4f(1.,0.,0.,0.),near);
    o.depth=select(.8,.2+.02*f32(sample),near);
    if (p.x>1. && p.x<2.) {
        // Continuous surface: the depth span fits inside its one-pixel slope.
        o.ids=vec4u(7u,0u,sample,bitcast<u32>(.6));o.depth=.2+.2*f32(sample);
    }
    if (p.x>2.) {o.ids.y=select(1u,0u,near);o.ids.w=bitcast<u32>(.6);}
    return o;
}
"#))});
        let targets=[wgpu::TextureFormat::Rgba32Uint,wgpu::TextureFormat::Rgba16Float].map(|format|Some(wgpu::ColorTargetState {format,blend:None,write_mask:wgpu::ColorWrites::ALL}));
        let pipeline=d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {label:None,layout:None,
            vertex:wgpu::VertexState {module:&module,entry_point:Some("vs"),compilation_options:Default::default(),buffers:&[]},
            fragment:Some(wgpu::FragmentState {module:&module,entry_point:Some("fs"),compilation_options:Default::default(),targets:&targets}),
            primitive:Default::default(),depth_stencil:Some(wgpu::DepthStencilState {format:wgpu::TextureFormat::Depth32Float,depth_write_enabled:Some(true),depth_compare:Some(wgpu::CompareFunction::Always),stencil:Default::default(),bias:Default::default()}),
            multisample:wgpu::MultisampleState {count:4,..Default::default()},multiview_mask:None,cache:None});
        let images=[wgpu::TextureFormat::Rgba32Uint,wgpu::TextureFormat::Rgba16Float,wgpu::TextureFormat::Depth32Float].map(|format|texture(d,"shared-pass MSAA edge",3,1,4,format,wgpu::TextureUsages::RENDER_ATTACHMENT|wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default()));
        let attachments=[0,1].map(|i|Some(wgpu::RenderPassColorAttachment {view:&images[i],depth_slice:None,resolve_target:None,ops:wgpu::Operations {load:wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),store:wgpu::StoreOp::Store}}));
        let mut encoder=d.create_command_encoder(&Default::default());
        {let mut pass=encoder.begin_render_pass(&wgpu::RenderPassDescriptor {label:None,color_attachments:&attachments,multiview_mask:None,
            depth_stencil_attachment:Some(wgpu::RenderPassDepthStencilAttachment {view:&images[2],depth_ops:Some(wgpu::Operations {load:wgpu::LoadOp::Clear(1.),store:wgpu::StoreOp::Store}),stencil_ops:None}),timestamp_writes:None,occlusion_query_set:None});
            pass.set_pipeline(&pipeline);pass.draw(0..3,0..1);}
        r.queue.submit([encoder.finish()]);
        let source=r#"
import vork_control_sample;
[[vk::binding(0,0)]] Texture2DMS<float> depth : register(t0);
[[vk::binding(1,0)]] Texture2DMS<uint4> ids : register(t1);
[[vk::binding(2,0)]] Texture2DMS<float4> normals : register(t2);
[[vk::binding(3,0)]] RWStructuredBuffer<float4> result : register(u3);
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    let c=sample_controls(int2(id.x,0),depth,ids,normals,normals,normals,4u);
    result[id.x*2]=c.depth;result[id.x*2+1]=c.normals;
}
"#;
        let mut entries=vec![pipelines::texture_entry(0,wgpu::TextureSampleType::Depth,true),pipelines::texture_entry(1,wgpu::TextureSampleType::Uint,true),pipelines::texture_entry(2,wgpu::TextureSampleType::Float {filterable:false},true),pipelines::buffer_entry(3,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false})];
        for e in &mut entries {e.visibility=wgpu::ShaderStages::COMPUTE;}
        let compute=crate::medium::test_pipeline(&r,source,&crate::medium::Native::default(),&entries,(1,1,1))?;
        let output=crate::init(d,"transport controls result",&[0u8;96],wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC);
        let bind=d.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&compute.get_bind_group_layout(0),entries:&[
            entry(0,wgpu::BindingResource::TextureView(&images[2])),entry(1,wgpu::BindingResource::TextureView(&images[0])),entry(2,wgpu::BindingResource::TextureView(&images[1])),entry(3,output.as_entire_binding())]});
        let actual=compute_vec4_count(&r,&compute,&bind,&output,3,6)?;
        assert!((actual[0][0]-0.21).abs()<1e-6,"exported depth changed: {:?}",actual[0]);
        assert!((actual[0][1]-0.2).abs()<1e-6,"invented transport surface: {:?}",actual[0]);
        assert_eq!(actual[1],[1.,0.,0.,1.],"nearest normal or sample index was lost");
        assert!((actual[2][0]-0.5).abs()<1e-6,"continuous triangle boundary moved the centroid: {:?}",actual[2]);
        assert!((actual[4][0]-0.21).abs()<1e-6,"separate objects joined: {:?}",actual[4]);
        r.errors.check()?;Ok(())
    }


    // This reduction retains the camera, vertex positions and pixel coordinates
    // from BB109. Bounds come from projecting the original triangle vertices
    // onto the camera's view axis, independently of raster depth reconstruction.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn folded_mesh_depth_stays_on_near_surface() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let mut json: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/depth-folds.json"))?;
        json["render"]["settings"] = serde_json::json!({"integrator": "raster"});
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        // Under 4x MSAA, pixel (167, 108) covers the near fold on samples 0..2
        // and the rear fold on samples 2..4: a shared object, separate objects
        // sharing a public pass index, and distinct public indices must all
        // keep depth on the near fold instead of averaging between folds.
        // Under default calibrated single-sample controls, pixel centre
        // (167.5, 108.5) lies only on the rear triangle (z ≈ 6.0520 m), while
        // (167.5, 107.5) lies only on the near triangle (z ≈ 4.6050 m).
        for msaa in [true, false] {
            for split in 0..3 {
                let mut scene = json.clone();
                if split != 0 {
                    let mut rear = scene["nodes"][0].clone();
                    scene["nodes"][0]["geometry"]["indices"]["data"] = serde_json::json!([3,5,4]);
                    rear["geometry"]["indices"]["data"] = serde_json::json!([0,2,1]);
                    rear["name"] = serde_json::json!("rear");
                    if split == 2 { rear["pass_index"] = serde_json::json!(81); }
                    scene["nodes"].as_array_mut().unwrap().push(rear);
                }
                let mut installed = renderer.install_with_options(
                    vork_scene::v2::from_test_value(scene)?,
                    &base,
                    crate::InstallOptions { test_msaa4: msaa, ..Default::default() },
                )?;
                assert_eq!(installed.pipelines.raster_samples, if msaa { crate::constants::RASTER_MSAA_SAMPLES } else { 1 });
                let mut slot = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
                let output = installed.render_frame(&renderer, &mut slot, 2./7.)?;
                let at = 108 * 320 + 167;
                let z = output.depth_f32.as_ref().unwrap()[at];
                if msaa {
                    assert_eq!(output.ids[at], 80);
                    assert!((4.56..=4.5966).contains(&z), "msaa split {split}: depth {z} lies off the near fold");
                } else {
                    let expected_id = if split == 2 { 81 } else { 80 };
                    assert_eq!(output.ids[at], expected_id);
                    assert!((z - 6.0520328).abs() < 1e-3, "centre split {split}: rear depth {z} drifted from pixel centre");
                    let near_at = 107 * 320 + 167;
                    let near_z = output.depth_f32.as_ref().unwrap()[near_at];
                    assert_eq!(output.ids[near_at], 80);
                    assert!((near_z - 4.6050493).abs() < 1e-3, "centre split {split}: near depth {near_z} drifted from pixel centre");
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn wavefront_reflection_resolve_walks_beyond_2048_and_reports_corrupt_links() -> Result<()> {
        use vork_slang::registry::{LOOP_EXHAUSTED, LOOP_SITE_REFLECTION_RESOLVE, LOOP_SITE_WORD, SHADER_DIAGNOSTICS_WORDS};
        let r = crate::test_renderer()?;
        let d = &r.device;
        let bind_layout = crate::rt::hit_eval_refl_resolve_layout(d);
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("test hit_eval_refl_resolve layout"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        let module = crate::native::shader_module(d, &crate::native::HIT_EVAL_REFL_RESOLVE_REFLECTIONS_RESOLVE);
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("test hit_eval_refl_resolve"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(crate::native::HIT_EVAL_REFL_RESOLVE_REFLECTIONS_RESOLVE.entry),
            compilation_options: Default::default(),
            cache: None,
        });

        let run_case = |max_hits: u32, head: u32, pending: &[[f32; 4]]| -> Result<([f32; 4], Vec<u32>)> {
            let classes = constants::REFLECTION_CLASSES;
            let pixel_slots = classes;
            let total_bins = 2u32;
            let output_tex = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("test refl resolve output"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: classes },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: OUTPUT_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let output_view = output_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            let dispatch_words: [u32; 8] = [0, 1, 0, 0, 1, 1, 0, 0];
            let dispatch_buf = crate::init(d, "test refl dispatch", bytemuck::cast_slice(&dispatch_words), wgpu::BufferUsages::UNIFORM);
            let accum_buf = crate::init(d, "test refl accum", &[0u8; 32], wgpu::BufferUsages::STORAGE);
            let config_words: [u32; 4] = [0, max_hits, total_bins, pixel_slots];
            let config_buf = crate::init(d, "test refl config", bytemuck::cast_slice(&config_words), wgpu::BufferUsages::UNIFORM);
            let head_offset = (3 + 3 * total_bins + max_hits) as usize;
            let mut bins_words = vec![0u32; head_offset + pixel_slots as usize];
            bins_words[head_offset] = head;
            bins_words[head_offset + 1] = u32::MAX;
            let bins_buf = crate::init(d, "test refl bins", bytemuck::cast_slice(&bins_words), wgpu::BufferUsages::STORAGE);
            let pending_buf = crate::init(d, "test refl pending", bytemuck::cast_slice(pending), wgpu::BufferUsages::STORAGE);
            let params_words: [u32; 4] = [1, 0, 0, 0];
            let params_buf = crate::init(d, "test refl params", bytemuck::cast_slice(&params_words), wgpu::BufferUsages::UNIFORM);
            let errors_buf = crate::init(
                d,
                "test refl resolve errors",
                bytemuck::cast_slice(&crate::materials::SHADER_DIAGNOSTICS_INIT),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test refl resolve bind"),
                layout: &bind_layout,
                entries: &[
                    entry(0, wgpu::BindingResource::TextureView(&output_view)),
                    entry(1, wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &dispatch_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(32),
                    })),
                    entry(2, accum_buf.as_entire_binding()),
                    entry(3, config_buf.as_entire_binding()),
                    entry(4, bins_buf.as_entire_binding()),
                    entry(5, pending_buf.as_entire_binding()),
                    entry(6, params_buf.as_entire_binding()),
                    entry(7, errors_buf.as_entire_binding()),
                ],
            });
            let pixel_readback = crate::gpu_memory::buffer(d, &wgpu::BufferDescriptor {
                label: Some("test refl pixel readback"),
                size: 256,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let errors_bytes = 4 * u64::from(SHADER_DIAGNOSTICS_WORDS);
            let errors_readback = crate::gpu_memory::buffer(d, &wgpu::BufferDescriptor {
                label: Some("test refl errors readback"),
                size: errors_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = d.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind, &[0]);
                pass.dispatch_workgroups(1, 1, classes);
            }
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &output_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &pixel_readback,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(1) },
                },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            encoder.copy_buffer_to_buffer(&errors_buf, 0, &errors_readback, 0, errors_bytes);
            let submission = r.queue.submit([encoder.finish()]);
            let (tx_p, rx_p) = std::sync::mpsc::channel();
            let (tx_e, rx_e) = std::sync::mpsc::channel();
            pixel_readback.map_async(wgpu::MapMode::Read, .., move |v| { let _ = tx_p.send(v); });
            errors_readback.map_async(wgpu::MapMode::Read, .., move |v| { let _ = tx_e.send(v); });
            d.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None })?;
            rx_p.recv()??;
            rx_e.recv()??;
            let pixel: [f32; 4] = *bytemuck::from_bytes(&pixel_readback.get_mapped_range(..16));
            let errors: Vec<u32> = bytemuck::cast_slice(&errors_readback.get_mapped_range(..)).to_vec();
            pixel_readback.unmap();
            errors_readback.unmap();
            r.errors.check()?;
            Ok((pixel, errors))
        };

        // 1. Valid acyclic list with 2500 nodes (> the former hardcoded 2048 cap)
        // inside max_hits = 4096 must sum every node without truncating.
        let max_hits = 4096u32;
        let nodes = 2500u32;
        let words_per_node = 7usize;
        let mut pending = vec![[0.0f32; 4]; max_hits as usize * words_per_node + constants::REFLECTION_CLASSES as usize];
        for i in 0..nodes {
            let base = i as usize * words_per_node;
            let next = if i + 1 < nodes { i + 1 } else { u32::MAX };
            pending[base] = [0.0, 0.0, 0.0, f32::from_bits(next)];
            pending[base + 1] = [0.25, 0.5, 0.75, 1.0];
            pending[base + 3] = [1.0, 1.0, 1.0, 0.0];
        }
        pending[max_hits as usize * words_per_node] = [0.0, 0.0, 0.0, 1.0];
        let (pixel, errors) = run_case(max_hits, 0, &pending)?;
        assert_eq!(&errors[..], &crate::materials::SHADER_DIAGNOSTICS_INIT[..], "valid 2500-node list must not report diagnostics");
        assert!((pixel[0] - 625.0).abs() < 1e-3 && (pixel[1] - 1250.0).abs() < 1e-3 && (pixel[2] - 1875.0).abs() < 1e-3 && pixel[3] == 1.0,
            "resolve walk truncated a 2500-node list: {pixel:?}");

        // 2. Cyclic list (0 -> 1 -> 0) must hit the producer max_hits bound and report LOOP_SITE_REFLECTION_RESOLVE.
        let small_cap = 64u32;
        let mut cyclic = vec![[0.0f32; 4]; small_cap as usize * words_per_node + constants::REFLECTION_CLASSES as usize];
        cyclic[0] = [0.0, 0.0, 0.0, f32::from_bits(1)];
        cyclic[words_per_node] = [0.0, 0.0, 0.0, f32::from_bits(0)];
        let (_, errors) = run_case(small_cap, 0, &cyclic)?;
        assert_eq!(errors[0], LOOP_EXHAUSTED, "cyclic pending list must report LOOP_EXHAUSTED");
        assert_eq!(errors[LOOP_SITE_WORD as usize], LOOP_SITE_REFLECTION_RESOLVE);

        // 3. Out-of-bounds link (node == max_hits) must be rejected before indexing hit_eval_pending.
        let mut oob = vec![[0.0f32; 4]; small_cap as usize * words_per_node + constants::REFLECTION_CLASSES as usize];
        oob[0] = [0.0, 0.0, 0.0, f32::from_bits(small_cap)];
        let (_, errors) = run_case(small_cap, 0, &oob)?;
        assert_eq!(errors[0], LOOP_EXHAUSTED, "OOB pending list link must report LOOP_EXHAUSTED");
        assert_eq!(errors[LOOP_SITE_WORD as usize], LOOP_SITE_REFLECTION_RESOLVE);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn wavefront_reflection_continuation_depth_below_at_and_beyond_limit() -> Result<()> {
        let r = crate::test_renderer()?;
        if !r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY | crate::rt::HIT_BUFFER_FEATURES) {
            return Ok(());
        }
        let limit = vork_slang::registry::REFLECTION_WAVEFRONT_CONTINUE_ROUNDS;
        let build_scene = |panes: u32, sky_backdrop: bool, authored_mirror: bool| -> serde_json::Value {
            let mut materials = serde_json::json!({
                "pane": {
                    "inputs": {
                        "base_weight": 0.0,
                        "specular_weight": 0.0,
                        "specular_ior": 1.0,
                        "specular_roughness": 0.0,
                        "transmission_weight": 1.0,
                        "transmission_color": [0.9, 0.9, 0.9],
                        "geometry_thin_walled": true
                    }
                },
                "backdrop": {
                    "inputs": {
                        "base_weight": 0.0,
                        "specular_weight": 0.0,
                        "emission_color": [1.0, 1.0, 1.0],
                        "emission_luminance": 10.0
                    }
                }
            });
            let mut programs = serde_json::Map::new();
            if authored_mirror {
                programs.insert(
                    "mirror_prog".into(),
                    serde_json::json!({
                        "source": "struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = float3(1.0); c.base_weight = 1.0; c.base_metalness = 1.0; c.specular_roughness = 0.0; return c; }"
                    }),
                );
                materials["mirror"] = serde_json::json!({ "program": "mirror_prog" });
            } else {
                materials["mirror"] = serde_json::json!({
                    "inputs": {
                        "base_color": [1.0, 1.0, 1.0],
                        "base_weight": 1.0,
                        "base_metalness": 1.0,
                        "specular_roughness": 0.0
                    }
                });
            }
            let mut nodes = vec![
                serde_json::json!({
                    "type": "camera",
                    "translation": [0.0, 0.0, 3.0],
                    "material": {
                        "program": "std/camera",
                        "inputs": { "projection": "ortho", "ortho_scale": 0.2 }
                    }
                }),
                serde_json::json!({
                    "type": "mesh",
                    "name": "mirror",
                    "geometry": "quad",
                    "materials": ["mirror"]
                }),
            ];
            for k in 0..panes {
                nodes.push(serde_json::json!({
                    "type": "mesh",
                    "name": format!("pane_{k}"),
                    "geometry": "quad",
                    "materials": ["pane"],
                    "translation": [0.0, 0.0, 4.0 + 0.1 * f64::from(k)],
                    "rotation": [0.0, 1.0, 0.0, 0.0]
                }));
            }
            if sky_backdrop {
                nodes.push(serde_json::json!({
                    "type": "light",
                    "shape": "environment",
                    "color": [10.0, 10.0, 10.0]
                }));
            } else {
                let backdrop_z = 4.0 + 0.1 * f64::from(panes) + 0.5;
                nodes.push(serde_json::json!({
                    "type": "mesh",
                    "name": "backdrop",
                    "geometry": "quad",
                    "materials": ["backdrop"],
                    "translation": [0.0, 0.0, backdrop_z],
                    "rotation": [0.0, 1.0, 0.0, 0.0]
                }));
                nodes.push(serde_json::json!({
                    "type": "light",
                    "shape": "environment",
                    "color": [0.0, 0.0, 0.0]
                }));
            }
            serde_json::json!({
                "version": 2,
                "render": { "resolution": [16, 16], "background": [0, 0, 0] },
                "buffers": {
                    "p": { "type": "vec3", "data": [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]] },
                    "n": { "type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]] },
                    "i": { "type": "u32", "data": [0, 1, 2, 0, 2, 3] }
                },
                "geometry": { "quad": { "attributes": { "POSITION": "p", "NORMAL": "n" }, "indices": "i" } },
                "programs": programs,
                "materials": materials,
                "nodes": nodes
            })
        };

        let render_mean = |doc: serde_json::Value, profile: &str, expect_wavefront: bool| -> Result<(f64, Vec<crate::warnings::RenderWarning>)> {
            let collector = crate::warnings::Collector::quiet();
            let _scope = collector.enter();
            let mut scene = crate::test_scene(doc, Path::new("."))?;
            let settings = vork_scene::Profile::load(profile)?.resolve(&Default::default())?;
            let mut overrides = serde_json::json!({ "samples": 32, "denoiser": null });
            if profile == "std/final" {
                overrides["shadow_method"] = "ray".into();
                overrides["fast_gi"] = serde_json::Value::Null;
                overrides["reflections"] = "ray".into();
            }
            scene.render.settings = vork_scene::test_settings(&settings, overrides.as_object().unwrap())?;
            if let Some(path) = scene.render.settings.integrator.path_mut() {
                path.quality.bounces.total = limit + 8;
                path.quality.bounces.transmission = limit + 8;
                path.quality.bounces.transparent = limit + 8;
            }
            let mut installed = r.install(scene, Path::new("."))?;
            if expect_wavefront {
                let wf = installed.reflections_wavefront.as_ref().context("authored mirror must use reflections wavefront")?;
                assert!(wf.continue_trace.is_some(), "null-connection panes must install reflection continuation stage");
            }
            let mut slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
            let frame = installed.render_frame(&r, &mut slot, 0.)?;
            let pixels = frame.linear_rgba.as_ref().context("float readback")?;
            let mean = pixels.iter().map(|p| f64::from(p[0])).sum::<f64>() / pixels.len() as f64;
            Ok((mean, collector.snapshot()))
        };

        // Below (4), at (8, both opaque backdrop and sky), and beyond (9) the continuation limit.
        for (panes, sky_backdrop) in [(4, false), (limit, false), (limit, true), (limit + 1, false)] {
            let (wf_mean, wf_warnings) = render_mean(build_scene(panes, sky_backdrop, true), "std/final", true)?;
            let (ref_final, ref_final_warnings) = render_mean(build_scene(panes, sky_backdrop, false), "std/final", false)?;
            let (ref_path, _) = render_mean(build_scene(panes, sky_backdrop, false), "std/path", false)?;
            let analytic = 10.0 * 0.9f64.powi(panes as i32);
            eprintln!("panes={panes} sky={sky_backdrop}: wf={wf_mean:.4} ref_final={ref_final:.4} ref_path={ref_path:.4} analytic={analytic:.4}");
            assert!((ref_final / analytic - 1.0).abs() < 0.04, "monolithic final reference drifted: {ref_final} vs {analytic}");
            assert!((ref_path / analytic - 1.0).abs() < 0.04, "path reference drifted: {ref_path} vs {analytic}");
            let limit_warnings: Vec<_> = wf_warnings.iter().filter(|w| w.code == "reflection_continuation_limit").collect();
            assert!(ref_final_warnings.iter().all(|w| w.code != "reflection_continuation_limit"));
            if panes <= limit {
                assert!((wf_mean / ref_path - 1.0).abs() < 0.04, "panes={panes} sky={sky_backdrop}: wavefront {wf_mean} disagreed with path {ref_path}");
                assert!(limit_warnings.is_empty(), "unexpected continuation warning at panes={panes}: {limit_warnings:?}");
            } else {
                assert!(wf_mean < 0.05 * ref_path, "panes={panes}: expected omitted backdrop beyond limit, got {wf_mean} vs {ref_path}");
                assert_eq!(limit_warnings.len(), 1, "expected reflection_continuation_limit warning beyond limit, got {wf_warnings:?}");
                assert_eq!(limit_warnings[0].requested["node"], format!("pane_{limit}"), "warning should name the exhausted pane: {:?}", limit_warnings[0]);
                assert!(limit_warnings[0].dropped.contains(&format!("{limit}-round")), "{}", limit_warnings[0].dropped);
            }
        }
        Ok(())
    }

}
