//! Opaque Burley diffusion: the decoupled shade captures each pixel's diffusing
//! slots (shaders/decoupled.slang), a compute filter diffuses them, and a
//! correction replaces its unfiltered diffusion in the resolved colour and ambient.
use crate::*;

pub(crate) struct Resources {
    composite: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    /// The resolved colour and ambient the correction adds to.
    resolved: wgpu::TextureView,
    resolved_ambient: wgpu::TextureView,
    receiver: Option<(wgpu::RenderPipeline, wgpu::BindGroup, wgpu::TextureView)>,
}

/// Explicit native Slang layout, also inspected by native::tests.
pub(crate) fn entries(composite: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
    use wgpu::{BindingType, ShaderStages, TextureSampleType};
    let stage = if composite {
        ShaderStages::FRAGMENT
    } else {
        ShaderStages::COMPUTE
    };
    let mut entries = Vec::new();
    if composite {
        for binding in [0, 1] {
            let mut e = pipelines::texture_entry(
                binding,
                TextureSampleType::Float { filterable: false },
                false,
            );
            e.visibility = stage;
            entries.push(e);
        }
    } else {
        entries.push(pipelines::buffer_entry(
            0,
            stage,
            wgpu::BufferBindingType::Uniform,
        ));
        for binding in [1, 2] {
            entries.push(pipelines::buffer_entry(
                binding,
                stage,
                wgpu::BufferBindingType::Storage { read_only: true },
            ));
        }
        for binding in [3, 4] {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: stage,
                ty: BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            });
        }
        entries.push(pipelines::buffer_entry(5, stage, wgpu::BufferBindingType::Uniform));
        entries.push(pipelines::buffer_entry(7, stage, wgpu::BufferBindingType::Storage {read_only:false}));
        entries.push(pipelines::buffer_entry(6, stage, wgpu::BufferBindingType::Storage {read_only:false}));
    }
    entries
}
impl Resources {
    pub(crate) fn new(
        s: &InstalledScene,
        r: &Renderer,
        size: [u32; 2],
        samples: u32,
        uniform: &wgpu::Buffer,
        resolved: &wgpu::TextureView,
        resolved_ambient: &wgpu::TextureView,
        slots: &wgpu::Buffer,
        shader_errors: &wgpu::Buffer,
        records: &wgpu::Buffer,
        receiver: Option<&(wgpu::TextureView,wgpu::Buffer)>,
        recorder: &mut graph::Recorder,
    ) -> Result<Self> {
        let d = &r.device;
        let [w, h] = size;
        let target = |name, format, usage| {
            s.transients
                .target(d, name, w, h, 1, format, usage)
                .create_view(&Default::default())
        };
        let correction = target(
            "subsurface correction",
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let ambient_correction = target(
            "subsurface ambient correction",
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (pipeline, composite) = pipelines(r, s.pipelines.raster_samples);
        let compute_layout = pipeline.get_bind_group_layout(0);
        let composite_layout = composite.get_bind_group_layout(0);
        let ranges = diffusion_ranges(samples)?;
        let stride=d.limits().min_uniform_buffer_offset_alignment.max(16) as usize / 4;
        let mut words=vec![0u32;ranges.len()*stride];
        for (range,words) in ranges.iter().zip(words.chunks_exact_mut(stride)) {
            words[..2].copy_from_slice(range);
        }
        let parameters=init(d,"diffusion probe ranges",bytemuck::cast_slice(&words),wgpu::BufferUsages::UNIFORM);
        // Nine FP32 sums per retained receiver only when the integral spans
        // dispatches. Camera and refraction receivers reuse the same scratch.
        let sums=u64::from(vork_slang::renderer_registry::REG_SUBSURFACE_ACCUMULATION_WORDS);
        let bytes=if ranges.len()>1 {records.size()/u64::from(constants::VISIBILITY_DIFFUSION_WORDS)*sums} else {sums*4};
        gpu_memory::storage_binding(&d.limits(),"diffusion accumulation",bytes, "reduce resolution or request fewer samples")?;
        let accumulation=s.transients.buffer(d,"diffusion accumulation",bytes,wgpu::BufferUsages::STORAGE);
        let dispatch = |records: &wgpu::Buffer, color: &wgpu::TextureView, ambient: &wgpu::TextureView| {
            ranges.iter().enumerate().map(|(index,_)| {
                let bind=d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label:Some("Burley diffusion batch"), layout:&compute_layout, entries:&[
                        entry(0,uniform.as_entire_binding()),
                        entry(1,slots.as_entire_binding()),
                        entry(2,records.as_entire_binding()),
                        entry(3,wgpu::BindingResource::TextureView(color)),
                        entry(4,wgpu::BindingResource::TextureView(ambient)),
                        entry(5,wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer:&parameters,offset:(index*stride*4) as u64,size:std::num::NonZeroU64::new(16),
                        })),
                        entry(6,accumulation.as_entire_binding()),
                        entry(7,shader_errors.as_entire_binding()),
                    ],
                });
                graph::Dispatch::new(&pipeline,bind,[w.div_ceil(8),h.div_ceil(8),1])
            }).collect::<Vec<_>>()
        };
        let mut dispatches=dispatch(records,&correction,&ambient_correction);
        let receiver = receiver.map(|(source, capture)| {
            let color = target(
                "subsurface receiver correction",
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let ambient = target(
                "subsurface receiver ambient correction",
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            dispatches.extend(dispatch(capture,&color,&ambient));
            let (_, composite) = pipelines_for_receiver(r, s.pipelines.raster_samples, true);
            let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("opaque receiver diffusion correction"),
                layout: &composite.get_bind_group_layout(0),
                entries: &[
                    entry(0, wgpu::BindingResource::TextureView(&color)),
                    entry(1, wgpu::BindingResource::TextureView(&ambient)),
                ],
            });
            (composite, bind, source.clone())
        });
        recorder.compute(
            graph::Pass::SubsurfaceDiffuse,
            "Burley diffusion",
            "subsurface_diffuse",
            false,
            dispatches,
        );
        let composite_resources = [
            entry(0, wgpu::BindingResource::TextureView(&correction)),
            entry(1, wgpu::BindingResource::TextureView(&ambient_correction)),
        ];
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subsurface correction"),
            layout: &composite_layout,
            entries: &composite_resources,
        });
        Ok(Self {
            composite,
            bind,
            receiver,
            resolved: resolved.clone(),
            resolved_ambient: resolved_ambient.clone(),
        })
    }
}

pub(crate) fn compose(encoder: &mut wgpu::CommandEncoder, f: &crate::view::ViewState) {
    let Some(s) = &f.subsurface else {
        return;
    };
    let attachment = |view| {
        Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })
    };
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("subsurface correction"),
        color_attachments: &[attachment(&s.resolved), attachment(&s.resolved_ambient)],
        depth_stencil_attachment: None,
        timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
            query_set: &f.queries,
            beginning_of_pass_write_index: Some(timing::query("subsurface_compose")),
            end_of_pass_write_index: s
                .receiver
                .is_none()
                .then(|| timing::query("subsurface_compose") + 1),
        }),
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&s.composite);
    pass.set_bind_group(0, &s.bind, &[]);
    pass.draw(0..3, 0..1);
    drop(pass);
    if let Some((pipeline, bind, source)) = &s.receiver {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("opaque receiver diffusion correction"),
            color_attachments: &[attachment(source), None],
            depth_stencil_attachment: None,
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: &f.queries,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(timing::query("subsurface_compose") + 1),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

pub(crate) fn pipelines(
    r: &Renderer,
    samples: u32,
) -> (wgpu::ComputePipeline, wgpu::RenderPipeline) {
    pipelines_for_receiver(r, samples, false)
}
fn pipelines_for_receiver(
    r: &Renderer,
    samples: u32,
    receiver: bool,
) -> (wgpu::ComputePipeline, wgpu::RenderPipeline) {
    let d = &r.device;
    let layout = |composite| {
        d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subsurface"),
            entries: &entries(composite),
        })
    };
    let compute_layout = layout(false);
    let pipeline_layout = |layout: &wgpu::BindGroupLayout| {
        d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subsurface"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        })
    };
    let compute = &native::SUBSURFACE_SINGLE_SUBSURFACE_DIFFUSE;
    let module = native::shader_module(d, compute);
    let pipeline = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Burley diffusion"),
        layout: Some(&pipeline_layout(&compute_layout)),
        module: &module,
        entry_point: Some(compute.entry),
        compilation_options: Default::default(),
        cache: r.compiler.cache(),
    });
    let composite_layout = layout(true);
    let vs = &native::SUBSURFACE_COMPOSITE_SINGLE_SUBSURFACE_VS;
    let fs = &native::SUBSURFACE_COMPOSITE_SINGLE_SUBSURFACE_COMPOSE;
    let vertex = native::shader_module(d, vs);
    let fragment = native::shader_module(d, fs);
    let additive = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let composite = r.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("subsurface correction"),
        layout: Some(&pipeline_layout(&composite_layout)),
        vertex: wgpu::VertexState {
            module: &vertex,
            entry_point: Some(vs.entry),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &fragment,
            entry_point: Some(fs.entry),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: if receiver {wgpu::TextureFormat::Rgba16Float} else {wgpu::TextureFormat::Rgba32Float},
                    blend: Some(wgpu::BlendState {
                        color: additive,
                        alpha: additive,
                    }),
                    write_mask: wgpu::ColorWrites::COLOR,
                }),
                (!receiver).then_some(wgpu::ColorTargetState {
                    format: pipelines::resolved_ambient_format(samples),
                    blend: Some(wgpu::BlendState {
                        color: additive,
                        alpha: additive,
                    }),
                    write_mask: wgpu::ColorWrites::COLOR,
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: r.compiler.cache(),
    });
    (pipeline, composite)
}

/// Split the complete sequence into dispatches without changing its lattice.
fn diffusion_ranges(samples:u32)->Result<Vec<[u32;2]>> {
    use vork_slang::renderer_registry::{REG_SUBSURFACE_BASE_PROBES,REG_SUBSURFACE_BATCH_PROBES};
    let count=samples.checked_add(REG_SUBSURFACE_BASE_PROBES).context("diffusion probe count overflows u32")?;
    Ok((0..count).step_by(REG_SUBSURFACE_BATCH_PROBES as usize)
        .map(|first|[first,first.saturating_add(REG_SUBSURFACE_BATCH_PROBES).min(count)]).collect())
}

#[cfg(test)]
mod tests {
    #[test]
    fn diffusion_batches_cover_every_probe_and_partial_tail() {
        use vork_slang::renderer_registry::REG_SUBSURFACE_BASE_PROBES;
        for samples in [1,16,64,192,193,256,1024,4096] {
            let ranges=super::diffusion_ranges(samples).unwrap();
            assert_eq!(ranges.first().unwrap()[0],0);
            assert_eq!(ranges.last().unwrap()[1],samples+REG_SUBSURFACE_BASE_PROBES);
            assert!(ranges.iter().all(|r|r[0]<r[1]));
            assert!(ranges.windows(2).all(|r|r[0][1]==r[1][0]));
        }
        assert!(super::diffusion_ranges(u32::MAX).is_err());
    }

    /// Packing large radii/albedos into FP16 records, projecting probes far beyond
    /// the image (past int32 range), zero-radius channels and degenerate camera
    /// depths must all stay finite in screen-space Burley diffusion.
    #[test]
    #[ignore = "requires pinned Slang and Vulkan (lavapipe works)"]
    fn diffusion_large_radius_and_extreme_projection_stay_finite() -> crate::Result<()> {
        use crate::*;
        let r=Renderer::new()?;
        let initialize=r#"import decoupled_slots;import subsurface_capture;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> records;
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    let layout=SlotLayout(8u,64u);
    var rec=DiffusionReceiver(float3(1.,.5,.25),float3(.2,.1,.05),float3(1e6,5e5,2.5e5),float3(1e6,.5,.25),float3(0.,0.,-1.),1.,1.);
    if (id.x==1u) {rec.radius=float3(65504.);rec.albedo=float3(1.);}
    if (id.x==2u) {rec.light=float3(1e27);rec.radius=float3(65504.,0.,0.);rec.albedo=float3(1.);}
    if (id.x==3u) {rec.radius=float3(10.);rec.albedo=float3(1.);rec.position=float3(0.,0.,0.);}
    if (id.x==4u) {rec.radius=float3(10.);rec.albedo=float3(1.);rec.position=float3(0.,0.,-1e-35);}
    store_diffusion(records,layout.diffusion(layout.dense(id.x,0u)),rec);
}"#;
        let source=r#"import vork_constants;import subsurface_diffusion;import subsurface_capture;import decoupled_slots;
[[vk::binding(0,0)]] StructuredBuffer<uint> slots;
[[vk::binding(1,0)]] StructuredBuffer<uint> records;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> result;
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    let layout=SlotLayout(8u,64u);let at=layout.first(slots,id.x);
    let loaded=load_diffusion(records,layout.diffusion(at));
    let ortho=id.x<3u;
    let projection=id.x==1u ? float2(1e6) : float2(2.);
    float3 c,a;
    diffuse(slots,records,layout,at,int2(id.x,0),uint2(8u,1u),projection,ortho,16u,0u,c,a);
    result[id.x*3u]=float4(loaded.radius,loaded.albedo.x);
    result[id.x*3u+1u]=float4(c,0.);
    result[id.x*3u+2u]=float4(a,0.);
}"#;
        let init_entries=[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage{read_only:false})];
        let init_pipeline=medium::test_pipeline(&r,initialize,&medium::Native::default(),&init_entries,(1,1,1))?;
        let entries=[
            pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage{read_only:true}),
            pipelines::buffer_entry(1,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage{read_only:true}),
            pipelines::buffer_entry(2,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage{read_only:false})];
        let (pipeline,errors)=medium::test_loop_pipeline(&r,source,&medium::Native::default(),&entries,(1,1,1))?;
        let stride=constants::VISIBILITY_KEY_WORDS+64u32.div_ceil(32);
        let mut slots=vec![0u32;(8*(constants::VISIBILITY_SLOTS*stride+1)+1) as usize];
        for pixel in 0..8 {slots[(pixel*constants::VISIBILITY_SLOTS*stride) as usize]=1;}
        let input=gpu_memory::buffer_init(&r.device,"extreme diffusion slots",bytemuck::cast_slice(&slots),wgpu::BufferUsages::STORAGE);
        let capture=r.device.create_buffer(&wgpu::BufferDescriptor{label:None,size:8*u64::from(constants::VISIBILITY_SLOTS*constants::VISIBILITY_DIFFUSION_WORDS)*4,usage:wgpu::BufferUsages::STORAGE,mapped_at_creation:false});
        let init_bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&init_pipeline.get_bind_group_layout(0),entries:&[entry(0,capture.as_entire_binding())]});
        let output_bytes=5*3*16;
        let output=r.device.create_buffer(&wgpu::BufferDescriptor{label:None,size:output_bytes,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
        let readback=r.device.create_buffer(&wgpu::BufferDescriptor{label:None,size:output_bytes,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
        let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor{label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,input.as_entire_binding()),entry(1,capture.as_entire_binding()),entry(2,output.as_entire_binding()),entry(3,errors.as_entire_binding())]});
        let mut encoder=r.device.create_command_encoder(&Default::default());
        {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&init_pipeline);pass.set_bind_group(0,&init_bind,&[]);pass.dispatch_workgroups(5,1,1);}
        {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(5,1,1);}
        encoder.copy_buffer_to_buffer(&output,0,&readback,0,output_bytes);let submission=r.queue.submit([encoder.finish()]);
        let(tx,rx)=std::sync::mpsc::channel();readback.map_async(wgpu::MapMode::Read,..,move|v|{let _=tx.send(v);});
        r.device.poll(wgpu::PollType::Wait{submission_index:Some(submission),timeout:None})?;rx.recv()??;
        let mapped=readback.get_mapped_range(..);let values:&[[f32;4]]=bytemuck::cast_slice(&mapped);
        assert_eq!(values[0],[65504.,65504.,65504.,65504.],"store_diffusion must clamp radius and albedo to finite binary16");
        assert_eq!(values[6],[65504.,0.,0.,1.],"zero-radius channels must remain zero");
        for case in 0..5 {
            let loaded=values[case*3];let color=values[case*3+1];let ambient=values[case*3+2];
            assert!(loaded.iter().all(|v|v.is_finite()),"case {case} loaded: {loaded:?}");
            assert!(color.iter().all(|v|v.is_finite()),"case {case} color: {color:?}");
            assert!(ambient.iter().all(|v|v.is_finite()),"case {case} ambient: {ambient:?}");
        }
        r.errors.check()?;Ok(())
    }

    /// Valid std/final scenes with huge subsurface_radius, high anisotropy, tiny
    /// ortho_scale or bright lights must produce finite scene-linear radiance.
    #[test]
    #[ignore = "requires pinned Slang and Vulkan (lavapipe works)"]
    fn large_radius_final_renders_finite() -> crate::Result<()> {
        use crate::*;
        let r=Renderer::new()?;
        let cases=[
            (1_000_000.0_f64, [1.0, 0.5, 0.25], 0.0_f64, 2.5_f64, 3.0_f64),
            (1e37_f64, [1.0, 0.5, 0.0], 1.0_f64, 1e-4_f64, 3.0_f64),
            (1.0_f64, [1.0, 0.5, 0.25], 0.0_f64, 2.5_f64, 1e6_f64),
        ];
        for (radius,scale,anisotropy,ortho_scale,light_energy) in cases {
            let mut scene: vork_scene::v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
                "version":2,
                "render":{"resolution":[16,16],"background":[0,0,0]},
                "buffers":{
                    "p":{"type":"vec3","data":[[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]]},
                    "n":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1],[0,0,1]]},
                    "i":{"type":"u32","data":[0,1,2,0,2,3]}
                },
                "geometry":{"slab":{"attributes":{"POSITION":"p","NORMAL":"n"},"indices":"i"}},
                "materials":{"sss":{"inputs":{
                    "base_color":[0.7,0.3,0.075],
                    "subsurface_weight":0.9,
                    "subsurface_color":[1.0,0.45,0.15],
                    "subsurface_radius":radius,
                    "subsurface_radius_scale":scale,
                    "subsurface_scatter_anisotropy":anisotropy,
                    "specular_roughness":0.32
                }}},
                "nodes":[
                    {"name":"camera","type":"camera","translation":[0,0,5],"material":{"program":"std/camera","inputs":{
                        "projection":"ortho","ortho_scale":ortho_scale,"clip_start":0.01,"clip_end":30
                    }}},
                    {"name":"slab","type":"mesh","geometry":"slab","materials":["sss"]},
                    {"name":"key","type":"light","shape":"point","translation":[0.5,0.0,1.0],"energy":light_energy},
                    {"name":"world","type":"light","shape":"environment","color":[0.2,0.2,0.2]}
                ]
            }))?;
            scene.render.settings=vork_scene::Settings::for_test_profile("std/final", vork_scene::v2::RenderSettings {
                samples:std::num::NonZeroU32::new(8),
                ..Default::default()
            });
            let installed=r.install(scene,Path::new("."))?;
            assert!(installed.plan.effects.subsurface,"std/final must activate subsurface diffusion");
            let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            slot.submit_outputs(&installed,&r,0.,ReadbackOutputs{float:FloatOutputs{color:true,..Default::default()},..Default::default()})?;
            let pixels=slot.collect(&r)?.linear_rgba.unwrap();
            assert!(pixels.iter().all(|p|p.iter().all(|v|v.is_finite())),"non-finite pixel for radius={radius}, g={anisotropy}, ortho_scale={ortho_scale}, energy={light_energy}");
            assert!(pixels.iter().any(|p|p[0]>0.),"expected lit subsurface pixels for radius={radius}");
        }
        r.errors.check()?;Ok(())
    }

    /// Both overloads of subsurface_transmission share one transport equation:
    /// precomputing dielectric_ior before dielectric_interface matches the
    /// original closure's transmission while preserving the narrow path transfer.
    #[test]
    #[ignore = "requires pinned Slang and Vulkan (lavapipe works)"]
    fn subsurface_transmission_precomputed_ior_matches_closure() -> crate::Result<()> {
        use crate::*;
        let r = test_renderer()?;
        let source = r#"
import subsurface_transport;
import dielectric_interface;
import closure;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    float iors[4] = {1.0, 1.5, 1.8, 2.4};
    float spec_weights[4] = {0.0, 1.0, 0.5, 1.0};
    float base_weights[4] = {1.0, 0.8, 0.9, 0.7};
    float sss_weights[4] = {1.0, 0.7, 0.6, 0.85};
    float metalness[4] = {0.0, 0.2, 0.1, 0.0};
    float thickness[4] = {0.25, 0.8, 1.5, 0.4};
    uint k = id.x;
    Closure original = {};
    original.base_weight = base_weights[k];
    original.base_color = float3(0.9, 0.6, 0.3);
    original.base_metalness = metalness[k];
    original.specular_weight = spec_weights[k];
    original.specular_ior = iors[k];
    original.subsurface_weight = sss_weights[k];
    original.subsurface_color = float3(0.9, 0.5, 0.25);
    original.subsurface_radius = 1.0;
    original.subsurface_radius_scale = float3(1.0, 0.7, 0.4);
    original.subsurface_scatter_anisotropy = 0.2;
    let normal = float3(0., 0., 1.);
    let view = normalize(float3(0.4, 0.0, 0.9));
    let incident = normalize(float3(-0.5, 0.0, -0.8660254));
    let original_ior = dielectric_ior(original);
    let direct = subsurface_transmission(original, normal, view, incident, thickness[k]);
    let precomputed = subsurface_transmission(original, normal, view, incident, thickness[k], original_ior);
    let submerged = dielectric_interface(original, 1.33, original.specular_ior, original.specular_ior / 1.33);
    let narrowed = subsurface_transmission(submerged, normal, view, incident, thickness[k], original_ior);
    let mutated = subsurface_transmission(submerged, normal, view, incident, thickness[k]);
    result[k * 4u + 0u] = float4(direct, 0.);
    result[k * 4u + 1u] = float4(precomputed, 0.);
    result[k * 4u + 2u] = float4(narrowed, 0.);
    result[k * 4u + 3u] = float4(mutated, 0.);
}
"#;
        let entries = [pipelines::buffer_entry(
            0,
            wgpu::ShaderStages::COMPUTE,
            wgpu::BufferBindingType::Storage { read_only: false },
        )];
        let pipeline = medium::test_pipeline(&r, source, &medium::Native::default(), &entries, (1, 1, 1))?;
        let byte_size = (16 * 16) as u64;
        let output = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[entry(0, output.as_entire_binding())],
        });
        let mut encoder = r.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(4, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, byte_size);
        let submission = r.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |v| { let _ = tx.send(v); });
        r.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None })?;
        rx.recv()??;
        let mapped = readback.get_mapped_range(..);
        let values: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
        for case in 0..4 {
            let direct = values[case * 4];
            let precomputed = values[case * 4 + 1];
            let narrowed = values[case * 4 + 2];
            let mutated = values[case * 4 + 3];
            for ch in 0..3 {
                assert!(direct[ch] > 0.0 && direct[ch].is_finite(), "case {case} ch {ch}: {direct:?}");
                assert_eq!(precomputed[ch], direct[ch], "case {case} ch {ch}: precomputed != direct");
                assert_eq!(narrowed[ch], direct[ch], "case {case} ch {ch}: narrowed != direct");
            }
            // Non-unit dielectric interface (case >= 1) changes dielectric_ior(submerged),
            // proving the precomputed original_ior overload actually controls the Fresnel factor.
            if case >= 1 {
                assert!(
                    (mutated[0] - direct[0]).abs() > 1e-3,
                    "case {case}: expected mutated interface IOR to differ from original: direct={direct:?}, mutated={mutated:?}"
                );
            }
        }
        r.errors.check()?;
        Ok(())
    }
}
