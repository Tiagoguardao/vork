//! Post resources and the compose and resolve steps: MSAA resolve, shutter
//! accumulation, display conversion and packed controls; optional pixel readback.
use crate::*;

pub(crate) struct Resources {
    pub pixels: wgpu::Buffer,
    pub(crate) accumulation: wgpu::Buffer,
    pub(crate) noisy_accumulation: Option<wgpu::Buffer>,
    pub(crate) invalid_bitmap: std::ops::Range<u64>,
    pub(crate) output_layout: wgpu::BindGroupLayout,
    pub(crate) display_inputs: Option<wgpu::Buffer>,
    pub(crate) compositor_inputs: crate::compositor::FrameInputs,
    pub nonfinite: wgpu::Buffer,
    pub(crate) display_base: Option<u32>,
    pub(crate) planes: crate::ring::OutputPlaneLayout,
    pub(crate) denoiser: Option<crate::denoise::Stage>,
    pub(crate) reconstruction: Option<crate::denoise::spatial::Stage>,
}
impl Resources {
    pub(crate) fn new(
        s: &InstalledScene,
        r: &Renderer,
        uniform: &wgpu::Buffer,
        ao_guides: Option<(&wgpu::TextureView, &wgpu::TextureView)>,
        lights: &wgpu::Buffer,
        analytic_light_tree: &wgpu::Buffer,
        cluster_config: &wgpu::Buffer,
        cluster_lights: &wgpu::Buffer,
        material_records: &wgpu::Buffer,
        objects: &wgpu::Buffer,
        targets: &crate::view::Targets,
        reflections: &passes::reflections::Resources,
        ao: &passes::ao::Resources,
        output: &wgpu::Texture,
        plane_layout: crate::ring::OutputPlaneLayout,
        exposure_samples: u32,
        rays: Option<&crate::rt::FrameRays>,
        path_material: &crate::materials::FrameMaterials,
        shader_errors: Option<&wgpu::Buffer>,
        recorder: &mut crate::graph::Recorder,
        view_desc: &crate::views::ViewDesc,
        compositor: &[vork_scene::v2::CompositeEntry],
        denoiser: Option<&vork_scene::v2::Denoiser>,
        reconstruct: bool,
        graph: &crate::graph::Graph,
        dependencies: crate::compositor::Dependencies,
    ) -> Result<(Self, wgpu::BindGroup)> {
        let planes = plane_layout.total;
        let needs_source=dependencies.beauty || dependencies.noisy_image;
        let denoiser=denoiser.filter(|_|needs_source);
        let reconstruct=reconstruct && needs_source;
        let resolve_pipeline = &view_desc.output_resolve;
        let d = &r.device;
        let [w,h] = view_desc.extent;
        let crate::view::Targets {
            post_depth,
            post_ids,
            post_normals,
            post_ambient,
            post_motion,
            resolved,
            ..
        } = targets;
        let ao_view = &ao.output;
        let capture = view_desc.passes == crate::views::PassSet::Image;
        // Captures share the camera output texture binding, but their planar
        // pixels and dispatches belong to their own logical output extent.
        let [output_width, output_height] = view_desc.extent;
        let size = if graph.runs(crate::graph::Pass::Resolve) || graph.runs(crate::graph::Pass::AovResolve) || graph.runs(crate::graph::Pass::Path) {u64::from(output_width) * u64::from(output_height) * u64::from(planes) * 4} else {16};
        let bitmap_bytes = crate::frame::invalid_pixel_bitmap_bytes(u64::from(output_width) * u64::from(output_height));
        let invalid_bitmap = size..size + bitmap_bytes;
        // Captures can rerun between camera exposure samples.
        // Keep each capture's resolve separate from the retained camera sum.
        let buffer = |label: &str, size: u64, usage| {
            let owned;
            let label = if let crate::views::ViewKind::Image { name, .. } = &view_desc.kind {
                owned = format!("image {name}: {label}");
                owned.as_str()
            } else { label };
            s.transients.buffer(d, label, size, usage)
        };
        // Resolve stages unassociated scene-linear colour for the display program.
        let pixels = buffer("packed PNG pixels", invalid_bitmap.end,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        // Offline preparation compiled the portable stages during install. Only a draw records transport.
        if !r.noop() && graph.runs(crate::graph::Pass::Path) {
            let record = |recorder: &mut crate::graph::Recorder, outputs, position_only| {
                passes::path::record(s, r, uniform, lights, analytic_light_tree, cluster_config,
                    cluster_lights, objects, rays, path_material, resolved, &targets.aov_values,
                    targets, &targets.catcher, &pixels, plane_layout, (invalid_bitmap.start / 4) as u32,
                    recorder, view_desc, outputs, position_only)
            };
            // Reserve the beauty stream's pooled buffers before recording the smaller
            // Position stream. Execute Position first, before beauty owns its film rows.
            record(recorder, crate::compositor::Dependencies { position: false, ..dependencies }, false)?;
            if dependencies.position && !capture && plane_layout.position_base.is_some() {
                let mut position = crate::graph::Recorder::default();
                record(&mut position, crate::compositor::Dependencies { position: true, ..Default::default() }, true)?;
                recorder.prepend_steps(position);
            }
        }
        let accumulation = buffer(
            "linear sample accumulation",
            if needs_source && (exposure_samples > 1 || !compositor.is_empty() || s.has_catchers || denoiser.is_some() || reconstruct) {
                u64::from(w) * u64::from(h) * constants::ACCUMULATION_PIXEL_BYTES
            } else {
                constants::ACCUMULATION_PIXEL_BYTES
            },
            wgpu::BufferUsages::STORAGE
                | if denoiser.is_some() {
                    wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST
                } else {
                    wgpu::BufferUsages::empty()
                },
        );
        let output_view = output.create_view(&Default::default());
        let view_render = match &view_desc.kind {
            crate::views::ViewKind::Image {render,..} => &render.settings,
            _ => &s.render,
        };
        let camera = match &view_desc.kind {
            crate::views::ViewKind::Camera(camera) => *camera,
            crate::views::ViewKind::Image {render,..} => render.camera,
        };
        // Ray generation alone does not change the guide meaning. Only the
        // active view's detector/throughput can invalidate surface RGB guides;
        // an unrelated camera program must not disable them for this view.
        let camera_program=s.camera_programs.iter().find(|p|p.node==camera);
        // The staged path records camera endpoints even when the medium scatters.
        let camera_guides = !s.has_media || s.path.is_some();
        let use_guides = camera_guides && camera_program
            .is_none_or(|p|p.unit_weight && !p.spectral && !p.sensor);
        let spectral=s.spectral || camera_program.is_some_and(|p|p.spectral);
        let guides = (denoiser.is_some() || reconstruct).then(|| targets.denoising_guides.as_ref()
            .context("OIDN guide buffer missing")).transpose()?;
        let denoised = (denoiser.is_some() || reconstruct).then(|| {
            buffer(
                "denoised colour",
                u64::from(w) * u64::from(h) * 16,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });
        let noisy_accumulation = (denoiser.is_some() && dependencies.noisy_image).then(|| {
            buffer(
                "raw noisy accumulation",
                u64::from(w) * u64::from(h) * constants::ACCUMULATION_PIXEL_BYTES,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )
        });
        let reconstruction = reconstruct.then(|| crate::denoise::spatial::Stage::new(
            r, &accumulation, denoised.as_ref().unwrap(), [w,h], exposure_samples,
        ));
        let denoiser = denoiser.filter(|_|s.plan.effects.denoise)
            .map(|settings| {
                let mut stage=crate::denoise::Stage::new(
                    r,
                    settings,
                    &accumulation,
                    denoised.as_ref().unwrap(),
                    guides.expect("validated guide buffer"),
                    view_render.background.transparent(),
                    use_guides,
                    [w, h],
                )?;
                stage.spectral=spectral;
                Ok::<_,anyhow::Error>(stage)
            })
            .transpose()?;

        let compositor_inputs = crate::compositor::FrameInputs::new(&s.compositor, r, compositor);
        let mut post_color = if let Some(denoised) = &denoised {
            denoised.clone()
        } else {
            buffer("unused post colour",constants::ACCUMULATION_PIXEL_BYTES,wgpu::BufferUsages::STORAGE)
        };
        if dependencies.color && (!compositor.is_empty() || s.has_catchers) {
            post_color = crate::compositor::record(
                s,
                r,
                uniform,
                targets,
                &pixels,
                plane_layout.light_group_base,
                &view_desc.light_groups.names,
                &accumulation,
                noisy_accumulation.as_ref().unwrap_or(&accumulation),
                compositor,
                &compositor_inputs,
                [w, h],
                crate::compositor::Normalization::Frame,
                recorder,
                crate::graph::Pass::Compositor,
                dependencies.beauty,
            )?;
        }
        let [surface_bytes, caster_bytes] = view_desc.studio_workspace.unwrap_or([4, 4]);
        // Every view rebuilds these guides before reading them in the same resolve.
        let studio_depth = s.transients.buffer(d, crate::graph::STUDIO_RECEIVERS, surface_bytes, wgpu::BufferUsages::STORAGE);
        let studio_casters = s.transients.buffer(d, crate::graph::STUDIO_CASTERS, caster_bytes, wgpu::BufferUsages::STORAGE);
        let resolve_entries = vec![
                entry(72, studio_casters.as_entire_binding()),
                entry(71, studio_depth.as_entire_binding()),
                entry(47, targets.nonfinite.as_entire_binding()),
                entry(70, shader_errors.context("radiance diagnostics")?.as_entire_binding()),
                entry(51, wgpu::BindingResource::TextureView(&targets.depth)),
                entry(52, wgpu::BindingResource::TextureView(&targets.ids)),
                entry(53, wgpu::BindingResource::TextureView(&targets.normals)),
                entry(54, wgpu::BindingResource::TextureView(&targets.ambient)),
                entry(55, wgpu::BindingResource::TextureView(&targets.motion)),
                entry(45, post_color.as_entire_binding()),
                entry(24, wgpu::BindingResource::TextureView(&reflections.output)),
                entry(41, wgpu::BindingResource::TextureView(&ao.incident)),
                entry(58, wgpu::BindingResource::TextureView(&ao.receivers)),
                entry(0, wgpu::BindingResource::TextureView(&resolved)),
                entry(1, wgpu::BindingResource::TextureView(&post_depth)),
                entry(2, wgpu::BindingResource::TextureView(&post_ids)),
                entry(4, pixels.as_entire_binding()),
                entry(67, s.sampling.buffer.as_entire_binding()),
                entry(11, targets.diffuse_response.as_entire_binding()),
                // Disabled AO keeps ordinary view placeholders; enabled AO requires guides.
                entry(68, wgpu::BindingResource::TextureView(ao_guides.map_or(post_depth, |g| g.0))),
                entry(69, wgpu::BindingResource::TextureView(ao_guides.map_or(post_normals, |g| g.1))),
                entry(5, uniform.as_entire_binding()),
                entry(6, wgpu::BindingResource::TextureView(&post_normals)),
                entry(7, wgpu::BindingResource::TextureView(post_ambient)),
                entry(8, wgpu::BindingResource::TextureView(&ao_view)),
                entry(9, wgpu::BindingResource::TextureView(&post_motion)),
                entry(10, accumulation.as_entire_binding()),
                entry(12, wgpu::BindingResource::Sampler(&s.environment.sampler)),
                entry(43, material_records.as_entire_binding()),
                entry(44, lights.as_entire_binding()),
                entry(46, objects.as_entire_binding()),
                entry(
                    16,
                    wgpu::BindingResource::TextureView(&s.environment.specular),
                ),
            ];
        let resolve_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resolve plan"),
            layout: &resolve_pipeline.get_bind_group_layout(0),
            entries: &resolve_entries,
        });
        let output_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("encoder surface"),
            layout: &resolve_pipeline.get_bind_group_layout(1),
            entries: &[entry(0, wgpu::BindingResource::TextureView(&output_view))],
        });
        let pipeline = |p: &OnceLock<wgpu::ComputePipeline>| {
            p.get().cloned().context("incomplete installed post plan")
        };
        let full = [w.div_ceil(8), h.div_ceil(8), 1];
        let mut dispatches = Vec::new();
        if view_desc.studio_workspace.is_some() {
            dispatches.push(crate::graph::Dispatch::new(
                &pipeline(&s.pipelines.studio_bounds_pipeline)?, resolve_bind.clone(),
                [w.div_ceil(32),h.div_ceil(32),1],
            ));
            dispatches.push(crate::graph::Dispatch::new(
                &pipeline(&s.pipelines.studio_trace_pipeline)?, resolve_bind.clone(), full,
            ));
        }
        if needs_source && (!compositor.is_empty() || s.has_catchers || denoiser.is_some() || reconstruct) {
            dispatches.push(crate::graph::Dispatch::new(
                &pipeline(&s.pipelines.post_source_pipeline)?,
                resolve_bind.clone(),
                full,
            ));
            recorder.compute(
                crate::graph::Pass::PostSource,
                "resolve scene-linear post source",
                "post_source",
                true,
                std::mem::take(&mut dispatches),
            );
        }
        dispatches.push(
            crate::graph::Dispatch::new(resolve_pipeline, resolve_bind.clone(), full).all_targets(),
        );
        let display_inputs = if capture { None } else { s.display_program.frame_inputs(r) };
        let display_base = plane_layout.display_base;
        if !capture {
            let stage = &s.display_program;
            dispatches.push(stage.dispatch(r, uniform, display_inputs.as_ref(), pixels.as_entire_binding(), shader_errors.context("display diagnostics")?, [output_width,output_height]));
        }
        recorder.compute(
            crate::graph::Pass::Resolve,
            "display conversion + exact controls",
            "resolve",
            true,
            dispatches,
        );
        Ok((Self { pixels, accumulation, noisy_accumulation, invalid_bitmap, output_layout:resolve_pipeline.get_bind_group_layout(1), display_inputs, compositor_inputs, denoiser, reconstruction, nonfinite:targets.nonfinite.clone(), display_base, planes: plane_layout }, output_bind))
    }
}

pub(crate) fn studio_workspace(limits: &wgpu::Limits, [w, h]: [u32; 2], samples: u32) -> Result<[u64; 2]> {
    let words = |block| u64::from(w.div_ceil(block)) * u64::from(h.div_ceil(block));
    let multisampled = samples > 1;
    let receiver = words(1).saturating_mul(if multisampled {16} else {4});
    crate::gpu_memory::storage_binding(limits, crate::graph::STUDIO_RECEIVERS, receiver, "reduce resolution")?;
    let caster = 4 * (if multisampled {words(1)} else {0} + words(4) + words(32));
    crate::gpu_memory::storage_binding(limits, crate::graph::STUDIO_CASTERS, caster, "reduce resolution")?;
    Ok([receiver, caster])
}

#[cfg(test)]
#[test]
fn studio_workspace_admits_uhd() {
    let limits = wgpu::Limits { max_storage_buffer_binding_size: 128 << 20, ..Default::default() };
    assert_eq!(studio_workspace(&limits, [3840, 2160], 4).unwrap(), [132710400, 35283840]);
    assert_eq!(studio_workspace(&limits, [3840, 2160], 1).unwrap(), [33177600, 2106240]);
}

/// Original API bindings; native sources map these to Vulkan's dense indices.
pub(crate) fn layout_entries(entry: &str) -> Vec<wgpu::BindGroupLayoutEntry> {
    use wgpu::{BindingType as T, BufferBindingType as B};
    use crate::resolve_native::Kind;
    let binding_type = |binding| match crate::resolve_native::kind(binding) {
        Kind::Uniform => T::Buffer {
            ty: B::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        Kind::Read | Kind::Write => T::Buffer {
            ty: B::Storage {
                read_only: matches!(crate::resolve_native::kind(binding), Kind::Read),
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        Kind::Sampler => T::Sampler(wgpu::SamplerBindingType::Filtering),
        Kind::Texture => T::Texture {
            sample_type: if binding == 51 {wgpu::TextureSampleType::Depth} else if matches!(binding, 2 | 52) {
                wgpu::TextureSampleType::Uint
            } else {
                wgpu::TextureSampleType::Float {
                    filterable: matches!(binding, 13 | 16),
                }
            },
            view_dimension: if binding == 24 {wgpu::TextureViewDimension::D2Array} else {
                wgpu::TextureViewDimension::D2
            },
            multisampled: (51..=55).contains(&binding) && !crate::resolve_native::single_sample(entry),
        },
    };
    crate::resolve_native::bindings(entry)
        .iter()
        .map(|&binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: binding_type(binding),
            count: None,
        })
        .collect()
}
pub(crate) fn output_shader(samples: u32, resolve: pipelines::OutputResolve) -> &'static crate::native::Compiled {
    use crate::native::*;
    use pipelines::OutputResolve::{Color, Fused};
    match (resolve, samples > 1) {
        (Color, true) => &RESOLVE_RESOLVE_COLOR,
        (Color, false) => &RESOLVE_RESOLVE_COLOR_SINGLE,
        (Fused, true) => &RESOLVE_RESOLVE_FUSED,
        (Fused, false) => &RESOLVE_RESOLVE_FUSED_SINGLE,
    }
}

#[cfg(test)]
pub(crate) fn shaders() -> [&'static crate::native::Compiled; 10] {
    use pipelines::OutputResolve::{Color, Fused};
    [
        &crate::native::RESOLVE_STUDIO_BOUNDS,
        &crate::native::RESOLVE_STUDIO_BOUNDS_SINGLE,
        &crate::native::RESOLVE_STUDIO_TRACE,
        &crate::native::RESOLVE_STUDIO_TRACE_SINGLE,
        output_shader(1, Color),
        output_shader(2, Color),
        &crate::native::RESOLVE_POST_SOURCE,
        &crate::native::RESOLVE_POST_SOURCE_SINGLE,
        output_shader(2, Fused),
        output_shader(1, Fused),
    ]
}
