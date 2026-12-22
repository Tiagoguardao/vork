//! Per-camera resources over one shared installed and evaluated scene.
use crate::*;

pub struct View {
    #[cfg(test)]
    path_targets: Option<Targets>,
    pub(crate) diagnostic_name: String,
    pub(crate) decoupled: Option<passes::decoupled::View>,
    pub(crate) aov_resolve: Option<crate::aov::Resolve>,
    pub(crate) crypto: Option<crate::cryptomatte::CryptoPass>,
    pub(crate) aovs: Vec<vork_scene::v2::Aov>,
    pub(crate) light_groups: Vec<String>,
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) catcher_scratch_bytes: u64,
    pub(crate) crypto_types: Vec<crate::CryptoType>,
    pub(crate) crypto_levels: u32,
    pub(crate) has_catchers: bool,
    variants: std::sync::OnceLock<ShadingBundles>,
    pending_bundles: std::sync::Mutex<Option<(ShadingBundles, Rerecord)>>,
    pub(crate) steps: Vec<crate::graph::Step>,
    graph: crate::graph::Graph,
    pub(crate) uniform: wgpu::Buffer,
    pub(crate) depth: wgpu::TextureView,
    pub(crate) ids: wgpu::TextureView,
    pub(crate) normals: wgpu::TextureView,
    pub(crate) motion: wgpu::TextureView,
    pub(crate) ambient: wgpu::TextureView,
    pub(crate) denoising_albedo: Option<wgpu::TextureView>,
    pub(crate) subsurface: Option<passes::subsurface::Resources>,
    pub(crate) depth_bundle: wgpu::RenderBundle,
    pub(crate) camera_cull: passes::camera_cull::Resources,
    pub(crate) transparent_instances: Option<wgpu::Buffer>,
    pub(crate) transparent_indirect: Option<wgpu::Buffer>,
    pub(crate) post: passes::resolve::Resources,
    pub(crate) sequence_compositor: Option<crate::compositor::SequenceTargets>,
    pub(crate) publication: Option<wgpu::BindGroup>,
    pub(crate) float_output: bool,
    /// Output resolution: colour output, packed planes and readback.
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Raster and screen-effect resolution.
    pub(crate) internal: [u32; 2],
    pub(crate) gi_ready: bool,
    pub(crate) reflections_ready: bool,
    pub(crate) lighting: ViewLighting,
}
/// Values and upload handles for one ring entry over its immutable recorded work.
pub struct ViewState {
    recorded: std::sync::Arc<View>,
    pub(crate) queries: wgpu::QuerySet,
    /// Captures share the frame query set and number their own samples.
    pub(crate) reports_frame_timing: bool,
    pub(crate) output_bind: wgpu::BindGroup,
    /// Tonemapped GPU output for downstream encoding.
    pub output: wgpu::Texture,
    /// Produce GPU colour; CPU readback is independent.
    pub write_color: bool,
    pub(crate) color_enabled: bool,
    pub(crate) transparent_order: Vec<usize>,
    pub(crate) transparent_runs: Vec<usize>,
    pub(crate) readback_outputs: ReadbackOutputs,
    pub(crate) sample_index: usize,
    pub(crate) sample_batch_count: usize,
    pub(crate) sample_count: usize,
    pub(crate) sequence_budget: Option<usize>,
    pub(crate) visibility_samples: u32,
    pub(crate) nominal_sample: bool,
    pub(crate) composite_shutter: [f32; 4],
    pub(crate) composite_steps: u32,
    pub(crate) stop_still: Option<std::sync::Arc<dyn crate::shot::StopSignal>>,
    pub(crate) realtime: crate::realtime::RealtimeOverrides,
    /// Per-stage readiness bitmask snapshotted from `passes::path::Pipeline::ready_stage_mask`
    /// at the start of each frame and each path sample batch.
    pub(crate) path_ready_mask: u64,
}
impl std::ops::Deref for ViewState {
    type Target = View;
    fn deref(&self) -> &View {
        &self.recorded
    }
}

pub(crate) struct ViewLighting {
    pub(crate) active: bool,
    pub(crate) uniform: wgpu::Buffer,
    pub(crate) lights: wgpu::Buffer,
    pub(crate) analytic_light_tree: wgpu::Buffer,
    pub(crate) cluster_config: wgpu::Buffer,
    pub(crate) cluster_lights: wgpu::Buffer,
    pub(crate) clusters: Option<(wgpu::ComputePipeline, wgpu::BindGroup, [u32; 3])>,
}

impl ViewLighting {
    pub(crate) fn upload_lights(&self, changes: &mut crate::values::ChangeTracker, lights: &mut [Light]) -> Result<()> {
        if !self.active { return Ok(()); }
        lights::distribution::prepare_score_runs(lights);
        let bytes = bytemuck::cast_slice(lights);
        if !bytes.is_empty() { changes.upload(&self.lights, 0, bytes); }
        let tree = &self.analytic_light_tree;
        changes.derive_upload(crate::values::ChangeKey::LightTree(tree.clone()), bytes, tree, 0, || {
            Ok((0u32, bytemuck::cast_slice(&crate::lights::distribution::nodes(lights)?).to_vec()))
        })?;
        Ok(())
    }
}

pub(crate) struct SharedBindings<'a> {
    pub compute: Option<&'a wgpu::Buffer>,
    pub points: &'a wgpu::Buffer,
    pub point_commands: Option<&'a wgpu::Buffer>,
    pub objects: &'a wgpu::Buffer,
    pub deforms: &'a [Option<EvaluatedGeometry>],
    pub materials: &'a Option<materials::FrameMaterials>,
    pub shadow_bind: &'a wgpu::BindGroup,
    pub output: Option<&'a wgpu::Texture>,
    pub rays: Option<&'a crate::rt::FrameRays>,
}
impl ViewState {
    pub(crate) fn uses_studio_visibility_controls(&self) -> bool {
        self.color_enabled
            && self.decoupled.as_ref().is_some_and(|view| view.studio_visibility_controls)
            && !self.readback_outputs.has_controls()
    }

    pub(crate) fn sample_budget(&self) -> usize {
        self.sequence_budget.unwrap_or(self.sample_count)
    }
    pub(crate) fn direct_accumulate_batch(&self) -> Option<usize> {
        self.steps.iter().find_map(crate::graph::Step::direct_accumulate_batch)
    }
    pub(crate) fn refresh_variants(&mut self,s:&InstalledScene,r:&Renderer,geometry:&crate::pipelines::GeometrySnapshot)->Result<()> {
        // A settled recording may never refresh again. Sample the stage mask
        // after the readiness check so it includes every stage that settled it.
        self.recorded.refresh_variants(s,r,geometry)?;
        if let Some(path) = &s.path {
            self.path_ready_mask = path.ready_stage_mask();
        }
        Ok(())
    }
    /// Keep the installed recording borrowed independently while frame passes
    /// update ring state (ray acceleration structures, for example).
    pub(crate) fn recording(&self) -> std::sync::Arc<View> {
        self.recorded.clone()
    }

    pub(crate) fn new(
        s: &InstalledScene,
        r: &Renderer,
        geometry: &crate::pipelines::GeometrySnapshot,
        settings: &vork_scene::v2::Render,
        precision: ReadbackPrecision,
        desc: &crate::views::ViewDesc,
        queries: &wgpu::QuerySet,
        shared: SharedBindings<'_>,
        subset: Option<&crate::render_images::Subset>,
    ) -> Result<Self> {
        let capture = desc.passes == crate::views::PassSet::Image;
        let mut dependencies = desc.outputs;
        dependencies.images &= s.graph.views.image_renders().next().is_some();
        let view_graph=crate::graph::Graph::for_view(&s.plan,!capture && s.readback.any(),dependencies,&settings.settings)?;
        use crate::graph::Pass;
        let raster=view_graph.rasterizes();
        let scene_work=raster || view_graph.runs(Pass::Path) || view_graph.runs(Pass::Shade);
        let unused=(!scene_work).then(||crate::render_images::Subset {draws:vec![false;s.draws.len()],objects:vec![false;s.objects.len()],lights:vec![false;s.light_plan.nodes.len()]});
        let subset=unused.as_ref().or(subset);
        let decoupled_enabled=s.plan.decoupled && (view_graph.runs(Pass::Visibility) || (s.pipelines.field_controls && view_graph.runs(Pass::Forward)));
        let label = match &desc.kind {
            crate::views::ViewKind::Camera(node) => format!("camera view {node}"),
            crate::views::ViewKind::Image { name, .. } => format!("image view {name}"),
        };
        ensure!(
            desc.extent == settings.resolution,
            "view extent differs from installed render settings"
        );
        let (exposure_samples, visibility_samples) = match &desc.kind {
            crate::views::ViewKind::Image { render, .. } => (render.exposure_samples, render.visibility_samples),
            _ => crate::plan::sampling_counts(settings, true),
        };
        let visibility_samples=dependencies.visibility_samples(&settings.settings,visibility_samples);
        let d = &r.device;
        let [w, h] = desc.extent;
        let internal = settings.resolution;
        let [iw, ih] = internal;
        ensure!(
            w <= d.limits().max_texture_dimension_2d && h <= d.limits().max_texture_dimension_2d,
            crate::gpu_memory::device_limit("render resolution", format_args!("{w}x{h} pixels"), format_args!("max_texture_dimension_2d={} pixels per axis",d.limits().max_texture_dimension_2d), "reduce render.resolution")
        );
        let float_output = precision == ReadbackPrecision::Float;
        let aov_base = if float_output {
            if capture {
                (constants::FLOAT_COLOR_PLANE + 4) as u32
            } else {
                constants::FLOAT_OUTPUT_PLANES + 4 * u32::from(s.readback.path_passes.vector)
            }
        } else {
            constants::PACKED_OUTPUT_PLANES
        };
        let light_group_count = if dependencies.light_groups {
            desc.light_groups.names.len() as u32
        } else {
            0
        };
        let crypto_type_count = if !capture && dependencies.crypto {
            s.cryptomatte.types.len() as u32
        } else {
            0
        };
        let crypto_levels = if crypto_type_count > 0 { s.cryptomatte.levels } else { 0 };
        let has_noisy = !capture && s.readback.float.noisy_image;
        let has_lighting = !capture && dependencies.lighting_layers;
        let has_variance = !capture && dependencies.variance;
        let has_denoise_guides = !capture && dependencies.denoise_guides;
        let has_lobe_colors = !capture && dependencies.lobe_colors;
        let has_material_index = !capture && dependencies.material_index;
        let has_sample_count = !capture && dependencies.sample_count;
        let has_mist = !capture && dependencies.mist;
        let has_ao = !capture && dependencies.ao;
        let has_uv = !capture && dependencies.uv;
        let has_world_normal = !capture && dependencies.world_normal;
        let has_position = !capture && dependencies.position;
        let has_extra_guides = !capture && dependencies.extra_guides;
        let has_any_path_pass = has_lighting || has_variance || has_denoise_guides || has_world_normal || has_uv || has_ao || has_mist || has_sample_count || has_material_index || has_lobe_colors || has_position || has_extra_guides;
        // Packed colour needs one delivery plane and four float display-input
        // planes. Keep fixed control/AOV offsets only when a consumer uses them.
        let plane_layout = if !capture && !float_output && !s.main_outputs.controls()
            && !dependencies.aov_output && !s.has_catchers && light_group_count == 0 && crypto_type_count == 0 && !has_noisy && !has_any_path_pass
        {
            crate::ring::OutputPlaneLayout {
                aov_base,
                total: 5,
                catcher_base: 0,
                noisy_base: None,
                light_group_base: None,
                light_group_count: 0,
                crypto_sample_base: None,
                crypto_base: None,
                crypto_types: 0,
                crypto_levels: 0,
                lighting_base: None,
                variance_base: None,
                denoise_guides_base: None,
                world_normal_base: None,
                uv_base: None,
                ao_base: None,
                material_index_base: None,
                sample_count_base: None,
                mist_base: None,
                lobe_colors_base: None,
                position_base: None,
                extra_guides_base: None,
                display_base: Some(1),
            }
        } else {
            let mut cursor = aov_base;
            let aov_planes = if dependencies.aov_output { s.render.aovs.len() as u32 * 4 } else { 0 };
            cursor += aov_planes;
            let catcher_base = cursor;
            if s.has_catchers { cursor += 4; }
            let noisy_base = if has_noisy { let b = cursor; cursor += 4; Some(b) } else { None };
            let light_group_base = if light_group_count > 0 { let b = cursor; cursor += light_group_count * 3; Some(b) } else { None };
            let (crypto_sample_base, crypto_base) = if crypto_type_count > 0 {
                let sb = cursor;
                cursor += 1;
                let cb = cursor;
                cursor += crypto_type_count * crypto_levels * 2;
                (Some(sb), Some(cb))
            } else {
                (None, None)
            };
            let lighting_base = if has_lighting { let b = cursor; cursor += 30; Some(b) } else { None };
            let variance_base = if has_variance { let b = cursor; cursor += 3; Some(b) } else { None };
            let denoise_guides_base = if has_denoise_guides { let b = cursor; cursor += 6; Some(b) } else { None };
            let world_normal_base = if has_world_normal { let b = cursor; cursor += 3; Some(b) } else { None };
            let uv_base = if has_uv { let b = cursor; cursor += 3; Some(b) } else { None };
            let lobe_colors_base = if has_lobe_colors { let b = cursor; cursor += 9; Some(b) } else { None };
            let ao_base = if has_ao { let b = cursor; cursor += 3; Some(b) } else { None };
            let mist_base = if has_mist { let b = cursor; cursor += 1; Some(b) } else { None };
            // The main transport writes the material index after its surface rows.
            // Position has its own transport and independently addressed planes.
            let material_index_base = if has_material_index { let b = cursor; cursor += 1; Some(b) } else { None };
            let sample_count_base = if has_sample_count { let b = cursor; cursor += 1; Some(b) } else { None };
            let position_base = if has_position { let b = cursor; cursor += 3; Some(b) } else { None };
            let extra_guides_base = if has_extra_guides { let b = cursor; cursor += 12; Some(b) } else { None };
            let display_base = if !capture { let b = cursor; cursor += 4; Some(b) } else { None };
            crate::ring::OutputPlaneLayout {
                aov_base,
                total: cursor,
                catcher_base,
                noisy_base,
                light_group_base,
                light_group_count,
                crypto_sample_base,
                crypto_base,
                crypto_types: crypto_type_count,
                crypto_levels,
                lighting_base,
                variance_base,
                denoise_guides_base,
                world_normal_base,
                uv_base,
                ao_base,
                material_index_base,
                sample_count_base,
                mist_base,
                lobe_colors_base,
                position_base,
                extra_guides_base,
                display_base,
            }
        };
        let catcher_scratch_stride = passes::path::catcher_scratch_stride(
            s.has_catchers,
            light_group_count,
            has_lighting,
            has_variance,
            has_extra_guides,
            u32::from(has_mist) + u32::from(has_world_normal) + u32::from(has_uv) + u32::from(has_ao) + 3 * u32::from(has_lobe_colors),
        );
        let output_planes = plane_layout.total;
        let output_pixels = u64::from(w) * u64::from(h);
        let pixels = u64::from(iw) * u64::from(ih);
        let aov_bytes=if view_graph.uses("AOV resolved") {(pixels*s.render.aovs.len() as u64*16).max(16)} else {16};
        for (name, bytes) in [
            ("AOV resolved",aov_bytes),
            ("catcher radiance sums",if catcher_scratch_stride > 0 && view_graph.runs(Pass::Path) {pixels * u64::from(catcher_scratch_stride) * 16} else {48}),
            (
                "packed output",
                output_pixels * 4 * u64::from(output_planes) + crate::frame::invalid_pixel_bitmap_bytes(output_pixels),
            ),
            (
                "linear sample accumulation",
                if exposure_samples > 1 || s.has_catchers || !settings.compositor.is_empty() || settings.settings.integrator.denoiser().is_some() || settings.settings.reconstruct {
                    pixels * 16
                } else {
                    16
                },
            ),

        ] {
            ensure!(
                bytes <= d.limits().max_storage_buffer_binding_size
                    && bytes <= d.limits().max_buffer_size,
                crate::gpu_memory::device_limit(format_args!("render.aovs: {} declared; {name}",s.render.aovs.len()), format_args!("{bytes} bytes at {w}x{h}"), format_args!("max_storage_buffer_binding_size={} bytes, max_buffer_size={} bytes",d.limits().max_storage_buffer_binding_size,d.limits().max_buffer_size), "reduce resolution or the number of render.aovs")
            );
        }
        if s.pipelines.denoise && view_graph.runs(Pass::Denoise) {
            let guide_bytes = pixels * 32;
            ensure!(guide_bytes <= d.limits().max_storage_buffer_binding_size && guide_bytes <= d.limits().max_buffer_size,
                crate::gpu_memory::device_limit("OIDN guides", format_args!("{guide_bytes} bytes"), format_args!("storage binding={} bytes, buffer={} bytes",d.limits().max_storage_buffer_binding_size,d.limits().max_buffer_size), "reduce resolution or disable denoising with --set denoise=false"));
            ensure!(pixels * 48 <= d.limits().max_buffer_size,
                crate::gpu_memory::device_limit("OIDN staging", format_args!("{} bytes",pixels*48), format_args!("max_buffer_size={} bytes",d.limits().max_buffer_size), "reduce resolution or disable denoising with --set denoise=false"));
        }
        let uniform = crate::gpu_memory::buffer(&d, &wgpu::BufferDescriptor {
            label: Some(&label),
            size: std::mem::size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let transparent_order: Vec<_> = if view_graph.runs(Pass::TransparentControls) {
            s.plan.draws.iter().enumerate().filter_map(|(i, draw)| {
                (draw.transparent && subset.is_none_or(|subset| subset.draws[i])).then_some(i)
            }).collect()
        } else {
            Vec::new()
        };
        let has_transparent = !transparent_order.is_empty();
        let objects = shared.objects;
        let transparent_instancing = d
            .features()
            .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE)
            && has_transparent;
        // Sort instance indices, never object records: ray hits and raster fragments
        // must keep the same installed object identity through every view.
        let transparent_instances = has_transparent.then(|| {
            init(
                d,
                "sorted transparent instances",
                bytemuck::cast_slice(&(1..=s.objects.len() as u32).collect::<Vec<_>>()),
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            )
        });
        let transparent_indirect = transparent_instancing.then(|| {
            crate::gpu_memory::buffer(&d, &wgpu::BufferDescriptor {
                label: Some("transparent instance runs"),
                size: (s.draws.len().max(1)
                    * std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>())
                    as u64,
                usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let no_clusters = init(
            d,
            "unclustered config",
            &[0; 32],
            wgpu::BufferUsages::UNIFORM,
        );
        let empty_mask = init(d, "unclustered mask", &[0; 4], wgpu::BufferUsages::STORAGE);
        let camera_cull = if view_graph.runs(Pass::Depth) {passes::camera_cull::Resources::new(s,r,&uniform,&objects,
            shared.materials.as_ref().map_or_else(||s.material_table.records(),|m|&m.records),shared.compute,subset)} else {passes::camera_cull::Resources::unused(d)};
        let make_global = |uniform: &wgpu::Buffer,
                           lights: &wgpu::Buffer,
                           config: &wgpu::Buffer,
                           mask: &wgpu::Buffer,
                           objects: &wgpu::Buffer, tree: Option<&wgpu::Buffer>| {
            global(s, d, uniform, lights, config, mask, objects, shared.points, tree)
        };
        let dummy_lights = init(
            d,
            "empty light",
            bytemuck::bytes_of(&Light::zeroed()),
            wgpu::BufferUsages::STORAGE,
        );
        let global = make_global(&uniform, &dummy_lights, &no_clusters, &empty_mask, &objects, None);
        let forward_global;
        // Compute work the pass modules record for this view's graph steps.
        let mut work = crate::graph::Recorder::default();
        let capture_owner = capture.then_some(label.as_str());
        // Float-only capture resolve never writes the display output. Reuse
        // the existing binding rather than allocating a throwaway texture.
        let output = shared.output.cloned().unwrap_or_else(|| {
            texture(
                d,
                "colour output",
                w,
                h,
                1,
                r.output_format(),
                wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            )
        });
        let shadow_bind = shared.shadow_bind;
        let deforms = shared.deforms;
        let frame_materials = shared.materials;
        let software_resources=s.pipelines.software_raster && raster;
        let visibility = (decoupled_enabled || software_resources).then(|| passes::decoupled::Sampling::new(d, [iw, ih], visibility_samples));
        let fragments = (decoupled_enabled || software_resources).then(|| passes::decoupled::Fragments::new(s, r, [iw, ih], visibility_samples, visibility.as_ref().unwrap(), if decoupled_enabled { &s.opaque_ranks } else { &[] }, &deforms)).transpose()?;
        let fragments_bind = fragments.as_ref().and_then(|f| f.bind.clone());
        let fragments_geometry = fragments.as_ref().and_then(|f| f.geometry.clone());
        let recorder = crate::bundles::Recorder {
            geometry,
            shadow_bind,
            graph: &view_graph,
            camera_instances: Some(&camera_cull.instances),
            transparent_instances: transparent_instances.as_ref(),
            compute: shared.compute,
            point_commands: shared.point_commands,
            included: subset.map(|s| s.draws.as_slice()),
            included_objects: subset.map(|s| s.objects.as_slice()),
            fibre_capture: None,
            visibility: visibility.as_ref(),
            fragments: fragments_bind.as_ref(),
            fragments_geometry: fragments_geometry.as_ref(),
            material_bind: frame_materials
                .as_ref()
                .map_or_else(|| s.material_table.bind(), |m| &m.bind),
            s,
            deforms: &deforms,
            r,
        };
        use crate::bundles::Kind;
        let depth_bundle = recorder.record("depth plan", Kind::Depth, &global, camera_cull.commands(), None)?;
        let visibility_passes = decoupled_enabled.then(|| -> Result<_> { Ok([
            (0..visibility_samples)
                .map(|sample| recorder.record("decoupled visibility", Kind::Visibility(sample), &global, camera_cull.commands(), None))
                .collect::<Result<Vec<_>>>()?,
            if s.plan.transparent { (0..visibility_samples)
                .map(|sample| recorder.record("decoupled transparent fragments", Kind::TransparentFragments(sample), &global, camera_cull.commands(), None))
                .collect::<Result<Vec<_>>>()? } else { Vec::new() },
        ]) }).transpose()?;
        let lighting;
        let controls_bundle;
        {
            let batch = &s.light_plan;
            let batch_uniform = uniform.clone();
            let lights = init(
                d,
                "batch lights",
                &vec![0; if scene_work {batch.capacity().max(1)} else {1} * std::mem::size_of::<Light>()],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let analytic_light_tree = init(
                d, "analytic spatial light tree",
                &vec![0; crate::lights::distribution::node_count(if scene_work {batch.capacity()} else {0}) * std::mem::size_of::<crate::lights::tree::Node>()],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let list_stride = batch.capacity() as u32 + constants::CLUSTER_LIST_HEADER;
            let max_bytes = u64::from(d.limits().max_storage_buffer_binding_size)
                .min(d.limits().max_buffer_size);
            let (grid, tile, bytes) = light_grid(iw, ih, list_stride, max_bytes)?;
            let slices = grid[2];
            let enabled = s.plan.cluster && view_graph.runs(Pass::Clusters);
            let config_data = [
                grid[0],
                grid[1],
                list_stride,
                u32::from(enabled),
                iw,
                ih,
                slices,
                tile,
            ];
            let config = init(
                d,
                "cluster config",
                bytemuck::cast_slice(&config_data),
                wgpu::BufferUsages::UNIFORM,
            );
            let mask = s.transients.buffer(
                d,
                "cluster light lists",
                if enabled { bytes } else { 4 },
                wgpu::BufferUsages::STORAGE,
            );
            let clusters = if enabled {
                let pipeline = r.pipelines.cluster_pipeline.get()
                    .context("incomplete installed cluster plan")?;
                Some((
                    pipeline.clone(),
                    d.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("cluster culling"),
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &[
                            entry(0, batch_uniform.as_entire_binding()),
                            entry(1, lights.as_entire_binding()),
                            entry(2, config.as_entire_binding()),
                            entry(3, mask.as_entire_binding()),
                        ],
                    }),
                    grid,
                ))
            } else {
                None
            };
            let global = make_global(&batch_uniform, &lights, &config, &mask, &objects, Some(&analytic_light_tree));
            controls_bundle = recorder.record("opaque controls plan", Kind::Controls, &global, camera_cull.commands(), None)?;
            forward_global = global;
            lighting = ViewLighting {
                active: scene_work,
                uniform: batch_uniform,
                lights,
                analytic_light_tree,
                cluster_config: config,
                cluster_lights: mask,
                clusters,
            };
        }
        let control_materials = frame_materials.as_ref().map_or_else(|| s.material_table.records(), |m| &m.records);
        let sequence_copy = (!capture
            && dependencies.color
            && s.render.settings.integrator.denoiser().is_some_and(|d| d.sequence)
            && (!s.render.compositor.is_empty() || s.has_catchers))
            .then(|| crate::compositor::dependencies(&s.compositor, &s.render.compositor).0);
        let mut targets = Targets::new(s, r, internal, aov_bytes, catcher_scratch_stride, has_denoise_guides, &uniform, &lighting.lights,
            control_materials, &view_graph, &mut work, capture_owner, sequence_copy)?;
        let fixed_camera = match &desc.kind {
            crate::views::ViewKind::Image { render, .. } => Some(render.camera),
            _ => None,
        };
        let decoupled = visibility_passes.zip(fragments).map(|(passes, fragments)| passes::decoupled::View::new(s, r, settings, &view_graph, exposure_samples, fixed_camera, [iw, ih], visibility.as_ref().unwrap(), &mut targets, passes, fragments, deforms,
            [forward_global.clone(), recorder.material_bind.clone(), shadow_bind.clone()],frame_materials.as_ref().map(|m|&m.shader_errors),shared.rays.and_then(|r|r.emitter_weights.as_ref().map(|w|&w.buffer)), !capture)).transpose()?;
        let lighting_resolved=decoupled.as_ref().is_some_and(|v|v.lighting_resolved);
        let subsurface = if view_graph.runs(Pass::SubsurfaceDiffuse) {
            let visibility=decoupled.as_ref().context("subsurface visibility")?;
            Some(passes::subsurface::Resources::new(s, r, internal, settings.settings.samples, &uniform, &targets.resolved, &targets.post_ambient, &visibility.slots, &frame_materials.as_ref().unwrap_or_else(||s.material_table.shared_frame()).shader_errors, &visibility.subsurface_records, visibility.refraction_source.as_ref(), &mut work)?)
        } else {
            None
        };
        // Ray reflections shade unseen hits with this view's lights.
        let reflections_ready = s.reflections_ready();
        let reflections = passes::reflections::Resources::new(
            d,
            s,
            iw,
            ih,
            decoupled.as_ref(),
            &targets.post_ambient,
            &targets.resolved,
            &lighting.uniform,
            &lighting.lights,
            &lighting.analytic_light_tree,
            objects,
            &lighting.cluster_config,
            &lighting.cluster_lights,
            shared.rays,
            shared
                .materials
                .as_ref()
                .map_or_else(|| s.material_table.bind(), |m| &m.bind),
            &frame_materials.as_ref().unwrap_or_else(|| s.material_table.shared_frame()).shader_errors,
            view_graph.runs(Pass::Reflections) && reflections_ready,
            !capture,
            &mut work,
        )?;
        let transparent_bundles = transparent_bundles(&recorder, &forward_global, transparent_indirect.as_ref())?;
        // While feature variants compile in the background, keep what re-recording
        // the shading bundles needs; the first frame after they land switches.
        let recording = Rerecord {
            fragments: fragments_bind.clone(),
            fragments_geometry: fragments_geometry.clone(),
            shadow_bind: shadow_bind.clone(),
            compute: shared.compute.cloned(),
            point_commands: shared.point_commands.cloned(),
            subset: subset.map(|s| (s.draws.clone(), s.objects.clone())),
            deforms: deforms.to_vec(),
            material_bind: recorder.material_bind.clone(),
            forward: forward_global,
        };
        let rerecord=(!s.variants_ready()).then_some(recording);
        let ao_guides = decoupled.as_ref().map(|v| (&v.receivers, &v.normals));
        let gi_ready = s.gi_ready();
        let ao = passes::ao::Resources::new(
            s, d, &lighting.uniform,
            ao_guides, [targets.resolved.texture().width(), targets.resolved.texture().height()], &targets.post_ambient, &targets.diffuse_response,
            shared.rays, &lighting.lights, Some(&lighting.analytic_light_tree), objects, &lighting.cluster_config, &lighting.cluster_lights,
            frame_materials.as_ref().map_or_else(|| s.material_table.bind(), |m| &m.bind), visibility_samples, view_graph.runs(Pass::Ao) && gi_ready, !capture, &mut work,
        )?;
        let (mut post, output_bind) = passes::resolve::Resources::new(
            s,
            r,
            &lighting.uniform,
            ao_guides,
            &lighting.lights,
            &lighting.analytic_light_tree,
            &lighting.cluster_config,
            &lighting.cluster_lights,
            frame_materials
                .as_ref()
                .map_or_else(|| s.material_table.records(), |m| &m.records),
            objects,
            &targets,
            &reflections,
            &ao,
            &output,
            plane_layout,
            exposure_samples,
            shared.rays,
            frame_materials.as_ref().unwrap_or_else(||s.material_table.shared_frame()),
            frame_materials.as_ref().map(|m| &m.shader_errors),
            &mut work,
            desc,
            &settings.compositor,
            settings.settings.integrator.denoiser().filter(|_|!lighting_resolved),
            settings.settings.reconstruct || lighting_resolved,
            &view_graph,
            dependencies,
        )?;
        if let Some(stage) = &mut post.denoiser {
            let mut feedback = Vec::new();
            if let Some(materials) = frame_materials {
                // Fatal diagnostics and evaluation demand; the intervening
                // detail and nonfatal continuation warning are not rejections.
                feedback.push((materials.shader_errors.clone(), 0..4));
                feedback.push((materials.shader_errors.clone(), 12..16));
            }
            if let Some(view) = &decoupled {
                feedback.push((view.overflow.clone(), 4..8));
                feedback.push((view.fragments.buffer.clone(), 4..8));
            }
            stage.set_rejection_feedback(r, feedback);
        }
        let aov_resolve=if view_graph.runs(Pass::AovResolve) {crate::aov::Resolve::new(s,r,&uniform,&targets.aov_values,&post.pixels,[w,h],[iw,ih],aov_base)?} else {None};
        let crypto = if let (Some(sample_plane), Some(output_plane)) = (plane_layout.crypto_sample_base, plane_layout.crypto_base)
            && view_graph.runs(Pass::CryptoResolve)
        {
            crate::cryptomatte::CryptoPass::new(s, r, &uniform, &post.pixels, [w, h], sample_plane, output_plane)?
        } else {
            None
        };
        let publication = if let crate::views::ViewKind::Image { render, .. } = &desc.kind {
            // Native Metal does not expose StructuredBuffer.GetDimensions.
            let settings = init(d, "render image publication offset",
                bytemuck::cast_slice(&[(post.invalid_bitmap.start / 4) as u32, 0, 0, 0]),
                wgpu::BufferUsages::UNIFORM);
            Some(d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("render image publication"),
                layout: &render.pipeline.get_bind_group_layout(0),
                entries: &[
                    entry(0, post.pixels.as_entire_binding()),
                    entry(1, wgpu::BindingResource::TextureView(&render.level_zero)),
                    entry(2, settings.as_entire_binding()),
                ],
            }))
        } else {
            None
        };
        let sequence_compositor = sequence_copy.and_then(|deps| {
            crate::compositor::SequenceTargets::new(s, deps, &targets, &post, [w, h])
        });
        #[cfg(test)]
        let path_targets = (!r.noop() && view_graph.runs(Pass::Path)).then(|| targets.clone());
        let _ = (plane_layout, dependencies);
        let Targets {
            depth,
            ids,
            normals,
            motion,
            ambient,
            denoising_albedo,
            #[cfg(any(test, feature = "test-support"))]
            catcher,
            ..
        } = targets;
        let bundles = ShadingBundles {
            controls: controls_bundle,
            transparent: transparent_bundles,
        };
        let (variants, pending_bundles) = match rerecord {
            Some(inputs) => (Default::default(), Some((bundles, inputs))),
            None => (std::sync::OnceLock::from(bundles), None),
        };
        let result = View {
            #[cfg(test)]
            path_targets,
            diagnostic_name: match &desc.kind {
                crate::views::ViewKind::Camera(_) => "camera".into(),
                crate::views::ViewKind::Image { name, .. } => format!("image:{name}"),
            },
            decoupled,
            camera_cull,
            aov_resolve,
            crypto,
            has_catchers: s.has_catchers,
            light_groups: if light_group_count > 0 { desc.light_groups.names.clone() } else { Vec::new() },
            #[cfg(any(test, feature = "test-support"))]
            catcher_scratch_bytes: catcher.size(),
            crypto_types: if crypto_type_count > 0 { s.cryptomatte.types.clone() } else { Vec::new() },
            crypto_levels,
            aovs: s.render.aovs.iter().cloned().chain(s.has_catchers.then(||vork_scene::v2::Aov {name:"shadow_catcher".into(),kind:vork_scene::v2::AovType::Color})).collect(),
            variants,
            subsurface,
            pending_bundles: std::sync::Mutex::new(pending_bundles),
            float_output,
            uniform: uniform,
            depth: depth,
            ids: ids,
            normals: normals,
            motion: motion,
            ambient: ambient,
            denoising_albedo,
            depth_bundle: depth_bundle,
            transparent_instances: transparent_instances,
            transparent_indirect: transparent_indirect,
            post: post,
            sequence_compositor,
            publication,
            steps: view_graph.record(!capture, work)?,
            graph: view_graph,
            width: w,
            height: h,
            internal,
            gi_ready,
            reflections_ready,
            lighting,
        };
        let recorded = std::sync::Arc::new(result);
        Ok(Self {
            queries: queries.clone(),
            reports_frame_timing: !capture,
            recorded,
            output_bind,
            output,
            write_color: !capture,
            color_enabled: true,
            readback_outputs: if capture {
                ReadbackOutputs {
                    float: FloatOutputs {
                        color: true,
                        ..FloatOutputs::NONE
                    },
                    ..Default::default()
                }
            } else {
                ReadbackOutputs::ALL
            },
            sample_index: 0,
            sample_batch_count: 1,
            sample_count: exposure_samples as usize,
            sequence_budget: None,
            visibility_samples,
            nominal_sample: false,
            composite_shutter: [0.; 4],
            composite_steps: 1,
            stop_still: None,
            realtime: Default::default(),
            path_ready_mask: s.path.as_ref().map_or(!0u64, |p| p.ready_stage_mask()),
            transparent_order,
            transparent_runs: Vec::new(),
        })
    }
}

/// Owned recorder inputs for the one-time switch from superset to variant pipelines.
#[derive(Clone)]
pub(crate) struct Rerecord {
    fragments: Option<wgpu::BindGroup>,
    fragments_geometry: Option<wgpu::BindGroup>,
    compute: Option<wgpu::Buffer>,
    point_commands: Option<wgpu::Buffer>,
    subset: Option<(Vec<bool>, Vec<bool>)>,
    deforms: Vec<Option<EvaluatedGeometry>>,
    material_bind: wgpu::BindGroup,
    shadow_bind: wgpu::BindGroup,
    forward: wgpu::BindGroup,
}
pub(crate) struct ShadingBundles {
    pub controls: wgpu::RenderBundle,
    /// Each transparent draw's controls bundle (the shade blends its colour).
    pub transparent: Vec<Option<wgpu::RenderBundle>>,
}
fn transparent_bundles(
    recorder: &crate::bundles::Recorder,
    global: &wgpu::BindGroup,
    indirect: Option<&wgpu::Buffer>,
) -> Result<Vec<Option<wgpu::RenderBundle>>> {
    // Each finished bundle retains device-sized resource trackers, even when empty.
    if recorder.transparent_instances.is_none() {
        return Ok(Vec::new());
    }
    let s = recorder.s;
    (0..s.draws.len())
        .map(|i| s.plan.draws[i].transparent.then(|| recorder.record("transparent controls", crate::bundles::Kind::TransparentControls, global, indirect, Some(i))).transpose())
        .collect()
}
/// Warm views borrow the published bundles without a lock. Only cold fallback
/// draws hold a guard, until the one-time switch releases their old bundles.
pub(crate) enum BundleRef<'a> {
    Ready(&'a ShadingBundles),
    Cold(std::sync::MutexGuard<'a, Option<(ShadingBundles, Rerecord)>>),
}
impl std::ops::Deref for BundleRef<'_> {
    type Target = ShadingBundles;
    fn deref(&self) -> &ShadingBundles {
        match self {
            Self::Ready(bundles) => bundles,
            Self::Cold(pending) => &pending.as_ref().expect("cold view bundles").0,
        }
    }
}
impl View {
    pub(crate) fn indirect_mode(&self, enabled: bool) -> f32 {
        if enabled && self.graph.runs(crate::graph::Pass::Ao) && self.decoupled.as_ref().is_some_and(|v|v.spatial_lighting) {
            vork_slang::registry::CAMERA_INDIRECT_PER_SLOT as f32
        } else {f32::from(enabled)}
    }

    pub(crate) fn bundles(&self) -> BundleRef<'_> {
        if let Some(ready) = self.variants.get() {
            return BundleRef::Ready(ready);
        }
        let pending = self.pending_bundles.lock().expect("view variants poisoned");
        if pending.is_none() {
            return BundleRef::Ready(self.variants.get().expect("published view bundles"));
        }
        BundleRef::Cold(pending)
    }
    pub(crate) fn variants_pending(&self) -> bool {
        self.variants.get().is_none()
    }
    pub(crate) fn refresh_variants(&self, s: &InstalledScene, r: &Renderer, geometry: &crate::pipelines::GeometrySnapshot) -> Result<()> {
        if !self.variants_pending() || !s.variants_ready() {
            return Ok(());
        }
        let mut pending = self.pending_bundles.lock().expect("view variants poisoned");
        let Some((_, p)) = pending.as_ref() else {
            return Ok(());
        };
        let recorder = crate::bundles::Recorder {
            geometry,
            shadow_bind: &p.shadow_bind,
            graph: &self.graph,
            camera_instances: Some(&self.camera_cull.instances),
            transparent_instances: self.transparent_instances.as_ref(),
            compute: p.compute.as_ref(),
            point_commands: p.point_commands.as_ref(),
            included: p.subset.as_ref().map(|s| s.0.as_slice()),
            included_objects: p.subset.as_ref().map(|s| s.1.as_slice()),
            fibre_capture: None,
            visibility: None,
            fragments: p.fragments.as_ref(),
            fragments_geometry: p.fragments_geometry.as_ref(),
            material_bind: &p.material_bind,
            s,
            deforms: &p.deforms,
            r,
        };
        use crate::bundles::Kind;
        let controls = recorder.record("opaque controls plan", Kind::Controls, &p.forward, self.camera_cull.commands(), None)?;
        let transparent = transparent_bundles(&recorder, &p.forward, self.transparent_indirect.as_ref())?;
        let _ = self.variants.set(ShadingBundles {
            controls,
            transparent,
        });
        // The completed set replaces the fallback and its recorder inputs.
        pending.take();
        Ok(())
    }
}

pub(crate) fn global(
    s: &InstalledScene,
    d: &wgpu::Device,
    uniform: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    config: &wgpu::Buffer,
    mask: &wgpu::Buffer,
    object_buffer: &wgpu::Buffer,
    points: &wgpu::Buffer,
    tree: Option<&wgpu::Buffer>,
) -> wgpu::BindGroup {
    let empty_tree = tree.is_none().then(|| init(d, "empty analytic tree", bytemuck::bytes_of(&crate::lights::tree::Node::zeroed()), wgpu::BufferUsages::STORAGE));
    let tree = tree.or(empty_tree.as_ref()).expect("analytic tree binding");
    d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("frame bindings"),
        layout: &s.pipelines.global_layout,
        entries: &[
            entry(0, uniform.as_entire_binding()),
            entry(1, object_buffer.as_entire_binding()),
            entry(11, points.as_entire_binding()),
            entry(10, tree.as_entire_binding()),
            entry(2, lights.as_entire_binding()),
            entry(7, config.as_entire_binding()),
            entry(8, mask.as_entire_binding()),
            entry(
                3,
                wgpu::BindingResource::TextureView(&s.environment.specular),
            ),
            entry(4, wgpu::BindingResource::Sampler(&s.environment.sampler)),
            entry(
                5,
                wgpu::BindingResource::TextureView(&s.environment.diffuse),
            ),
            entry(6, wgpu::BindingResource::TextureView(&s.environment.brdf)),
            entry(
                9,
                wgpu::BindingResource::TextureView(&s.scattering_fits),
            ),
        ],
    })
}

/// Raster attachments and resolved controls of one view, backed by the installed
/// scene's shared transients.
#[derive(Clone)]
pub(crate) struct Targets {
    pub depth: wgpu::TextureView,
    pub resolved: wgpu::TextureView,
    pub aov_values: wgpu::Buffer,
    pub coverage: Option<passes::coverage::Coverage>,
    pub catcher: wgpu::Buffer,
    pub nonfinite: wgpu::Buffer,
    pub ids: wgpu::TextureView,
    pub motion: wgpu::TextureView,
    pub normals: wgpu::TextureView,
    pub ambient: wgpu::TextureView,
    pub denoising_albedo: Option<wgpu::TextureView>,
    pub denoising_guides: Option<wgpu::Buffer>,
    pub post_depth: wgpu::TextureView,
    pub post_ids: wgpu::TextureView,
    pub diffuse_response: wgpu::Buffer,
    pub post_normals: wgpu::TextureView,
    pub post_ambient: wgpu::TextureView,
    pub post_motion: wgpu::TextureView,
}
impl Targets {
    fn new(
        s: &InstalledScene,
        r: &Renderer,
        resolution: [u32; 2],
        aov_bytes: u64,
        catcher_scratch_stride: u32,
        export_denoise_guides: bool,
        uniform: &wgpu::Buffer,
        lights: &wgpu::Buffer,
        material_words: &wgpu::Buffer,
        graph: &crate::graph::Graph,
        recorder: &mut crate::graph::Recorder,
        capture_owner: Option<&str>,
        sequence_copy: Option<crate::compositor::Dependencies>,
    ) -> Result<Self> {
        use crate::graph::Pass;
        let d = &r.device;
        let [w, h] = resolution;
        let buffer = |label: &str, size, usage| {
            let owned;
            let label = if let Some(owner) = capture_owner {
                owned = format!("{owner}: {label}"); owned.as_str()
            } else { label };
            s.transients.buffer(d,label,size,usage)
        };
        let copy_buffer = |needed: bool| {
            if needed {
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST
            } else {
                wgpu::BufferUsages::empty()
            }
        };
        let nonfinite=s.transients.buffer(d,"nonfinite output diagnostics",(vork_slang::registry::NONFINITE_WORDS*4) as u64,wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC|wgpu::BufferUsages::COPY_DST);
        let catcher=buffer("catcher radiance sums",
            if catcher_scratch_stride > 0 && graph.runs(Pass::Path) {u64::from(w)*u64::from(h)*u64::from(catcher_scratch_stride)*16}
            else {48},wgpu::BufferUsages::STORAGE | copy_buffer(sequence_copy.is_some_and(|deps| deps.catcher || (s.has_catchers && deps.beauty))));
        let aov_values=buffer("AOV resolved",if graph.uses("AOV resolved") {aov_bytes} else {16},wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | copy_buffer(sequence_copy.is_some_and(|deps| deps.aovs)));
        let samples = s.pipelines.raster_samples;
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let view = |label, format, samples, usage| {
            let (tw,th)=if graph.uses(label) || label=="denoising albedo 4x" {(w,h)} else {(1,1)};
            s.transients
                .target(d, label, tw, th, samples, format, usage)
                .create_view(&Default::default())
        };
        let depth = view(
            "depth 4x",
            wgpu::TextureFormat::Depth32Float,
            samples,
            usage,
        );
        let resolved = view(
            "HDR resolved",
            wgpu::TextureFormat::Rgba32Float,
            1,
            usage | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::STORAGE_BINDING,
        );
        let ids = view("ID 4x", wgpu::TextureFormat::Rgba32Uint, samples, usage);
        let motion = view(
            "screen motion 4x",
            wgpu::TextureFormat::Rgba16Float,
            samples,
            usage,
        );
        let normals = view(
            "world normals 4x",
            wgpu::TextureFormat::Rgba16Float,
            samples,
            usage,
        );
        let ambient = view(
            "ambient 4x",
            wgpu::TextureFormat::Rgba16Float,
            samples,
            usage,
        );
        let denoising_albedo = (s.pipelines.denoise && graph.runs(Pass::Forward)).then(|| {
            view(
                "denoising albedo 4x",
                wgpu::TextureFormat::Rgba32Float,
                samples,
                usage,
            )
        });
        let control_view = |label, format, copy: bool| {
            let copy_usage = if copy {
                wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST
            } else {
                wgpu::TextureUsages::empty()
            };
            view(
                label,
                format,
                1,
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | copy_usage,
            )
        };
        let post_depth = control_view("resolved depth", wgpu::TextureFormat::Rg32Float, sequence_copy.is_some_and(|deps| deps.depth));
        let post_ids = control_view("resolved IDs", wgpu::TextureFormat::R32Uint, sequence_copy.is_some_and(|deps| deps.ids));
        // Only raster indirect replacement consumes the exact three-channel
        // response. All other plans bind one unused RGB record.
        let diffuse_response = buffer( "indirect diffuse response",
            if graph.runs(Pass::Ao) {u64::from(w)*u64::from(h)*12} else {12},
            wgpu::BufferUsages::STORAGE);
        let post_normals = control_view("resolved normals", wgpu::TextureFormat::Rgba16Float, sequence_copy.is_some_and(|deps| deps.normals));
        // The subsurface correction adds to the resolved ambient as an attachment.
        let post_ambient = view("resolved ambient", pipelines::resolved_ambient_format(samples), 1,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT);
        let denoising_guides = ((s.pipelines.denoise && ((graph.runs(Pass::Path) && graph.runs(Pass::Denoise)) || graph.runs(Pass::Controls))) || (export_denoise_guides && graph.runs(Pass::Path))).then(|| buffer( "denoising guides", u64::from(w)*u64::from(h)*32, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST));
        let post_motion = control_view("resolved motion", wgpu::TextureFormat::Rgba16Float, sequence_copy.is_some_and(|deps| deps.motion));
        if graph.runs(crate::graph::Pass::Controls) {
        let control_resolve = s.pipelines.control_resolve_pipeline.get()
            .context("scheduled controls pass has no installed control-resolve pipeline")?;
        let mut control_entries = vec![
                entry(0, wgpu::BindingResource::TextureView(&depth)),
                entry(1, wgpu::BindingResource::TextureView(&ids)),
                entry(2, wgpu::BindingResource::TextureView(&normals)),
                entry(3, wgpu::BindingResource::TextureView(&ambient)),
                entry(4, wgpu::BindingResource::TextureView(&motion)),
                entry(5, wgpu::BindingResource::TextureView(&post_depth)),
                entry(6, wgpu::BindingResource::TextureView(&post_ids)),
                entry(7, wgpu::BindingResource::TextureView(&post_normals)),
                entry(8, wgpu::BindingResource::TextureView(&post_ambient)),
                entry(9, wgpu::BindingResource::TextureView(&post_motion)),
                entry(10, uniform.as_entire_binding()),
                entry(11, lights.as_entire_binding()),
                entry(12, material_words.as_entire_binding()),
            ];
        if let (Some(albedo), Some(guides)) = (&denoising_albedo, &denoising_guides) {
            control_entries.push(entry(13, wgpu::BindingResource::TextureView(albedo)));
            control_entries.push(entry(14, guides.as_entire_binding()));
        }
        let control_resolve_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("control resolve"),
            layout: &control_resolve.get_bind_group_layout(0),
            entries: &control_entries,
        });
        recorder.compute(
            crate::graph::Pass::Controls,
            "resolve controls once",
            "controls",
            false,
            vec![
                crate::graph::Dispatch::new(
                    control_resolve,
                    control_resolve_bind,
                    [w.div_ceil(8), h.div_ceil(8), 1],
                )
                .all_targets(),
            ],
        );
        }
        Ok(Self {
            depth,
            resolved,
            aov_values, coverage:None, catcher, nonfinite,
            ids,
            motion,
            normals,
            ambient,
            denoising_albedo,
            denoising_guides,
            post_depth,
            post_ids, diffuse_response,
            post_normals,
            post_ambient,
            post_motion,
        })
    }
}

// Coarsen the installed grid to fit the device, retaining every light in every
// list. Small batches and large images use the same culling path.
fn light_grid(
    width: u32,
    height: u32,
    stride: u32,
    max_bytes: u64,
) -> Result<([u32; 3], u32, u64)> {
    ensure!(
        u64::from(stride) * 4 <= max_bytes,
        crate::gpu_memory::device_limit("one cluster light list", format_args!("{} bytes",u64::from(stride)*4), format_args!("{max_bytes} bytes"), "reduce light count")
    );
    let mut tile = constants::CLUSTER_TILE_PIXELS;
    let mut slices = constants::CLUSTER_DEPTH_SLICES;
    loop {
        let grid = [width.div_ceil(tile), height.div_ceil(tile), slices];
        let bytes =
            u64::from(grid[0]) * u64::from(grid[1]) * u64::from(slices) * u64::from(stride) * 4;
        if bytes <= max_bytes {
            return Ok((grid, tile, bytes));
        }
        if grid[0] > 1 || grid[1] > 1 {
            tile *= 2;
        } else {
            slices = (slices / 2).max(1);
        }
    }
}

#[cfg(test)]
mod path_guide_tests {
    use super::*;
    use serde_json::json;

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn photon_launch_preserves_camera_film() -> Result<()> {
        let mut renderer = crate::test_renderer()?;
        renderer.test_path_launches = Some(std::sync::Mutex::new(crate::graph::TestPathLaunches {
            max_rays: 64, ..Default::default()
        }));
        for energy in [0, 1] {
            let (positions, indices) = crate::modelling::box_columns([2.; 3]);
            let mut scene: vork_scene::Scene = vork_scene::v2::from_test_value(json!({
                "version":2, "render":{"resolution":[8,8], "background":"environment",
                    "settings":{"integrator":"path","samples":1,"denoiser":null}},
                "programs":{"world":{"source":"struct Inputs {}; float3 environment(EnvironmentContext c, Inputs i) { return float3(2., 3.+c.direction.y, 4.); }"}},
                "materials":{"world":{"program":"world"},"glass":{"inputs":{"transmission_weight":1,"specular_roughness":0}},
                    "matte":{"inputs":{"base_color":[0.5,0.5,0.5],"specular_weight":0}}},
                "geometry":{"box":{"attributes":{"POSITION":{"type":"vec3","data":positions}},"indices":{"type":"u32","data":indices}}},
                "nodes":[{"type":"camera"},
                    {"type":"mesh","geometry":"box","translation":[0,0,-4],"materials":["glass"]},
                    {"type":"mesh","geometry":"box","translation":[0,-3,-4],"materials":["matte"]},
                    {"type":"light","shape":"environment","material":"world"},
                    {"type":"light","shape":"sun","energy":energy}]
            }))?;
            let vork_scene::v2::Integrator::Path(path) = &mut scene.render.settings.integrator else { unreachable!() };
            path.quality.caustics.photon = true;
            let scene = renderer.install(scene, Path::new("."))?;
            let mut slot = scene.create_frame_slot(&renderer, ReadbackPrecision::Float)?;
            let film = slot.view.path_targets.as_ref().context("path targets")?.resolved.texture().clone();
            let observation = renderer.test_path_launches.as_ref().unwrap();
            observation.lock().unwrap().film = Some(film);
            slot.submit_outputs(&scene, &renderer, 0., ReadbackOutputs {
                float: FloatOutputs { color: true, ..FloatOutputs::NONE }, ..Default::default()
            })?;
            slot.collect(&renderer)?;
            let mut launches = observation.lock().unwrap();
            eprintln!("sun energy {energy}, primary widths {:?}, film {:?}", launches.published, launches.film_pixels);
            let [before, after] = launches.film_pixels[0];
            assert_eq!(before, after, "light pass wrote the camera environment");
            assert_eq!(launches.published, [if energy == 0 {0} else {64}, 64], "primary widths for light and eye passes");
            launches.published.clear();
            launches.film_pixels.clear();
        }
        Ok(())
    }

    fn render_guides(renderer: &Renderer, document: &serde_json::Value, time: f32) -> Result<Vec<[f32; 4]>> {
        let scene = crate::test_scene(document.clone(), Path::new("."))?;
        let mut installed = renderer.install_media_for_test(scene, Path::new("."))?;
        let mut slot = installed.create_frame_slot(renderer, Default::default())?;
        installed.render_frame(renderer, &mut slot, time)?;

        let guides = slot.view.path_targets.as_ref().context("path targets")?
            .denoising_guides.as_ref().context("OIDN guides")?;
        let readback = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("OIDN guide readback"),
            size: guides.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(guides, 0, &readback, 0, guides.size());
        let (send, receive) = std::sync::mpsc::channel();
        encoder.map_buffer_on_submit(&readback, wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        let submission = renderer.queue.submit([encoder.finish()]);
        renderer.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission), timeout: None,
        })?;
        receive.recv()??;
        let mapped = readback.get_mapped_range(..);
        Ok(bytemuck::cast_slice(&mapped).to_vec())
    }

    #[test]
    #[ignore = "requires supported GPU, pinned Slang and OIDN; set VORK_GPU_TESTS=1"]
    fn empty_medium_carrier_preserves_oidn_guides() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let mut document = json!({
            "version": 2,
            "render": {
                "resolution": [32, 24], "background": [0.2, 0.3, 0.4],
                "settings": {"integrator": "path", "samples": 8, "denoiser": {}}
            },
            "materials": {
                "receiver": {"inputs": {"base_color": [0.5, 0.25, 0.125]}},
                "puff": {"program": {"source": r#"
                    import vork;
                    struct Inputs {}
                    MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
                        MediumCoefficients m;
                        if (ctx.time > 1.) m.scattering = float3(saturate(ctx.position.x));
                        return m;
                    }
                "#}, "extinction_majorant": 2.6}
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 4]},
                {"type": "mesh", "name": "receiver", "geometry": {
                    "attributes": {"POSITION": {"type": "vec3", "data": [
                        [-0.75, -0.75, 0], [0.75, -0.75, 0], [0.75, 0.75, 0], [-0.75, 0.75, 0]
                    ]}},
                    "indices": {"type": "u32", "data": [0, 1, 2, 0, 2, 3]}
                 },
                 "materials": ["receiver"], "translation": [0.65, 0, -1.5]},
                {"type": "mesh", "name": "carrier", "geometry": {"std": "sphere", "radius": 1},
                 "materials": ["puff"]}
            ]
        });
        let mut control = document.clone();
        control["nodes"].as_array_mut().unwrap().pop();
        let without_carrier = render_guides(&renderer, &control, 0.)?;
        assert!(without_carrier.chunks_exact(2).any(|pixel| pixel[0][3] == 0.));
        assert!(without_carrier.chunks_exact(2).any(|pixel| pixel[1][2] > 0.));
        // Keep the authored default (125/12 seconds) as well as the old favorable split
        // and a shot where the first half includes both empty and scattering samples.
        for duration in [None, Some(2), Some(4)] {
            if let Some(duration) = duration {
                document["render"]["duration"] = duration.into();
            }
            let with_carrier = render_guides(&renderer, &document, 0.)?;
            assert_eq!(with_carrier.len(), without_carrier.len());
            for (index, (with, without)) in with_carrier.iter().zip(&without_carrier).enumerate() {
                // Parallel direct guide accumulation (and packed direct guides when no medium is
                // installed) preserves exact sample coverage and guide values up to atomic
                // summation / fixed-point packing tolerance.
                assert_eq!(with[3], without[3], "duration {duration:?}, pixel {} guide {} coverage", index / 2, index % 2);
                for c in 0..3 {
                    assert!(
                        (with[c] - without[c]).abs() <= 5e-3,
                        "duration {duration:?}, pixel {} guide {} channel {c}: with={with:?} without={without:?}",
                        index / 2, index % 2,
                    );
                }
            }
        }
        let scattering = render_guides(&renderer, &document, 2.)?;
        assert!(scattering.chunks_exact(2).zip(without_carrier.chunks_exact(2))
            .any(|(with, without)| with[0][3] == 1. && without[0][3] == 0.));
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU, pinned Slang and OIDN; set VORK_GPU_TESTS=1"]
    fn escaping_absorbing_medium_keeps_oidn_coverage() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let mut document = json!({
            "version": 2,
            "render": {
                "resolution": [16, 16], "background": "environment",
                "settings": {"integrator": "path", "samples": 1, "denoiser": {}}
            },
            "materials": {
                "pocket": {"program": {"source": r#"
                    import vork;
                    struct Inputs {}
                    MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
                        MediumCoefficients m;
                        m.absorption = float3(0.12 + 0.07 * saturate(ctx.position.x), 0.08, 0.04);
                        return m;
                    }
                "#}, "extinction_majorant": 0.2}
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 4],
                 "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 0.5}}},
                {"type": "light", "shape": "environment", "color": [1, 0.65, 0.4], "energy": 2},
                {"type": "mesh", "name": "carrier", "geometry": {"std": "sphere", "radius": 1},
                 "materials": ["pocket"]}
            ]
        });
        let guides = render_guides(&renderer, &document, 0.)?;
        assert_eq!(guides.len(), 16 * 16 * 2);
        for (pixel, guide) in guides.chunks_exact(2).enumerate() {
            assert_eq!(guide[0], [0., 0., 0., 1.], "pixel {pixel} albedo and coverage");
            assert_eq!(guide[1], [0.; 4], "pixel {pixel} normal");
        }

        document["render"]["settings"]["denoiser"] = serde_json::Value::Null;
        let render_raw = |document: &serde_json::Value| -> Result<Vec<[f32; 4]>> {
            let scene = crate::test_scene(document.clone(), Path::new("."))?;
            let mut installed = renderer.install_media_for_test(scene, Path::new("."))?;
            let mut slot = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
            installed.render_frame(&renderer, &mut slot, 0.)?.linear_rgba.context("linear RGB environment")
        };
        let with_pocket = render_raw(&document)?;
        document["nodes"].as_array_mut().unwrap().pop();
        let environment = render_raw(&document)?;
        let escaped = with_pocket.iter().zip(&environment).filter(|(pocket, sky)| {
            sky[0] > 0. && pocket[..3] == sky[..3]
        }).count();
        assert!(escaped > 0 && escaped < environment.len(), "{escaped} unmodified environment samples");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU, pinned Slang and OIDN; set VORK_GPU_TESTS=1"]
    fn participating_media_write_volume_albedo_and_attenuate_surface_guides() -> Result<()> {
        let renderer = crate::test_renderer()?;

        // 1. Homogeneous scattering sphere: analytical volume albedo and neutral zero normal.
        let homog = json!({
            "version": 2,
            "render": {
                "resolution": [16, 16], "background": "environment",
                "settings": {"integrator": "path", "samples": 4, "denoiser": {}}
            },
            "materials": {
                "haze": {"program": {"source": r#"
                    import vork;
                    struct Inputs {}
                    MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
                        MediumCoefficients m;
                        m.scattering = float3(0.6, 0.3, 0.15);
                        m.absorption = float3(0.2, 0.1, 0.05);
                        return m;
                    }
                "#}}
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 4],
                 "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 0.1}}},
                {"type": "light", "shape": "environment", "color": [1, 1, 1], "energy": 1},
                {"type": "mesh", "name": "carrier", "geometry": {"std": "sphere", "radius": 1},
                 "materials": ["haze"]}
            ]
        });
        let homog_guides = render_guides(&renderer, &homog, 0.)?;
        let mut sum_albedo = [0.0_f64; 3];
        let mut sum_cov = 0.0_f64;
        for pixel in homog_guides.chunks_exact(2) {
            assert!((pixel[0][3] - 4.).abs() < 1e-4, "expected 4 samples coverage, got {}", pixel[0][3]);
            sum_cov += pixel[0][3] as f64;
            for c in 0..3 {
                sum_albedo[c] += pixel[0][c] as f64;
                assert!(pixel[1][c].abs() < 1e-5, "volume normal should be neutral zero, got {:?}", pixel[1]);
            }
        }
        let expected = [0.8_f64, 0.4, 0.2].map(|s| 0.75 * (1. - (-s * 2.).exp()));
        for c in 0..3 {
            let got = sum_albedo[c] / sum_cov;
            assert!((got - expected[c]).abs() < 0.05,
                "homogeneous volume albedo ch {c}: got {got}, expected {}", expected[c]);
        }

        // 2. Mixed shot: dense heterogeneous smoke+emission in front of a bright red wall on the
        //    left, with the wall unoccluded on the right. Controls (depth/ids) still resolve behind
        //    the smoke without overwriting the volume's OIDN guides.
        let mixed = json!({
            "version": 2,
            "render": {
                "resolution": [32, 24], "background": "environment",
                "settings": {"integrator": "path", "samples": 16, "denoiser": {}}
            },
            "materials": {
                "wall": {"inputs": {"base_color": [0.9, 0.1, 0.05], "specular_weight": 0}},
                "smoke": {"program": {"source": r#"
                    import vork;
                    struct Inputs {}
                    MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
                        MediumCoefficients m;
                        float d = 1.0 + 0.01 * saturate(ctx.position.x);
                        m.scattering = float3(10.0 * d, 10.0 * d, 10.0 * d);
                        m.emission = float3(0.0, 0.25 * d, 0.0);
                        return m;
                    }
                "#}, "extinction_majorant": 12.0}
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 4],
                 "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 2.0}}},
                {"type": "light", "shape": "environment", "color": [1, 1, 1], "energy": 1},
                {"type": "mesh", "name": "wall", "geometry": {
                    "attributes": {"POSITION": {"type": "vec3", "data": [
                        [-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]
                    ]}},
                    "indices": {"type": "u32", "data": [0, 1, 2, 0, 2, 3]}
                 },
                 "materials": ["wall"], "translation": [0, 0, -2]},
                {"type": "mesh", "name": "plume", "geometry": {"std": "sphere", "radius": 0.65},
                 "materials": ["smoke"], "translation": [-0.7, 0, 0]}
            ]
        });
        let scene = crate::test_scene(mixed, Path::new("."))?;
        let installed = renderer.install_media_for_test(scene, Path::new("."))?;
        let mut slot = installed.create_frame_slot(&renderer, Default::default())?;
        slot.submit_outputs(&installed, &renderer, 0., crate::ReadbackOutputs::ALL)?;
        let frame = slot.collect(&renderer)?;
        let guides = {
            let buf = slot.view.path_targets.as_ref().context("path targets")?
                .denoising_guides.as_ref().context("OIDN guides")?;
            let readback = renderer.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mixed guide readback"),
                size: buf.size(),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = renderer.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(buf, 0, &readback, 0, buf.size());
            let (send, receive) = std::sync::mpsc::channel();
            encoder.map_buffer_on_submit(&readback, wgpu::MapMode::Read, .., move |r| { let _ = send.send(r); });
            let sub = renderer.queue.submit([encoder.finish()]);
            renderer.device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None })?;
            receive.recv()??;
            let mapped = readback.get_mapped_range(..);
            bytemuck::cast_slice::<u8, [f32; 4]>(&mapped).to_vec()
        };
        // Unoccluded wall on right (x=25, y=12): intact red surface albedo and +Z normal.
        let right = (12 * 32 + 25) * 2;
        let rcov = guides[right][3];
        assert!(rcov > 0., "unoccluded surface coverage");
        let ralb = [0, 1, 2].map(|c| guides[right][c] / rcov);
        let rnrm = [0, 1, 2].map(|c| guides[right + 1][c] / rcov);
        assert!((ralb[0] - 0.9).abs() < 0.03 && ralb[1] < 0.15 && ralb[2] < 0.1,
            "unoccluded wall albedo damaged: {ralb:?}");
        assert!(rnrm[2] > 0.98, "unoccluded wall normal damaged: {rnrm:?}");

        // Dense smoke on left (x=7, y=12): bright white+green volume albedo, wall normal occluded.
        let left_px = 12 * 32 + 7;
        let left = left_px * 2;
        let lcov = guides[left][3];
        assert!(lcov > 0., "smoke pixel coverage");
        let lalb = [0, 1, 2].map(|c| guides[left][c] / lcov);
        let lnrm = [0, 1, 2].map(|c| guides[left + 1][c] / lcov);
        assert!(lalb[0] > 0.85 && lalb[1] > 0.9 && lalb[2] > 0.85,
            "dense smoke pixel lost volume albedo (got wall leak?): {lalb:?}");
        assert!(lnrm[2] < 0.1, "dense smoke pixel leaked hidden wall normal: {lnrm:?}");

        // Depth and object-id controls on the smoke pixel still resolve to the wall behind it.
        assert!(frame.depth_u16[left_px] < u16::MAX && frame.ids[left_px] != 0,
            "controls behind scattered smoke were dropped: depth_u16={}, id={}",
            frame.depth_u16[left_px], frame.ids[left_px]);
        Ok(())
    }

}

#[cfg(test)]
mod light_grid_tests {
    use super::*;
    #[test]
    fn large_light_lists_coarsen_without_dropping_entries() {
        for (width, height, stride, limit) in [
            (1920, 1080, 2, 128 << 20),
            (3840, 2160, 4097, 128 << 20),
            (8192, 8192, 65537, 1 << 20),
        ] {
            let (grid, tile, bytes) = light_grid(width, height, stride, limit).unwrap();
            assert_eq!(grid[0], width.div_ceil(tile));
            assert_eq!(grid[1], height.div_ceil(tile));
            assert!(grid[2] >= 1 && bytes <= limit);
            assert_eq!(
                bytes,
                u64::from(grid[0])
                    * u64::from(grid[1])
                    * u64::from(grid[2])
                    * u64::from(stride)
                    * 4
            );
        }
    }

    #[test]
    fn disjoint_views_allocate_only_their_requested_light_groups() -> Result<()> {
        use serde_json::json;
        let renderer = pollster::block_on(Renderer::create(
            DeviceNeeds::ALL,
            DeviceMode::Noop(NoopWork::Check { shaders: false }),
        ))?;
        let document = json!({
            "version": 2,
            "render": {"resolution": [16, 16], "background": [0, 0, 0]},
            "buffers": {
                "p": {"type": "vec3", "data": [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, -2, 0], [2, 2, 0], [-2, 2, 0]]},
                "n": {"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]]}
            },
            "geometry": {"wall": {"attributes": {"POSITION": "p", "NORMAL": "n"}}},
            "programs": {
                "read_group": {"source": "struct Inputs { Image lg; }; float4 composite(CompositeContext c, Inputs i) { return float4(compositor_sample(i.lg, c.uv).rgb, 1.); }"},
                "combine": {"source": "struct Inputs { Image lg; Image a; Image b; Image plain; }; float4 composite(CompositeContext c, Inputs i) { return float4(compositor_sample(i.lg, c.uv).rgb + compositor_sample(i.a, c.uv).rgb + compositor_sample(i.b, c.uv).rgb + compositor_sample(i.plain, c.uv).rgb * 0., 1.); }"}
            },
            "materials": {
                "white": {"program": "std/openpbr", "inputs": {"base_color": [0.8, 0.8, 0.8], "base_weight": 1.0, "specular_weight": 0.0}}
            },
            "images": {
                "key_capture": {
                    "render": {"camera": "cam", "resolution": [16, 16], "background": [0, 0, 0]},
                    "composition": {"compositor": [{"material": {"program": "read_group", "inputs": {"lg": {"channel": "lightgroup:key"}}}}]}
                },
                "fill_capture": {
                    "render": {"camera": "cam", "resolution": [16, 16], "background": [0, 0, 0]},
                    "composition": {"compositor": [{"material": {"program": "read_group", "inputs": {"lg": {"channel": "lightgroup:fill"}}}}]}
                },
                "plain_capture": {
                    "render": {"camera": "cam", "resolution": [16, 16], "background": [0, 0, 0]}
                }
            },
            "composition": {
                "space": "3d",
                "compositor": [{
                    "material": {
                        "program": "combine",
                        "inputs": {
                            "lg": {"channel": "lightgroup:rim"},
                            "a": {"image": "key_capture"},
                            "b": {"image": "fill_capture"},
                            "plain": {"image": "plain_capture"}
                        }
                    }
                }]
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 2]},
                {"type": "mesh", "name": "wall", "geometry": "wall", "materials": ["white"]},
                {"type": "light", "name": "env", "shape": "environment", "energy": 0},
                {"type": "light", "name": "key_light", "shape": "point", "translation": [-0.5, 0, 1.5], "color": [1, 0, 0], "energy": 40, "lightgroup": "key"},
                {"type": "light", "name": "fill_light", "shape": "point", "translation": [0.5, 0, 1.5], "color": [0, 1, 0], "energy": 40, "lightgroup": "fill"},
                {"type": "light", "name": "rim_light", "shape": "point", "translation": [0, 0.5, 1.5], "color": [0, 0, 1], "energy": 40, "lightgroup": "rim"}
            ]
        });
        let mut scene = vork_scene::v2::Scene::from_json(&serde_json::to_vec(&document)?)?;
        scene.render.settings = vork_scene::Profile::load("std/path")?
            .resolve(json!({"samples": 4, "denoise": false}).as_object().unwrap())?;
        let mut options = InstallOptions::default();
        options.readback = ReadbackOutputs {
            float: FloatOutputs { color: true, ..Default::default() },
            ..Default::default()
        };
        let installed = renderer.install_with_options(scene, Path::new("."), options)?;
        let slot = installed.create_frame_slot(&renderer, ReadbackPrecision::Float)?;
        let allocations: std::collections::BTreeMap<String, (Vec<String>, u32, u64)> = slot
            .view_light_group_allocations()
            .into_iter()
            .map(|(name, groups, count, bytes)| (name, (groups, count, bytes)))
            .collect();
        let one_group_scratch = 16u64 * 16 * 16;
        assert_eq!(allocations["camera"], (vec!["rim".to_owned()], 1, one_group_scratch));
        assert_eq!(allocations["image:key_capture"], (vec!["key".to_owned()], 1, one_group_scratch));
        assert_eq!(allocations["image:fill_capture"], (vec!["fill".to_owned()], 1, one_group_scratch));
        assert_eq!(allocations["image:plain_capture"], (Vec::<String>::new(), 0, 48));
        Ok(())
    }
}
