//! Retained AO visibility and tile-local separable reconstruction.
use crate::*;
use wgpu::util::DeviceExt;

#[cfg(test)]
thread_local! {
    static TEST_GI_BUDGET: std::cell::Cell<Option<u32>> = const {std::cell::Cell::new(None)};
    static TEST_GI_LIMIT: std::cell::Cell<Option<u64>> = const {std::cell::Cell::new(None)};
    static TEST_GI_BYTES: std::cell::Cell<u64> = const {std::cell::Cell::new(0)};
    static TEST_GI_CAPTURE_ENABLED: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    static TEST_GI_GUIDE_CAPTURE: std::cell::RefCell<Option<(wgpu::Buffer, u32, u32)>> = const {std::cell::RefCell::new(None)};
}

// Match gi_guide.slang: one float4 per receiver and two per 2x2 tile.
// Width and height are the half-resolution receiver extent.
fn gi_guide_bytes(limits: &wgpu::Limits, width: u32, height: u32) -> Result<u64> {
    let cells = u64::from(width) * u64::from(height);
    let pilots = u64::from(width.div_ceil(2)) * u64::from(height.div_ceil(2));
    let bytes = (cells + 2 * pilots) * 16;
    gpu_memory::storage_binding(limits, "GI independent pilot guide", bytes, "reduce resolution")?;
    Ok(bytes)
}

// Retain complete rows, reusing their records only after every ray batch finishes.
fn accumulation_band(limits: &wgpu::Limits, width: u32, height: u32, budget: u32) -> Result<(u32, u64)> {
    let row = u64::from(width) * constants::GI_QUERY_BYTES;
    gpu_memory::storage_binding(limits, "GI prepared queries: one row", row, "reduce resolution or request fewer samples")?;
    let rows = (limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) / row)
        .min(u64::from(height)).min(u64::from((budget / width).max(1))) as u32;
    let bytes = row * u64::from(rows);
    gpu_memory::storage_binding(limits, "GI prepared queries and accumulation", bytes, "reduce resolution or request fewer samples")?;
    Ok((rows, bytes))
}

// Internal execution control: never changes scene sampling or estimator budgets.
// Metal needs smaller command buffers; retain ordinary grouping elsewhere
// unless the operator explicitly enables the same work limit.
pub(super) fn default_query_budget(backend: wgpu::Backend) -> Option<u32> {
    (backend == wgpu::Backend::Metal).then_some(8192)
}

fn query_budget(backend: wgpu::Backend) -> Result<(Option<u32>, bool)> {
    #[cfg(test)]
    if let Some(budget) = TEST_GI_BUDGET.with(|cap|cap.get()) { return Ok((Some(budget), true)); }
    let budget = match std::env::var("VORK_GI_QUERIES_PER_SUBMISSION") {
        Ok(value) => value.parse::<u32>().context("VORK_GI_QUERIES_PER_SUBMISSION must be a positive integer")?,
        Err(std::env::VarError::NotPresent) => return Ok((default_query_budget(backend), false)),
        Err(error) => return Err(error.into()),
    };
    anyhow::ensure!(budget > 0, "VORK_GI_QUERIES_PER_SUBMISSION must be positive");
    Ok((Some(budget), true))
}

fn query_tiles(width: u32, height: u32, budget: u32) -> Vec<[u32; 4]> {
    let tile_width = width.min(budget);
    let tile_height = (budget / tile_width).min(height);
    let mut tiles = Vec::new();
    for y in (0..height).step_by(tile_height as usize) {
        for x in (0..width).step_by(tile_width as usize) {
            tiles.push([x, y, tile_width.min(width-x), tile_height.min(height-y)]);
        }
    }
    tiles
}

#[derive(Clone)]
struct GiResolveResources {
    layout: wgpu::BindGroupLayout,
    output: wgpu::TextureView,
    incident: wgpu::TextureView,
    demand: wgpu::TextureView,
    accumulation: wgpu::Buffer,
    guide: wgpu::Buffer,
    config: wgpu::Buffer,
    requests: wgpu::Buffer,
    bins: wgpu::Buffer,
    pending: wgpu::Buffer,
}

// Each tile owns a disjoint output rectangle. Stage inputs remain immutable
// until every tile finishes; ray accumulation keeps its original band indices.
#[allow(clippy::too_many_arguments)]
fn tiled_dispatches(
    d: &wgpu::Device, pipeline: &wgpu::ComputePipeline, label: &'static str,
    entries: &[wgpu::BindGroupEntry<'_>], binding: u32, prefix: &[u32],
    extent: [u32; 2], budget: u32, in_workgroups: bool,
    resolve: Option<&GiResolveResources>,
) -> Vec<crate::graph::Dispatch> {
    let [width, height] = extent;
    let tiles = if in_workgroups {
        query_tiles(width.div_ceil(8), height.div_ceil(8), budget).into_iter().map(|[x, y, w, h]| {
            [x*8, y*8, (w*8).min(width-x*8), (h*8).min(height-y*8)]
        }).collect()
    } else {
        query_tiles(width, height, budget)
    };
    let mut words = vec![0u32; tiles.len()*64];
    for (i,tile) in tiles.iter().enumerate() {
        words[i*64..i*64+prefix.len()].copy_from_slice(prefix);
        words[i*64+prefix.len()..i*64+prefix.len()+4].copy_from_slice(tile);
    }
    let parameters = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label), contents: bytemuck::cast_slice(&words), usage: wgpu::BufferUsages::UNIFORM,
    });
    let resolve_bind = resolve.map(|res| {
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("secondary hit wavefront GI resolve"),
            layout: &res.layout,
            entries: &[
                entry(0, wgpu::BindingResource::TextureView(&res.output)),
                entry(1, wgpu::BindingResource::TextureView(&res.incident)),
                entry(2, wgpu::BindingResource::TextureView(&res.demand)),
                entry(3, wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &parameters,
                    offset: 0,
                    size: std::num::NonZeroU64::new((prefix.len() as u64 + 4) * 4),
                })),
                entry(4, res.accumulation.as_entire_binding()),
                entry(5, res.guide.as_entire_binding()),
                entry(6, wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &res.config,
                    offset: 0,
                    size: std::num::NonZeroU64::new(16),
                })),
                entry(7, res.requests.as_entire_binding()),
                entry(8, res.bins.as_entire_binding()),
                entry(9, res.pending.as_entire_binding()),
            ],
        })
    });
    tiles.iter().enumerate().map(|(i,tile)| {
        let mut entries = entries.to_vec();
        entries.iter_mut().find(|entry|entry.binding==binding).unwrap().resource =
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &parameters, offset: i as u64*256,
                size: std::num::NonZeroU64::new((prefix.len() as u64+4)*4),
            });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label), layout: &pipeline.get_bind_group_layout(0), entries: &entries,
        });
        let dispatch = crate::graph::Dispatch::new(pipeline, bind, [tile[2].div_ceil(8),tile[3].div_ceil(8),1]);
        if let Some(res_bind) = &resolve_bind {
            dispatch.with_resolve_bind(res_bind.clone(), i as u32 * 256)
        } else {
            dispatch
        }
    }).collect()
}

pub(crate) struct Resources {
    pub output: wgpu::TextureView,
    pub incident: wgpu::TextureView,
    pub receivers: wgpu::TextureView,
}
impl Resources {
    pub(crate) fn new(
        s: &InstalledScene,
        d: &wgpu::Device,
        uniform: &wgpu::Buffer,
        guides: Option<(&wgpu::TextureView, &wgpu::TextureView)>,
        extent: [u32; 2],
        ambient: &wgpu::TextureView,
        diffuse_response: &wgpu::Buffer,
        rays: Option<&crate::rt::FrameRays>,
        lights: &wgpu::Buffer,
        light_tree: Option<&wgpu::Buffer>,
        objects: &wgpu::Buffer,
        cluster_config: &wgpu::Buffer,
        cluster_lights: &wgpu::Buffer,
        material: &wgpu::BindGroup,
        visibility_samples: u32,
        enabled: bool,
        retain_budget: bool,
        recorder: &mut crate::graph::Recorder,
    ) -> Result<Self> {
        let [w, h] = extent;
        let backend = d.adapter_info().backend;
        let (configured_budget, budget_overridden) = query_budget(backend)?;
        let budget = configured_budget.unwrap_or(u32::MAX);
        let divisor = constants::GI_RESOLUTION_DIVISOR;
        let (iw, ih) = if enabled && s.plan.effects.indirect {
            (w.div_ceil(divisor), h.div_ceil(divisor))
        } else {
            (1, 1)
        };
        let image = |label, width, height, format| {
            s.transients
                .target(
                    d,
                    label,
                    width,
                    height,
                    1,
                    format,
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                )
                .create_view(&Default::default())
        };
        let (aw, ah) = if enabled && s.plan.effects.indirect { (w.div_ceil(divisor), h.div_ceil(divisor)) } else { (1, 1) };
        let raw_ao = image("AO per-sample visibility depth normal", aw, ah, wgpu::TextureFormat::Rgba32Float);
        let incident_image = |label| image(label, iw, ih, wgpu::TextureFormat::Rgba32Float);
        let incident = incident_image("hemisphere per-sample incident radiance");
        // Query selection is shared by both blur axes and every upsampling tap.
        let cell_receivers = image("AO selected receivers", aw, ah, wgpu::TextureFormat::Rgba32Float);
        if enabled && s.plan.effects.indirect {
            let steps = reconstruction_steps(extent);
            let ao_view = image("AO filtered visibility depth normal", aw, ah, wgpu::TextureFormat::Rgba32Float);
            let incident_horizontal = incident_image("hemisphere incident radiance");
            let (receivers, post_normals) = guides.context("AO needs retained slot receivers")?;
            let demand = [
                image("GI demand a", aw, ah, wgpu::TextureFormat::R32Uint),
                image("GI demand b", aw, ah, wgpu::TextureFormat::R32Uint),
            ];
            let (demand_work, demand_ping) = demand_dispatches(
                d, s.pipelines.gi_demand_pipeline.get().context("GI demand pipeline")?,
                uniform, receivers, ambient, diffuse_response, &demand, extent, &steps, budget,
            );
            recorder.compute(crate::graph::Pass::Ao,"GI exact consumer demand","gi demand",false,demand_work);
            if configured_budget.is_some() {recorder.separate_last_every(1);}
            let frame_rays = rays.context("diffuse GI needs the scene TLAS")?;
            let batch=vork_slang::registry::GI_RAY_BATCH;
            let batches=(visibility_samples.max(1)*constants::GI_RAYS_PER_SAMPLE).div_ceil(batch);
            let limits = d.limits();
            #[cfg(test)]
            let limits = TEST_GI_LIMIT.with(|cap| {
                let mut limits=limits;
                if let Some(bytes)=cap.get() {limits.max_storage_buffer_binding_size=bytes;}
                limits
            });
            let (band_rows, accumulation_bytes) = accumulation_band(&limits, aw, ah, budget)?;
            let bands = ah.div_ceil(band_rows);
            let guide_bytes = gi_guide_bytes(&d.limits(), aw, ah)?;
            #[cfg(not(test))]
            let guide_usage = wgpu::BufferUsages::STORAGE;
            #[cfg(test)]
            let guide_usage = if TEST_GI_CAPTURE_ENABLED.with(|enabled| enabled.get()) {
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC
            } else {
                wgpu::BufferUsages::STORAGE
            };
            let guide=s.transients.buffer(d,"GI independent pilot guide",guide_bytes,guide_usage);
            #[cfg(test)]
            if TEST_GI_CAPTURE_ENABLED.with(|enabled| enabled.get()) {
                TEST_GI_GUIDE_CAPTURE.with(|slot| *slot.borrow_mut() = Some((guide.clone(), aw, ah)));
            }
            let accumulation = s.transients.buffer(d, "GI prepared queries and accumulation", accumulation_bytes, wgpu::BufferUsages::STORAGE);
            #[cfg(test)]
            TEST_GI_BYTES.with(|bytes| bytes.set(accumulation.size()));
            let hits = {
                let geometry = frame_rays.hit_bindings();
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("GI hit and accumulation buffers"),
                    layout: &crate::rt::gi_read_layout(d),
                    entries: &[
                        entry(0, wgpu::BindingResource::BufferArray(&geometry)),
                        entry(1, accumulation.as_entire_binding()),
                        entry(2, guide.as_entire_binding()),
                        entry(3, light_tree.context("GI light tree")?.as_entire_binding()),
                    ],
                })
            };
            let source_records=u64::from(bands)*(u64::from(batches)+1);
            anyhow::ensure!(source_records<=d.limits().max_buffer_size/256,
                crate::gpu_memory::device_limit("GI dispatch uniforms", format_args!("{} bytes",source_records*256), format_args!("max_buffer_size={} bytes",d.limits().max_buffer_size), "reduce resolution or samples with --set samples=N"));
            // The equirectangular proposal is bounded by the device's texture extent.
            let environment_size = if s.environment.distribution.is_some() {
                let [width, height] = s.environment.distribution_size;
                width | (height << 16)
            } else { 0 };
            let mut source_words=vec![0u32;source_records as usize*64];
            let topology=s.rays.as_ref().unwrap();
            for band in 0..bands {
                for batch_index in 0..batches {
                    let at=((band*batches+batch_index)*64) as usize;
                    source_words[at..at+4].copy_from_slice(&[topology.emitters,topology.implicit[2],topology.implicit[3],environment_size]);
                    source_words[at+4..at+8].copy_from_slice(&[batch_index*batch,band*band_rows,(ah-band*band_rows).min(band_rows),0]);
                }
            }
            for band in 0..bands {
                let at=((bands*batches+band)*64) as usize;
                source_words[at..at+4].copy_from_slice(&[topology.emitters,topology.implicit[2],topology.implicit[3],environment_size]);
                source_words[at+4..at+8].copy_from_slice(&[0,band*band_rows,(ah-band*band_rows).min(band_rows),1]);
            }
            let sources=crate::init(d,"diffuse source topology",bytemuck::cast_slice(&source_words),wgpu::BufferUsages::UNIFORM);
            let visibility = {
                let frame_rays = rays.context("ray GI needs the scene TLAS")?;
                let tlas = &frame_rays.tlas;
                let installed_rays = s
                    .rays
                    .as_ref()
                    .context("ray GI needs the scene TLAS")?;
                let table = &installed_rays.alpha;
                let weights = frame_rays.emitter_weights_binding(installed_rays)?;
                (
                    s.gi_wavefront.as_ref().map(|wf| wf.trace.current(false)).or_else(|| s.gi.as_ref().map(|pipeline|pipeline.current(false))),
                    "ray GI plan",
                    // rt::gi_entries: the scene globals, then GI's images and rays.
                    { let mut entries=pipelines::ray_globals(s,uniform,objects,lights,cluster_config,cluster_lights,light_tree.context("analytic light tree")?);
                      entries.extend([
                        entry(11, wgpu::BindingResource::TextureView(receivers)),
                        entry(12, wgpu::BindingResource::TextureView(post_normals)),
                        entry(13, wgpu::BindingResource::TextureView(&raw_ao)),
                        entry(14, wgpu::BindingResource::TextureView(&incident)),
                        entry(15, tlas.as_binding()),
                        entry(16, table.as_entire_binding()),
                        entry(17, wgpu::BindingResource::TextureView(&cell_receivers)),
                        entry(18,sources.as_entire_binding()),
                        entry(19,weights.as_entire_binding()),
                        entry(20,wgpu::BindingResource::TextureView(ambient)),
                        entry(21,diffuse_response.as_entire_binding()),
                        entry(22,wgpu::BindingResource::TextureView(&demand[demand_ping])),
                        entry(23,wgpu::BindingResource::TextureView(&s.environment.source)),
                        entry(24,s.environment.distribution.as_ref().unwrap_or(table).as_entire_binding()),
                    ]);
                    entries },
                    Some(material),
                )
            };
            let mut scale_words=vec![0u32;steps.len()*64];
            for (level,step) in steps.iter().enumerate() {
                scale_words[level*64..level*64+4].copy_from_slice(step);
            }
            let scales=d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label:Some("GI reconstruction scales"),contents:bytemuck::cast_slice(&scale_words),usage:wgpu::BufferUsages::UNIFORM,
            });
            let reconstruction = |pipeline, label, vertical, level: u64| {
                let (output, input, out_incident, in_incident) = if vertical {
                    (&raw_ao, &ao_view, &incident, &incident_horizontal)
                } else {
                    (&ao_view, &raw_ao, &incident_horizontal, &incident)
                };
                (pipeline, label, vec![
                    entry(0, wgpu::BindingResource::TextureView(&cell_receivers)),
                    entry(1, uniform.as_entire_binding()),
                    entry(2, wgpu::BindingResource::TextureView(output)),
                    entry(3, wgpu::BindingResource::TextureView(input)),
                    entry(4, wgpu::BindingResource::TextureView(out_incident)),
                    entry(5, wgpu::BindingResource::TextureView(in_incident)),
                    entry(6,guide.as_entire_binding()),
                    entry(7,wgpu::BindingResource::Buffer(wgpu::BufferBinding {buffer:&scales,offset:level*256,size:std::num::NonZeroU64::new(16)})),
                ], None)
            };
            let mut pilot=visibility.clone();pilot.1="GI independent proposal pilots";
            let mut stages=vec![(pilot,true),(visibility,false)];
            for level in 0..steps.len() {
                stages.push((reconstruction(s.pipelines.ao_blur_horizontal_pipeline.get(),"GI horizontal reconstruction",false,level as u64),false));
                stages.push((reconstruction(s.pipelines.ao_blur_vertical_pipeline.get(),"GI vertical reconstruction",true,level as u64),false));
            }
            let pilot_budget = if retain_budget { s.gi_budget[1].clone() } else { Default::default() };
            let beauty_budget = if retain_budget { s.gi_budget[0].clone() } else { Default::default() };
            let gi_wavefront = if let Some(gi_wf) = &s.gi_wavefront {
                let max_hits = crate::rt::secondary_wavefront_max_hits(d);
                let pixel_slots = max_hits.min(aw.saturating_mul(band_rows).max(64));
                let bufs = crate::rt::secondary_wavefront_buffers(
                    d,
                    s,
                    frame_rays,
                    uniform,
                    objects,
                    lights,
                    cluster_config,
                    cluster_lights,
                    light_tree.context("analytic light tree")?,
                    max_hits,
                    pixel_slots,
                    3,
                    0,
                    false,
                )?;
                let wf = std::sync::Arc::new(crate::graph::SecondaryWavefront {
                    reset: s.pipelines.hit_eval_reset_pipeline.get().context("secondary hit wavefront reset pipeline")?.clone(),
                    prefix: s.pipelines.hit_eval_prefix_pipeline.get().context("secondary hit wavefront prefix pipeline")?.clone(),
                    scatter: s.pipelines.hit_eval_scatter_pipeline.get().context("secondary hit wavefront scatter pipeline")?.clone(),
                    prepare_continue: None,
                    eval_globals: bufs.eval_globals,
                    eval_hits: bufs.eval_hits,
                    eval_units: s.hit_eval_units.clone(),
                    shade: gi_wf.shade.clone(),
                    continue_trace: None,
                    resolve: s.pipelines.hit_eval_gi_resolve_pipeline.get().context("secondary hit wavefront GI resolve pipeline")?.clone(),
                    prefix_bind: bufs.prefix_bind,
                    wf_bind: bufs.wf_bind,
                    args: bufs.args,
                    config_stride: bufs.config_stride,
                    max_continue_rounds: 0,
                });
                let resolve_res = GiResolveResources {
                    layout: crate::rt::hit_eval_gi_resolve_layout(d),
                    output: raw_ao.clone(),
                    incident: incident.clone(),
                    demand: demand[demand_ping].clone(),
                    accumulation: accumulation.clone(),
                    guide: guide.clone(),
                    config: bufs.config,
                    requests: bufs.requests,
                    bins: bufs.bins,
                    pending: bufs.pending,
                };
                Some((wf, gi_wf.trace.clone(), max_hits, pixel_slots, resolve_res))
            } else {
                None
            };
            for ((pipeline, label, entries, material), pilot) in stages {
                let pipeline = pipeline.context("incomplete installed AO plan")?;
                if let Some(material) = material {
                    let full_groups = aw.div_ceil(8) * band_rows.div_ceil(8);
                    let mut groups = configured_budget.map_or(full_groups, |b| full_groups.min((b / 64).max(1)));
                    let max_batch_rays = (visibility_samples.max(1) * constants::GI_RAYS_PER_SAMPLE).min(batch);
                    let wf_tile_pixels = gi_wavefront.as_ref().map(|(_, _, max_hits, pixel_slots, _)| {
                        let hits_per_pixel = if pilot { 1 } else if s.hit_mesh_emitters { 2 * max_batch_rays } else { max_batch_rays };
                        (max_hits / hits_per_pixel).max(64).min(*pixel_slots)
                    });
                    if let Some(tile_pixels) = wf_tile_pixels {
                        groups = groups.min((tile_pixels / 64).max(1));
                    }
                    let budget = if pilot { pilot_budget.clone() } else { beauty_budget.clone() };
                    let span = if pilot { "gi pilots" } else { "gi beauty" };
                    let device = d.clone();
                    let pipeline = pipeline.clone();
                    let variant = gi_wavefront.as_ref().map(|(_, trace, _, _, _)| trace.clone()).unwrap_or_else(|| s.gi.as_ref().unwrap().clone());
                    let wavefront = gi_wavefront.as_ref().map(|(wf, _, _, _, _)| wf.clone());
                    let resolve_res = gi_wavefront.as_ref().map(|(_, _, _, _, res)| res.clone());
                    let material = material.clone();
                    let hits = hits.clone();
                    let probes = s.plan.effects.ray_indirect.then(|| s.probes.as_ref().map(|p| p.read_bind(d))).flatten();
                    let bindings = crate::raster_budget::Bindings::new(&entries);
                    let sources = source_words.clone();
                    let mut work = crate::raster_budget::Work::new(groups, budget, crate::raster_budget::GI_COLD_MS, configured_budget.is_some(), move |size| {
                        let in_workgroups = size < full_groups;
                        let wf_groups = wf_tile_pixels.map(|px| (px / 64).max(1));
                        let limit = if in_workgroups {
                            wf_groups.map_or(size, |cap| size.min(cap))
                        } else {
                            let base = configured_budget.unwrap_or(u32::MAX);
                            wf_tile_pixels.map_or(base, |cap| base.min(cap))
                        };
                        let entries = bindings.entries();
                        let mut units = Vec::new();
                        for band in 0..bands {
                            let tile_extent = [aw, (ah-band*band_rows).min(band_rows)];
                            for batch in 0..if pilot { 1 } else { batches } {
                                let at = (if pilot { bands*batches+band } else { band*batches+batch }) as usize*64;
                                let tiles = tiled_dispatches(&device, &pipeline, label, &entries, 18, &sources[at..at+8], tile_extent, limit, in_workgroups, resolve_res.as_ref());
                                units.push(tiles.into_iter().map(|dispatch| {
                                    let dispatch = dispatch
                                        .with_pipeline(variant.clone()).with_hits(hits.clone())
                                        .with_read_table(probes.clone()).with_material(&material);
                                    if let Some(wf) = &wavefront { dispatch.with_wavefront(wf.clone()) } else { dispatch }
                                }).collect());
                            }
                        }
                        units
                    });
                    if !pilot && !budget_overridden {
                        let last_rows = ah - (bands - 1) * band_rows;
                        let rows = (bands - 1) * band_rows.div_ceil(8) + last_rows.div_ceil(8);
                        let total = u64::from(aw.div_ceil(8)) * u64::from(rows) * u64::from(batches);
                        // gi_ray.slang traces one pilot per 2x2 block and can
                        // omit the source-origin half of its rays. Use the
                        // largest ray-count ratio until beauty has run once.
                        let min_pilot_rays = vork_slang::renderer_registry::REG_GI_PILOT_RAYS / 2;
                        let cold_scale = 4. * f64::from(max_batch_rays) / f64::from(min_pilot_rays);
                        work = work.with_ceiling_hint(pilot_budget.clone(), cold_scale, total);
                    }
                    recorder.compute_raster(crate::graph::Pass::Ao, label, span, work);
                } else {
                    let offset = match entries.iter().find(|e| e.binding == 7).unwrap().resource {
                        wgpu::BindingResource::Buffer(ref b) => b.offset as usize / 4,
                        _ => unreachable!(),
                    };
                    let dispatches = tiled_dispatches(d, pipeline, label, &entries, 7, &scale_words[offset..offset+4], [aw, ah], budget, false, None);
                    recorder.compute(crate::graph::Pass::Ao, label, "gi reconstruction", false, dispatches);
                    if configured_budget.is_some() { recorder.separate_last_every(1); }
                }
            }
        }
        Ok(Self {
            output: raw_ao,
            incident,
            receivers: cell_receivers,
        })
    }
}

fn reconstruction_steps([w,h]: [u32;2]) -> Vec<[u32;4]> {
    let max_step=(w.min(h)/vork_slang::registry::GI_FILTER_EXTENT_PER_STEP)
        .clamp(1,vork_slang::registry::GI_FILTER_MAX_STEP);
    let mut steps=Vec::new();
    let mut step=1;
    while step<=max_step {
        steps.push([step,0,0,0]);
        step*=2;
    }
    steps.last_mut().unwrap()[1]=1;
    steps
}

// Three translated copies extend [-r,r] to [-r-s,r+s] without gaps
// whenever s <= 2r+1. The schedule follows the full reconstruction support.
fn demand_steps(reconstruction: &[[u32;4]]) -> Vec<[u32;4]> {
    let radius=vork_slang::renderer_registry::REG_AO_UPSAMPLE_RADIUS as u32
        + vork_slang::renderer_registry::REG_GI_FILTER_RADIUS as u32*reconstruction.iter().map(|step|step[0]).sum::<u32>();
    let mut steps=vec![[0,0,1,0]];
    for axis in 0..2 {
        let mut covered=0;
        while covered<radius {
            let stride=(2*covered+1).min(radius-covered);
            let mut value=[0;4];value[axis]=stride;steps.push(value);
            covered+=stride;
        }
    }
    steps
}

fn demand_dispatches(
    d: &wgpu::Device, pipeline: &wgpu::ComputePipeline, uniform: &wgpu::Buffer,
    receivers: &wgpu::TextureView, ambient: &wgpu::TextureView, response: &wgpu::Buffer,
    masks: &[wgpu::TextureView;2], extent: [u32;2], reconstruction: &[[u32;4]], budget: u32,
) -> (Vec<crate::graph::Dispatch>, usize) {
    let steps=demand_steps(reconstruction);
    let mut words=vec![0u32;steps.len()*64];
    for (i,step) in steps.iter().enumerate() {words[i*64..i*64+4].copy_from_slice(step);}
    let parameters=d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label:Some("GI exact demand intervals"),contents:bytemuck::cast_slice(&words),usage:wgpu::BufferUsages::UNIFORM,
    });
    let mut dispatches=Vec::new();let mut ping=0;
    for (i,_) in steps.iter().enumerate() {
        let next=1-ping;
        let entries = [
                entry(0,uniform.as_entire_binding()),
                entry(1,wgpu::BindingResource::TextureView(receivers)),
                entry(2,wgpu::BindingResource::TextureView(ambient)),
                entry(3,response.as_entire_binding()),
                entry(4,wgpu::BindingResource::TextureView(&masks[ping])),
                entry(5,wgpu::BindingResource::TextureView(&masks[next])),
                entry(6,wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer:&parameters,offset:i as u64*256,size:std::num::NonZeroU64::new(16),
                })),
            ];
        dispatches.extend(tiled_dispatches(d,pipeline,"GI exact consumer demand",&entries,6,&steps[i],
            [extent[0].div_ceil(constants::GI_RESOLUTION_DIVISOR),extent[1].div_ceil(constants::GI_RESOLUTION_DIVISOR)],budget,false,None));
        ping=next;
    }
    (dispatches,ping)
}

pub(crate) fn demand_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute=wgpu::ShaderStages::COMPUTE;
    vec![
        pipelines::buffer_entry(0,compute,wgpu::BufferBindingType::Uniform),
        pipelines::texture_entry(1,wgpu::TextureSampleType::Float {filterable:false},false),
        pipelines::texture_entry(2,wgpu::TextureSampleType::Float {filterable:false},false),
        pipelines::buffer_entry(3,compute,wgpu::BufferBindingType::Storage {read_only:true}),
        pipelines::texture_entry(4,wgpu::TextureSampleType::Uint,false),
        wgpu::BindGroupLayoutEntry {binding:5,visibility:compute,ty:wgpu::BindingType::StorageTexture {
            access:wgpu::StorageTextureAccess::WriteOnly,format:wgpu::TextureFormat::R32Uint,view_dimension:wgpu::TextureViewDimension::D2,
        },count:None},
        pipelines::buffer_entry(6,compute,wgpu::BufferBindingType::Uniform),
    ].into_iter().map(|mut entry| {entry.visibility=compute;entry}).collect()
}

pub(crate) fn demand_layout(d: &wgpu::Device) -> wgpu::PipelineLayout {
    let group=d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label:Some("GI consumer demand"),entries:&demand_entries(),
    });
    d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label:Some("GI consumer demand"),bind_group_layouts:&[Some(&group)],immediate_size:0,
    })
}

/// Native shaders need explicit layouts; Metal indices follow these bindings.
pub(crate) fn slang_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    (0..8).map(|binding| wgpu::BindGroupLayoutEntry {
        binding, visibility: wgpu::ShaderStages::COMPUTE,
        ty: match binding {
            6 => wgpu::BindingType::Buffer {ty:wgpu::BufferBindingType::Storage {read_only:true},has_dynamic_offset:false,min_binding_size:None},
            1 | 7 => wgpu::BindingType::Buffer {ty:wgpu::BufferBindingType::Uniform,has_dynamic_offset:false,min_binding_size:None},
            2 | 4 => wgpu::BindingType::StorageTexture {access:wgpu::StorageTextureAccess::WriteOnly,format:wgpu::TextureFormat::Rgba32Float,view_dimension:wgpu::TextureViewDimension::D2},
            _ => wgpu::BindingType::Texture {sample_type:wgpu::TextureSampleType::Float {filterable:false},view_dimension:wgpu::TextureViewDimension::D2,multisampled:false},
        },count:None,
    }).collect()
}

pub(crate) fn slang_layout(d: &wgpu::Device) -> wgpu::PipelineLayout {
    let entries = slang_entries();
    let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Slang AO resources"),
        entries: &entries,
    });
    d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Slang AO"),
        bind_group_layouts: &[Some(&group)],
        immediate_size: 0,
    })
}

#[cfg(test)]
mod accumulation_tests {
    use super::*;
    #[test]
    fn guide_fits_old_square_binding_boundaries() {
        for side in [4096u32, 8192] {
            let cells = side.div_ceil(2);
            let old_bytes = 32 * u64::from(cells).pow(2);
            for limits in [
                wgpu::Limits { max_storage_buffer_binding_size: old_bytes, max_buffer_size: 2 * old_bytes, ..Default::default() },
                wgpu::Limits { max_storage_buffer_binding_size: 2 * old_bytes, max_buffer_size: old_bytes, ..Default::default() },
            ] {
                assert_eq!(gi_guide_bytes(&limits, cells, cells).unwrap(), old_bytes * 3 / 4);
            }
        }
        let limits = wgpu::Limits::default();
        assert_eq!(gi_guide_bytes(&limits, 5, 3).unwrap(), 432);
        assert_eq!(gi_guide_bytes(&limits, 1, 1).unwrap(), 48);
        assert!(gi_guide_bytes(&limits, 8192, 8192).is_err());
    }

    #[test]
    fn gi_work_budget_defaults_to_metal_only() {
        assert_eq!(default_query_budget(wgpu::Backend::Metal), Some(8192));
        assert_eq!(default_query_budget(wgpu::Backend::Vulkan), None);
        assert_eq!(default_query_budget(wgpu::Backend::Noop), None);
    }

    #[test]
    fn gi_submission_tiles_cover_odd_and_wide_images_once() {
        for (width,height,budget) in [(1,1,1),(33,25,7),(33,25,37),(960,540,8192),(16384,3,8192)] {
            let mut visits=vec![0u8;(width*height) as usize];
            for [x,y,w,h] in query_tiles(width,height,budget) {
                assert!(w*h<=budget && w>0 && h>0);
                for row in y..y+h { for col in x..x+w {visits[(row*width+col) as usize]+=1;} }
            }
            assert!(visits.iter().all(|count|*count==1));
        }
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn gi_bands_preserve_float_output_with_independent_storage_limit() -> Result<()> {
        // Explicit GPU runs require renderer creation and all assertions to succeed.
        let r = crate::test_renderer()?;
        let mut scene=crate::test_scene(serde_json::json!({"version":2,
            "render":{"resolution":[66,50]},
            "nodes":[
                {"type":"mesh","geometry":crate::test_geometry::latitude_longitude(1.,32,16),"materials":[{"inputs":{"base_color":[0.2,0.4,0.7]}}]},
                {"type":"mesh","translation":[0,-1,0],"geometry":crate::test_geometry::plane([8.,8.],[1,1])},
                {"type":"camera","translation":[3,2,5],"target":[0,0,0]},
                {"type":"light","shape":"environment","color":[0.4,0.6,0.8]},
                {"type":"light","shape":"rectangle","translation":[-3,5,4],"target":[0,0,0],"energy":500,"size":3}
            ]}),Path::new("."))?;
        scene.render.settings=vork_scene::v2::Profile::load(vork_scene::v2::DEFAULT_PROFILE)?.resolve(
            &serde_json::from_value(serde_json::json!({"denoise":false}))?)?;
        let draw=|limit, budget| -> Result<Vec<[f32;4]>> {
            TEST_GI_BUDGET.with(|cap|cap.set(budget));
            // Only GI sees this limit: reflection and visibility admission use
            // the actual device limits. Seven-row bands include partial groups
            // and a partial final band; every band retains all sample batches.
            TEST_GI_LIMIT.with(|cap|cap.set(limit));
            TEST_GI_BYTES.with(|bytes|bytes.set(0));
            struct Reset;
            impl Drop for Reset {fn drop(&mut self) {TEST_GI_LIMIT.with(|cap|cap.set(None));TEST_GI_BUDGET.with(|cap|cap.set(None));}}
            let _reset=Reset;
            let mut installed=r.install_with_options(scene.clone(),Path::new("."),InstallOptions {
                variants:crate::pipelines::VariantCompile::Inline,..Default::default()})?;
            assert!(installed.plan.effects.ray_indirect);
            let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            let image=installed.render_frame(&r,&mut slot,0.)?;
            if let Some(limit)=limit {
                TEST_GI_BYTES.with(|bytes|assert!(bytes.get()>0 && bytes.get()<=limit,
                    "GI allocation {} exceeds independent limit {limit}",bytes.get()));
            }
            image.linear_rgba.context("float readback")
        };
        let whole=draw(None,None)?;
        let banded=draw(Some(33*7*constants::GI_QUERY_BYTES),None)?;
        for budget in [7,37,8192] {
            let tiled=draw(None,Some(budget))?;
            assert_eq!(bytemuck::cast_slice::<_,u32>(&whole),bytemuck::cast_slice::<_,u32>(&tiled),"budget {budget}");
        }
        assert!(whole.iter().any(|p|p[0]>0.01 && p[1]>0.01));
        crate::test_linear::assert_linear_eq(&whole,&banded);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn gi_demand_matches_full_pixel_support_without_false_negatives() -> Result<()> {
        let r = crate::test_renderer()?;
        let d=&r.device;
        let layout=demand_layout(d);
        let module=crate::native::shader_module(d,&crate::native::GI_DEMAND_BUILD);
        let pipeline=r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label:Some("exact demand qualification"),layout:Some(&layout),module:&module,
            entry_point:Some("build"),compilation_options:Default::default(),cache:r.compiler.cache(),
        });
        for (w,h) in [(1u32,1u32),(3,5),(131,129),(257,255),(1920,1080),(320,180)] {
          for diffuse in [false,true] {
            let (cw,ch)=(w.div_ceil(2),h.div_ceil(2));
            let texture=|width,height,format| d.create_texture(&wgpu::TextureDescriptor {
                label:Some("exact demand fixture"),size:extent(width,height),mip_level_count:1,sample_count:1,
                dimension:wgpu::TextureDimension::D2,format,
                usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::STORAGE_BINDING|wgpu::TextureUsages::COPY_DST|wgpu::TextureUsages::COPY_SRC,view_formats:&[],
            });
            let receivers=texture(w,h,wgpu::TextureFormat::Rgba32Float);
            let ambient=texture(w,h,wgpu::TextureFormat::Rgba32Float);
            let masks=[texture(cw,ch,wgpu::TextureFormat::R32Uint),texture(cw,ch,wgpu::TextureFormat::R32Uint)];
            let mut geometry=vec![[0f32;4];(w*h) as usize];
            let mut baseline=geometry.clone();let mut response=vec![0f32;(w*h*3) as usize];
            // Sparse donors exercise every support edge, all channels, signed
            // and tiny FP32 payloads, and the clipped odd-size corner.
            let mut consumers=Vec::new();
            for (i,(x,y)) in [(0,0),(w-1,h-1),(w/2,h/2),(w/3,h/3),(w-1,0),(0,h-1)].into_iter().enumerate() {
                let at=(y*w+x) as usize;
                if i%2==0 {baseline[at][i%3]=if i==0 {-1.0e-25} else {0.001};}
                else {response[at*3+i%3]=1.0e-20;}
            }
            // A background pixel with nonzero payload is never a consumer.
            geometry[(h/3*w+w/3) as usize][3]=1.;
            for y in 0..h {for x in 0..w {
                let at=(y*w+x) as usize;
                if geometry[at][3]<1. && (baseline[at][..3].iter().any(|v|*v!=0.) ||
                    (diffuse && response[at*3..at*3+3].iter().any(|v|*v!=0.))) {consumers.push((x,y));}
            }}
            for (image,data) in [(&receivers,&geometry),(&ambient,&baseline)] {
                r.queue.write_texture(image.as_image_copy(),bytemuck::cast_slice(data),wgpu::TexelCopyBufferLayout {
                    offset:0,bytes_per_row:Some(w*16),rows_per_image:Some(h),
                },extent(w,h));
            }
            let response=init(d,"exact diffuse response",bytemuck::cast_slice(&response),wgpu::BufferUsages::STORAGE);
            let mut frame=Uniform::zeroed();frame.ao[3]=2.;frame.flags[3]=if diffuse {1.} else {0.};
            let uniform=init(d,"exact demand frame",bytemuck::bytes_of(&frame),wgpu::BufferUsages::UNIFORM);
            let rv=receivers.create_view(&Default::default());let av=ambient.create_view(&Default::default());
            let mv=masks.each_ref().map(|t|t.create_view(&Default::default()));
            let mut encoder=d.create_command_encoder(&Default::default());let mut ping=0;
            for step in demand_steps(&reconstruction_steps([w,h])) {
                let next=1-ping;
                let parameter=init(d,"exact demand interval",bytemuck::cast_slice(&[step[0],step[1],step[2],step[3],0,0,cw,ch]),wgpu::BufferUsages::UNIFORM);
                let bind=d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[
                        entry(0,uniform.as_entire_binding()),entry(1,wgpu::BindingResource::TextureView(&rv)),
                        entry(2,wgpu::BindingResource::TextureView(&av)),entry(3,response.as_entire_binding()),
                        entry(4,wgpu::BindingResource::TextureView(&mv[ping])),entry(5,wgpu::BindingResource::TextureView(&mv[next])),
                        entry(6,parameter.as_entire_binding()),
                    ],
                });
                {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(cw.div_ceil(8),ch.div_ceil(8),1);}
                ping=next;
            }
            let row=(cw*4).div_ceil(256)*256;
            let readback=d.create_buffer(&wgpu::BufferDescriptor {
                label:Some("exact demand readback"),size:u64::from(row*ch),usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false,
            });
            encoder.copy_texture_to_buffer(masks[ping].as_image_copy(),wgpu::TexelCopyBufferInfo {
                buffer:&readback,layout:wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(row),rows_per_image:Some(ch)},
            },extent(cw,ch));
            let submission=r.queue.submit([encoder.finish()]);let(tx,rx)=std::sync::mpsc::channel();
            readback.map_async(wgpu::MapMode::Read,..,move|v|{let _=tx.send(v);});r.wait(Some(submission))?;rx.recv()??;
            let mapped=readback.get_mapped_range(..);
            // Independent oracle: original clipped full-resolution square.
            let max_step=(w.min(h)/64).clamp(1,16);let mut stride=1;let mut radius=2i32;
            while stride<=max_step {radius+=2*stride as i32;stride*=2;}
            for y in 0..ch {for x in 0..cw {
                let lo=[((x as i32-radius)*2).max(0),((y as i32-radius)*2).max(0)];
                let hi=[((x as i32+radius+1)*2).min(w as i32),((y as i32+radius+1)*2).min(h as i32)];
                let expected=consumers.iter().any(|&(px,py)|(px as i32)>=lo[0] && (px as i32)<hi[0] && (py as i32)>=lo[1] && (py as i32)<hi[1]);
                let at=(y*row+x*4) as usize;
                let actual=u32::from_ne_bytes(mapped[at..at+4].try_into().unwrap());
                let direct=consumers.iter().any(|&(px,py)| px/2==x && py/2==y);
                assert_eq!(actual,u32::from(expected) | (u32::from(direct)<<1),"{w}x{h}, diffuse={diffuse}, cell ({x},{y})");
            }}
          }
        }
        r.errors.check()?;Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn gi_proposal_keeps_sampled_cap_density_at_float_boundaries() -> Result<()> {
        let r = crate::test_renderer()?;
        let source=r#"
import gi_proposal;
import vork_sampling;
import vork_constants;
export float3 ray_eye() {return float3(0.);}
[[vk::binding(0,0)]] RWStructuredBuffer<float4> result;
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    let a=pixel_hash(id.x+1u);let b=pixel_hash(a);let c=pixel_hash(b);
    var axis=float3(float(a&65535u),float(b&65535u),float(c&65535u))/65536.-.5;
    if(dot(axis,axis)<1.e-6) axis=float3(0.,0.,1.);
    axis=normalize(axis);
    GiProposal guide={};guide.axis[0]=axis;guide.weight[0]=1.;guide.total=1.;
    guide.cap_height=(id.x&2u)!=0u ? .05 : 0.;
    if((id.x&4u)!=0u) guide.cap_height=.9;
    let edge=(id.x&1u)==0u ? 1.-REG_FP32_EPSILON*.5 : 1.-1./65536.;
    uint sampled;
    let direction=gi_proposal_direction(guide,axis,float2(edge,float(c>>16u)/65536.),float2(0.),sampled);
    let height=max(guide.cap_height,1.-REG_GI_GUIDE_COSINE);
    let minimum=gi_guide_mix(guide)/(2.*REG_PI*height);
    result[id.x]=float4(gi_proposal_pdf(guide,axis,direction,sampled)/minimum,
        gi_proposal_pdf(guide,axis,direction)/minimum,length(direction),float(sampled));
}
"#;
        let entries=[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false})];
        let pipeline=crate::medium::test_pipeline(&r,source,&crate::medium::Native::default(),&entries,(1,1,1))?;
        let bytes=4096*16;
        let output=r.device.create_buffer(&wgpu::BufferDescriptor {label:None,size:bytes,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
        let read=r.device.create_buffer(&wgpu::BufferDescriptor {label:None,size:bytes,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
        let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,output.as_entire_binding())]});
        let mut encoder=r.device.create_command_encoder(&Default::default());
        {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(4096,1,1);}
        encoder.copy_buffer_to_buffer(&output,0,&read,0,bytes);
        let submission=r.queue.submit([encoder.finish()]);let(tx,rx)=std::sync::mpsc::channel();
        read.map_async(wgpu::MapMode::Read,..,move|v|{let _=tx.send(v);});r.wait(Some(submission))?;rx.recv()??;
        let mapped=read.get_mapped_range(..);let values:&[[f32;4]]=bytemuck::cast_slice(&mapped);
        for (i,value) in values.iter().enumerate() {
            assert!(value[0].is_finite() && value[0]>=1.,"sampled cap omitted at {i}: {value:?}");
            assert!((value[2]-1.).abs()<1e-6 && value[3]==0.,"invalid cap sample at {i}: {value:?}");
        }
        eprintln!("unguarded boundary gaps: {} / {}",values.iter().filter(|v|v[1]<1.).count(),values.len());
        r.errors.check()?;Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn gi_reconstruction_preserves_incident_and_visibility_sums() -> Result<()> {
        let r = crate::test_renderer()?;
        let d=&r.device;let (w,h)=(17u32,9u32);let count=(w*h) as usize;
        let texture=|label,format| d.create_texture(&wgpu::TextureDescriptor {
            label:Some(label),size:extent(w,h),mip_level_count:1,sample_count:1,
            dimension:wgpu::TextureDimension::D2,format,
            usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::STORAGE_BINDING|wgpu::TextureUsages::COPY_DST|wgpu::TextureUsages::COPY_SRC,view_formats:&[],
        });
        let receivers=texture("conservation planes",wgpu::TextureFormat::Rgba32Float);
        let ao=[texture("visibility a",wgpu::TextureFormat::Rgba32Float),texture("visibility b",wgpu::TextureFormat::Rgba32Float)];
        let incident=[texture("incident a",wgpu::TextureFormat::Rgba32Float),texture("incident b",wgpu::TextureFormat::Rgba32Float)];
        let mut positions=vec![[0f32;4];count];let mut visibility=vec![[0f32;4];count];let mut lighting=vec![[0f32;4];count];let mut guides=vec![[0f32;4];count];
        let mut expected=[0f64;4];
        for y in 0..h {for x in 0..w {
            let at=(y*w+x) as usize;let valid=x!=8;
            positions[at]=[x as f32*0.002,y as f32*0.002,((x*x+y)%5) as f32*0.0002,0.];
            let v=if x==4 && y==2 {-0.5} else if x==0 && y==0 {0.25} else {1.};
            let rgb=[if x==0 && y==0 {64.} else {0.},if x==7 && y==h-1 {32.} else {0.},if x==10 && y==3 {-1.} else if x>8 {0.2} else {0.}];
            let a=[v,if valid {1.+x as f32*0.05} else {0.},0.,0.];
            let b=if valid {[rgb[0],rgb[1],rgb[2],8.]} else {[0.;4]};
            visibility[at]=a;lighting[at]=b;
            for c in 0..3 {expected[c]+=f64::from(lighting[at][c]);}
            expected[3]+=f64::from(visibility[at][0]);
            guides[at]=[0.,0.03,if y<5 {16.} else {-16.},0.];
        }}
        r.queue.write_texture(receivers.as_image_copy(),bytemuck::cast_slice(&positions),wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(w*16),rows_per_image:Some(h)},extent(w,h));
        for (image,data) in [(&ao[0],&visibility),(&incident[0],&lighting)] {
            r.queue.write_texture(image.as_image_copy(),bytemuck::cast_slice(data),wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(w*16),rows_per_image:Some(h)},extent(w,h));
        }
        let guide=init(d,"raw visibility moments",bytemuck::cast_slice(&guides),wgpu::BufferUsages::STORAGE);
        let mut frame=Uniform::zeroed();frame.flags[3]=1.;
        let uniform=init(d,"conservation frame",bytemuck::bytes_of(&frame),wgpu::BufferUsages::UNIFORM);
        let layout=slang_layout(d);
        let pipelines=[(&crate::native::AO_BLUR_HORIZONTAL,"horizontal"),(&crate::native::AO_BLUR_VERTICAL,"vertical")].map(|(shader,entry)| {
            let module=crate::native::shader_module(d,shader);
            r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:Some("conservative reconstruction"),layout:Some(&layout),module:&module,entry_point:Some(entry),compilation_options:Default::default(),cache:r.compiler.cache()})
        });
        let av=ao.each_ref().map(|t|t.create_view(&Default::default()));let iv=incident.each_ref().map(|t|t.create_view(&Default::default()));
        let rv=receivers.create_view(&Default::default());let mut encoder=d.create_command_encoder(&Default::default());let mut ping=0;
        let probe=d.create_buffer(&wgpu::BufferDescriptor {label:Some("wide incident tap"),size:16,
            usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
        let dispatch=|encoder:&mut wgpu::CommandEncoder, step:u32, coarsest:u32, axis:usize, ping:usize| {
            let scale=init(d,"conservation scale",bytemuck::cast_slice(&[step,coarsest,0,0,0,0,w,h]),wgpu::BufferUsages::UNIFORM);
            let pipeline=&pipelines[axis];
            let next=1-ping;
            let bind=d.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[
                entry(0,wgpu::BindingResource::TextureView(&rv)),entry(1,uniform.as_entire_binding()),
                entry(2,wgpu::BindingResource::TextureView(&av[next])),entry(3,wgpu::BindingResource::TextureView(&av[ping])),
                entry(4,wgpu::BindingResource::TextureView(&iv[next])),entry(5,wgpu::BindingResource::TextureView(&iv[ping])),
                entry(6,guide.as_entire_binding()),entry(7,scale.as_entire_binding()),
            ]});
            {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(w.div_ceil(8),h.div_ceil(8),1);}
        };
        // The only red source is (0,0). A noisy estimate must exchange incident
        // radiance four cells away, beyond the ordinary two-tap radius.
        dispatch(&mut encoder,1,1,0,0);
        encoder.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo {origin:wgpu::Origin3d {x:4,y:0,z:0},..incident[1].as_image_copy()},
            wgpu::TexelCopyBufferInfo {buffer:&probe,layout:Default::default()},extent(1,1));
        for (step,coarsest) in [(1,0),(2,0),(4,0),(8,0),(16,0),(4,1)] {
            for axis in 0..2 {
                dispatch(&mut encoder,step,coarsest,axis,ping);
                ping=1-ping;
            }
        }
        let row=512u32;let plane=u64::from(row*h);
        let readback=d.create_buffer(&wgpu::BufferDescriptor {label:Some("conservation readback"),size:plane*2,usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
        for (i,image) in [&incident[ping],&ao[ping]].into_iter().enumerate() {
            encoder.copy_texture_to_buffer(image.as_image_copy(),wgpu::TexelCopyBufferInfo {buffer:&readback,layout:wgpu::TexelCopyBufferLayout {offset:plane*i as u64,bytes_per_row:Some(row),rows_per_image:Some(h)}},extent(w,h));
        }
        let submission=r.queue.submit([encoder.finish()]);let(tx,rx)=std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read,..,move|v|{let _=tx.send(v);});r.wait(Some(submission))?;rx.recv()??;
        let (tx,rx)=std::sync::mpsc::channel();
        probe.map_async(wgpu::MapMode::Read,..,move|v|{let _=tx.send(v);});r.wait(None)?;rx.recv()??;
        let probe_values=probe.get_mapped_range(..);
        assert!(f32::from_ne_bytes(probe_values[..4].try_into().unwrap())>0.,"no long-range incident transfer");
        let mapped=readback.get_mapped_range(..);let mut actual=[0f64;4];let mut negative_visibility=false;
        for y in 0..h {for x in 0..w {
            let at=(y*row+x*16) as usize;
            let get=|offset| f64::from(f32::from_ne_bytes([mapped[offset],mapped[offset+1],mapped[offset+2],mapped[offset+3]]));
            for c in 0..3 {actual[c]+=get(at+c*4);}
            let v=get(plane as usize+at);actual[3]+=v;negative_visibility|=v<0.;
        }}
        for c in 0..4 {assert!((actual[c]-expected[c]).abs()<0.00001*expected[c].abs().max(1.),"channel {c}: {actual:?} != {expected:?}");}
        assert!(negative_visibility,"signed ambient replacement was clipped");
        r.errors.check()?;Ok(())
    }

    #[test]
    fn gi_accumulation_bands_follow_both_device_limits() -> Result<()> {
        let mut limits=wgpu::Limits::default();
        for (binding, allocation) in [(128<<20, 1<<30), (1<<30,128<<20), (1<<30,1<<30)] {
            limits.max_storage_buffer_binding_size=binding;
            limits.max_buffer_size=allocation;
            let (rows,bytes)=accumulation_band(&limits,1920,1080,u32::MAX)?;
            assert_eq!(bytes,u64::from(rows)*1920*constants::GI_QUERY_BYTES);
            assert!(bytes<=binding.min(allocation));
            assert_eq!(rows,(binding.min(allocation)/(1920*constants::GI_QUERY_BYTES)).min(1080) as u32);
            // Every full-resolution GI cell is processed exactly once, including the tail.
            assert_eq!((0..1080u32.div_ceil(rows)).map(|b|(1080-b*rows).min(rows)).sum::<u32>(),1080);
        }
        limits.max_buffer_size=1920*constants::GI_QUERY_BYTES-1;
        assert!(accumulation_band(&limits,1920,1080,u32::MAX).unwrap_err().to_string().contains("GI prepared queries"));
        Ok(())
    }

    fn measure_gi_budget_counts(r: &Renderer, scene: vork_scene::Scene, dir: &Path) -> Result<(usize, usize, f32, f32)> {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_GI_CAPTURE_ENABLED.with(|c| c.set(false));
                TEST_GI_GUIDE_CAPTURE.with(|s| *s.borrow_mut() = None);
            }
        }
        TEST_GI_GUIDE_CAPTURE.with(|s| *s.borrow_mut() = None);
        TEST_GI_CAPTURE_ENABLED.with(|c| c.set(true));
        let _reset = Reset;
        let samples = scene.render.settings.samples.max(1);
        let max_rays = (constants::GI_RAYS_PER_SAMPLE * samples) as f32;
        let base_rays = ((constants::GI_RAYS_PER_SAMPLE / vork_slang::renderer_registry::REG_GI_ADAPTIVE_RATIO).max(1) * samples) as f32;
        let mut installed = r.install_with_options(scene, dir, InstallOptions {
            variants: crate::pipelines::VariantCompile::Inline, ..Default::default()
        })?;
        assert!(installed.plan.effects.ray_indirect);
        let mut slot = installed.create_frame_slot(r, ReadbackPrecision::Float)?;
        let _ = installed.render_frame(r, &mut slot, 0.)?;
        let (guide, aw, ah) = TEST_GI_GUIDE_CAPTURE
            .with(|s| s.borrow_mut().take())
            .context("GI guide buffer not captured")?;
        let cells = (aw * ah) as usize;
        let bytes = (cells * 16) as u64;
        let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GI guide budget readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = r.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&guide, 0, &readback, 0, bytes);
        let submission = r.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |v| { let _ = tx.send(v); });
        r.wait(Some(submission))?;
        rx.recv()??;
        let mapped = readback.get_mapped_range(..);
        let records: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
        let mut active = 0usize;
        let mut promoted = 0usize;
        for rec in records {
            let rays = rec[2].abs();
            if rays > 0. {
                active += 1;
                if rays > base_rays + 0.5 {
                    promoted += 1;
                }
            }
        }
        Ok((active, promoted, base_rays, max_rays))
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn gi_adaptive_budget_avoids_false_promotion_on_lit_scenes_and_promotes_concentrated_bounce() -> Result<()> {
        let r = crate::test_renderer()?;
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");

        // #5825 controls fixture: directly sun-lit box/sphere/plane in open sky.
        let controls_json = vork_scene::v2::with_test_settings(
            include_str!("../../tests/fixtures/analytic.json"),
            include_str!("../../tests/presets/analytic-7fefd52a.json"),
        )?;
        let (active, promoted, _, _) = measure_gi_budget_counts(&r, vork_scene::v2::from_test_value(controls_json.clone())?, &base)?;
        assert!(active > 100, "expected active GI receivers on analytic controls, got {active}");
        assert!(promoted * 20 <= active, "analytic controls falsely promoted {promoted}/{active} GI receivers");

        // #5822/#5823/#5824 clocks rig: sun-lit box + plane with sky borders.
        let mut clocks_json = controls_json;
        let nodes = clocks_json["nodes"].as_array_mut().unwrap();
        nodes.retain(|n| n["name"] != "box" && n["name"] != "sphere");
        nodes.push(serde_json::json!({"name":"box","type":"mesh","geometry":"shape_box","pass_index":7}));
        let (active, promoted, _, _) = measure_gi_budget_counts(&r, vork_scene::v2::from_test_value(clocks_json)?, &base)?;
        assert!(active > 100, "expected active GI receivers on clocks rig, got {active}");
        assert!(promoted * 20 <= active, "clocks rig falsely promoted {promoted}/{active} GI receivers");

        // #5376 concentrated indirect bounce: narrow spot illuminates floor only,
        // wall receives purely indirect bounce (environment energy = 0).
        let mut spot_scene = crate::test_scene(serde_json::json!({
            "version": 2,
            "render": {"resolution": [64, 48]},
            "nodes": [
                {"type": "light", "shape": "environment", "energy": 0},
                {"type": "mesh", "name": "floor", "geometry": crate::test_geometry::plane([20., 20.], [1, 1]),
                 "materials": [{"inputs": {"base_color": [0.6, 0.6, 0.6]}}]},
                {"type": "mesh", "name": "wall", "translation": [0, 2, -2],
                 "geometry": {"std": "box", "size": [10., 4., 0.1]},
                 "materials": [{"inputs": {"base_color": [0.6, 0.6, 0.6]}}]},
                {"type": "light", "shape": "spot", "name": "beam", "translation": [0, 3, 0],
                 "target": [0, 0, -1], "energy": 300, "spot_size": 0.4},
                {"type": "camera", "translation": [0, 2, 5], "target": [0, 1, -1]}
            ]
        }), Path::new("."))?;
        spot_scene.render.settings = vork_scene::v2::Profile::load(vork_scene::v2::DEFAULT_PROFILE)?
            .resolve(&serde_json::from_value(serde_json::json!({"samples": 4, "denoise": false}))?)?;
        let (active, promoted, _, _) = measure_gi_budget_counts(&r, spot_scene, Path::new("."))?;
        assert!(active > 100, "expected active GI receivers on spot bounce, got {active}");
        assert!(promoted > 0, "spot bounce failed to promote concentrated indirect receivers ({promoted}/{active})");

        // #5376 occluded narrow ellipse inside opaque enclosure: zero false promotions.
        let mut enclosed_scene = crate::test_scene(serde_json::json!({
            "version": 2,
            "render": {"resolution": [64, 48]},
            "nodes": [
                {"type": "light", "shape": "environment", "energy": 0},
                {"type": "mesh", "name": "floor", "geometry": crate::test_geometry::plane([20., 20.], [1, 1]),
                 "materials": [{"inputs": {"base_color": [0.6, 0.6, 0.6]}}]},
                {"type": "mesh", "name": "wall", "translation": [0, 2, -2],
                 "geometry": {"std": "box", "size": [10., 4., 0.1]},
                 "materials": [{"inputs": {"base_color": [0.6, 0.6, 0.6]}}]},
                {"type": "light", "shape": "ellipse", "name": "beam", "translation": [0, 2, -8],
                 "target": [0, 2, -10], "energy": 300, "size": 0.5, "spread": 0.4},
                {"type": "mesh", "name": "enclosure", "translation": [0, 2, -8],
                 "geometry": {"std": "box", "size": [2., 2., 2.]}},
                {"type": "camera", "translation": [0, 2, 5], "target": [0, 1, -1]}
            ]
        }), Path::new("."))?;
        enclosed_scene.render.settings = vork_scene::v2::Profile::load(vork_scene::v2::DEFAULT_PROFILE)?
            .resolve(&serde_json::from_value(serde_json::json!({"samples": 4, "denoise": false}))?)?;
        let (active, promoted, _, _) = measure_gi_budget_counts(&r, enclosed_scene, Path::new("."))?;
        assert_eq!(promoted, 0, "enclosed narrow ellipse falsely promoted {promoted}/{active} GI receivers");

        r.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn gi_adaptive_budget_ignores_fully_blocked_lights() -> Result<()> {
        let r = crate::test_renderer()?;
        let settings = vork_scene::v2::Profile::load(vork_scene::v2::DEFAULT_PROFILE)?
            .resolve(&serde_json::from_value(serde_json::json!({"samples": 4, "denoise": false}))?)?;
        let make_scene = |extra_nodes: Vec<serde_json::Value>| -> Result<vork_scene::Scene> {
            let mut nodes = vec![
                serde_json::json!({"type": "light", "shape": "environment", "energy": 0}),
                serde_json::json!({"type": "mesh", "name": "floor", "geometry": crate::test_geometry::plane([20., 20.], [1, 1]),
                 "materials": [{"inputs": {"base_color": [0.6, 0.6, 0.6]}}]}),
                serde_json::json!({"type": "mesh", "name": "wall", "translation": [0, 2, -2],
                 "geometry": {"std": "box", "size": [10., 4., 0.1]},
                 "materials": [{"inputs": {"base_color": [0.6, 0.6, 0.6]}}]}),
                serde_json::json!({"type": "light", "shape": "spot", "name": "beam", "translation": [0, 3, 0],
                 "target": [0, 0, -1], "energy": 300, "spot_size": 0.4}),
                serde_json::json!({"type": "camera", "translation": [0, 2, 5], "target": [0, 1, -1]}),
            ];
            nodes.extend(extra_nodes);
            let mut scene = crate::test_scene(serde_json::json!({
                "version": 2,
                "render": {"resolution": [64, 48]},
                "nodes": nodes,
            }), Path::new("."))?;
            scene.render.settings = settings.clone();
            Ok(scene)
        };

        // #5868: bright point light behind an opaque enclosure must not suppress
        // promotion on the indirectly lit wall (proven-opaque shadow path).
        let (active, promoted, _, _) = measure_gi_budget_counts(&r, make_scene(vec![
            serde_json::json!({"type": "light", "shape": "point", "name": "blocked_lamp", "translation": [0, 2, 8], "energy": 50000}),
            serde_json::json!({"type": "mesh", "name": "blocker", "translation": [0, 2, 8],
                "geometry": {"std": "box", "size": [1.5, 1.5, 1.5]}}),
        ])?, Path::new("."))?;
        assert!(active > 100 && promoted > 0, "blocked point light suppressed GI promotion ({promoted}/{active})");

        // #5868: bright sun light behind a single-sided plane whose front
        // face points away from the wall (+z) must also be treated as occluded.
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let (active, promoted, _, _) = measure_gi_budget_counts(&r, make_scene(vec![
            serde_json::json!({"type": "light", "shape": "sun", "name": "blocked_sun", "rotation": [0, 0, 0, 1], "energy": 200}),
            serde_json::json!({"type": "mesh", "name": "blocker_plane", "translation": [0, 2, 8],
                "rotation": [s, 0., 0., s],
                "geometry": crate::test_geometry::plane([40., 40.], [1, 1])}),
        ])?, Path::new("."))?;
        assert!(active > 100 && promoted > 0, "blocked sun light behind back-facing plane suppressed GI promotion ({promoted}/{active})");

        // #5868: non-opaque scene (with a transmissive glass sphere off-screen)
        // exercises the SurfaceQuery fallback path for the opaque blocker.
        let (active, promoted, _, _) = measure_gi_budget_counts(&r, make_scene(vec![
            serde_json::json!({"type": "light", "shape": "point", "name": "blocked_lamp", "translation": [0, 2, 8], "energy": 50000}),
            serde_json::json!({"type": "mesh", "name": "blocker", "translation": [0, 2, 8],
                "geometry": {"std": "box", "size": [1.5, 1.5, 1.5]}}),
            serde_json::json!({"type": "mesh", "name": "glass", "translation": [8, 2, 8],
                "geometry": {"std": "sphere", "radius": 0.5},
                "materials": [{"inputs": {"transmission_weight": 1.0, "specular_roughness": 0.05}}]}),
        ])?, Path::new("."))?;
        assert!(active > 100 && promoted > 0, "blocked point light in non-opaque scene suppressed GI promotion ({promoted}/{active})");

        // Control: when the bright point light IS visible to the wall, direct
        // illumination still suppresses unnecessary GI promotions.
        let (active, promoted, _, _) = measure_gi_budget_counts(&r, make_scene(vec![
            serde_json::json!({"type": "light", "shape": "point", "name": "visible_lamp", "translation": [0, 2, 3], "energy": 50000}),
        ])?, Path::new("."))?;
        assert!(active > 100, "expected active GI receivers with visible lamp, got {active}");
        assert!(promoted * 20 <= active, "visible bright lamp failed to suppress GI promotions ({promoted}/{active})");

        r.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn gi_area_only_specialization_matches_unspecialized_light_kinds() -> Result<()> {
        let r = crate::test_renderer()?;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        let mut scene = vork_scene::v2::Scene::from_json(&std::fs::read(root.join("jitter-aa.json"))?)?;
        scene.render.resolution = [64, 64];
        scene.render.settings = vork_scene::v2::from_test_value(serde_json::json!({"samples": 1, "fast_gi": {}}))?;
        for material in scene.materials.values_mut().filter(|m| m.program == "std/openpbr") {
            material.inputs.insert("transmission_weight".into(), vork_scene::Input::Number(0.));
            material.inputs.insert("geometry_opacity".into(), vork_scene::Input::Number(1.));
        }
        let render = |scene: vork_scene::Scene, expected_light_types: crate::forward_variant::FeatureMask| -> Result<Vec<[f32; 4]>> {
            r.compiler.hit_selections.lock().unwrap().clear();
            let mut installed = r.install_with_options(scene, &root, InstallOptions {
                variants: crate::pipelines::VariantCompile::Inline,
                ..Default::default()
            })?;
            let gi_features = r.compiler.hit_selections.lock().unwrap().iter().find_map(|(_, selected)| match *selected {
                crate::pipelines::ProgramKernel::Gi { features, .. } => Some(features),
                _ => None,
            }).context("GI pipeline selection was not recorded")?;
            assert_eq!(gi_features & crate::forward_variant::FEATURE_LIGHT_TYPES, expected_light_types);
            let mut slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
            Ok(installed.render_frame(&r, &mut slot, 0.)?.linear_rgba.context("linear readback")?)
        };
        let area_only = render(scene.clone(), crate::forward_variant::FEATURE_LIGHT_AREA)?;
        scene.nodes.push(vork_scene::v2::from_test_value(serde_json::json!({
            "type": "light", "name": "zero_point", "shape": "point", "energy": 0.0, "translation": [0, 10, 0]
        }))?);
        let multi_kind = render(scene, crate::forward_variant::FEATURE_LIGHT_TYPES)?;
        crate::test_linear::assert_linear_eq(&area_only, &multi_kind);
        r.errors.check()?;
        Ok(())
    }
}
