//! Hardware ray queries over the installed geometry. Install builds one BLAS per
//! unique static geometry set straight from the shared vertex/index pages;
//! each frame slot owns its TLAS and the BLAS of its deformed streams. The
//! change tracker's object and skin uploads decide when they rebuild. Visibility
//! queries share opaque static hierarchies; identity consumers retain primitives.
//! Only skinning and morphs on a fixed rest mesh prefer native BLAS refits.
use crate::*;

const BUILD_FLAGS: wgpu::AccelerationStructureFlags =
    wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;

/// The scene TLAS at `first` and the alpha table at `first + 1`.
pub(crate) fn layout_entries(first: u32, stages: wgpu::ShaderStages) -> [wgpu::BindGroupLayoutEntry; 2] {
    [
        wgpu::BindGroupLayoutEntry {
            binding: first,
            visibility: stages,
            ty: wgpu::BindingType::AccelerationStructure { vertex_return: false },
            count: None,
        },
        pipelines::buffer_entry(
            first + 1,
            stages,
            wgpu::BufferBindingType::Storage { read_only: true },
        ),
    ]
}

/// AO/GI query outputs: visibility/radiance and the selected world position.
fn storage_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly,
            format, view_dimension: wgpu::TextureViewDimension::D2 }, count: None }
}
/// Ray GI group 0: the shared scene globals (frame.slang), then depth, normals,
/// the AO/visibility output, camera colour, incident output, TLAS and hit table.
/// Group 1 is the scene material table, group 2 the hit buffer array.
pub(crate) fn gi_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    let texture = |binding| wgpu::BindGroupLayoutEntry {
        visibility: compute,
        ..pipelines::texture_entry(binding, wgpu::TextureSampleType::Float { filterable: false }, false)
    };
    let mut entries = pipelines::global_entries();
    entries.extend([texture(11), texture(12), storage_entry(13,wgpu::TextureFormat::Rgba32Float), storage_entry(14,wgpu::TextureFormat::Rgba32Float)]);
    entries.extend(layout_entries(15, compute));
    entries.push(storage_entry(17,wgpu::TextureFormat::Rgba32Float));
    entries.push(pipelines::buffer_entry(18,compute,wgpu::BufferBindingType::Uniform));
    entries.push(pipelines::buffer_entry(19,compute,wgpu::BufferBindingType::Storage {read_only:true}));
    entries.push(texture(20));
    entries.push(wgpu::BindGroupLayoutEntry {
        visibility: compute,
        ..pipelines::texture_entry(22, wgpu::TextureSampleType::Uint, false)
    });
    entries.push(pipelines::buffer_entry(21,compute,wgpu::BufferBindingType::Storage {read_only:true}));
    entries.push(pipelines::environment_texture_entry(23));
    entries.push(pipelines::buffer_entry(24,compute,wgpu::BufferBindingType::Storage {read_only:true}));
    for e in &mut entries {
        e.visibility = compute;
    }
    entries
}

pub(crate) fn gi_read_entries()->Vec<wgpu::BindGroupLayoutEntry> {
    let mut entries=vec![hit_buffers_entry(0,wgpu::ShaderStages::COMPUTE)];
    entries.push(pipelines::buffer_entry(1,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false}));
    entries.push(pipelines::buffer_entry(2,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false}));
    entries.push(pipelines::buffer_entry(3,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:true}));
    entries
}
pub(crate) fn gi_read_layout(d:&wgpu::Device)->wgpu::BindGroupLayout {
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some("GI hit and accumulation buffers"),entries:&gi_read_entries()})
}
/// Group 3 of hit-shading compute kernels: only the hit buffer array (wgpu
/// keeps binding arrays out of groups with uniform buffers; group 2 is the
/// shadow modules' own).
pub(crate) fn hits_layout(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("hit buffers"),
        entries: &[hit_buffers_entry(0, wgpu::ShaderStages::COMPUTE)],
    })
}

/// Ray reflections that shade unseen hits: the scene globals (frame.slang), then
/// colour, depth, normals, ambient, the output, TLAS and hit table. Group 1 is
/// the scene material table, group 3 the hit geometry and reflection field arrays.
pub(crate) fn reflections_hits_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    let texture = |binding| wgpu::BindGroupLayoutEntry {
        visibility: compute,
        ..pipelines::texture_entry(binding, wgpu::TextureSampleType::Float { filterable: false }, false)
    };
    let mut entries = pipelines::global_entries();
    entries.extend([texture(11), texture(12), texture(13), texture(14)]);
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 15,
        visibility: compute,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: crate::passes::reflections::OUTPUT_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2Array,
        },
        count: None,
    });
    entries.extend(layout_entries(16, compute));
    entries.push(pipelines::buffer_entry(18, compute, wgpu::BufferBindingType::Storage {read_only:true}));
    entries.push(pipelines::buffer_entry(19, compute, wgpu::BufferBindingType::Storage {read_only:true}));
    entries.push(pipelines::buffer_entry(20, compute, wgpu::BufferBindingType::Storage {read_only:true}));
    let mut range = pipelines::buffer_entry(21, compute, wgpu::BufferBindingType::Uniform);
    if let wgpu::BindingType::Buffer { has_dynamic_offset, .. } = &mut range.ty {
        *has_dynamic_offset = true;
    }
    entries.push(range);
    entries.push(pipelines::buffer_entry(22,compute,wgpu::BufferBindingType::Storage {read_only:false}));
    entries.push(pipelines::buffer_entry(23,compute,wgpu::BufferBindingType::Storage {read_only:true}));
    for e in &mut entries {
        e.visibility = compute;
    }
    entries
}
/// Geometry and reflection records share the hit-table group.
pub(crate) fn reflection_read_entries()->Vec<wgpu::BindGroupLayoutEntry> {
    vec![hit_buffers_entry(0,wgpu::ShaderStages::COMPUTE),crate::passes::reflections::record_fields_entry(1,true)]
}

/// Group 0 for per-material secondary `hit_program_eval`: scene globals plus `ray_alpha`.
pub(crate) fn hit_eval_global_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    let mut entries = pipelines::global_entries();
    entries.push(pipelines::buffer_entry(11, compute, wgpu::BufferBindingType::Storage { read_only: true }));
    for e in &mut entries {
        e.visibility = compute;
    }
    entries
}

/// Group 4 shared by GI/reflections wavefront stages and `hit_program_eval` (and Group 0 of `hit_eval_scatter`).
pub(crate) fn hit_eval_wavefront_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    let mut config = pipelines::buffer_entry(0, compute, wgpu::BufferBindingType::Uniform);
    if let wgpu::BindingType::Buffer { has_dynamic_offset, .. } = &mut config.ty {
        *has_dynamic_offset = true;
    }
    vec![
        config,
        pipelines::buffer_entry(1, compute, wgpu::BufferBindingType::Storage { read_only: false }),
        pipelines::buffer_entry(2, compute, wgpu::BufferBindingType::Storage { read_only: false }),
        pipelines::buffer_entry(3, compute, wgpu::BufferBindingType::Storage { read_only: false }),
        pipelines::buffer_entry(4, compute, wgpu::BufferBindingType::Storage { read_only: false }),
    ]
}

/// Group 0 for `hit_eval_prefix` (`reset`, `prefix`, `prepare_continue`): holds `hit_eval_args`
/// separately from Group 4 so `dispatch_workgroups_indirect` never conflicts with STORAGE_READ_WRITE.
pub(crate) fn hit_eval_prefix_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    vec![
        pipelines::buffer_entry(0, compute, wgpu::BufferBindingType::Uniform),
        pipelines::buffer_entry(1, compute, wgpu::BufferBindingType::Storage { read_only: false }),
        pipelines::buffer_entry(2, compute, wgpu::BufferBindingType::Storage { read_only: false }),
    ]
}

pub(crate) fn hit_eval_global_layout(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("secondary hit_program_eval globals"),
        entries: &hit_eval_global_entries(),
    })
}

pub(crate) fn hit_eval_wavefront_layout(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("secondary hit wavefront buffers"),
        entries: &hit_eval_wavefront_entries(),
    })
}

pub(crate) fn hit_eval_prefix_layout(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("secondary hit wavefront prefix buffers"),
        entries: &hit_eval_prefix_entries(),
    })
}

/// Group 0 for shipped `hit_eval_gi_resolve`.
pub(crate) fn hit_eval_gi_resolve_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    let mut sources = pipelines::buffer_entry(3, compute, wgpu::BufferBindingType::Uniform);
    if let wgpu::BindingType::Buffer { has_dynamic_offset, .. } = &mut sources.ty {
        *has_dynamic_offset = true;
    }
    vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: compute,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: compute,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: compute,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        sources,
        pipelines::buffer_entry(4, compute, wgpu::BufferBindingType::Storage { read_only: false }),
        pipelines::buffer_entry(5, compute, wgpu::BufferBindingType::Storage { read_only: false }),
        pipelines::buffer_entry(6, compute, wgpu::BufferBindingType::Uniform),
        pipelines::buffer_entry(7, compute, wgpu::BufferBindingType::Storage { read_only: true }),
        pipelines::buffer_entry(8, compute, wgpu::BufferBindingType::Storage { read_only: true }),
        pipelines::buffer_entry(9, compute, wgpu::BufferBindingType::Storage { read_only: true }),
    ]
}

pub(crate) fn hit_eval_gi_resolve_layout(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("secondary hit wavefront GI resolve"),
        entries: &hit_eval_gi_resolve_entries(),
    })
}

/// Group 0 for shipped `hit_eval_refl_resolve`.
pub(crate) fn hit_eval_refl_resolve_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    let mut dispatch = pipelines::buffer_entry(1, compute, wgpu::BufferBindingType::Uniform);
    if let wgpu::BindingType::Buffer { has_dynamic_offset, .. } = &mut dispatch.ty {
        *has_dynamic_offset = true;
    }
    vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: compute,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: crate::passes::reflections::OUTPUT_FORMAT,
                view_dimension: wgpu::TextureViewDimension::D2Array,
            },
            count: None,
        },
        dispatch,
        pipelines::buffer_entry(2, compute, wgpu::BufferBindingType::Storage { read_only: false }),
        pipelines::buffer_entry(3, compute, wgpu::BufferBindingType::Uniform),
        pipelines::buffer_entry(4, compute, wgpu::BufferBindingType::Storage { read_only: true }),
        pipelines::buffer_entry(5, compute, wgpu::BufferBindingType::Storage { read_only: true }),
        pipelines::buffer_entry(6, compute, wgpu::BufferBindingType::Uniform),
        pipelines::buffer_entry(7, compute, wgpu::BufferBindingType::Storage { read_only: false }),
    ]
}

pub(crate) fn hit_eval_refl_resolve_layout(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("secondary hit wavefront reflections resolve"),
        entries: &hit_eval_refl_resolve_entries(),
    })
}

pub(crate) struct WavefrontBuffers {
    pub(crate) config_stride: u32,
    pub(crate) prefix_bind: wgpu::BindGroup,
    pub(crate) wf_bind: wgpu::BindGroup,
    pub(crate) eval_globals: wgpu::BindGroup,
    pub(crate) eval_hits: wgpu::BindGroup,
    pub(crate) args: wgpu::Buffer,
    pub(crate) config: wgpu::Buffer,
    pub(crate) requests: wgpu::Buffer,
    pub(crate) bins: wgpu::Buffer,
    pub(crate) pending: wgpu::Buffer,
}

pub(crate) fn secondary_wavefront_max_hits(d: &wgpu::Device) -> u32 {
    let base: u32 = if d.adapter_info().backend == wgpu::Backend::Metal {
        65_536
    } else {
        262_144
    };
    let planes = u64::from(crate::programs::hit_transfer_planes());
    let limit = d.limits().max_storage_buffer_binding_size.min(d.limits().max_buffer_size);
    let max_by_limit = (limit / (planes * 16)).min(u64::from(base)) as u32;
    max_by_limit.max(4096)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn secondary_wavefront_buffers(
    d: &wgpu::Device,
    s: &InstalledScene,
    frame_rays: &FrameRays,
    uniform: &wgpu::Buffer,
    objects: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    cluster_config: &wgpu::Buffer,
    cluster_lights: &wgpu::Buffer,
    light_tree: &wgpu::Buffer,
    max_hits: u32,
    pixel_slots: u32,
    pending_vec4s: u32,
    extra_pending_vec4s: u32,
    has_continue: bool,
) -> Result<WavefrontBuffers> {
    let authored_bins = u32::try_from(s.hit_eval_units.len())?;
    let total_bins = authored_bins + 1;
    let stride = d.limits().min_uniform_buffer_offset_alignment.max(16);
    let words_per_entry = (stride as usize) / 4;
    let mut config_words = vec![0u32; (authored_bins as usize + 1) * words_per_entry];
    config_words[0..4].copy_from_slice(&[0, max_hits, total_bins, pixel_slots]);
    for b in 0..authored_bins {
        let at = (b as usize + 1) * words_per_entry;
        config_words[at..at + 4].copy_from_slice(&[b + 1, max_hits, total_bins, pixel_slots]);
    }
    let config = crate::init(
        d,
        "secondary hit wavefront config",
        bytemuck::cast_slice(&config_words),
        wgpu::BufferUsages::UNIFORM,
    );
    let requests_bytes = u64::from(max_hits) * 4 * 16;
    let bins_words = 3u64
        + 3 * u64::from(total_bins)
        + u64::from(max_hits)
        + u64::from(pixel_slots)
        + if has_continue { u64::from(max_hits) } else { 0 };
    let bins_bytes = bins_words * 4;
    let transfer_bytes = u64::from(max_hits) * u64::from(crate::programs::hit_transfer_planes()) * 16;
    let pending_bytes = (u64::from(max_hits) * u64::from(pending_vec4s) + u64::from(extra_pending_vec4s)) * 16;
    let args_bytes = (8 + 4 * u64::from(total_bins)) * 4;

    let limits = d.limits();
    crate::gpu_memory::storage_binding(&limits, "secondary hit wavefront transfer", transfer_bytes, "reduce resolution")?;
    crate::gpu_memory::storage_binding(&limits, "secondary hit wavefront pending", pending_bytes, "reduce resolution")?;

    let requests = s.transients.buffer(d, "secondary hit wavefront requests", requests_bytes, wgpu::BufferUsages::STORAGE);
    let bins = s.transients.buffer(d, "secondary hit wavefront bins", bins_bytes, wgpu::BufferUsages::STORAGE);
    let transfer = s.transients.buffer(d, "secondary hit wavefront transfer", transfer_bytes, wgpu::BufferUsages::STORAGE);
    let pending = s.transients.buffer(d, "secondary hit wavefront pending", pending_bytes, wgpu::BufferUsages::STORAGE);
    let args = s.transients.buffer(
        d,
        "secondary hit wavefront indirect args",
        args_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
    );

    let config_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: &config,
        offset: 0,
        size: std::num::NonZeroU64::new(16),
    });
    let prefix_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("secondary hit wavefront prefix"),
        layout: &hit_eval_prefix_layout(d),
        entries: &[
            entry(0, config_binding.clone()),
            entry(1, bins.as_entire_binding()),
            entry(2, args.as_entire_binding()),
        ],
    });
    let wf_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("secondary hit wavefront buffers"),
        layout: &hit_eval_wavefront_layout(d),
        entries: &[
            entry(0, config_binding),
            entry(1, requests.as_entire_binding()),
            entry(2, bins.as_entire_binding()),
            entry(3, transfer.as_entire_binding()),
            entry(4, pending.as_entire_binding()),
        ],
    });
    let installed_rays = s.rays.as_ref().context("secondary wavefront needs installed rays")?;
    let mut global_entries = pipelines::ray_globals(s, uniform, objects, lights, cluster_config, cluster_lights, light_tree);
    global_entries.push(entry(11, installed_rays.alpha.as_entire_binding()));
    let eval_globals = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("secondary hit_program_eval globals"),
        layout: &hit_eval_global_layout(d),
        entries: &global_entries,
    });
    let geometry = frame_rays.hit_bindings();
    let eval_hits = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("secondary hit_program_eval hit buffers"),
        layout: &hits_layout(d),
        entries: &[entry(0, wgpu::BindingResource::BufferArray(&geometry))],
    });
    Ok(WavefrontBuffers {
        config_stride: stride,
        prefix_bind,
        wf_bind,
        eval_globals,
        eval_hits,
        args,
        config,
        requests,
        bins,
        pending,
    })
}


/// Raster geometry buffers double as BLAS inputs only in scenes that trace rays.
pub(crate) fn geometry_usage(rays: bool) -> wgpu::BufferUsages {
    if rays {
        wgpu::BufferUsages::BLAS_INPUT
    } else {
        wgpu::BufferUsages::empty()
    }
}

fn intern_buffer(buffers: &mut Vec<HitBuffer>, buffer: HitBuffer) -> u32 {
    buffers.iter().position(|b| *b == buffer).unwrap_or_else(|| {
        buffers.push(buffer);
        buffers.len() - 1
    }) as u32
}

/// Where one draw's ray-hit corners live in the raster buffers (hit.slang):
/// positions, indices and the packed attribute stream of its VertexLayout,
/// addressed through the hit buffer array. No second copy of geometry.
fn hit_record(
    draw: &install::Draw,
    buffers: &mut Vec<HitBuffer>,
    leader: Option<usize>,
    displaced: Option<(usize, u64)>,
) -> [u32; constants::RAY_HIT_RECORD_WORDS] {
    use vork_slang::registry as reg;
    let mut slot = |buffer| intern_buffer(buffers, buffer);
    if let Some(shape) = &draw.curves {
        let controls = slot(if draw.computed {HitBuffer::Deformed(leader.expect("computed curve leader"))} else {HitBuffer::Static(shape.controls.clone())});
        let spans = slot(HitBuffer::Static(shape.source.clone()));
        let cones = if shape.posed_cones {
            slot(HitBuffer::CurveCones(leader.expect("computed curve leader")))
        } else {
            shape.cones.as_ref().map_or(controls, |b| slot(HitBuffer::Static(b.clone())))
        };
        let attributes = slot(if draw.computed {HitBuffer::Attributes(leader.unwrap())} else {HitBuffer::Static(draw.attributes.clone())});
        let history=if draw.computed {slot(HitBuffer::Previous(leader.unwrap()))} else {controls};
        let rest=slot(HitBuffer::Static(shape.controls.clone()));
        let mut record=[0; constants::RAY_HIT_RECORD_WORDS];
        record[reg::HIT_CURVE_CONTROLS]=controls;
        record[reg::HIT_CURVE_SPANS]=spans;
        record[reg::HIT_CURVE_CONES]=cones;
        record[reg::HIT_CURVE_ATTRIBUTES]=attributes;
        record[reg::HIT_CURVE_STRIDE]=draw.curve_attribute_stride;
        record[reg::HIT_CURVE_HISTORY]=history;
        record[reg::HIT_CURVE_REST]=rest;
        record[reg::HIT_CURVE_COMPUTED]=u32::from(draw.computed);
        record[reg::HIT_GEOMETRY_KIND]=reg::HIT_KIND_CURVE;
        record[reg::HIT_PRIMITIVE_START]=draw.primitive_start;
        return record;
    }
    if let Some(splat)=&draw.procedural_points {
        let points=slot(HitBuffer::Static(draw.vertices.clone()));
        let offsets=slot(HitBuffer::Static(splat.attribute_offsets.clone()));
        let (pose,base,stride,attributes)=if let Some((page,offset))=displaced {
            (slot(HitBuffer::EvaluatedPage(page)),(offset/4) as u32+2,10,points)
        } else if draw.computed {
            let leader=leader.expect("computed sphere leader");
            (slot(HitBuffer::Deformed(leader)),0,10,slot(HitBuffer::Attributes(leader)))
        } else {(points,0,splat.stride,points)};
        let mut record=[0; constants::RAY_HIT_RECORD_WORDS];
        record[reg::HIT_POINT_POSE]=pose;
        record[reg::HIT_POINT_BASE]=base;
        record[reg::HIT_POINT_STRIDE]=stride;
        record[reg::HIT_POINT_OFFSETS]=offsets;
        record[reg::HIT_POINT_CHANNELS]=u32::from(draw.layout.custom);
        record[reg::HIT_POINT_ATTRIBUTES]=attributes;
        record[reg::HIT_POINT_ATTRIBUTE_STRIDE]=splat.stride;
        record[reg::HIT_GEOMETRY_KIND]=splat.primitive.hit_kind();
        record[reg::HIT_POINT_REST]=points;
        record[reg::HIT_PRIMITIVE_START]=draw.primitive_start;
        return record;
    }
    let layout = draw.layout;
    let deformed = layout.deform;
    let (positions, base, stride) = if let Some((page, offset)) = displaced {
        (slot(HitBuffer::EvaluatedPage(page)), (offset / 4) as u32, DeformedVertex::WORDS as u32)
    } else {
        match leader {
        Some(leader) => (slot(HitBuffer::Deformed(leader)), 0, DeformedVertex::WORDS as u32),
        None => (slot(HitBuffer::Static(draw.vertices.clone())), (draw.vertex_offset / 4) as u32, (layout.vertex_stride()/4) as u32),
        }
    };
    let indices = slot(HitBuffer::Static(draw.indices.clone()));
    let attributes = slot(if draw.computed || layout.points { HitBuffer::Attributes(leader.expect("evaluated attribute leader")) } else { HitBuffer::Static(draw.attributes.clone()) });
    const NONE: u32 = 0xff;
    // Float offsets within a vertex: deformed normals/tangents follow the pose.
    let (normal, tangent, rest, surface) = if deformed {
        (3, 6, 0, 3)
    } else {
        (0, if layout.tangent { 3 } else { NONE }, NONE, 3 + if layout.tangent { 4 } else { 0 })
    };
    let uv = |set: usize| {
        let packed = layout.uv[set];
        if packed == constants::VERTEX_DEFAULT_UV { NONE } else { surface + 2 * u32::from(packed) }
    };
    let uv_count = layout.uv.iter().filter(|&&p| p != constants::VERTEX_DEFAULT_UV).map(|&p| u32::from(p) + 1).max().unwrap_or(0);
    let color = surface + 2 * uv_count;
    let custom = color + if layout.color { 4 } else { 0 };
    // Pulled draws read the compact pose rows through one shape's connectivity.
    debug_assert!(!draw.pulled_points || layout.points, "pulled points use the compact point layout");
    let points = if draw.pulled_points { reg::HIT_TRIANGLE_POINTS_SHARED }
        else if layout.points { reg::HIT_TRIANGLE_POINTS_COMPACT } else { reg::HIT_TRIANGLE_POINTS_NONE };
    [
        positions,
        base,
        // HIT_TRIANGLE_ADDRESS, by the points field below.
        if draw.adaptive_point_lod { u32::MAX } else if draw.pulled_points { (draw.indices.size() / 4) as u32 } else { stride },
        indices,
        (draw.index_offset / 4) as u32,
        attributes,
        if layout.points {0} else {(draw.attribute_offset() / 4) as u32},
        (layout.attribute_stride() / 4) as u32,
        normal | tangent << 8 | rest << 16 | if deformed { reg::HIT_TRIANGLE_DEFORMED } else { 0 } | points,
        uv(0) | uv(1) << 8 | (if layout.color { color } else { NONE }) << 16 | (if layout.custom > 0 { custom } else { NONE }) << 24,
        0, // Primitive offset within the authored draw.
    ]
}
/// One element of the hit buffer array: an installed raster buffer, or a
/// deformation leader's range of the frame slot's deform pool.
#[derive(Clone, PartialEq)]
pub(crate) enum HitBuffer {
    CurveCones(usize),
    Static(wgpu::Buffer),
    Deformed(usize),
    /// Interleaved previous/next pose, used only by software raster controls.
    Previous(usize),
    PreviousPage(usize),
    EvaluatedPage(usize),
    Attributes(usize),
}
/// Installed buffers are bound whole by both camera and ray-hit readers.
/// Evaluated ranges have already been admitted by the geometry page planner.
fn admit_static_hit_buffers(limits: &wgpu::Limits, buffers: &[HitBuffer]) -> Result<()> {
    for (index, buffer) in buffers.iter().enumerate() {
        if let HitBuffer::Static(buffer) = buffer {
            crate::gpu_memory::storage_binding(limits, &format!("hit geometry buffer {index}"), buffer.size(), "reduce geometry or instance count")?;
        }
    }
    Ok(())
}
/// Resolve installed hit records to the frame slot's evaluated geometry ranges.
pub(crate) fn resolve_hit_buffers(buffers: &[HitBuffer], deforms: &[Option<EvaluatedGeometry>]) -> Vec<(wgpu::Buffer, u64, u64)> {
    buffers.iter().map(|b| match b {
        HitBuffer::PreviousPage(i) => {let b=&deforms[*i].as_ref().unwrap().previous_output.buffer;(b.clone(),0,b.size())},
        HitBuffer::CurveCones(i) => {let b=deforms[*i].as_ref().unwrap().curves.as_ref().unwrap().cones.as_ref().unwrap(); (b.clone(),0,b.size())},
        HitBuffer::Previous(i) => {let b=&deforms[*i].as_ref().expect("evaluated history").previous_output;(b.buffer.clone(),b.offset,b.size)},
        HitBuffer::Attributes(i) => { let b=deforms[*i].as_ref().unwrap().attributes.as_ref().unwrap(); (b.clone(),0,b.size()) },
        HitBuffer::Static(buffer) => (buffer.clone(), 0, buffer.size()),
        HitBuffer::EvaluatedPage(leader) => {
            let output = &deforms[*leader].as_ref().expect("evaluated page").output;
            (output.buffer.clone(), 0, output.buffer.size())
        }
        HitBuffer::Deformed(leader) => {
            let output = &deforms[*leader].as_ref().expect("deformation leader output").output;
            (output.buffer.clone(), output.offset, output.size)
        }
    }).collect()
}
/// The hit buffer array binding; unused slots stay unbound (partially bound).
pub(crate) fn hit_bindings(buffers: &[(wgpu::Buffer, u64, u64)]) -> Vec<wgpu::BufferBinding<'_>> {
    buffers.iter().map(|(buffer, offset, size)| wgpu::BufferBinding {
        buffer, offset: *offset, size: std::num::NonZeroU64::new(*size),
    }).collect()
}
/// The hit-buffer group shared by compute surface kernels.
pub(crate) fn hits_bind(d: &wgpu::Device, buffers: &[(wgpu::Buffer, u64, u64)]) -> wgpu::BindGroup {
    let bindings = hit_bindings(buffers);
    d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hit buffers"),
        layout: &hits_layout(d),
        entries: &[entry(0, wgpu::BindingResource::BufferArray(&bindings))],
    })
}
/// Device features the hit buffer array needs (rt::require).
pub(crate) const HIT_BUFFER_FEATURES: wgpu::Features = wgpu::Features::BUFFER_BINDING_ARRAY
    .union(wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY)
    .union(wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING)
    .union(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY);
/// Path, ray GI, ray refraction and probes shade hit surfaces (hit.slang).
pub(crate) fn traces_hit_surfaces(scene: &Scene) -> bool {
    ray_refraction(scene) || other_hit_surfaces(scene)
}
/// Hit shading still needed after installed materials prove there is no solid glass.
pub(crate) fn other_hit_surfaces(scene: &Scene) -> bool {
    ray_indirect(scene) || scene.render.settings.integrator.reflections() == Some(vork_scene::Reflections::Ray) || scene.render.settings.integrator.is_path()
        || scene.render.settings.integrator.probe_volume().is_some()
}
/// The hit buffer array layout entry (`count` elements, partially bound).
pub(crate) fn hit_buffers_entry(binding: u32, stages: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        count: std::num::NonZeroU32::new(constants::RAY_HIT_BUFFERS),
        ..pipelines::buffer_entry(binding, stages, wgpu::BufferBindingType::Storage { read_only: true })
    }
}

/// Installed triangle-shadow permission, including automatic local lights.
pub(crate) fn traces_shadows(kind: &NodeKind) -> bool {
    kind.casts_shadows()
        && !matches!(kind, NodeKind::Light { shape: vork_scene::LightShape::Environment, .. })
}

// Reserve unknown environment exports and imported lights before compilation.
// Installed consumers refine this reservation against actual evaluated lights.
fn automatic_light_shadows(scene: &Scene) -> bool {
    fn possible(nodes: &[Node]) -> bool {
        nodes.iter().any(|node| (matches!(node.kind,
            NodeKind::Light { .. }) && node.kind.casts_shadows())
            || matches!(node.kind, NodeKind::Light { shape: vork_scene::LightShape::Environment, .. } | NodeKind::Asset { .. })
            || possible(&node.children))
    }
    scene.render.settings.integrator.shadow_method() == vork_scene::ShadowMethod::Auto
        && surface_transport_required(scene) && possible(&scene.nodes)
}
pub(crate) fn installed_shadow_rays(scene: &Scene, nodes: &[EvalNode]) -> bool {
    if scene.render.settings.integrator.shadow_method()!=vork_scene::ShadowMethod::Auto {return ray_shadows(scene);}
    scene.render.settings.integrator.subsurface_method().is_some()
        || (surface_transport_required(scene)
            && nodes.iter().any(|node| traces_shadows(&node.node.kind)))
}

/// Scene options that trace rays, as their scene paths.
fn options(scene: &Scene) -> Vec<String> {
    ray_options(scene, ray_refraction(scene))
}
pub(crate) fn ray_options(scene: &Scene, refraction: bool) -> Vec<String> {
    let mut out = Vec::new();
    if crate::catcher::has_mattes(scene) {out.push("node matte transport (is_holdout/is_shadow_catcher)".into());}
    if !scene.render.settings.integrator.is_path()
        && scene.render.settings.integrator.shadow_method() == vork_scene::ShadowMethod::Ray {
        out.push("ray-traced shadows".into());
    } else if automatic_light_shadows(scene) {
        out.push("automatic light shadows".into());
    }
    if scene.render.settings.integrator.is_path() {
        out.push("path transport".into());
    }
    if scene.render.settings.integrator.subsurface_method().is_some() {
        out.push("spatial subsurface scattering".into());
    }
    if scene.render.settings.integrator.reflections() == Some(vork_scene::Reflections::Ray) {
        out.push("glossy reflections".into());
    }
    if refraction {out.push("glass refraction".into());}
    if ray_indirect(scene) {
        out.push("diffuse indirect lighting".into());
    }
    if scene.render.settings.integrator.probe_volume().is_some() && surface_transport_required(scene) {
        out.push("retained indirect lighting".into());
    }
    out
}
/// Ray-traced diffuse indirect: install keeps hit attributes in the ray table.
pub(crate) fn ray_indirect(scene: &Scene) -> bool {
    scene.render.settings.integrator.indirect().is_some_and(|gi| gi.method == vork_scene::FastGiMethod::Ray)
}

// Groups, cameras and lights cannot receive surface transport. Imported and
// procedural geometry remain required/unknown; never infer absence from views
// or visibility, since captures and secondary rays can see other receivers.
fn surface_transport_required(scene:&Scene)->bool {
    fn any(nodes:&[vork_scene::v2::Node])->bool {
        nodes.iter().any(|node| !matches!(&node.kind,NodeKind::Node{..} | NodeKind::Camera{..} | NodeKind::Light{..}) || any(&node.children))
    }
    any(&scene.nodes)
}

pub(crate) fn resolve_indirect(scene:&mut Scene,features:wgpu::Features)->Result<()> {
    let required=surface_transport_required(scene);
    // An aggregate field cannot separate World receiver classes. Preserve the
    // scene's links with the complete per-receiver query provider instead.
    fn linked_world(nodes:&[vork_scene::v2::Node])->bool {
        nodes.iter().any(|n| matches!(&n.kind,NodeKind::Light {shape:vork_scene::LightShape::Environment,illuminates:Some(_),..}) || linked_world(&n.children))
    }
    let linked_world=linked_world(&scene.nodes) || scene.geometry.values().any(|g|matches!(g.topology,vork_scene::v2::Topology::Implicit));
    let Some(raster)=scene.render.settings.integrator.raster_mut() else {return Ok(())};
    let Some(gi)=raster.fast_gi.as_mut() else {return Ok(())};
    if gi.method!=vork_scene::FastGiMethod::Auto {return Ok(())}
    if !required {raster.fast_gi=None;raster.probes=None;return Ok(())}
    let queries=features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY | HIT_BUFFER_FEATURES);
        ensure!(queries,"effect unavailable: diffuse indirect lighting needs complete scene queries; use a ray-query capable adapter, simplify the scene");
        if linked_world { raster.probes=None; }
        // Integrate the receiver hemisphere before displaying retained lighting.
        // Exact receiver-to-probe connections remain cache leak guards, not
        // point-light silhouettes projected directly onto the primary surface.
        gi.method=vork_scene::FastGiMethod::Ray;
    Ok(())
}

pub(crate) fn automatic_indirect_requested(scene:&Scene)->bool {
    scene.render.settings.integrator.raster().is_some_and(|r|r.fast_gi.as_ref().is_some_and(|gi|gi.method==vork_scene::FastGiMethod::Auto))
        && surface_transport_required(scene)
}

/// Conservative preflight before assets/programs are installed. Imported materials
/// and program outputs are unknown here; native OpenPBR uses the normal compiler's
/// transmission capability, including animated and textured weights.
pub(crate) fn may_refract(scene: &Scene) -> bool {
    fn assets(nodes: &[Node]) -> bool {
        nodes.iter().any(|n| matches!(n.kind, NodeKind::Asset { .. }) || assets(&n.children))
    }
    if assets(&scene.nodes) {return true;}
    let Ok(animated) = materials::animated_inputs(scene) else {return true;};
    programs::candidate_surface_materials(scene).any(|(name, material)| {
        if material.implementation() != vork_scene::v2::MaterialImplementation::OpenPbr {return true;}
        let inputs = animated.get(name).cloned().unwrap_or_default();
        materials::openpbr_values(scene, Some(name), &inputs, |_| Ok(0))
            .map_or(true, |m|m.transmissive)
    })
}

/// Device creation precedes compiled program capabilities. Reserve queries for
/// possible solid SSS or RGB connections; installation refines unknown programs.
pub(crate) fn possible_transport_queries(scene: &Scene) -> bool {
    let needs_queries = || -> Result<bool> {
        let animated = materials::animated_inputs(scene)?;
        let empty = Default::default();
        for (name, material) in programs::candidate_surface_materials(scene) {
            if material.implementation() != vork_scene::v2::MaterialImplementation::OpenPbr {
                return Ok(true);
            }
            let inputs = animated.get(name).unwrap_or(&empty);
            if materials::openpbr_values(scene, Some(name), inputs, |_| Ok(0))?.spatial_subsurface() {
                return Ok(true);
            }
        }
        Ok(false)
    };
    needs_queries().unwrap_or(true) || may_refract(scene)
}

/// Thin and solid camera interfaces both need scene boundary transport.
pub(crate) fn automatic_refraction(scene: &Scene) -> bool {
    scene.render.settings.integrator.raster().is_some_and(|r|r.refraction == vork_scene::Refraction::Auto) && may_refract(scene)
}
pub(crate) fn automatic_refraction_supported(_device_type: wgpu::DeviceType, features: wgpu::Features) -> bool {
    // Complete interface transport depends on capabilities, including software
    // queries; a CPU classification cannot strand it after public overrides retire.
    features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY | HIT_BUFFER_FEATURES)
}

/// Elide screen capture for opaque scenes and select a provider for automatic refraction.
pub(crate) fn resolve_refraction(scene: &mut Scene, device_type: wgpu::DeviceType, features: wgpu::Features) {
    if !scene.render.settings.integrator.raster().is_some_and(|r| matches!(r.refraction, vork_scene::Refraction::Auto | vork_scene::Refraction::Screen)) {return;}
    let transmission = may_refract(scene);
    if let Some(raster) = scene.render.settings.integrator.raster_mut() {
        raster.refraction = if !transmission {
            vork_scene::Refraction::Environment
        } else if raster.refraction == vork_scene::Refraction::Auto && automatic_refraction_supported(device_type, features) {
            vork_scene::Refraction::Ray
        } else {
            vork_scene::Refraction::Screen
        };
    }
}

pub(crate) fn ray_refraction(scene: &Scene) -> bool {
    scene.render.settings.integrator.raster().is_some_and(|r|r.refraction == vork_scene::Refraction::Ray)
}

/// Resolve the authored automatic reflection technique once, before planning.
/// Adapter admission already guarantees ray queries; scene absence disables work.
pub(crate) fn resolve_reflections(scene: &mut Scene) {
    let required=surface_transport_required(scene);
    if let Some(raster) = scene.render.settings.integrator.raster_mut()
        && raster.reflections == vork_scene::Reflections::Auto
    {
        if !required {
            raster.reflections=vork_scene::Reflections::Environment;
            return;
        }
        // Neither World nor the directional capture currently certifies the
        // filtered lobe's local visibility/radiance residual. Unknown error
        // cannot qualify an approximation at any roughness, including one.
        // Keep sampling instead of turning roughness into a correctness limit.
        raster.reflections = vork_scene::Reflections::Ray;
    }
}

/// Automatic transport requests the optional query capability during startup;
/// only the resolved scene determines whether installation needs an AS.
pub(crate) fn automatic_reflections_requested(scene: &Scene) -> bool {
    scene.render.settings.integrator.reflections() == Some(vork_scene::Reflections::Auto)
        && surface_transport_required(scene)
}

/// Compute trace effects become known when Slang compiles the programs at install. Until then a compute program
/// that can reach `trace` (by name, or through a file or import not read here) reserves ray queries.
pub(crate) fn may_trace(program: &vork_scene::v2::Program) -> bool {
    program.is_compute() && program.source.as_deref().is_none_or(source_may_trace)
}

/// Whether Slang `source` can reach `trace`: by name, or through an include or
/// an import other than vork, whose text is not read here.
pub(crate) fn source_may_trace(source: &str) -> bool {
    source.contains("trace")
        || source.contains('#')
        || source.match_indices("import").any(|(at, word)| {
            let name = source[at + word.len()..].split(';').next().unwrap_or("").trim();
            name != "vork"
        })
}

/// What drawing `scene` needs from the device: what its own space needs, and what each of its parts needs (a
/// world inside a canvas, a canvas pictured in a world, and theirs in turn), since every part is drawn on the
/// document's one device. A canvas's own drawing traces nothing. A world is judged before its assets and
/// programs are installed, so a technique it may resolve to counts as needed: installation then chooses among
/// techniques this device provides and never asks for more.
pub(crate) fn device_needs(scene: &Scene) -> Result<crate::DeviceNeeds> {
    fn capture_track(track: &vork_scene::v2::Track) -> bool {
        track.path.last().is_some_and(|field| matches!(field.as_str(),
            "filter" | "mask" | "clip-path" | "opacity" | "isolation" | "mix-blend-mode"))
    }
    let canvas = scene.is_canvas();
    let approximate = crate::raster_admission::approximates(scene);
    let mut needs = crate::DeviceNeeds {
        ray_queries: !canvas && ((!approximate && scene.propagation.is_some()) || scene.programs.values().any(may_trace) || uses_rays(scene) || possible_transport_queries(scene) || automatic_refraction(scene)
            || automatic_reflections_requested(scene) || automatic_indirect_requested(scene)),
        prefer_layered_captures: canvas && scene.animation.iter().flat_map(|layer| layer.tracks.iter().flatten()).any(capture_track),
    };
    let mut parts = Vec::new();
    scene.visit_space_nodes(|node, part| {
        if part { parts.push(node); }
        if canvas && !needs.prefer_layered_captures {
            needs.prefer_layered_captures = node.filter.is_some() || node.mask.is_some() || node.clip_path.is_some()
                || node.opacity != 1.0 || node.isolation == vork_scene::v2::Isolation::Isolate
                || node.mix_blend_mode != vork_scene::v2::MixBlendMode::Normal
                || node.animation.iter().flat_map(|layer| layer.tracks.iter().flatten()).any(capture_track);
        }
    });
    for part in parts {
        if needs == crate::DeviceNeeds::ALL { break; }
        // A part's needs follow from its nodes and the document's settings, not from the size it is drawn at.
        let part = scene.composition_scene(&part.name, scene.render.resolution).with_context(|| format!("node {:?}", part.name))?;
        needs = needs.with(device_needs(&part)?);
    }
    Ok(needs)
}

/// Any ray technique: the install builds acceleration structures.
pub(crate) fn uses_rays(scene: &Scene) -> bool {
    installed_rays(scene, ray_refraction(scene))
}
/// Refine conservative preflight after imported/program material capabilities exist.
pub(crate) fn installed_rays(scene: &Scene, refraction: bool) -> bool {
    !ray_options(scene, refraction).is_empty()
}
/// Ray AO is required when authored or keyed strength can activate it.

/// Ray-traced light shadows: the forward shader variant reads the TLAS.
pub(crate) fn ray_shadows(scene: &Scene) -> bool {
    automatic_light_shadows(scene)
        || scene.render.settings.integrator.shadow_method() == vork_scene::ShadowMethod::Ray
        || scene.render.settings.integrator.subsurface_method().is_some()
}

#[derive(Debug)]
pub(crate) struct NoSupportedGpu;

impl std::fmt::Display for NoSupportedGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(adapter_help())
    }
}

fn adapter_help() -> &'static str {
    if cfg!(target_os = "macos") {
        "No supported ray-tracing GPU; Apple Silicon is required on macOS."
    } else if cfg!(target_os = "windows") {
        "No supported ray-tracing GPU. For slow CPU rendering, install a Vulkan loader and a recent Mesa lavapipe Vulkan driver (with its ICD manifest), then set VORK_GPU=cpu (or --gpu cpu). Windows CPU rendering has not been qualified."
    } else {
        "No eligible hardware Vulkan adapter with the required renderer features. For slow CPU rendering, install recent Mesa Vulkan drivers (mesa-vulkan-drivers on Debian/Ubuntu; mesa-vulkan-drivers or vulkan-swrast elsewhere) and set VORK_GPU=cpu (or --gpu cpu)."
    }
}

pub(crate) fn check_adapter_requirements(
    info: &wgpu::AdapterInfo, features: wgpu::Features, required: wgpu::Features, allow_cpu: bool,
) -> Result<()> {
    if !features.contains(required) {
        return Err(anyhow::Error::new(crate::NoEligibleAdapter(format!(
            "Adapter {} ({:?}) is missing required features {:?}.",
            info.name, info.backend, required - features,
        ))).context(NoSupportedGpu));
    }
    if info.device_type == wgpu::DeviceType::Cpu && !allow_cpu {
        return Err(anyhow::Error::new(crate::NoEligibleAdapter(format!(
            "Adapter {} ({:?}) renders on the CPU. Select --gpu cpu to use software rendering.",
            info.name, info.backend,
        ))).context(NoSupportedGpu));
    }
    Ok(())
}

#[test]
fn capable_cpu_reports_the_opt_in_when_hardware_is_required() {
    let info = wgpu::AdapterInfo {
        name: "software device".into(), vendor: 0, device: 0, device_type: wgpu::DeviceType::Cpu,
        device_pci_bus_id: String::new(), driver: String::new(), driver_info: String::new(),
        backend: wgpu::Backend::Vulkan, subgroup_min_size: 32, subgroup_max_size: 32,
        transient_saves_memory: false,
    };
    let features = wgpu::Features::EXPERIMENTAL_RAY_QUERY | HIT_BUFFER_FEATURES;
    let error = check_adapter_requirements(&info, features, features, false).unwrap_err();
    assert!(error.is::<NoSupportedGpu>());
    let cause = error.root_cause().to_string();
    assert!(cause.contains("software device") && cause.contains("--gpu cpu"), "{cause}");
    assert!(check_adapter_requirements(&info, features, features, true).is_ok());
    let missing = check_adapter_requirements(&info, HIT_BUFFER_FEATURES, features, true).unwrap_err();
    assert!(missing.root_cause().to_string().contains("RAY_QUERY"));
}

/// Ray techniques are explicit scene choices; a device without ray queries is an
/// error naming the option, never a silent fallback to another technique.
pub(crate) fn require(r: &Renderer, scene: &Scene) -> Result<()> {
    if scene.render.settings.integrator.is_path() && let Some(message) = &r.path_unavailable {
        bail!(crate::gpu_memory::DeviceLimit(message.clone()));
    }
    let supported = r
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
    let adapter = format!("{} ({:?})", r.adapter_info.name, r.adapter_info.backend);
    if let Some(message) = missing(scene, supported, &adapter) {
        bail!(crate::gpu_memory::DeviceLimit(message));
    }
    ensure!(
        !traces_hit_surfaces(scene) || r.device.features().contains(HIT_BUFFER_FEATURES),
        crate::gpu_memory::DeviceLimit(format!("{} reads hit geometry through storage buffer arrays ({HIT_BUFFER_FEATURES:?}); adapter {adapter} lacks them",
            options(scene).join(", ")))
    );
    Ok(())
}
fn missing(scene: &Scene, supported: bool, adapter: &str) -> Option<String> {
    let chosen = options(scene);
    (!supported && !chosen.is_empty()).then(|| {
        let effect=if ray_indirect(scene) {"diffuse indirect lighting; "} else {""};
        format!(
            "effect unavailable: {effect}{} needs hardware ray queries (wgpu EXPERIMENTAL_RAY_QUERY); adapter {adapter} has none; use a ray-query capable adapter",
            chosen.join(", ")
        )
    })
}

/// Driver size arithmetic can wrap before the reported primitive limit. Budget
/// a 256-byte node pair per triangle; the backend also checks actual bytes.
pub(crate) fn blas_triangle_budget(limits: &wgpu::Limits) -> u32 {
    u64::from(limits.max_blas_primitive_count)
        .min(limits.max_buffer_size / 256)
        .min(u64::from(u32::MAX / 3)) as u32
}

fn draw_no_duplicate(draw: &install::Draw, material: &Material) -> bool {
    draw.ray_nonopaque || !material.opaque_blocker || material.medium_boundary || material.subsurface
}

fn triangles(
    alpha_tested: bool,
    no_duplicate: bool,
    vertex_count: u32,
    index_count: u32,
) -> wgpu::BlasTriangleGeometrySizeDescriptor {
    wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count,
        index_format: Some(wgpu::IndexFormat::Uint32),
        index_count: Some(index_count),
        // Alpha-tested draws and non-idempotent candidate surfaces (thin/null
        // sheets, medium boundaries, subsurface reservoirs) require single
        // delivery. Pure opaque blockers omit NO_DUPLICATE_ANY_HIT_INVOCATION
        // so backends can enable spatial splits (SBVH).
        flags: if alpha_tested {
            wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION
        } else if no_duplicate {
            wgpu::AccelerationStructureGeometryFlags::OPAQUE
                | wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION
        } else {
            wgpu::AccelerationStructureGeometryFlags::OPAQUE
        },
    }
}
fn blas(
    d: &wgpu::Device,
    label: &str,
    size: &wgpu::BlasTriangleGeometrySizeDescriptor,
) -> wgpu::Blas {
    blas_geometries(d, label, std::slice::from_ref(size))
}
fn blas_geometries(d: &wgpu::Device, label: &str, sizes: &[wgpu::BlasTriangleGeometrySizeDescriptor]) -> wgpu::Blas {
    d.create_blas(
        &wgpu::CreateBlasDescriptor {
            label: Some(label),
            flags: BUILD_FLAGS,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        },
        wgpu::BlasGeometrySizeDescriptors::Triangles {
            descriptors: sizes.to_vec(),
        },
    )
}
fn geometry<'a>(
    size: &'a wgpu::BlasTriangleGeometrySizeDescriptor,
    vertices: &'a wgpu::Buffer,
    first_vertex: u32,
    stride: u64,
    indices: &'a wgpu::Buffer,
    first_index: u32,
) -> wgpu::BlasGeometries<'a> {
    wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
        size,
        vertex_buffer: vertices,
        first_vertex,
        vertex_stride: stride,
        index_buffer: Some(indices),
        first_index: Some(first_index),
        transform_buffer: None,
        transform_buffer_offset: None,
    }])
}

/// Install-owned static BLAS, shared by every frame slot, and the ray table:
/// RAY_SLOT_WORDS per TLAS instance (first corner word, or NO_ALPHA when opaque;
/// the material record; first hit-triangle word, or NO_ALPHA; the first slot
/// points to the optional shadow-containment table), then TEXCOORD_0,
/// TEXCOORD_1 and vertex-colour alpha of each index of the alpha-tested draws
/// (five words per corner), then the hit triangles of `indirect.method: ray` scenes.
pub(crate) struct Rays {
    /// All installed BLAS geometry accepts opaque intersections directly.
    pub(crate) opaque: bool,
    /// Per instance: authored double sidedness and path solid-exit eligibility.
    instance_options: Vec<crate::gpu_tlas::InstanceOptions>,
    /// Offset of the path emitter topology in the shared ray table.
    pub(crate) emitters: u32,
    /// Number of mesh emitter sources written at `emitters` in `alpha`.
    pub(crate) emitter_sources: u32,
    pub(crate) probe_emitters: bool,
    pub(crate) emitter_weights: Option<crate::emitter_weights::Plan>,
    /// Offset of per-instance solid-boundary capability descriptors.
    pub(crate) boundaries: u32,
    /// Per-object solid identity for raster camera interfaces.
    pub(crate) object_boundaries: u32,
    /// Offset of per-instance authored mesh identities for spatial BSSRDFs.
    pub(crate) subsurface: u32,
    /// Offset of per-solid records (constants::PATH_SOLID_WORDS each).
    pub(crate) occupancy_solids: u32,
    pub(crate) occupancy_solid_count: u32,
    /// Offset of the path camera film inverse CDF in the shared ray table.
    pub(crate) film_filter: u32,
    /// Per draw; None for deformed draws, whose BLAS are frame-private.
    blas: Vec<Option<wgpu::Blas>>,
    hit_record_words: Vec<Option<u32>>,
    edited_slots: std::collections::HashMap<usize, [Option<usize>; 3]>,
    visibility_groups: Vec<VisibilityGroup>,
    walk_slots: Vec<(usize,u32)>,
    points: Vec<Option<PointShape>>,
    point_rows: Vec<Option<u32>>,
    /// Dense TLAS slots represented by shared opaque visibility hierarchies.
    #[cfg(test)]
    grouped_instances: Vec<bool>,
    /// Ray topology; opacity headers use this same CandidateInstanceIndex order.
    pub(crate) instances: Vec<(usize,u32)>,
    /// Every frame slot uses the installed topology and descriptor ABI.
    placement_pipeline: crate::gpu_tlas::Pipelines,
    /// Per draw: `(alpha_tested, no_duplicate_any_hit)` for deformed BLAS geometry.
    alpha_tested: Vec<(bool, bool)>,
    shadow_solids: Vec<bool>,
    shadow_bounds: Option<crate::shadow_containment::Plan>,
    pub(crate) alpha: wgpu::Buffer,
    /// The hit buffer array's elements (hit records index them).
    pub(crate) hit_buffers: Vec<HitBuffer>,
    pub(crate) implicit: [u32;4],
}
/// An immutable query snapshot for compute. Every potentially selected target must
/// be static; simulation writers cannot create an implicit read/write AS cycle.
pub(crate) struct ComputeSnapshot {
    pub has_curves: bool,
    pub has_hidden_colliders: bool,
    pub objects: wgpu::Buffer,
    pub rays: Rays,
    pub tlas: wgpu::Tlas,
}
impl ComputeSnapshot {
    pub(crate) fn new(r:&Renderer,filters:&[vork_slang::QueryFilter],source:&vork_scene::v2::Scene,nodes:&[install::EvalNode],roots:&[install::MeshRoot],draws:&[install::Draw],objects:&[Object],materials:&[Material],integrator:&vork_scene::Integrator)->Result<Self> {
        let mut selected=Vec::new();
        let mut hidden_objects=std::collections::BTreeSet::new();
        let mut matched_objects=std::collections::BTreeSet::new();
        let solids=crate::passes::path::solids(draws,roots,materials)?;
        let absorbing:std::collections::BTreeSet<_>=draws.iter().filter(|d|d.implicit.is_none() && materials[d.material].solid_absorption)
            .flat_map(|d|d.instances.clone()).filter_map(|object|solids.owners.get(object as usize).copied().filter(|&id|id!=u32::MAX)).collect();
        for (draw_id,draw) in draws.iter().enumerate() {
            for object in draw.instances.clone() {
                let record=&objects[object as usize];
                let public=record.opacity[1] as u32;
                // An animated mask may enter any category; only exact identity
                // proves that a changing object is outside the read set.
                let reads=filters.iter().any(|f|(f.mask!=0 || f.include_hidden) && f.object.is_none_or(|id|id==public));
                if !reads {continue;}
                let node=&nodes[roots[object as usize].node];
                ensure!(!node.dynamic && !draw.evaluated() && !crate::compute::places_instances(source,&node.node),
                    "compute trace requires immutable target geometry; object {public} can change or depends on compute; select a static collider with object_id");
                ensure!(draw.implicit.is_none(),"compute trace does not yet support implicit target geometry");
                ensure!(draw.procedural_points.as_ref().is_none_or(|shape|shape.primitive.analytic()),"compute trace does not support Gaussian point targets; select a mesh collider with object_id");
                // Match transport's installed mask, including its auxiliary
                // opaque/solid categories, without evaluating a hit material.
                let determinant=record.model.determinant();
                let valid_transform=determinant!=0. && determinant.is_finite() && record.model.is_finite();
                let mut mask=if !valid_transform {0} else {record.metadata[1] & 255};
                if gi_occluder(draw, &materials[draw.material], false) && mask&constants::RAY_DIFFUSE!=0 {mask|=constants::RAY_GI_OCCLUDER;}
                if solids.owners.get(object as usize).is_some_and(|id|absorbing.contains(id)) && mask&constants::RAY_SHADOW!=0 {mask|=constants::RAY_SHADOW_SOLID;}
                let matched_visible=filters.iter().any(|f|f.mask as u32&mask!=0 && f.object.is_none_or(|id|id==public));
                let matched_hidden=valid_transform && mask==0
                    && filters.iter().any(|f|f.include_hidden && f.object==Some(public));
                if matched_visible || matched_hidden {
                    selected.push((draw_id,object));
                    matched_objects.insert(public);
                    if matched_hidden {hidden_objects.insert(object);}
                }
            }
        }
        let unmatched_colliders:std::collections::BTreeSet<u32>=filters.iter()
            .filter(|f|f.include_hidden)
            .filter_map(|f|f.object)
            .filter(|id|!matched_objects.contains(id))
            .collect();
        for id in unmatched_colliders {
            crate::warnings::dropped(
                "particle_collider_unmatched",
                serde_json::json!({"object": id}),
                format!("warning: sim/particles collider object {id} matched zero static collider meshes; assign pass_index {id} to a static mesh with non-zero scale"),
            );
        }
        let rays=Rays::new(r,draws,&selected,objects,&[],true,false,false,materials,integrator,integrator.path().map(|p| p.quality.film_filter.width),&[],&[],&[],&[],&[],false,None)?;
        let packed=gpu_objects(objects);
        let object_buffer=init(&r.device,"compute query objects",bytemuck::cast_slice(&packed),wgpu::BufferUsages::STORAGE);
        let tlas=r.device.create_tlas(&wgpu::CreateTlasDescriptor {label:Some("compute query snapshot"),max_instances:rays.instances.len().max(1) as u32,flags:BUILD_FLAGS,update_mode:wgpu::AccelerationStructureUpdateMode::Build});
        let mut encoder=r.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {label:Some("compute query snapshot build")});
        if rays.instances.is_empty() {
            encoder.build_acceleration_structures(std::iter::empty(),std::iter::once(&tlas));
        } else {
            let instances:Vec<_>=rays.instances.iter().enumerate().map(|(slot,&(draw,object))| {
                let visibility = if hidden_objects.contains(&object) {
                    255 | crate::gpu_tlas::FORCE_HIDDEN_MASK
                } else {
                    255
                };
                (object,!materials[draws[draw].material].transparent,visibility,rays.shadow_solids[slot],rays.blas[draw].as_ref().expect("static query BLAS").clone())
            }).collect();
            let poses:Vec<_>=rays.instances.iter().zip(&rays.point_rows).map(|(&(draw,_),row)|row.map(|row| {
                let shape=rays.points[draw].as_ref().unwrap();
                shape.pose(shape.rest_poses.clone(),row*8+4,row)
            })).collect();
            let placement=crate::gpu_tlas::Placement::with_points(r,&object_buffer,&instances,&rays.placement_pipeline,&poses,&rays.instance_options)?;
            placement.encode(&mut encoder,&tlas, false);
        }
        crate::command_finish::Segments::submit(&r.queue,encoder);
        let has_curves = selected.iter().any(|&(draw, _)| draws[draw].curves.is_some());
        let has_hidden_colliders = !hidden_objects.is_empty();
        Ok(Self {objects:object_buffer,rays,tlas,has_curves,has_hidden_colliders})
    }
}

/// Visibility-only opaque geometry needs neither primitive material IDs nor hit
/// attributes. Static instances with identical transforms, masks, groups and material sidedness can
/// share one triangle hierarchy without changing the rays' intersection space.
struct VisibilityGroup { slot: usize, blas: wgpu::Blas }

/// The scene TLAS can serve every walk when all its slots belong to one owner.
fn subsurface_walk_slots(
    instances: &[(usize, u32)],
    ids: &[u32],
    subsurface_draw: impl Fn(usize) -> bool,
) -> Vec<(usize, u32)> {
    if ids.is_empty() {
        return Vec::new();
    }
    let owners: std::collections::HashSet<_> = instances.iter()
        .filter(|&&(draw, _)| subsurface_draw(draw))
        .map(|&(_, object)| ids[object as usize])
        .collect();
    if owners.is_empty() {
        return Vec::new();
    }
    if owners.len() == 1 {
        let &owner = owners.iter().next().unwrap();
        if instances.iter().all(|&(_, object)| ids[object as usize] == owner) {
            return Vec::new();
        }
    }
    instances.iter().enumerate().filter_map(|(slot, &(_, object))| {
        let owner = ids[object as usize];
        owners.contains(&owner).then_some((slot, 1u32 << (owner % 8)))
    }).collect()
}

pub(crate) fn build_aabb_blas(
    renderer: &Renderer,
    label: &str,
    bounds: &wgpu::Buffer,
    count: u32,
) -> Result<wgpu::Blas> {
    let device = &renderer.device;
    let size = wgpu::BlasAabbGeometrySizeDescriptor {
        count,
        flags: wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION,
    };
    let blas = device.create_blas(
        &wgpu::CreateBlasDescriptor {
            label: Some(label),
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        },
        wgpu::BlasGeometrySizeDescriptors::Aabbs { descriptors: vec![size.clone()] },
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    encoder.build_acceleration_structures(
        [&wgpu::BlasBuildEntry {
            blas: &blas,
            geometry: wgpu::BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry {
                size: &size, buffer: bounds, offset: 0, stride: 24,
            }]),
        }],
        std::iter::empty(),
    );
    renderer.wait(Some(crate::command_finish::Segments::submit(&renderer.queue, encoder)))?;
    Ok(blas)
}

/// Shared immutable shape for compact computed point placements. The ray hit
/// record retains the original draw/point identity independently of TLAS slots.
struct PointShape {
    blas: wgpu::Blas,
    count: u32,
    indices: u32,
    vtx_start: u32,
    idx_start: u32,
    rest_poses: wgpu::Buffer,
    /// Disc rows: u, v and normal per row, three vec4s each.
    frames: Option<wgpu::Buffer>,
}
impl PointShape {
    fn pose(&self, poses: wgpu::Buffer, word: u32, row: u32) -> crate::gpu_tlas::PointPose {
        crate::gpu_tlas::PointPose {poses, word, frame: self.frames.as_ref().map(|frames| (frames.clone(), row * 3))}
    }
}
fn point_shapes(r: &Renderer, draws: &[install::Draw], materials: &[Material]) -> Result<Vec<Option<PointShape>>> {
    let mut shared=std::collections::HashMap::new();
    draws.iter().map(|draw| {
        if draw.procedural_points.is_some() {return Ok(None);}
        let Some(mesh)=draw.exit_geometry.as_ref().filter(|mesh|!mesh.point_centers.is_empty()) else {return Ok(None)};
        let count=mesh.point_centers.len();
        let (vtx_start, vertices, idx_start, indices) = if mesh.adaptive_point_lod {
            let template = crate::points::adaptive_template();
            (template.rt_vtx_start, template.rt_vtx_count, template.rt_idx_start, template.rt_idx_count)
        } else {
            let repeats = if mesh.shared_point_shape { 1 } else { count };
            ensure!(mesh.vertices.len()%repeats==0 && mesh.indices.len()%repeats==0,"invalid repeated point topology");
            (0, mesh.vertices.len()/repeats, 0, mesh.indices.len()/repeats)
        };
        let positions:Vec<_>=if mesh.adaptive_point_lod {
            mesh.vertices[vtx_start..vtx_start+vertices].iter().map(|v|v.NORMAL).collect()
        } else {
            crate::points::template(mesh,vertices)?.into_iter().map(|(offset,_)|offset).collect()
        };
        let connectivity=&mesh.indices[idx_start..idx_start+indices];
        let no_duplicate = draw_no_duplicate(draw, &materials[draw.material]);
        let mut hash=blake3::Hasher::new();hash.update(bytemuck::cast_slice(&positions));hash.update(bytemuck::cast_slice(connectivity));hash.update(&[u8::from(draw.ray_nonopaque), u8::from(no_duplicate)]);
        let key=hash.finalize();
        let built=if let Some(built)=shared.get(&key) {wgpu::Blas::clone(built)} else {
            let size=triangles(draw.ray_nonopaque,no_duplicate,vertices.try_into()?,indices.try_into()?);
            let built=blas(&r.device,"shared point shape BLAS",&size);
            let usage=wgpu::BufferUsages::BLAS_INPUT;
            let positions=init(&r.device,"shared point shape positions",bytemuck::cast_slice(&positions),usage);
            let connectivity=init(&r.device,"shared point shape indices",bytemuck::cast_slice(connectivity),usage);
            let mut encoder=r.device.create_command_encoder(&Default::default());
            encoder.build_acceleration_structures([&wgpu::BlasBuildEntry {blas:&built,geometry:geometry(&size,&positions,0,12,&connectivity,0)}],std::iter::empty());
            crate::command_finish::Segments::submit(&r.queue,encoder);
            shared.insert(key,built.clone());built
        };
        ensure!(mesh.point_widths.len()==count,"point widths lost during shape installation");
        let poses:Vec<_>=mesh.point_centers.iter().zip(&mesh.point_widths).flat_map(|(center,width)|[[center[0],center[1],center[2],*width];2]).collect();
        let rest_poses=init(&r.device,"authored point endpoints",bytemuck::cast_slice(&poses),wgpu::BufferUsages::STORAGE);
        let frames=(!mesh.point_normals.is_empty()).then(|| {
            let frames:Vec<_>=mesh.point_normals.iter().flat_map(|&normal| {
                let normal=Vec3::from(normal);
                let (u,v)=crate::points::disc_frame(normal);
                [u.extend(0.),v.extend(0.),normal.extend(0.)].map(|axis|axis.to_array())
            }).collect();
            init(&r.device,"authored point disc frames",bytemuck::cast_slice(&frames),wgpu::BufferUsages::STORAGE)
        });
        Ok(Some(PointShape {blas:built,count:count.try_into()?,indices:indices.try_into()?,vtx_start:vtx_start.try_into()?,idx_start:idx_start.try_into()?,rest_poses,frames}))
    }).collect()
}


fn checked_placement_count(counts:impl IntoIterator<Item=u32>,limit:u32)->Result<u32> {
    let mut total=0u32;
    for count in counts {total=total.checked_add(count).filter(|&n|n<=limit).with_context(|| crate::gpu_memory::device_limit("point placements in TLAS", format_args!("{} instances",u64::from(total)+u64::from(count)), format_args!("{limit} instances"), "reduce point pool size or instance count"))?;}
    Ok(total)
}

// Diffuse continuation and connection rays share this membership across geometry types.
fn gi_occluder(draw: &install::Draw, material: &Material, full_coverage: bool) -> bool {
    !material.transparent && !(full_coverage && draw.ray_nonopaque && material.fractional_coverage)
}

pub(crate) fn uses_evaluated_coverage(draw: &install::Draw, material: &Material) -> bool {
    (draw.computed || draw.pulled_points) && draw.procedural_points.is_none() && draw.curves.is_none()
        && material.ray_coverage_uses_corners
        && material.closest_coverage != materials::ClosestCoverage::Full
}

/// Material bindings are final only after geometry reuse and primitive groups.
/// Resolve candidate flags per binding. Retain corners only when scalar
/// coverage can read them. Geometry buffers remain shared.
pub(crate) fn prepare_coverage(draws: &mut [install::Draw], materials: &[Material]) -> Result<()> {
    let mut shared = std::collections::HashMap::new();
    for draw in draws {
        let material = &materials[draw.material];
        draw.ray_nonopaque = draw.procedural_points.is_none() && draw.curves.is_none()
            && material.closest_coverage != materials::ClosestCoverage::Full;
        if !draw.ray_nonopaque || !material.ray_coverage_uses_corners
            || uses_evaluated_coverage(draw, material) {
            draw.ray_corners = None;
            continue;
        }
        let geometry = draw.exit_geometry.as_ref().context("ray opacity needs retained geometry")?;
        let key = (std::sync::Arc::as_ptr(geometry), draw.primitive_start, draw.count);
        draw.ray_corners = Some(shared.entry(key).or_insert_with(|| {
            let start = draw.primitive_start as usize * 3;
            std::sync::Arc::new(geometry.indices[start..start + draw.count as usize].iter().map(|&i| {
                let v = &geometry.vertices[i as usize];
                let uv1 = if v.TANGENT[3].abs() >= 2. { [0.; 2] } else { v.TEXCOORD_1 };
                [v.TEXCOORD_0[0], v.TEXCOORD_0[1], uv1[0], uv1[1], v.COLOR_0[3]]
            }).collect::<Vec<_>>())
        }).clone());
    }
    Ok(())
}
const NO_ALPHA: u32 = u32::MAX;
/// A page descriptor resolves through a draw's final stream. Choose an anchor
/// that still publishes this page even when its original allocator anchor
/// subsequently published a private stream.
fn hit_pages(r: &Renderer, draws: &[install::Draw]) -> Result<Vec<Option<(usize,u64)>>> {
    use crate::geometry_chain::Kind;
    let (skin, _) = crate::passes::deform::page_layout(draws, &r.device.limits())?;
    let (displaced, _) = crate::displacement::page_layout(draws, &r.device.limits())?;
    let mut anchors = std::collections::HashMap::new();
    Ok(draws.iter().enumerate().map(|(i, draw)| {
        let (displacement, (page, offset)) = match draw.final_stage? {
            Kind::Deform => (false, skin[i]?),
            Kind::Displace => (true, displaced[i]?),
            Kind::Compute => return None,
        };
        Some((*anchors.entry((displacement,page)).or_insert(i),offset))
    }).collect())
}
fn hit_leader(draw: &install::Draw, index: usize) -> Option<usize> {
    use crate::geometry_chain::Kind;
    match draw.final_stage? {
        Kind::Displace => Some(draw.displacement_leader.unwrap_or(index)),
        Kind::Deform if draw.displacement.is_none() && !draw.computed => draw.evaluation_leader(),
        _ => Some(index),
    }
}
/// The decoupled camera's draw table (decoupled.slang CameraGeometry): per draw,
/// RAY_SLOT_WORDS words whose third addresses its hit record, then the records.
/// Camera slots read their triangles through the records ray hits use, with
/// the draw index in place of a TLAS instance.
pub(crate) fn draw_table(r: &Renderer, draws: &[install::Draw]) -> Result<(wgpu::Buffer, Vec<HitBuffer>)> {
    draw_table_with_history(r, draws, r.adapter_info.device_type == wgpu::DeviceType::Cpu)
}

fn field_root_limit(dims: [u32; 3]) -> u32 {
    // The ray starts in one cell and can cross each sample plane once.
    // Each trilinear restriction yields at most four rounded endpoints or
    // bracketed roots. The bounding box can contribute two more crossings.
    let cells = 1 + dims.into_iter().map(u64::from).sum::<u64>();
    u32::try_from(4 * cells + 2).unwrap_or(u32::MAX)
}

// Mixed walks add the AS crossing allowance and two phase transitions to
// this word. Oversized theoretical sums may still complete on every ray.
fn packed_field_visit_limit(visits: u64) -> u32 {
    let maximum = u32::MAX - vork_slang::registry::RAY_QUERY_CROSSING_ALLOWANCE - 2;
    visits.min(u64::from(maximum)) as u32
}

#[cfg(test)]
#[test]
fn overlapping_field_budget_saturates_before_mixed_walk_additions() {
    let limit = u32::MAX - vork_slang::registry::RAY_QUERY_CROSSING_ALLOWANCE - 2;
    let visits = (u64::from(field_root_limit([32768, 2, 2])) + 1) * 32768;
    assert!(visits > u64::from(u32::MAX));
    assert_eq!(packed_field_visit_limit(visits), limit);
    assert_eq!(packed_field_visit_limit(3), 3);
}

#[cfg(test)]
#[test]
fn field_root_budget_checks_all_axes_before_narrowing() {
    assert_eq!(field_root_limit([3, 5, 7]), 66);
    let last = (u32::MAX - 6) / 4;
    assert_eq!(field_root_limit([last - 2, 1, 1]), 4 * last + 6);
    assert_eq!(field_root_limit([last - 1, 1, 1]), u32::MAX);
    assert_eq!(field_root_limit([u32::MAX; 3]), u32::MAX);
}

pub(crate) fn draw_table_with_history(r: &Renderer, draws: &[install::Draw], history: bool) -> Result<(wgpu::Buffer, Vec<HitBuffer>)> {
    let pages = hit_pages(r, draws)?;
    let slot_words = constants::RAY_SLOT_WORDS;
    // Exit-tree buffer index, reserved, hit record; one slot even without draws.
    let mut words = vec![NO_ALPHA; draws.len().max(1) * slot_words];
    let mut buffers = Vec::new();
    for (i, draw) in draws.iter().enumerate() {
        words[slot_words * i + 2] = words.len() as u32;
        let leader=hit_leader(draw,i);
        words.extend(hit_record(draw, &mut buffers, leader, pages[i]));
        if history {
            // A software-only tail follows the ordinary hit record; existing
            // readers use its explicit address and retain their unchanged ABI.
            let vertex_words = DeformedVertex::WORDS as u32;
            let (buffer,base,stride,next)=if let Some((page,offset))=pages[i] {
                (HitBuffer::PreviousPage(page),(offset/4) as u32*2,2*vertex_words,vertex_words)
            } else if let Some(leader)=leader {
                (HitBuffer::Previous(leader),0,2*vertex_words,vertex_words)
            } else {
                (HitBuffer::Static(draw.vertices.clone()),(draw.vertex_offset/4) as u32,(draw.layout.vertex_stride()/4) as u32,0)
            };
            let buffer=intern_buffer(&mut buffers,buffer);
            words.extend([buffer,base,stride,next]);
        }
        if let Some(field) = &draw.implicit {
            words[slot_words * i + 1] = words.len() as u32;
            words.extend(field.dims);
            words.push(field.spans.len() as u32);
            for (buffer, span) in &field.spans {
                let slot = intern_buffer(&mut buffers, HitBuffer::Static(buffer.clone()));
                words.extend([slot, span.offset, span.first, span.count]);
            }
            words.push(intern_buffer(&mut buffers,HitBuffer::Static(field.acceleration.buffer.clone())));
            words.push(field_root_limit(field.dims));
        }
        if let Some(tree) = &draw.exit_bvh {
            words[slot_words * i] = intern_buffer(&mut buffers, HitBuffer::Static(tree.clone()));
        }
    }
    ensure!(
        buffers.len() <= constants::RAY_HIT_BUFFERS as usize,
        "camera hits address {} geometry buffers; the hit buffer array holds {}",
        buffers.len(),
        constants::RAY_HIT_BUFFERS
    );
    admit_static_hit_buffers(&r.device.limits(), &buffers)?;
    crate::gpu_memory::storage_binding(&r.device.limits(), "camera draw table", words.len() as u64 * 4, "reduce geometry or instance count")?;
    let table = init(&r.device, "decoupled draw table", bytemuck::cast_slice(&words), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    // A binding array needs one element even without draws.
    r.errors.check()?;
    if buffers.is_empty() {
        buffers.push(HitBuffer::Static(table.clone()));
    }
    Ok((table, buffers))
}
fn alpha_table(
    r: &Renderer,
    draws: &[install::Draw],
    materials: &[Material],
    instances: &[(usize, u32)],
    hits: bool,
    full_coverage: bool,
    motion_history: bool,
    point_rows: &[Option<u32>],
    points: &[Option<PointShape>],
    film_radius: Option<f32>,
    buffers: &mut Vec<HitBuffer>,
    emitters: &[u32],
    implicit_sources: &[u32],
    boundary_ids: &[u32],
    subsurface_ids: &[u32],
    subsurface_bounds: &[[f32; 6]],
    walk_slots: &[(usize,u32)],
    solids: &[crate::passes::path::PathSolid],
    shadow_solids: &[bool],
    solid_owners: &[u32],
    shadow_bounds: Option<&mut crate::shadow_containment::Plan>,
) -> Result<(wgpu::Buffer, u32, u32, u32, u32, u32, u32, [u32;4], Vec<Option<u32>>)> {
    let pages = hit_pages(r, draws)?;
    let slot_words = constants::RAY_SLOT_WORDS;
    let mut words: Vec<u32> = instances
        .iter()
        .flat_map(|&(draw, _)| [NO_ALPHA, draws[draw].material as u32, NO_ALPHA, NO_ALPHA])
        .collect();
    words.resize(words.len().max(slot_words), NO_ALPHA);
    let mut first = std::collections::HashMap::new();
    for (slot, &(draw, _)) in instances.iter().enumerate() {
        let source = &draws[draw];
        let Some(corners) = &source.ray_corners else {
            if source.ray_nonopaque {
                words[slot_words * slot] = if uses_evaluated_coverage(source, &materials[source.material]) {
                    vork_slang::registry::RAY_EVALUATED_ALPHA
                } else {
                    vork_slang::registry::RAY_MATERIAL_ALPHA
                };
            }
            continue;
        };
        let start = *first
            .entry(std::sync::Arc::as_ptr(corners))
            .or_insert_with(|| words.len() as u32);
        if start == words.len() as u32 {
            words.extend(corners.iter().flatten().map(|v| v.to_bits()));
        }
        words[slot_words * slot] = start + point_rows[slot].map_or(0,|row|row*points[draw].as_ref().unwrap().indices*5);
    }
    // Hit records, one per draw: aliases of a deformation share its leader's pose.
    let mut records = std::collections::HashMap::new();
    for (slot, &(draw, _)) in instances.iter().enumerate() {
        // Even scalar shadow coverage needs connectivity at triangle edges.
        // Only proven opaque blockers can terminate without looking it up.
        if !hits && draws[draw].curves.is_none()
            && !draw_no_duplicate(&draws[draw], &materials[draws[draw].material])
            && words[slot_words * slot] != vork_slang::registry::RAY_EVALUATED_ALPHA {
            continue;
        }
        let start = *records.entry((draw,point_rows[slot])).or_insert_with(|| {
            let start = words.len() as u32;
            let leader = hit_leader(&draws[draw],draw);
            let mut record=hit_record(&draws[draw], buffers, leader, pages[draw]);
            if let Some(row)=point_rows[slot] {
                let shape=points[draw].as_ref().unwrap();
                let first=row*shape.indices;
                if draws[draw].layout.points {
                    // This TLAS instance intersects the first shape's local indices.
                    // Resolve its pose and attribute row once, when building the hit table.
                    let poses=record[1]+2;
                    record[1]=poses+row*10;
                    record[vork_slang::registry::HIT_TRIANGLE_ADDRESS]=poses+shape.count*10+shape.vtx_start*5;
                    record[4]+=shape.idx_start;
                    record[6]+=row*record[7];
                } else {
                    record[4]+=first;
                }
                record[vork_slang::registry::HIT_GEOMETRY_KIND]|=vork_slang::registry::HIT_TRIANGLE_POINT_ROW;
                if shape.frames.is_some() {
                    record[vork_slang::registry::HIT_GEOMETRY_KIND] |= vork_slang::registry::HIT_TRIANGLE_DISC_FRAME;
                }
                record[vork_slang::registry::HIT_PRIMITIVE_START]=first/3;
            }
            words.extend(record);
            if motion_history {
                // Four-word history tail matching draw_table_with_history; u32::MAX
                // marks static local geometry so motion reuses the hit's local point.
                let vertex_words = DeformedVertex::WORDS as u32;
                let row_offset = point_rows[slot]
                    .filter(|_| draws[draw].layout.points)
                    .map_or(0, |row| row * 2 * vertex_words);
                let tail = if draws[draw].curves.is_some() {
                    [u32::MAX, 0, 0, 0]
                } else if let Some((page, offset)) = pages[draw] {
                    let buffer = intern_buffer(buffers, HitBuffer::PreviousPage(page));
                    [buffer, (offset / 4) as u32 * 2 + row_offset, 2 * vertex_words, vertex_words]
                } else if let Some(leader) = leader {
                    let buffer = intern_buffer(buffers, HitBuffer::Previous(leader));
                    [buffer, row_offset, 2 * vertex_words, vertex_words]
                } else {
                    [u32::MAX, 0, 0, 0]
                };
                words.extend(tail);
            }
            start
        });
        words[slot_words * slot + 2] = start;
    }
    ensure!(
        buffers.len() <= constants::RAY_HIT_BUFFERS as usize,
        "ray hits address {} geometry buffers; the hit buffer array holds {}",
        buffers.len(),
        constants::RAY_HIT_BUFFERS
    );
    let fields:Vec<_>=instances.iter().enumerate().filter(|(_, (d,_))|draws[*d].implicit.is_some()).collect();
    // Aggregate root visits for a straight ray. Reserve one terminal visit per
    // field and two query/field phase transitions in the mixed traversal.
    // Compute the largest sum here so additions in every shader fit uint.
    let total_limit_word = words.len();
    words.push(0);
    let implicit_offset = u32::try_from(words.len())?;
    let mut root_visits = 0u64;
    words.resize(words.len()+fields.len()*3,0);
    for (row,&(instance,&(draw,object))) in fields.iter().enumerate() {
        let field=draws[draw].implicit.as_ref().unwrap();
        let descriptor=u32::try_from(words.len()).context("implicit descriptor exceeds the ray table range")?;
        words[implicit_offset as usize+row*3..implicit_offset as usize+row*3+3].copy_from_slice(&[instance as u32,object,descriptor]);
        words.extend(field.dims);
        words.push(field.spans.len() as u32);
        for (buffer,span) in &field.spans {
            let slot=intern_buffer(buffers,HitBuffer::Static(buffer.clone()));
            words.extend([slot,span.offset,span.first,span.count]);
        }
        words.push(intern_buffer(buffers,HitBuffer::Static(field.acceleration.buffer.clone())));
        let roots = field_root_limit(field.dims);
        // Ray descriptors extend the shared grid descriptor with GI membership.
        words.extend([roots, u32::from(gi_occluder(&draws[draw], &materials[draws[draw].material], full_coverage))]);
        root_visits = root_visits.saturating_add(u64::from(roots) + 1);
    }
    words[total_limit_word] = packed_field_visit_limit(root_visits);
    admit_static_hit_buffers(&r.device.limits(), buffers)?;
    ensure!(buffers.len()<=constants::RAY_HIT_BUFFERS as usize,"implicit grids exceed hit-buffer capacity");
    let implicit=[implicit_offset,fields.len() as u32,words.len() as u32,implicit_sources.len() as u32];
    words.extend_from_slice(implicit_sources);
    let emitter_offset = words.len() as u32;
    words.extend_from_slice(emitters);
    let boundary_offset = words.len() as u32;
    if !boundary_ids.is_empty() {
        words.extend(instances.iter().map(|&(draw, object)| {
            let boundary=boundary_ids[object as usize];
            if boundary==NO_ALPHA && materials[draws[draw].material].preserve_solid_backfaces
                && solid_owners.get(object as usize).is_some_and(|&owner|owner!=NO_ALPHA) {
                constants::RAY_OPAQUE_SOLID_OWNER
            } else {boundary}
        }));
    }
    let object_boundary_offset=words.len() as u32;
    words.extend_from_slice(boundary_ids);
    let walk_bounds = if subsurface_bounds.is_empty() {
        NO_ALPHA
    } else {
        let at = u32::try_from(words.len())?;
        words.extend(subsurface_bounds.iter().flatten().map(|v| v.to_bits()));
        at
    };
    // Compact walk slots address the original hit records through this mapping.
    let walk_mapping = u32::try_from(words.len())?;
    words.extend(walk_slots.iter().map(|&(slot,_)|slot as u32));
    let walk_identities = u32::try_from(words.len())?;
    words.extend(walk_slots.iter().map(|&(slot,_)|subsurface_ids[instances[slot].1 as usize]));
    words.extend([walk_bounds, walk_mapping, walk_identities]);
    let subsurface_offset=words.len() as u32;
    if !subsurface_ids.is_empty() {
        words.extend(instances.iter().map(|&(_,object)|subsurface_ids[object as usize]));
    }
    // Occupancy reads the count even for an empty solid set.
    let can_evict=solids.iter().any(|s|s.lo!=Vec3::splat(f32::NEG_INFINITY) || s.hi!=Vec3::splat(f32::INFINITY));
    words.extend([u32::from(can_evict),u32::try_from(solids.len())?]);
    let bounds_offset = words.len() as u32;
    words.extend(solids.iter().flat_map(|s| -> [u32; constants::PATH_SOLID_WORDS] {
        [s.lo.x.to_bits(), s.lo.y.to_bits(), s.lo.z.to_bits(), s.hi.x.to_bits(), s.hi.y.to_bits(), s.hi.z.to_bits(), s.row]
    }));
    words.extend(crate::passes::path::contact_clearances(solids).into_iter().map(f32::to_bits));
    words.extend(crate::passes::path::contact_neighbor_errors(solids).into_iter().map(f32::to_bits));
    if solids.len()<=8 {
        words.extend(solids.iter().flat_map(|s|s.contact_bounds.0.to_array().into_iter().chain(s.contact_bounds.1.to_array())).map(f32::to_bits));
    }
    // The first slot publishes only potentially absorbing solid identities.
    // Clear/depth-zero interfaces need no occupancy query beyond an emitter.
    let eligible=instances.iter().zip(shadow_solids).filter_map(|(&(_,object),&absorbing)| {
        let solid=solid_owners.get(object as usize).copied().unwrap_or(NO_ALPHA);
        (absorbing && solid!=NO_ALPHA).then_some(solid)
    }).collect::<std::collections::BTreeSet<_>>();
    if !eligible.is_empty() {
        let identities=words.len() as u32;
        words.extend(instances.iter().map(|&(_,object)|solid_owners.get(object as usize).copied().unwrap_or(NO_ALPHA)));
        let unbounded:Vec<_>=eligible.into_iter().filter(|&id|solids[id as usize].shadow_bounds.is_none()).collect();
        let (buffer,count)=if let Some(plan)=shadow_bounds {
            plan.slot=intern_buffer(buffers,HitBuffer::Static(plan.template.clone()));
            (plan.slot,plan.count)
        } else {(NO_ALPHA,0)};
        ensure!(buffers.len()<=constants::RAY_HIT_BUFFERS as usize,"shadow bounds exceed ray hit-buffer capacity");
        let table=words.len() as u32;
        let unbounded_count = u32::try_from(unbounded.len())?;
        let visits = u32::try_from(u64::from(unbounded_count) + u64::from(count))?;
        words.extend([unbounded_count,bounds_offset,identities,buffer,count,visits]);
        words.extend(unbounded);
        words[constants::RAY_SHADOW_TABLE_WORD]=table;
    }
    let film_filter = words.len() as u32;
    if let Some(radius) = film_radius { crate::sampling::append_path_filter(&mut words, radius); }
    let bytes = words.len() as u64 * 4;
    let limits = r.device.limits();
    ensure!(
        bytes <= u64::from(limits.max_storage_buffer_binding_size)
            && bytes <= limits.max_buffer_size,
        crate::gpu_memory::device_limit("ray table", format_args!("{bytes} bytes"), format_args!("storage binding={} bytes, buffer={} bytes",limits.max_storage_buffer_binding_size,limits.max_buffer_size), "reduce geometry and light count")
    );
    let mut hit_record_words = vec![None; draws.len()];
    for ((draw, row), offset) in records {
        if row.is_none() { hit_record_words[draw] = Some(offset); }
    }
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    #[cfg(test)]
    let usage = usage | wgpu::BufferUsages::COPY_SRC;
    let table = init(&r.device, "ray table", bytemuck::cast_slice(&words), usage);
    if buffers.is_empty() {
        buffers.push(HitBuffer::Static(table.clone()));
    }
    Ok((table, emitter_offset, boundary_offset, subsurface_offset, bounds_offset, film_filter, object_boundary_offset, implicit, hit_record_words))
}
// Intern geometry sets independently of their instance transforms. Repeated
// opaque assemblies retain shared BLAS instead of duplicating geometry per instance.
type GeometryKey = (wgpu::Buffer,wgpu::Buffer,u64,u64,u32,u32,u64,bool,bool);
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StaticTriangles {
    Buffers(GeometryKey),
    Source { digest: blake3::Hash, first_triangle: u32, indices: u32, vertices: u32, stride: u64, nonopaque: bool, no_duplicate: bool },
}

pub(crate) type StaticBlas = std::collections::HashMap<Vec<StaticTriangles>, wgpu::Blas>;

fn static_triangles(draw: &install::Draw, materials: &[Material]) -> StaticTriangles {
    let no_duplicate = draw_no_duplicate(draw, &materials[draw.material]);
    match draw.triangle_source {
        Some(digest) => StaticTriangles::Source {
            digest, first_triangle: draw.primitive_start, indices: draw.count,
            vertices: draw.vertex_count, stride: draw.layout.vertex_stride(), nonopaque: draw.ray_nonopaque, no_duplicate,
        },
        None => StaticTriangles::Buffers(geometry_key(draw, materials)),
    }
}

fn geometry_key(draw: &install::Draw, materials: &[Material]) -> GeometryKey {
    (draw.vertices.clone(),draw.indices.clone(),draw.vertex_offset,draw.index_offset,
        draw.count,draw.vertex_count,draw.layout.vertex_stride(),draw.ray_nonopaque,
        draw_no_duplicate(draw, &materials[draw.material]))
}
/// A shared position stream still needs separate BLAS for distinct topology or
/// coverage flags. Static geometry retains its installed ownership separately.
fn evaluated_owners(draws: &[install::Draw], materials: &[Material]) -> Vec<usize> {
    let mut geometries = std::collections::HashMap::new();
    draws.iter().enumerate().map(|(i, draw)| {
        if !draw.evaluated() { return i; }
        *geometries.entry((draw.evaluation_leader().unwrap_or(i), geometry_key(draw, materials))).or_insert(i)
    }).collect()
}
fn triangles_size(draw: &install::Draw, materials: &[Material]) -> wgpu::BlasTriangleGeometrySizeDescriptor {
    triangles(draw.ray_nonopaque, draw_no_duplicate(draw, &materials[draw.material]), draw.vertex_count, draw.count)
}
/// GPU allocations for one rigid triangle draw, prepared before publishing the edit.
pub(crate) struct TriangleEdit {
    draw: usize,
    blas: wgpu::Blas,
    buffers: Vec<HitBuffer>,
    slots: [Option<usize>; 3],
    record: [u32; constants::RAY_HIT_RECORD_WORDS],
    placements: Vec<(usize, Vec<u8>)>,
    weight_slot: Option<crate::emitter_weights::Slot>,
    emissive: bool,
    emitters: Option<(Vec<u32>, Option<crate::emitter_weights::Plan>)>,
}

/// Active per-submission hang-watchdog candidate budget for inline ray queries.
/// Starts at RAY_QUERY_CANDIDATE_ALLOWANCE (65,536) and grows across submissions
/// via Reservations::ray_query_candidates up to the explicit replay ceiling when
/// an AS-phase query consumes it, avoiding an unprovable fixed primitive
/// multiplier for repeated procedural boxes or spatial splits.
pub(crate) fn candidate_allowance(reserved: u32, initial: Option<u32>, ceiling: Option<u32>) -> u32 {
    let floor = initial.unwrap_or(vork_slang::registry::RAY_QUERY_CANDIDATE_ALLOWANCE);
    let active = reserved.max(floor);
    let maximum = ceiling.unwrap_or(vork_slang::registry::RAY_QUERY_MAX_CANDIDATE_ALLOWANCE);
    active.min(maximum)
}

/// Next per-submission candidate budget after an AS-phase query exhausts
/// `current`, or None once at the ceiling.
pub(crate) fn next_candidate_allowance(current: u32, ceiling: Option<u32>) -> Option<u32> {
    let maximum = ceiling.unwrap_or(vork_slang::registry::RAY_QUERY_MAX_CANDIDATE_ALLOWANCE);
    (current < maximum).then(|| current.saturating_mul(4).max(current.saturating_add(1)).min(maximum))
}

fn emitter_primitive_count(draw: &install::Draw, point_shape: Option<&PointShape>, row: Option<u32>) -> u32 {
    if draw.procedural_points.as_ref().is_some_and(|points| points.primitive.analytic()) {
        draw.vertex_count
    } else {
        point_shape.filter(|_| row.is_some()).map_or(draw.count, |shape| shape.indices) / 3
    }
}

impl Rays {
    pub(crate) fn grouped_placements(&self) -> bool { !self.visibility_groups.is_empty() }

    pub(crate) fn prepare_triangles(&self, r: &Renderer, draws: &[install::Draw],
        materials: &[Material], index: usize, replacement: &install::Draw, kept_history: bool) -> Result<Option<TriangleEdit>> {
        if self.emitter_weights.as_ref().is_some_and(|p| p.has_directory) || self.hit_record_words[index].is_none() || self.blas[index].is_none()
            || !self.visibility_groups.is_empty() || self.points[index].is_some() {
            return Ok(None);
        }
        let mut buffers = self.hit_buffers.clone();
        let resources = [&replacement.vertices, &replacement.indices, &replacement.attributes];
        let mut slots = self.edited_slots.get(&index).copied().unwrap_or_default();
        for (slot, resource) in slots.iter_mut().zip(resources) {
            let binding = HitBuffer::Static(resource.clone());
            if let Some(slot) = *slot {
                buffers[slot] = binding;
            } else if !buffers.contains(&binding) {
                *slot = Some(buffers.len());
                buffers.push(binding);
            }
        }
        if buffers.len() > constants::RAY_HIT_BUFFERS as usize { return Ok(None); }
        let record = hit_record(replacement, &mut buffers, None, None);
        let emissive = self.emitter_weights.is_some() && materials[replacement.material].source_emission
            && !materials[replacement.material].zero_opacity;
        let emitters = if draws[index].count != replacement.count && emissive && let Some(plan) = &self.emitter_weights {
            let words = crate::emitters::emitter_topology_counts(draws, &self.instances, materials, false,
                |slot, draw| {
                    let installed = if draw == index { replacement } else { &draws[draw] };
                    emitter_primitive_count(installed, self.points[draw].as_ref(), self.point_rows[slot])
                })?;
            let weights = plan.resized(r, words[1])?;
            Some((words, weights))
        } else { None };
        let size = triangles_size(replacement, materials);
        let blas = blas(&r.device, "edited triangle BLAS", &size);
        let mut encoder = r.device.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures([&wgpu::BlasBuildEntry { blas: &blas,
            geometry: geometry(&size, &replacement.vertices,
                u32::try_from(replacement.vertex_offset / replacement.layout.vertex_stride())?, replacement.layout.vertex_stride(),
                &replacement.indices, 0) }], std::iter::empty());
        let submission = crate::command_finish::Segments::submit(&r.queue, encoder);
        r.wait(Some(submission))?;
        let mut placements = Vec::new();
        let mut weight_slot = None;
        if kept_history {
            let (layout, template) = blas.native_tlas_instance(0, 0).context("edited TLAS instance")?;
            for (slot, &(draw, object)) in self.instances.iter().enumerate().filter(|(_, (d, _))| *d == index) {
                debug_assert_eq!(draw, index);
                let mut bytes = template.clone();
                crate::gpu_tlas::Placement::set_instance(&mut bytes, &layout, object, &self.instance_options[slot]);
                placements.push((slot, bytes));
            }
            if let Some((_, Some(plan))) = &emitters {
                weight_slot = Some(crate::emitter_weights::Slot::new(plan, &r.device));
                r.errors.check()?;
            }
        }
        Ok(Some(TriangleEdit { draw: index, blas, buffers, slots, record, emitters, placements, weight_slot, emissive }))
    }

    pub(crate) fn publish_triangles(&mut self, mut edit: TriangleEdit, history: Option<&mut FrameRays>, uploads: &crate::upload::Uploads) {
        if let Some(history) = history {
            if let Some(placement) = &mut history.placement {
                for (slot, bytes) in &edit.placements { placement.replace_instance(uploads, *slot, bytes); }
                let old = self.blas[edit.draw].as_ref().unwrap();
                if !self.blas.iter().enumerate().any(|(i, b)| i != edit.draw && b.as_ref() == Some(old)) {
                    placement.references.retain(|b| b != old);
                }
                placement.references.push(edit.blas.clone());
            }
            history.topology_changed = true;
            history.emitter_geometry_changed |= edit.emissive;
            if let Some(slot) = edit.weight_slot.take() { history.emitter_weights = Some(slot); }
        }
        self.blas[edit.draw] = Some(edit.blas);
        self.hit_buffers = edit.buffers;
        self.edited_slots.insert(edit.draw, edit.slots);
        uploads.write_buffer(&self.alpha, u64::from(self.hit_record_words[edit.draw].unwrap()) * 4,
            bytemuck::cast_slice(&edit.record));
        if let Some((words, weights)) = edit.emitters {
            self.emitter_sources = words[0];
            uploads.write_buffer(&self.alpha, u64::from(self.emitters) * 4, bytemuck::cast_slice(&words));
            if let Some(plan) = weights { self.emitter_weights = Some(plan); }
        }
    }
}
impl Rays {
    pub(crate) fn new(
        r: &Renderer,
        draws: &[install::Draw],
        instances: &[(usize, u32)],
        objects: &[Object],
        static_casters: &[(usize, u32)],
        hits: bool,
        full_coverage: bool,
        motion_history: bool,
        materials: &[Material],
        integrator: &vork_scene::Integrator,
        film_radius: Option<f32>,
        boundary_ids: &[u32],
        solid_owners: &[u32],
        subsurface_ids: &[u32],
        subsurface_bounds: &[[f32; 6]],
        solids: &[crate::passes::path::PathSolid],
        shared_emitter_sources: bool,
        mut retained: Option<(&StaticBlas, &mut std::sync::Arc<StaticBlas>)>,
    ) -> Result<Self> {
        let path=integrator.is_path();
        ensure!(
            objects.len() as u64 <= u64::from(constants::RAY_MAX_INSTANCE_INDEX) + 1,
            "{} object instances exceed the 24-bit ray instance index", objects.len()
        );
        let d = &r.device;
        let points=point_shapes(r,draws,materials)?;
        let mut pending = Vec::new();
        let mut planned = std::collections::HashSet::new();
        // Only the buffers and ranges consumed by a static BLAS determine its
        // shape. Placement and all per-instance hit records belong to this install.
        let mut unique = StaticBlas::new();
        let mut schedule = |records: Vec<(usize, wgpu::BlasTriangleGeometrySizeDescriptor)>| {
            let key: Vec<_> = records.iter().map(|(draw,_)| static_triangles(&draws[*draw], materials)).collect();
            if planned.insert(key.clone()) {
                if let Some(old) = retained.as_ref().and_then(|(old,_)| old.get(&key)) {
                    unique.insert(key.clone(), old.clone());
                } else {
                    pending.push((key.clone(), records));
                }
            }
            key
        };
        let mut group_keys = Vec::new();
        let mut grouped_instances = vec![false;instances.len()];
        if !hits && integrator.subsurface_method().is_none() {
            let eligible: std::collections::HashSet<_> = static_casters.iter().copied().collect();
            let mut groups = std::collections::BTreeMap::new();
            for (slot,&(draw,object)) in instances.iter().enumerate() {
                let source=&draws[draw];
                if !eligible.contains(&(draw,object)) || source.evaluated() || materials[source.material].may_filter_connection() || source.procedural_points.is_some() || source.curves.is_some() || points[draw].is_some() {continue;}
                let value=&objects[object as usize];
                let mask=if collapsed(value.model) {0} else {value.metadata[1]};
                let key=(value.model.to_cols_array().map(f32::to_bits),value.metadata[0],mask,!materials[source.material].transparent,materials[source.material].double_sided);
                groups.entry(key).or_insert_with(Vec::new).push((slot,draw,object));
            }
            let limits=d.limits();
            let primitive_limit=u64::from(blas_triangle_budget(&limits)).min(constants::RAY_BLAS_BATCH_TRIANGLES);
            for members in groups.values() {
                let mut start=0;
                while start<members.len() {
                    let mut end=start;let mut triangles=0u64;
                    while end<members.len() {
                        let count=u64::from(draws[members[end].1].count/3);
                        if end>start && ((end-start) as u32==limits.max_blas_geometry_count || triangles+count>primitive_limit) {break;}
                        triangles+=count;end+=1;
                    }
                    let records:Vec<_>=members[start..end].iter().map(|&(slot,draw,_)| {
                        grouped_instances[slot]=true;
                        (draw,triangles_size(&draws[draw], materials))
                    }).collect();
                    group_keys.push((members[start].0, schedule(records)));
                    start=end;
                }
            }
        }
        let mut primitive_needed=vec![false;draws.len()];
        for (slot,&(draw,_)) in instances.iter().enumerate() {primitive_needed[draw]|=!grouped_instances[slot];}
        let draw_keys: Vec<_> = draws.iter().enumerate().map(|(index,draw)| {
            (draw.curves.is_none() && draw.procedural_points.is_none() && points[index].is_none() && !draw.evaluated() && primitive_needed[index])
                .then(|| schedule(vec![(index, triangles_size(draw, materials))]))
        }).collect();
        let descriptor = |flags| wgpu::CreateBlasDescriptor {
            label: Some("static triangle BLAS"), flags, update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        };
        let compact_flags = BUILD_FLAGS | wgpu::AccelerationStructureFlags::ALLOW_COMPACTION;
        let mut budget = 0;
        struct Build {
            key: Vec<StaticTriangles>,
            records: Vec<(usize, wgpu::BlasTriangleGeometrySizeDescriptor)>,
            sizes: wgpu::BlasGeometrySizeDescriptors,
            original: u64,
            compactable: Option<u64>,
        }
        let mut jobs = std::collections::VecDeque::new();
        for (key,records) in pending {
            let sizes = wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: records.iter().map(|(_,size)| size.clone()).collect(),
            };
            let original = d.blas_storage_bytes(&descriptor(BUILD_FLAGS), &sizes)
                .with_context(|| {
                    let (first_draw, _) = records[0];
                    if records.len() == 1 {
                        format!("static BLAS for draw {first_draw}")
                    } else {
                        format!("static BLAS geometry group starting at draw {first_draw} ({} geometries)", records.len())
                    }
                })?;
            let compactable = d.blas_storage_bytes(&descriptor(compact_flags), &sizes).ok();
            budget += original;
            jobs.push_back(Build { key, records, sizes, original, compactable });
        }
        // Bound outstanding sources and destinations together by the former
        // install's allocation. A compactable build can itself be larger.
        let mut resident = 0;
        while !jobs.is_empty() {
            let available = budget - resident;
            let mut batch = Vec::new();
            let mut reserved = 0;
            let mut triangles = 0;
            while let Some(job) = jobs.front() {
                let copy_cost = job.compactable.and_then(|bytes| bytes.checked_add(job.original));
                let compact = copy_cost.is_some_and(|cost| cost <= available);
                let cost = if compact { copy_cost.unwrap() } else { job.original };
                if !batch.is_empty() && (cost > available - reserved || triangles >= constants::RAY_BLAS_BATCH_TRIANGLES) { break; }
                let job = jobs.pop_front().unwrap();
                reserved += cost;
                triangles += job.records.iter().map(|(_,size)| u64::from(size.index_count.unwrap_or(0)/3)).sum::<u64>();
                let flags = if compact { compact_flags } else { BUILD_FLAGS };
                let source = d.create_blas(&descriptor(flags), job.sizes.clone());
                let readback = compact.then(|| std::sync::Arc::new(std::sync::OnceLock::new()));
                batch.push((job, source, readback));
            }
            let entries: Vec<_> = batch.iter()
                .map(|(job,blas,_)| wgpu::BlasBuildEntry {
                    blas,
                    geometry: wgpu::BlasGeometries::TriangleGeometries(job.records.iter().map(|(index,size)| {
                        let draw=&draws[*index];let stride=draw.layout.vertex_stride();
                        wgpu::BlasTriangleGeometry {
                            size,vertex_buffer:&draw.vertices,first_vertex:(draw.vertex_offset/stride) as u32,vertex_stride:stride,
                            index_buffer:Some(&draw.indices),first_index:Some((draw.index_offset/4) as u32),
                            transform_buffer:None,transform_buffer_offset:None,
                        }
                    }).collect()),
                })
                .collect();
            let mut encoder = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("static BLAS build"),
            });
            encoder.build_acceleration_structures(entries.iter(), std::iter::empty());
            let submission = crate::command_finish::Segments::submit(&r.queue, encoder);
            let mut has_readback = false;
            for (_, source, readback) in &batch {
                if let Some(readback) = readback.clone() {
                    has_readback = true;
                    source.prepare_compaction_async(move |result| {
                        let _ = readback.set(result);
                    });
                }
            }
            // Later batches can reuse scratch after this one retires. A final
            // ordinary batch only has queue-ordered consumers.
            if has_readback || !jobs.is_empty() {
                r.wait(Some(submission))?;
            } else {
                r.errors.check()?;
            }
            let mut copied = false;
            for (mut job, source, readback) in batch {
                if let Some(readback) = readback {
                    let bytes = match readback.get() {
                        Some(Ok(())) => source.compact_bytes(),
                        Some(Err(error)) => {
                            warnings::diagnostic(&format!(
                                "warning: static BLAS at draw {} compaction readback failed: {error}",
                                job.records[0].0,
                            ));
                            None
                        }
                        None => {
                            warnings::diagnostic(&format!(
                                "warning: static BLAS at draw {} compaction callback did not complete",
                                job.records[0].0,
                            ));
                            None
                        }
                    };
                    if let Some(bytes) = bytes.filter(|&n| n > 0 && n < job.original && n < job.compactable.unwrap()) {
                        resident += bytes;
                        unique.insert(job.key, r.queue.compact_blas(&source));
                        copied = true;
                        continue;
                    }
                    if job.compactable.unwrap() > job.original {
                        // Retaining an oversized source could strand a later
                        // build. Rebuild this one once with its ordinary flags.
                        job.compactable = None;
                        jobs.push_front(job);
                        continue;
                    }
                }
                resident += job.original;
                unique.insert(job.key, source);
            }
            if copied { r.wait(Some(crate::command_finish::Segments::flush(&r.queue)))?; }
        }
        let mut visibility_groups: Vec<_> = group_keys.into_iter().map(|(slot,key)| VisibilityGroup {
            slot, blas: unique[&key].clone(),
        }).collect();
        let blas = draw_keys.into_iter().enumerate().map(|(i,key)| {
            key.map(|key| unique[&key].clone())
                .or_else(|| draws[i].curves.as_ref().filter(|_| !draws[i].computed).and_then(|shape| shape.blas.clone()))
                .or_else(|| draws[i].procedural_points.as_ref().and_then(|shape| shape.blas.clone()))
                .or_else(|| points[i].as_ref().map(|shape| shape.blas.clone()))
        }).collect();
        if let Some((_, next)) = retained.take() { *next = std::sync::Arc::new(unique); }
        // CandidateInstanceIndex addresses this dense TLAS order, not the
        // original raster instance list. Keep alpha headers in the same order.
        let mut leaders:std::collections::BTreeMap<_,_>=visibility_groups.iter().enumerate().map(|(i,g)|(g.slot,i)).collect();
        let placement_count=checked_placement_count(instances.iter().enumerate().filter(|(slot,_)|!grouped_instances[*slot] || leaders.contains_key(slot))
            .map(|(_, &(draw,_))|points[draw].as_ref().map_or(1,|p|p.count)),d.limits().max_tlas_instance_count)? as usize;
        let mut ray_instances=Vec::with_capacity(placement_count);let mut ray_grouped=Vec::with_capacity(placement_count);let mut point_rows=Vec::with_capacity(placement_count);
        for (slot,&instance) in instances.iter().enumerate() {
            if let Some(group)=leaders.remove(&slot) {
                visibility_groups[group].slot=ray_instances.len();
            } else if grouped_instances[slot] {continue;}
            if let Some(shape)=&points[instance.0] {
                for row in 0..shape.count {ray_instances.push(instance);ray_grouped.push(false);point_rows.push(Some(row));}
            } else {ray_instances.push(instance);ray_grouped.push(grouped_instances[slot]);point_rows.push(None);}

        }
        debug_assert_eq!(ray_instances.len(),placement_count);
        let mut hit_buffers = Vec::new();
        let probe_emitters = integrator.probe_volume().is_some()
            && crate::emitters::has_sources(draws,instances,materials,true);
        let gi_emitters=integrator.raster().is_some_and(|r|r.fast_gi.as_ref().is_some_and(|g|g.method==vork_scene::FastGiMethod::Ray))
            && crate::emitters::has_sources(draws,instances,materials,true);
        let reflection_emitters = integrator.reflections() == Some(vork_scene::Reflections::Ray)
            && crate::emitters::has_sources(draws, instances, materials, true);
        let mut topology = if path || probe_emitters || gi_emitters || shared_emitter_sources || reflection_emitters {
            crate::emitters::emitter_topology_counts(draws, &ray_instances, materials, !path, |slot,draw| {
                emitter_primitive_count(&draws[draw], points[draw].as_ref(), point_rows[slot])
            })?
        } else { vec![0, 0, 0] };
        let emitter_sources = topology[0];
        let area_layout = if emitter_sources != 0 {
            Some(crate::emitters::share_subtrees(&mut topology, draws, &ray_instances, &point_rows, &d.limits())?)
        } else { None };
        let absorbing=ray_instances.iter().filter_map(|&(draw,object)| {
            let solid=solid_owners.get(object as usize).copied().unwrap_or(NO_ALPHA);
            (draws[draw].implicit.is_none() && materials[draws[draw].material].solid_absorption && solid!=NO_ALPHA).then_some(solid)
        }).collect::<std::collections::BTreeSet<_>>();
        // All faces of a potentially absorbing solid participate in nearest-boundary
        // discovery, including clear and opaque material groups of that solid.
        let shadow_solids=ray_instances.iter().map(|&(_,object)|absorbing.contains(&solid_owners.get(object as usize).copied().unwrap_or(NO_ALPHA))).collect::<Vec<_>>();
        let mut shadow_bounds=crate::shadow_containment::Plan::new(r,solids,&absorbing,objects,draws,solid_owners)?;
        let walk_slots = subsurface_walk_slots(&ray_instances, subsurface_ids,
            |draw| materials[draws[draw].material].subsurface);
        let (alpha, emitters, boundaries, subsurface, occupancy_solids, film_filter, object_boundaries, implicit, hit_record_words) = alpha_table(r, draws, materials, &ray_instances, hits, full_coverage, motion_history, &point_rows, &points, film_radius, &mut hit_buffers, &topology, &crate::emitters::implicit_sources(draws,&ray_instances,materials), boundary_ids, subsurface_ids, subsurface_bounds, &walk_slots, solids, &shadow_solids, solid_owners, shadow_bounds.as_mut())?;
        let instance_options=ray_instances.iter().map(|&(draw,object)| {
            let material=&materials[draws[draw].material];
            let boundary=boundary_ids.get(object as usize).is_some_and(|&id| id!=NO_ALPHA);
            let solid_exit=boundary
                || (!boundary_ids.is_empty() && material.preserve_solid_backfaces
                    && solid_owners.get(object as usize).is_some_and(|&id| id!=NO_ALPHA));
            let curve_acceptance = r.adapter_info.backend == wgpu::Backend::Metal
                && draws[draw].curves.is_some()
                && (!material.opaque_blocker || material.medium_boundary);
            crate::gpu_tlas::InstanceOptions {
                path_boundary: path && boundary,
                disable_culling: material.double_sided || solid_exit,
                force_non_opaque: curve_acceptance
                    || (solid_exit && !material.double_sided)
                    || (path && r.adapter_info.backend != wgpu::Backend::Metal
                        && draws[draw].curves.is_none()
                        && draws[draw].procedural_points.is_none()
                        && (!material.opaque_blocker || material.medium_boundary))
                    || (!path
                        && (material.transmissive
                            || material.medium_boundary
                            || crate::proofs::Group::Coverage.disabled())),
            }
        }).collect();
        Ok(Self {
            walk_slots,
            instance_options,
            shadow_solids,
            points,
            point_rows,
            shadow_bounds,
            opaque: draws.iter().all(|draw| !materials[draw.material].may_filter_connection() && draw.procedural_points.is_none() && draw.curves.is_none()),
            emitters,
            emitter_sources,
            probe_emitters,
            emitter_weights: area_layout.map(|layout| crate::emitter_weights::Plan::new(r, emitters, layout)).transpose()?,
            boundaries,
            object_boundaries,
            subsurface,
            occupancy_solids,
            occupancy_solid_count: u32::try_from(solids.len())?,
            film_filter,
            blas,
            hit_record_words,
            edited_slots: Default::default(),
            visibility_groups,
            #[cfg(test)]
            grouped_instances:ray_grouped,
            instances:ray_instances,
            placement_pipeline: Default::default(),
            alpha_tested: draws.iter().map(|d| (
                d.ray_nonopaque || d.procedural_points.is_some() || d.curves.is_some(),
                draw_no_duplicate(d, &materials[d.material]),
            )).collect(),
            alpha,
            hit_buffers,
            implicit,
        })
    }
}

/// Frame-slot TLAS over every draw instance, plus BLAS of deformed streams.
pub(crate) struct FrameRays {
    shadow_bounds:Option<crate::shadow_containment::Slot>,
    pub(crate) emitter_weights:Option<crate::emitter_weights::Slot>,
    pub(crate) tlas: wgpu::Tlas,
    pub(crate) walk_tlas: Option<(wgpu::Tlas, crate::gpu_tlas::Placement)>,
    placement: Option<crate::gpu_tlas::Placement>,
    topology_changed: bool,
    emitter_geometry_changed: bool,
    placement_revision: u64,
    /// Changed object bytes since this slot's last full hierarchy build.
    motion_bytes: u64,
    /// Per object, up to four distinct nonzero placement masks of its instances
    /// in the scene and private walk hierarchies, one per byte (see `Presence`).
    traced_masks: Vec<u32>,
    walk_masks: Vec<u32>,
    /// Bound full hierarchy construction while shutter samples reuse this slot.
    rebuilt_exposure: bool,
    #[cfg(test)]
    pub(crate) builds: u32,
    #[cfg(test)]
    pub(crate) refits: u32,
    #[cfg(test)]
    pub(crate) rebuilds: u32,
    /// This slot's hit buffer array (Rays::hit_buffers with deformed ranges
    /// resolved to its deform pool), as (buffer, offset, size).
    pub(crate) hit_buffers: Vec<(wgpu::Buffer, u64, u64)>,
    /// Per draw: the size and BLAS built from this slot's deformed output.
    sphere_blas: Vec<Option<(wgpu::BlasAabbGeometrySizeDescriptor,wgpu::Blas)>>,
    deformed: Vec<Option<(wgpu::BlasTriangleGeometrySizeDescriptor, wgpu::Blas)>>,
}
impl Rays {
    pub(crate) fn has_point_shapes(&self) -> bool { self.points.iter().any(Option::is_some) }
    pub(crate) fn dynamic_shadow_bounds(&self)->bool {self.shadow_bounds.as_ref().is_some_and(|p|p.dynamic())}
}
impl FrameRays {
    pub(crate) fn presence(&self) -> Presence<'_> { Presence { scene: &self.traced_masks, walk: &self.walk_masks } }
    pub(crate) fn begin_exposure(&mut self) { self.rebuilt_exposure = false; }
    pub(crate) fn invalidate_aborted(&mut self) {
        self.rebuilt_exposure = false;
        self.placement_revision = 0;
        self.motion_bytes = 0;
        self.topology_changed = true;
        self.emitter_geometry_changed = true;
    }
    pub(crate) fn prepare_shadow_bounds(&self,s:&InstalledScene,local:&[(Vec3,Vec3)],changes:&mut values::ChangeTracker) {
        if let (Some(plan),Some(slot))=(&s.rays.as_ref().unwrap().shadow_bounds,&self.shadow_bounds) {plan.upload(slot,local,changes);}
    }
    /// Resolve the hit buffer array against this slot's deformation outputs.
    pub(crate) fn resolve_hit_buffers(&mut self, s: &InstalledScene, deforms: &[Option<EvaluatedGeometry>]) {
        let Some(installed) = s.rays.as_ref() else { return };
        self.hit_buffers = resolve_hit_buffers(&installed.hit_buffers, deforms);
        if let (Some(plan),Some(slot))=(&installed.shadow_bounds,&self.shadow_bounds) {
            self.hit_buffers[plan.slot as usize]=(slot.buffer.clone(),0,slot.buffer.size());
        }
    }
    /// The hit-buffer group of compute kernels (rt::hits_layout).
    pub(crate) fn hits_bind(&self, d: &wgpu::Device) -> wgpu::BindGroup {
        hits_bind(d, &self.hit_buffers)
    }
    /// The hit buffer array binding; unused slots stay unbound (partially bound).
    pub(crate) fn hit_bindings(&self) -> Vec<wgpu::BufferBinding<'_>> {
        hit_bindings(&self.hit_buffers)
    }

    pub(crate) fn new(s: &InstalledScene, r: &Renderer, objects: &wgpu::Buffer, deforms: &[Option<EvaluatedGeometry>]) -> Result<Option<Self>> {
        let d=&r.device;
        let Some(installed) = s.rays.as_ref() else {return Ok(None);};
        // Evaluated positions can be shared by draws with different index ranges.
        // Own BLAS by the complete geometry identity, not just the pose leader.
        let owners = evaluated_owners(&s.draws, &s.materials);
        let sphere_blas:Vec<_>=s.draws.iter().map(|draw|{
            if !draw.evaluated() || !draw.procedural_points.as_ref().is_some_and(|shape|shape.primitive.analytic()) {return None;}
            let size=wgpu::BlasAabbGeometrySizeDescriptor {count:draw.vertex_count,flags:wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION};
            let blas=d.create_blas(&wgpu::CreateBlasDescriptor {label:Some("evaluated point spheres"),flags:BUILD_FLAGS,update_mode:wgpu::AccelerationStructureUpdateMode::Build},
                wgpu::BlasGeometrySizeDescriptors::Aabbs {descriptors:vec![size.clone()]});
            Some((size,blas))
        }).collect();
        let deformed: Vec<Option<(wgpu::BlasTriangleGeometrySizeDescriptor, wgpu::Blas)>> = s
            .draws
            .iter()
            .zip(&installed.alpha_tested)
            .enumerate()
            .map(|(i, (draw, &(alpha_tested, no_duplicate)))| {
                if draw.curves.is_some() || sphere_blas[i].is_some() || !draw.evaluated() || owners[i] != i || installed.points[i].is_some() {return None;}
                let size = triangles(alpha_tested, no_duplicate, draw.vertex_count, draw.count);
                let built = d.create_blas(&wgpu::CreateBlasDescriptor {
                    label: Some("deformed primitive BLAS"), flags: BUILD_FLAGS,
                    update_mode: if draw.refit_indices.is_some() {wgpu::AccelerationStructureUpdateMode::PreferUpdate} else {wgpu::AccelerationStructureUpdateMode::Build},
                }, wgpu::BlasGeometrySizeDescriptors::Triangles {descriptors: vec![size.clone()]});
                Some((size, built))
            })
            .collect();
        let dynamic_tlas = s.compute.is_some()
            || s.take_instances.is_some()
            || s.draws.iter().any(|d| d.evaluated())
            || s.nodes.iter().any(|n| n.dynamic && !matches!(n.node.kind, vork_scene::NodeKind::Camera { .. } | vork_scene::NodeKind::Light { .. }));
        let tlas_update = if dynamic_tlas {
            wgpu::AccelerationStructureUpdateMode::PreferUpdate
        } else {
            wgpu::AccelerationStructureUpdateMode::Build
        };
        let tlas = d.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("scene TLAS"),
            max_instances: installed.instances.len().max(1) as u32,
            flags: BUILD_FLAGS,
            update_mode: tlas_update,
        });
        let mut walk_tlas = None;
        let (mut traced_masks, mut walk_masks) = (Vec::new(), Vec::new());
        let placement=(!installed.instances.is_empty()).then(|| {
                let visibility_blas:std::collections::HashMap<_,_>=installed.visibility_groups.iter().map(|group|(group.slot,&group.blas)).collect();
                let instances:Vec<_>=installed.instances.iter().enumerate().map(|(slot,&(draw,object))| {
                    let blas=deforms[draw].as_ref().and_then(|g|g.curves.as_ref()).map(|p|&p.blas).or_else(||sphere_blas[draw].as_ref().map(|(_,b)|b)).or_else(||installed.points[draw].as_ref().map(|p|&p.blas)).or_else(||visibility_blas.get(&slot).copied())
                        .or(installed.blas[draw].as_ref())
                        .or_else(||deformed[owners[draw]].as_ref().map(|(_,b)|b)).expect("ray instance BLAS");
                    let material = &s.materials[s.draws[draw].material];
                    let gi_occluder = gi_occluder(&s.draws[draw], material, s.full_coverage_masks != 0);
                    let visibility = if s.draws[draw].implicit.is_some() {
                        0
                    } else if !s.plan.effects.trace && material.closest_coverage == materials::ClosestCoverage::Empty && s.draws[draw].procedural_points.is_none() {
                        (if installed.shadow_solids[slot] { constants::RAY_SHADOW } else { 0 })
                            | if material.medium_boundary { constants::RAY_VOLUME } else { 0 }
                    } else {
                        255
                    };
                    (object,gi_occluder,visibility,installed.shadow_solids[slot],blas.clone())
                }).collect();
                for &(object,_,visibility,..) in &instances { add_traced_mask(&mut traced_masks, object, visibility); }
                for &(slot,_) in &installed.walk_slots { add_traced_mask(&mut walk_masks, instances[slot].0, instances[slot].2); }
                traced_masks.shrink_to_fit();
                walk_masks.shrink_to_fit();
                let point_poses:Vec<_>=installed.instances.iter().zip(&installed.point_rows).map(|(&(draw,_),row)|row.map(|row| {
                    let shape=installed.points[draw].as_ref().unwrap();
                    if let Some(g)=deforms[draw].as_ref().filter(|g|g.point_domain.is_some()) {shape.pose(g.output.buffer.clone(),(g.output.offset/4) as u32+2+row*10,row)}
                    else {shape.pose(deforms[draw].as_ref().and_then(|g|g.point_poses.as_ref()).unwrap_or(&shape.rest_poses).clone(),row*8+4,row)}
                })).collect();
                if !installed.walk_slots.is_empty() {
                    let slots = &installed.walk_slots;
                    let placements = slots.iter().map(|&(i,mask)| {
                        let mut placement = instances[i].clone();
                        placement.2 |= mask << 8;
                        placement
                    }).collect::<Vec<_>>();
                    let poses = slots.iter().map(|&(i,_)| point_poses[i].clone()).collect::<Vec<_>>();
                    let sides = slots.iter().map(|&(i,_)| installed.instance_options[i]).collect::<Vec<_>>();
                    let local = crate::gpu_tlas::Placement::with_points(r,objects,&placements,&installed.placement_pipeline,&poses,&sides)?;
                    let hierarchy = d.create_tlas(&wgpu::CreateTlasDescriptor {
                        label: Some("subsurface walk TLAS"), max_instances: slots.len() as u32,
                        flags: BUILD_FLAGS, update_mode: tlas_update,
                    });
                    walk_tlas = Some((hierarchy,local));
                }
                crate::gpu_tlas::Placement::with_points(r,objects,&instances,&installed.placement_pipeline,&point_poses,&installed.instance_options)
            }).transpose()?;
        let shadow_bounds=installed.shadow_bounds.as_ref().map(|plan|crate::shadow_containment::Slot::new(r,plan,objects)).transpose()?;
        Ok(Some(Self { shadow_bounds, tlas, walk_tlas, placement, topology_changed:false, emitter_geometry_changed:false, placement_revision:0, motion_bytes:0, traced_masks, walk_masks, rebuilt_exposure:false, #[cfg(test)] builds:0, #[cfg(test)] refits:0, #[cfg(test)] rebuilds:0, hit_buffers: Vec::new(), sphere_blas, deformed, emitter_weights:installed.emitter_weights.as_ref().map(|p|crate::emitter_weights::Slot::new(p,d)) }))
    }

    /// Bind the frame's float emitter-weights buffer whenever the ray table has
    /// mesh emitter sources; fall back to the `alpha` placeholder only when the
    /// emitter table is empty and shaders will not index the weights binding.
    pub(crate) fn emitter_weights_binding<'a>(&'a self, installed: &'a Rays) -> Result<&'a wgpu::Buffer> {
        if installed.emitter_sources > 0 {
            self.emitter_weights
                .as_ref()
                .map(|weights| &weights.buffer)
                .context("mesh emitter topology requires an allocated emitter_weights buffer")
        } else {
            Ok(&installed.alpha)
        }
    }
}

/// Rebuild what this sample's uploads changed: deformed BLAS when skin or morph
/// values moved, and the TLAS when any object value (transform or ray mask) moved.
pub(crate) fn encode(encoder: &mut wgpu::CommandEncoder, s: &InstalledScene, f: &mut FrameSlot) {
    let (Some(rays), Some(installed)) = (f.rays.as_mut(), s.rays.as_ref()) else {
        return;
    };
    // The slot's first sample builds everything; later ones follow the uploads.
    let first = f.changes.changed(values::ChangeKey::RayStructures, &[1]);
    let uploaded = |buffer: &wgpu::Buffer| f.changes.buffer_dirty(buffer);
    // CPU subdivision uploads its evaluated poses with fixed skin parameters.
    // Those vertex changes invalidate the same deformed BLAS as GPU skin/morphs.
    let dirty_geometry: Vec<bool> = s.draws.iter().enumerate().map(|(i, draw)| {
        // Static draws and aliases own no evaluated BLAS to invalidate.
        if rays.deformed[i].is_none() && rays.sphere_blas[i].is_none() {return false;}
        let i = draw.displacement_leader.unwrap_or(i);
        first || f.geometry_chain.spatial_dirty(i,&f.changes)
    }).collect();
    let mut curves_changed=false;
    for (i,pose) in f.deforms.iter().enumerate() {
        let Some((pose,curve))=pose.as_ref().and_then(|pose|pose.curves.as_ref().map(|c|(pose,c))) else {continue};
        if first || f.geometry_chain.spatial_dirty(i,&f.changes) {
            curve.build(encoder,s.draws[i].curves.as_ref().unwrap(),&pose.output.buffer);
            curves_changed=true;
        }
    }
    let deform_changed = curves_changed || dirty_geometry.iter().any(|&dirty|dirty)
        || installed.points.iter().enumerate().any(|(i,p)|p.is_some() && (first || f.geometry_chain.spatial_dirty(i,&f.changes)));
    let placement_changed = if rays.placement.is_some() {
        let changed=rays.placement_revision != f.changes.placement_revision;
        rays.placement_revision=f.changes.placement_revision;
        changed
            || f.instance_poses.as_ref().is_some_and(|slot| uploaded(&slot.buffer))
            || f.compute.as_ref().is_some_and(|compute|uploaded(&compute.parents))
    } else {false};
    let topology_changed = std::mem::take(&mut rays.topology_changed);
    let objects_changed = first || uploaded(&f.objects) || placement_changed;
    let emitter_geometry_changed = std::mem::take(&mut rays.emitter_geometry_changed);
    if let Some(bounds)=&rays.shadow_bounds {
        if objects_changed || uploaded(&bounds.buffer) {bounds.encode(encoder);}
    }
    // Emission tracks update proposal mass without rebuilding acceleration
    // structures. Use the existing per-slot upload tracker for both inputs.
    let materials=f.materials.as_ref().map_or_else(||s.material_table.records(),|m|&m.records);
    if deform_changed || objects_changed || emitter_geometry_changed || uploaded(materials) || f.changes.dirty(values::ChangeKey::MaterialAttributes) {
        if let (Some(slot),Some(plan))=(&rays.emitter_weights,&installed.emitter_weights) {slot.encode(plan,encoder);}
    }
    if !deform_changed && !objects_changed && !topology_changed {
        return;
    }
    // Uploads contain only changed records. Accumulate across refits so repeated
    // small changes cannot indefinitely retain the original tree topology.
    // GPU publications have no CPU motion magnitudes. Request a full rebuild,
    // but amortize it across this exposure's shutter samples; later samples
    // refit their bounds without changing their evaluation or sampling order.
    let changed_bytes = f.changes.uploads.iter()
        .filter(|(buffer, ..)| buffer == &f.objects)
        .map(|(_, _, _, bytes)| *bytes).sum::<u64>();
    let budget_rebuild = rebuild_tlas(&mut rays.motion_bytes, changed_bytes,
        f.objects.size(), first || deform_changed || placement_changed, !rays.rebuilt_exposure);
    // An instance that appeared or vanished jumps between a placeholder point
    // and its full extent. A refit keeps the old topology, so every ray
    // crossing that instance's new bounds walks a degenerate subtree until the
    // next full build; build that hierarchy now, even within an exposure.
    // These extra builds leave the motion budget and exposure schedule, which
    // both hierarchies share, as the budget alone left them.
    let [scene_presence, walk_presence] = std::mem::take(&mut f.changes.presence_changed);
    rays.rebuilt_exposure |= budget_rebuild;
    let force_rebuild = budget_rebuild || scene_presence;
    let entries: Vec<_> = rays
        .deformed
        .iter()
        .enumerate()
        .filter(|(index, _)| dirty_geometry[*index])
        .filter_map(|(index, deformed)| {
            let (size, blas) = deformed.as_ref()?;
            let draw = &s.draws[index];
            Some(wgpu::BlasBuildEntry {
                blas,
                geometry: geometry(
                    size,
                    &f.deforms[index].as_ref()?.output.buffer,
                    f.deforms[index].as_ref()?.output.first_vertex(),
                    std::mem::size_of::<DeformedVertex>() as u64,
                    draw.refit_indices.as_ref().unwrap_or(&draw.indices),
                    (draw.index_offset / 4) as u32,
                ),
            })
        })
        .chain(rays.sphere_blas.iter().enumerate().filter_map(|(i,shape)| {
            let (size,blas)=shape.as_ref()?;
            if !dirty_geometry[i] {return None;}
            let output=&f.deforms[i].as_ref()?.output;
            Some(wgpu::BlasBuildEntry {blas,geometry:wgpu::BlasGeometries::AabbGeometries(vec![
                wgpu::BlasAabbGeometry {size,buffer:&output.buffer,offset:output.offset+if s.draws[i].displacement.is_some() {24} else {16},stride:40}
            ])})
        }))
        .collect();
    #[cfg(test)] {rays.builds+=1;}
    if let Some(placement)=&rays.placement {
        #[cfg(test)] { if force_rebuild { rays.rebuilds += 1; } else { rays.refits += 1; } }
        encoder.build_acceleration_structures(entries.iter(), std::iter::empty());
        placement.encode(encoder,&rays.tlas, force_rebuild);
        if let Some((local, placement)) = &rays.walk_tlas {placement.encode(encoder, local, budget_rebuild || walk_presence);}
    } else {
        encoder.build_acceleration_structures(entries.iter(), std::iter::once(&rays.tlas));
    }
}

/// More distinct masks than fit: any change to the object's ray bits builds.
/// Four distinct masks can never all be 255, so no real set packs to this.
const ANY_TRACED_MASK: u32 = u32::MAX;

/// Add one instance's placement mask to its object's packed distinct masks.
fn add_traced_mask(table: &mut Vec<u32>, object: u32, visibility: u32) {
    let (object, mask) = (object as usize, visibility & 255);
    if table.len() <= object { table.resize(object + 1, 0); }
    let packed = table[object];
    if mask == 0 || packed == ANY_TRACED_MASK || packed.to_le_bytes().contains(&(mask as u8)) { return; }
    table[object] = match packed.to_le_bytes().iter().position(|&byte| byte == 0) {
        Some(slot) => packed | mask << (8 * slot),
        None => ANY_TRACED_MASK,
    };
}

/// Which hierarchies a sample's ray-flag change moves an instance into or out
/// of. GPU placement keeps an instance when its object's flags meet its mask;
/// unchanged ray bits cost no lookup. Point radii, singular transforms and
/// computed live counts are GPU data and follow the publication policy.
/// Accepted limit (#6742): an instance those GPU rules
/// keep hidden (zero-scale rows, zero-width points, empty compute pools) can
/// still request one unneeded full build when its visibility toggles. That
/// costs one build on a rare sample; a missed build costs every frame of a shot.
pub(crate) struct Presence<'a> { scene: &'a [u32], walk: &'a [u32] }
impl Presence<'_> {
    pub(crate) fn changed(&self, object: usize, previous: u32, flags: u32) -> [bool; 2] {
        if (previous ^ flags) & 255 == 0 { return [false; 2]; }
        let moved = |table: &[u32]| {
            let packed = table.get(object).copied().unwrap_or(0);
            packed == ANY_TRACED_MASK || packed.to_le_bytes().iter().filter(|&&mask| mask != 0)
                .any(|&mask| (previous & u32::from(mask) != 0) != (flags & u32::from(mask) != 0))
        };
        [moved(self.scene), moved(self.walk)]
    }
}

fn rebuild_tlas(motion_bytes: &mut u64, changed_bytes: u64, total_bytes: u64, spatial_publication: bool, allow_rebuild: bool) -> bool {
    let threshold = total_bytes.div_ceil(4).max(1);
    *motion_bytes = motion_bytes.saturating_add(changed_bytes);
    // Remember GPU motion that arrives after this exposure's full build, so
    // the next changed exposure cannot silently retain an old tree forever.
    if spatial_publication { *motion_bytes = (*motion_bytes).max(threshold); }
    let rebuild = allow_rebuild && *motion_bytes >= threshold;
    if rebuild { *motion_bytes = 0; }
    rebuild
}

#[cfg(test)]
mod subsurface_walk_tests {
    #[test]
    fn single_subsurface_owner_reuses_scene_tlas_without_allocating_slots() {
        use super::subsurface_walk_slots;

        // A compact point draw repeats one object row for each TLAS slot.
        let mut instances = vec![(0, 0); 1024];
        // A non-subsurface primitive of the same mesh also belongs to the walk.
        instances.push((1, 1));
        let ids = [3, 3, 11, 4];
        let slots = subsurface_walk_slots(&instances, &ids, |draw| draw == 0);
        assert!(slots.is_empty());
        assert_eq!(slots.capacity(), 0, "reusing the scene TLAS needs no slot map");

        // A foreign owner forces a private map, even if its mask bit collides.
        instances.push((1, 2));
        let slots = subsurface_walk_slots(&instances, &ids, |draw| draw == 0);
        assert!(slots.iter().copied().eq((0..1025).map(|slot| (slot, 1 << 3))));

        // Two subsurface owners still need a private map when they cover all slots.
        instances.pop();
        instances.push((0, 3));
        let slots = subsurface_walk_slots(&instances, &ids, |draw| draw == 0);
        assert_eq!(slots.len(), 1026);
        assert_eq!(slots.last(), Some(&(1025, 1 << 4)));
    }
}

/// A lit receiver under `layers` stacked cutout planes 40 m wide (z 0.05 to 0.75).
/// Their opacity is a vertex attribute, 1 at one far corner and 0 at the others, so
/// coverage is below 1 almost everywhere and no install proof removes them. Every
/// probe-connection and probe ray through the stack crosses and rejects about
/// `layers` candidates (lavapipe delivers each plane twice). The stack is nodes[2].
#[cfg(test)]
pub(crate) fn rejected_cutout_stack(layers: usize) -> Result<(serde_json::Value, std::path::PathBuf)> {
    let mut json: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/analytic.json"))?;
    json["geometry"].as_object_mut().unwrap().retain(|name, _| name == "shape_plane");
    json["buffers"].as_object_mut().unwrap().retain(|name, _| name.starts_with("shape_plane_"));
    json["animation"] = serde_json::json!([]);
    json["render"] = serde_json::json!({"dither":false,"resolution":[8,8]});
    json["composition"] = serde_json::json!({"space":"3d","view":{"program":"std/standard"}});
    json["buffers"]["cutout_alpha"] = serde_json::json!({"type":"f32","data":[0.,0.,0.,0.,0.,1.]});
    let mut cutout = json["geometry"]["shape_plane"].clone();
    cutout["attributes"]["alpha"] = serde_json::json!("cutout_alpha");
    json["geometry"]["cutout_plane"] = cutout;
    json["materials"] = serde_json::json!({"receiver":{"inputs":{"base_color":[1,1,1]}},"cutout":{"double_sided":true,"inputs":{"geometry_opacity":{"attribute":"alpha"}}}});
    let scale = 40.;
    let heights: Vec<_> = (0..layers).map(|i| serde_json::json!([0., (0.05 + 0.7 * i as f64 / layers as f64) / scale, 0.])).collect();
    json["buffers"]["layers"] = serde_json::json!({"type":"vec3","data":heights});
    json["nodes"] = serde_json::json!([
        {"type":"camera","name":"camera","translation":[0,0,5],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2,"clip_start":0.1,"clip_end":10}}},
        {"type":"mesh","name":"receiver","geometry":"shape_plane","materials":["receiver"],"rotation":[0.70710678,0,0,0.70710678],"scale":[8,8,8]},
        {"type":"mesh","name":"stack","geometry":"cutout_plane","materials":["cutout"],"visible_camera":false,"rotation":[0.70710678,0,0,0.70710678],"scale":[scale,scale,scale],
            "instances":{"attributes":{"TRANSLATION":"layers"}}},
        {"type":"light","name":"world","shape":"environment","color":[1,1,1]}
    ]);
    Ok((json, std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")))
}
/// The stack scene at std/final (raster, ray GI with probes), one sample. Every
/// ray through the stack walks it whole, so the probe volume is kept small.
#[cfg(test)]
pub(crate) fn stack_scene(json: &serde_json::Value) -> Result<crate::Scene> {
    let mut scene: crate::Scene = vork_scene::v2::from_test_value(json.clone())?;
    scene.render.settings = vork_scene::Profile::load("std/final")?.resolve(&Default::default())?;
    scene.render.settings.samples = 1;
    if let Some(raster) = scene.render.settings.integrator.raster_mut() {
        raster.probes.get_or_insert_with(Default::default).volume =
            Some(vork_scene::ProbeVolume { resolution_x: 2, resolution_y: 2, resolution_z: 2, rays_per_probe: 64 });
    }
    Ok(scene)
}
#[cfg(all(test, vork_private_tests))]
include!("rt_tests_private.rs");
#[cfg(test)]
#[path = "rt_refit_tests.rs"]
mod refit_tests;
#[cfg(test)]
mod default_shadow_tests {
    use super::*;
    #[test]
    fn repeated_shape_capacity_is_admitted_before_allocation() {
        assert_eq!(checked_placement_count([96,96,1],193).unwrap(),193);
        assert!(checked_placement_count([96,96,1],192).is_err());
        assert!(checked_placement_count([u32::MAX,1],u32::MAX).is_err());
        assert_eq!(checked_placement_count([],0).unwrap(),0);
    }

    #[test]
    fn adaptive_candidate_allowance_bounds_each_submission() {
        let floor = vork_slang::registry::RAY_QUERY_CANDIDATE_ALLOWANCE;
        let max = vork_slang::registry::RAY_QUERY_MAX_CANDIDATE_ALLOWANCE;
        assert_eq!(super::candidate_allowance(0, None, None), floor);
        assert_eq!(super::candidate_allowance(floor * 4, None, None), floor * 4);
        assert_eq!(super::candidate_allowance(u32::MAX, None, None), max);
        assert_eq!(super::candidate_allowance(0, Some(64), None), 64);
        assert_eq!(super::candidate_allowance(256, Some(64), None), 256);
        assert_eq!(super::candidate_allowance(0, None, Some(100)), 100);
        assert_eq!(super::next_candidate_allowance(floor, None), Some(floor * 4));
        assert_eq!(super::next_candidate_allowance(max / 2, None), Some(max));
        assert_eq!(super::next_candidate_allowance(max, None), None);
        assert_eq!(super::next_candidate_allowance(100, Some(100)), None);
    }

    #[test]
    fn ray_profile_reserves_queries_for_imported_and_extracted_lights() {
        let scene: Scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version":2, "nodes":[{"type":"light","shape":"environment"}],
            "render":{"settings":{"integrator":"raster","shadow_method":"ray"}}
        })).unwrap();
        assert!(ray_shadows(&scene));
        assert!(ray_options(&scene, false).iter().any(|option| option.contains("ray-traced shadows")));
    }

    #[test]
    fn automatic_lights_admit_the_extracted_provider_after_install() {
        let mut scene: Scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version":2, "nodes":[{"type":"mesh","geometry":"shape_box"},
                {"type":"light","shape":"environment"}]
        })).unwrap();
        assert!(ray_shadows(&scene));
        assert!(!installed_shadow_rays(&scene,&[]));
        let node:Node=vork_scene::v2::from_test_value(serde_json::json!({"type":"light","shape":"sun"})).unwrap();
        let nodes=vec![EvalNode { camera: None,node:node.clone(),parent:None,world:Mat4::IDENTITY,dynamic:false,embedded:None}];
        assert!(installed_shadow_rays(&scene,&nodes));
        scene.nodes.push(node);
        assert!(ray_shadows(&scene));
        assert!(super::missing(&scene, false, "test (Vulkan)").unwrap().contains("automatic light shadows"));
    }

    #[test]
    fn automatic_lights_skip_empty_surface_trees() {
        let scene:Scene=vork_scene::v2::from_test_value(serde_json::json!({"version":2,
            "nodes":[{"type":"camera"},{"type":"light","shape":"sun"},
                {"type":"light","shape":"environment"}]})).unwrap();
        assert!(!ray_shadows(&scene));
        assert!(!uses_rays(&scene));
    }

    #[test]
    fn environment_lights_cast_no_ray_shadows() {
        for shape in ["environment","sun","point","spot","rectangle","ellipse"] {
            let node:Node=vork_scene::v2::from_test_value(serde_json::json!({"name":"light","type":"light","shape":shape})).unwrap();
            assert_eq!(traces_shadows(&node.kind),shape!="environment");
        }
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn sampled_alpha_scene_ignores_environment_shadow_defaults() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut scene:serde_json::Value=vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"), include_str!("../tests/presets/analytic-7fefd52a.json"))?;
        scene["render"]["settings"]["shadow_method"]="ray".into();
        scene["render"]["settings"]["samples"]=2.into();
        scene["render"]["settings"]["reflections"]="environment".into();
        scene["materials"]=serde_json::json!({"alpha":{"opacity":"transmittance","inputs":{"geometry_opacity":0.5}}});
        for n in scene["nodes"].as_array_mut().unwrap() {
            if n["type"]=="mesh" {n["materials"]=serde_json::json!(["alpha"]);}
        }
        scene["nodes"].as_array_mut().unwrap().push(serde_json::json!({"type":"light","name":"world","shape":"environment","color":[0.1,0.1,0.1]}));
        let base=Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let mut installed=r.install(vork_scene::v2::from_test_value(scene)?,&base)?;
        let mut frame=FrameSlot::new(&installed,&r,crate::frame::ReadbackPrecision::Packed)?;
        assert!(!installed.render_frame(&r,&mut frame,0.)?.rgba.is_empty());
        Ok(())
    }

}

// Keep default materials and imported material slots conservative. Visibility
// cannot prove absence: captures and secondary rays may consume any surface.
fn surface_stages_required(nodes:&[Node], stages:&std::collections::BTreeMap<String,crate::programs::Stages>)->bool {
    nodes.iter().any(|node| {
        let surface=match &node.kind {
            NodeKind::Mesh {materials,..}=>materials.is_empty() || materials.iter().any(|name|stages.get(name).is_none_or(|s|s.surface)),
            NodeKind::Asset {..}=>true,
            _=>false,
        };
        surface || surface_stages_required(&node.children,stages)
    })
}

pub(crate) fn resolve_empty_receivers(scene: &mut Scene, stages: &std::collections::BTreeMap<String,crate::programs::Stages>) {
    if !surface_stages_required(&scene.nodes, &stages) {
        if let Some(raster)=scene.render.settings.integrator.raster_mut() {
            raster.fast_gi=None;
            raster.probes=None;
            if raster.reflections==vork_scene::Reflections::Auto {raster.reflections=vork_scene::Reflections::Environment;}
            if matches!(raster.refraction, vork_scene::Refraction::Auto | vork_scene::Refraction::Screen) {raster.refraction=vork_scene::Refraction::Environment;}
        }
    }

}

#[cfg(test)]
mod transport_owner_tests {
    use super::*;

    #[test]
    fn a_device_is_opened_for_what_its_scene_draws() -> Result<()> {
        // Path transport traces whatever it draws, so only what a document draws decides here.
        let path = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let scene = |value: serde_json::Value| -> Result<Scene> {
            let mut scene = Scene::from_json(&serde_json::to_vec(&value)?)?;
            scene.render.settings = path.clone();
            Ok(scene)
        };
        let shape = serde_json::json!({"name":"shape","type":"path","d":"M0 0H10V10Z","fill":"red"});
        let world = |name: &str, children: serde_json::Value| serde_json::json!({"name":name,"composition":{"space":"3d"},"children":children});
        // A canvas's own drawing traces nothing.
        let canvas = scene(serde_json::json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[64,64]},"nodes":[shape]}))?;
        assert_eq!(device_needs(&canvas)?, crate::DeviceNeeds::default());
        // A world in the canvas is drawn on the canvas's device.
        let with_world = scene(serde_json::json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[64,64]},"nodes":[
            shape, world("shot", serde_json::json!([{"type":"camera","name":"cam"}]))]}))?;
        let rays = crate::DeviceNeeds { ray_queries: true, prefer_layered_captures: false };
        assert_eq!(device_needs(&with_world)?, rays);
        // A 3D document is judged as before.
        let three = scene(serde_json::json!({"version":2,"nodes":[{"type":"camera","name":"cam"}]}))?;
        assert_eq!(device_needs(&three)?, rays);
        let mut masked = canvas;
        masked.nodes[0].filter = Some("blur(4px)".into());
        assert_eq!(device_needs(&masked)?, crate::DeviceNeeds { ray_queries: false, prefer_layered_captures: true });
        masked.nodes[0].filter = None;
        let track = serde_json::from_value(serde_json::json!({"tracks":[{"path":["nodes","shape","filter"],
            "keys":[[0,"none"],[1,"blur(4px)"]]}]}))?;
        masked.animation.push(track);
        let animated = device_needs(&masked)?;
        assert!(animated.prefer_layered_captures);
        assert!(crate::DeviceNeeds::default().covers(animated));
        assert!(!animated.covers(rays));
        Ok(())
    }

    #[test]
    fn adapter_admission_names_all_missing_features() -> Result<()> {
        let renderer = pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let required = wgpu::Features::EXPERIMENTAL_RAY_QUERY | HIT_BUFFER_FEATURES;
        let error = check_adapter_requirements(&renderer.adapter_info, wgpu::Features::empty(), required, true).unwrap_err();
        let error = crate::failure::setup(error);
        let message = crate::failure::diagnostic(&error);
        for name in ["EXPERIMENTAL_RAY_QUERY", "BUFFER_BINDING_ARRAY", "STORAGE_RESOURCE_BINDING_ARRAY"] {
            assert!(message.contains(name), "{message}");
        }
        assert!(message.contains(adapter_help()));
        assert_eq!(message.lines().last(), Some(
            "You can render with vork in the cloud at https://voyager.so/cloud/vork."
        ));
        assert_eq!(crate::failure::exit_code(&error), 4);
        Ok(())
    }

    #[test]
    fn compute_trace_reserves_queries_before_effect_reflection() -> Result<()> {
        let scene = Scene::from_json(br#"{
            "version":2, "nodes":[{"type":"camera"}],
            "buffers":{"distance":{"type":"f32","data":[0]}},
            "materials":{"probe":{"program":"probe","inputs":{"distance":{"buffer":"distance"}}}},
            "programs":{"probe":{"schedule":"frame","dispatch":1,
                "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { distance_store(0u, trace(float3(0,1,0),float3(0,-1,0),0.,2.,255u,7u).distance); }"}}
        }"#)?;
        assert!(device_needs(&scene)?.ray_queries);
        Ok(())
    }

    #[test]
    fn inline_compute_with_textual_dependencies_reserves_queries() -> Result<()> {
        let program = serde_json::from_value(serde_json::json!({
            "schedule": "frame", "dispatch": 1,
            "source": "import vork;\n#include \"collider.slang\"\nstruct Inputs {}; void compute(ComputeContext c, Inputs i) { collide(c); }"
        }))?;
        assert!(may_trace(&program));
        Ok(())
    }

    #[test]
    fn compute_without_trace_needs_no_queries() -> Result<()> {
        let scene = Scene::from_json(br#"{
            "version":2, "nodes":[{"type":"camera"}],
            "buffers":{"distance":{"type":"f32","data":[0]}},
            "materials":{"fill":{"program":"fill","inputs":{"distance":{"buffer":"distance"}}}},
            "programs":{"fill":{"schedule":"frame","dispatch":1,
                "source":"import vork; struct Inputs {}; void compute(ComputeContext c, Inputs i) { distance_store(0u, 1.); }"}}
        }"#)?;
        assert!(!device_needs(&scene)?.ray_queries);
        Ok(())
    }

    #[test]
    fn approximating_raster_omits_propagation_from_device_needs() -> Result<()> {
        let mut document: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/previs-keyed-opacity.json"))?;
        document.as_object_mut().unwrap().remove("animation");
        document["programs"] = serde_json::json!({"bend": {"source":
            "struct Inputs {}; PropagationStep propagation(PropagationContext c, Inputs i) { PropagationStep s; s.direction=c.direction; s.distance=0.125; return s; }"}});
        let needs = |document, approximate_path_looks| -> Result<bool> {
            let mut scene = crate::test_scene(document, Path::new("."))?;
            scene.render.settings = vork_scene::Settings { approximate_path_looks, ..Default::default() };
            Ok(device_needs(&scene)?.ray_queries)
        };
        assert!(!needs(document.clone(), true)?);
        document["propagation"] = serde_json::json!({"program":"bend","bounds":[[-1,-1,-1],[1,1,1]]});
        assert!(!needs(document.clone(), true)?);
        assert!(needs(document, false)?);
        Ok(())
    }
}
