//! Dense fields publish retained compute pages into the existing medium table.
//! Reduction reads every cell, not probes. Only its finite range crosses to the
//! CPU certificate interpreter; voxel values and transport remain on the GPU.
use super::*;
use vork_slang::registry as abi;
use crate::buffers::ProgramBuffers;
use std::collections::BTreeMap;

/// Per-carrier descriptors. The primary sample keeps its ordinary dense row.
#[derive(Default)]
pub(crate) struct MotionInputs {
    pub left_base: u32,
    params: Option<u32>,
    links: Vec<(u32, u32)>,
    current: Vec<(String, u32)>,
    next: Vec<(String, u32)>,
}

/// Lower and upper snapshots are identical for every consumer of a solver buffer.
#[derive(Default)]
pub(crate) struct Endpoints {
    words: u32,
    current: std::collections::BTreeMap<String, u32>,
    next: std::collections::BTreeMap<String, u32>,
}

pub(crate) fn temporal_grid_params(scale: [f32;3]) -> [u32;abi::TEMPORAL_PARAMS_WORDS] {
    let mut words=[0;abi::TEMPORAL_PARAMS_WORDS];
    words[abi::TEMPORAL_PARAMS_VELOCITY_SCALE..].copy_from_slice(&scale.map(f32::to_bits));
    words
}

impl MotionInputs {
    pub(crate) fn is_active(&self) -> bool { self.params.is_some() }

    pub(crate) fn pack(
        scene: &Scene, geometry: &vork_scene::v2::Geometry, material: &vork_scene::v2::Material,
        layout: &vork_slang::InputLayout, values: &[u32], velocity: &str, base: u32, left_base: u32, endpoints: &mut Endpoints, table: &mut Vec<u32>,
    ) -> Result<Self> {
        use vork_scene::v2::{BufferType, Input};

        let buffer = &scene.buffers[velocity];
        buffer.dims.context("simulated volume velocity requires dense cell-centred samples")?;
        ensure!(buffer.element_type == BufferType::Vec3, "simulated volume velocity requires a vec3 grid");
        // Material copies share the installed lower grid payloads. Their
        // numeric parameters and temporal handles are independent.
        for field in &layout.fields {
            if matches!(field.ty, vork_slang::Type::FloatGrid | vork_slang::Type::VectorGrid) {
                table[base as usize + field.offset] = (left_base + values[field.offset]).wrapping_sub(base);
            }
        }
        let fields = layout.fields.iter().filter_map(|field| {
            let Input::Grid(binding) = material.inputs.get(&field.name)? else { return None; };
            (geometry.attributes.values().any(|name| name == &binding.grid)
                && binding.grid != velocity && scene.is_simulation_state(&binding.grid)
                && scene.buffers[&binding.grid].dims.is_some())
                .then_some((field, &binding.grid))
        }).collect::<Vec<_>>();
        if fields.is_empty() { return Ok(Self { left_base, ..Self::default() }); }

        let params = u32::try_from(table.len())?;

        let mut input = Self { left_base, params: Some(params), ..Default::default() };
        // Tile velocities are metres per second along the domain axes. Dense
        // velocity snapshots already use carrier coordinates per second.
        let velocity_scale = if let Some(grid) = &geometry.tile_grid {
            grid.domain_size.context("tile-grid velocity requires tile_grid.domain_size")?
                .map(|extent| 2. / extent)
        } else {
            [1.; 3]
        };
        table.extend(temporal_grid_params(velocity_scale));
        for (members, targets, offset) in [
            (&mut endpoints.current, &mut input.current, abi::TEMPORAL_PARAMS_LEFT_VELOCITY),
            (&mut endpoints.next, &mut input.next, abi::TEMPORAL_PARAMS_RIGHT_VELOCITY),
        ] {
            let slot = endpoint_slot(scene, geometry.tile_grid.is_some(), velocity, members, targets, &mut endpoints.words)?;
            input.links.push((params + offset as u32, slot.wrapping_sub(params)));
        }
        for (field, name) in fields {
            let left = left_base + values[field.offset];
            let right = endpoint_slot(scene, geometry.tile_grid.is_some(), name, &mut endpoints.next, &mut input.next, &mut endpoints.words)?;
            let handle = u32::try_from(table.len())?;
            let mut descriptor = [0; abi::TEMPORAL_GRID_WORDS];
            descriptor[0] = abi::TEMPORAL_GRID_TAG;
            descriptor[abi::TEMPORAL_GRID_LEFT] = left.wrapping_sub(handle);
            input.links.push((handle + abi::TEMPORAL_GRID_RIGHT as u32, right.wrapping_sub(handle)));
            descriptor[abi::TEMPORAL_GRID_PARAMS] = params.wrapping_sub(handle);
            table.extend(descriptor);
            table[base as usize + field.offset] = handle - base;
        }
        Ok(input)
    }
}

// Endpoint offsets are relative to the end of the ordinary material table.
fn endpoint_slot(scene: &Scene, sparse: bool, name: &str, slots: &mut std::collections::BTreeMap<String, u32>,
    targets: &mut Vec<(String, u32)>, words: &mut u32) -> Result<u32> {
    if let Some(&slot) = slots.get(name) { return Ok(slot); }
    let buffer = &scene.buffers[name];
    let size = if sparse { 4 } else {
        buffer.len().context("volume grid size")?.checked_mul(buffer.element_type.width())
            .and_then(|n| n.checked_add(6)).context("volume grid size")?
    };
    let slot = *words;
    *words = slot.checked_add(u32::try_from(size)?).context("volume grid size")?;
    slots.insert(name.to_owned(), slot);
    targets.push((name.to_owned(), slot + 4));
    Ok(slot)
}

/// Cached lower-endpoint dense range and emission-tile readback words for one
/// generation. Non-motion samples skip `ordinary == 0` fields (such as a
/// velocity grid bound only on the volume carrier), so `motion_fields` tracks
/// whether those fields were reduced in `words`.
struct LowerRanges {
    words: Vec<u32>,
    motion_fields: bool,
}

/// Simulation generations one exposure has already published. Shutter samples
/// visit their brackets in a permuted order, but every sample lies between two
/// of a few generations. Each generation is captured, encoded and range-reduced
/// once per frame; a sample then only selects its pair and its time.
#[derive(Default)]
pub(crate) struct Generations {
    /// Each generation's packed sparse channels, decoded once on the host
    /// from the live carriers or a recorded take.
    sparse: BTreeMap<crate::compute::ComputeTimeKey, BTreeMap<String, crate::sparse_volume::Channel>>,
    /// Keep every emission proposal used by the exposure as its shutter samples
    /// revisit the same sparse snapshots out of order.
    emission_proposals: emission::SparseProposals,
    /// Generations whose recorded take channels have been read.
    recorded: std::collections::BTreeSet<crate::compute::ComputeTimeKey>,
    /// Sparse buffers whose read descriptor was cleared to an empty grid on
    /// some sample of this exposure (absent channel or unplaced sample).
    sparse_empty: std::collections::BTreeSet<String>,
    /// The frame table's sparse region, a cache over `sparse`.
    region: SparseRegion,
    /// Dense range readback words of a generation published as the lower
    /// (current) endpoint, with its emission tiles, and as the upper endpoint.
    lower: BTreeMap<crate::compute::ComputeTimeKey, LowerRanges>,
    upper: BTreeMap<crate::compute::ComputeTimeKey, Vec<u32>>,
    /// Each grid's finite range over every generation published so far. It
    /// grows monotonically, so the majorant and emission proposal of every
    /// sample cover both of its endpoints and settle after the last new one.
    union: BTreeMap<String, [f32; 2]>,
    /// Publications that read back or captured a generation, for tests.
    pub(crate) captures: usize,
    /// Sparse-channel captures included in `captures`, preserved across a sparse redo.
    sparse_captures: usize,
}

struct SparsePlacement {
    offset: u64,
    // Equal byte sizes need not mean equal channels. Evict both together.
    layout: Vec<String>,
}

/// The sparse region at the end of the frame table. It holds the generations
/// samples read; when they do not all fit, a sample retires the generations it
/// does not read, so one sample's pair bounds what the binding must hold.
#[derive(Default)]
struct SparseRegion {
    /// Region offset of each resident generation's first channel. Its
    /// channels follow one another in buffer-name order.
    resident: BTreeMap<crate::compute::ComputeTimeKey, SparsePlacement>,
    /// Bytes in use from the region start.
    end: u64,
    /// Largest sample that failed admission, or zero when every sample fit.
    largest_failed_pair: u64,
    /// Binding bytes available to the region when a sample failed admission.
    binding_bytes: u64,
    /// Generations written into the region, for tests.
    #[cfg(test)]
    uploads: usize,
}

impl SparseRegion {
    /// Make room for one sample's generations, given as (key, bytes). Returns
    /// the region offset of each one not yet resident, or none when the pair
    /// exceeds `capacity`. Keep the largest failed pair for the frame's redo.
    fn admit(&mut self, reads: &[(&crate::compute::ComputeTimeKey, u64)], capacity: u64, binding_bytes: u64)
        -> Option<Vec<(crate::compute::ComputeTimeKey, u64)>> {
        let pair = reads.iter().map(|(_, bytes)| bytes).sum::<u64>();
        if pair > capacity {
            self.largest_failed_pair = self.largest_failed_pair.max(pair);
            self.binding_bytes = binding_bytes;
            return None;
        }
        let absent = |region: &Self| reads.iter().filter(|(key, _)| !region.resident.contains_key(*key)).map(|(_, bytes)| bytes).sum::<u64>();
        if self.end + absent(self) > capacity {
            // Retire every generation and repack this sample's from the start.
            self.resident.clear();
            self.end = 0;
        }
        let mut placed = Vec::new();
        for &(key, bytes) in reads {
            if self.resident.contains_key(key) { continue; }
            self.resident.insert(key.clone(), SparsePlacement { offset: self.end, layout: Vec::new() });
            placed.push((key.clone(), self.end));
            self.end += bytes;
            #[cfg(test)]
            {
                self.uploads += 1;
            }
        }
        Some(placed)
    }

    /// Decide the redo size once the frame has captured all its generations.
    fn redo_bytes(&self, captured_bytes: impl FnOnce() -> u64) -> u64 {
        if self.largest_failed_pair == 0 { return 0; }
        let whole = captured_bytes();
        if whole <= self.binding_bytes { whole } else { self.largest_failed_pair }
    }
}

/// The payload's length word is addressed relative to the descriptor's tag
/// word, in u32 words. Decoded by std.grid using the same registry layout.
pub(crate) fn sparse_grid_pointer(slot: u32, payload: u32) -> [u32; abi::SPARSE_GRID_POINTER_WORDS] {
    let mut words = [0; abi::SPARSE_GRID_POINTER_WORDS];
    words[0] = abi::SPARSE_GRID_POINTER_TAG;
    words[abi::SPARSE_GRID_POINTER_OFFSET] = payload.wrapping_sub(slot);
    words
}

fn channel_bytes(channel: &crate::sparse_volume::Channel) -> u64 {
    (channel.words.len() as u64 + 3) * 4
}

const SPARSE_REMEDY: &str = "reduce the volume's grid resolution or domain, or render without motion blur";

/// Name the sparse volumes a sample reads, with the grid, step and shutter
/// that set their size. Each sample reads `per_sample` generations, each at
/// most the size with gas in every 8³ tile. Warn at install when that most
/// exceeds the storage binding beside the table's `other` bytes. How much of
/// the grid the gas occupies is known only once the simulation runs, so this
/// warns; the first sample whose generations exceed the binding refuses. A
/// recorded take's grids have no such bound before they are read: it is
/// named, and only the refusal covers it.
fn sparse_binding(scene: &Scene, read: &std::collections::BTreeSet<&String>, per_sample: u64, other: u64, limits: &wgpu::Limits) -> Result<String> {
    let mut volumes = Vec::new();
    let mut full = 0;
    for (name, geometry) in scene.geometry.iter().filter(|(_, g)| g.publishes_sparse_grids()) {
        let channels = geometry.attributes.values().filter(|buffer| read.contains(buffer)).collect::<Vec<_>>();
        if channels.is_empty() { continue; }
        let Some(grid) = geometry.tile_grid.as_ref() else {
            volumes.push(format!("{name:?} (recorded take)"));
            continue;
        };
        for buffer in channels {
            full += crate::vdb::tiles::full_bytes(grid.dimensions, scene.buffers[buffer].element_type.width())
                .with_context(|| format!("volume {name:?}"))? + 12;
        }
        let [x, y, z] = grid.dimensions;
        volumes.push(format!("{name:?} ({x}x{y}x{z} cells)"));
    }
    let dt = scene.simulation.as_ref().map(|simulation| match serde_json::json!(simulation.dt) {
        serde_json::Value::String(dt) => dt,
        dt => dt.to_string(),
    }).map(|dt| format!(", simulation dt {dt}")).unwrap_or_default();
    let shutter = scene.render.motion_blur.as_ref().map_or(0., |blur| blur.shutter);
    let subject = format!("{}{dt}, shutter {shutter}", volumes.join(", "));
    let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let required = other + per_sample * full;
    if full > 0 && required > limit {
        let gb = |bytes: u64| format!("{:.2} GB", bytes as f64 / 1e9);
        let reads = if per_sample == 2 { "two generations of the simulation (the ticks either side of its time)" } else { "one generation" };
        let share = 100. * limit.saturating_sub(other) as f64 / (per_sample * full) as f64;
        crate::warnings::dropped_once("sparse_volume_binding",
            serde_json::json!({"volumes": subject, "generation_bytes": full, "per_sample": per_sample, "other_bytes": other, "limit": limit}),
            format!("volume {subject}: each sample reads {reads}, {} with gas in every tile, but one storage binding holds {} beside {} of other material data. \
The render stops at the first sample whose generations exceed it, once the gas occupies more than about {share:.0}% of the grid; {SPARSE_REMEDY}.",
                gb(per_sample * full), gb(limit), gb(other)));
    }
    Ok(subject)
}

impl Generations {
    /// Capture only live channels absent from this generation.
    pub(crate) fn missing_sparse<'a>(&self, live: &std::collections::BTreeSet<String>, key: Option<&crate::compute::ComputeTimeKey>,
        names: impl IntoIterator<Item = &'a String>) -> std::collections::BTreeSet<String> {
        let resident = key.and_then(|key| self.sparse.get(key));
        names.into_iter().filter(|name| live.contains(*name) && resident.is_none_or(|channels| !channels.contains_key(*name))).cloned().collect()
    }

    fn dense_known(
        &self,
        lower: Option<&crate::compute::ComputeTimeKey>,
        upper: Option<&crate::compute::ComputeTimeKey>,
        need_motion: bool,
    ) -> bool {
        lower.is_some_and(|key| {
            self.lower
                .get(key)
                .is_some_and(|entry| !need_motion || entry.motion_fields)
        }) && upper.is_none_or(|key| self.upper.contains_key(key))
    }

    fn widen(&mut self, name: &str, lo: f32, hi: f32) -> [u32; 2] {
        let range = self.union.entry(name.to_owned()).or_insert([lo, hi]);
        range[0] = range[0].min(lo);
        range[1] = range[1].max(hi);
        [range[0].to_bits(), range[1].to_bits()]
    }

    /// Keep one captured generation's packed channels for this exposure.
    pub(crate) fn insert_sparse(&mut self, key: Option<crate::compute::ComputeTimeKey>,
        channels: Vec<(String, crate::sparse_volume::Channel)>) {
        let Some(key) = key else { return; };
        self.captures += 1;
        self.sparse_captures += 1;
        self.add_channels(&key, channels);
    }

    /// A generation can gain channels after it was placed: first read as an
    /// upper endpoint, later as a lower one. Its placement then no longer
    /// covers them, so it is placed again when a sample next reads it.
    fn add_channels(&mut self, key: &crate::compute::ComputeTimeKey, channels: impl IntoIterator<Item = (String, crate::sparse_volume::Channel)>) {
        let held = self.sparse.entry(key.clone()).or_default();
        let before = held.len();
        held.extend(channels);
        if held.len() != before { self.region.resident.remove(key); }
    }

    /// Read a generation's recorded take channels once. They feed the same
    /// descriptors as live channels, so they share placement and selection.
    pub(crate) fn read_recorded(&mut self, takes: &crate::take_playback::Takes, dense: &Dense,
        key: Option<&crate::compute::ComputeTimeKey>, time: &vork_time::Request) -> Result<()> {
        let Some(key) = key else { return Ok(()); };
        if !self.recorded.insert(key.clone()) { return Ok(()); }
        let channels = takes.volume_channels(time)?.into_iter().filter(|(buffer, _)| dense.reads_sparse(buffer));
        self.add_channels(key, channels);
        Ok(())
    }

    fn sparse_bytes(&self, key: &crate::compute::ComputeTimeKey) -> u64 {
        self.sparse.get(key).map_or(0, |channels| channels.values().map(channel_bytes).sum())
    }

    /// Make the sample's lower and upper generations resident and point its
    /// sparse descriptors at them. Returns each buffer's range over every
    /// generation of the exposure. Queue writes stay in sample order: dense
    /// scenes submit each sample before the next, so retiring a generation
    /// never overwrites cells an earlier sample still reads.
    pub(crate) fn select_sparse(
        &mut self, r: &Renderer, table: &wgpu::Buffer, start: u64, dense: &Dense,
        lower: Option<&crate::compute::ComputeTimeKey>, upper: Option<&crate::compute::ComputeTimeKey>,
        has_endpoints: bool,
    ) -> Result<BTreeMap<String, [u32; 2]>> {
        debug_assert!(upper.is_none() || has_endpoints);
        let limits = r.device.limits();
        let available = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size).saturating_sub(start);
        #[cfg(test)]
        let available = dense.sparse_available.unwrap_or(available);
        // Keep one reusable layout per tick when the cached generations
        // fit together. Under pressure only this sample's descriptors count.
        let mut keys = lower.into_iter().chain(upper).collect::<Vec<_>>();
        keys.dedup();
        let whole = keys.iter().map(|key| self.sparse_bytes(key)).sum::<u64>()
            <= available.min(table.size() - start);
        let selected = |key: &crate::compute::ComputeTimeKey| {
            let left = lower == Some(key);
            let right = upper == Some(key);
            self.sparse.get(key).into_iter().flatten().filter(move |(buffer, _)| {
                whole || left && (dense.sparse_targets.contains_key(*buffer)
                    || upper.is_some() && dense.sparse_current.contains_key(*buffer))
                    || right && dense.sparse_next.contains_key(*buffer)
            })
        };
        let reads = keys.into_iter().map(|key| {
            (key, selected(key).map(|(_, channel)| channel_bytes(channel)).sum::<u64>())
        }).collect::<Vec<_>>();
        // No redo can hold a pair the binding does not: refuse at this sample.
        let pair = reads.iter().map(|(_, bytes)| bytes).sum::<u64>();
        anyhow::ensure!(pair <= available, crate::gpu_memory::device_limit(
            format!("material table holding the sparse volume generations one sample reads, {}", dense.sparse_subject),
            format_args!("{} bytes in one storage binding", start + pair), format_args!("{} bytes", start + available), SPARSE_REMEDY));
        let channels = |key: &crate::compute::ComputeTimeKey, at: u64| selected(key)
            .scan(start + at, |at, (buffer, channel)| { let here = *at; *at += channel_bytes(channel); Some((buffer, channel, here)) });
        for &(key, _) in &reads {
            if let Some(placed) = self.region.resident.get(key)
                && !placed.layout.iter().eq(selected(key).map(|(name, _)| name)) {
                self.region.resident.remove(key);
            }
        }
        let placed = self.region.admit(&reads, table.size() - start, available);
        #[cfg(test)]
        if dense.sparse_unplaced_frames { self.region.largest_failed_pair = 0; }
        let mut lower_at = BTreeMap::<&str, u64>::new();
        let mut upper_at = BTreeMap::<&str, u64>::new();
        if let Some(placed) = placed {
            for (key, at) in placed {
                let placement = self.region.resident.get_mut(&key).expect("admitted sparse generation");
                for (name, channel, at) in channels(&key, at) {
                    write_sparse_channel(r, table, at, channel)?;
                    placement.layout.push(name.clone());
                }
            }
            if let Some(key) = lower {
                for (buffer, _, at) in channels(key, self.region.resident[key].offset) {
                    lower_at.insert(buffer.as_str(), at);
                }
            }
            if let Some(key) = upper {
                for (buffer, _, at) in channels(key, self.region.resident[key].offset) {
                    upper_at.insert(buffer.as_str(), at);
                }
            }
        }
        // Always update every descriptor this table owns: an unplaced sample, a
        // single-endpoint sample after eviction, or an absent channel clears its
        // descriptor back to an empty sparse grid so the GPU never dereferences
        // stale or overwritten payload bytes.
        let mut write_descriptors = |targets: &BTreeMap<String, Vec<u32>>, offsets: Option<&BTreeMap<&str, u64>>, active_read: bool| -> Result<()> {
            let empty = [0u32; abi::SPARSE_GRID_POINTER_WORDS];
            for (buffer, destinations) in targets {
                let at = offsets.and_then(|map| map.get(buffer.as_str()).copied());
                if active_read && at.is_none() {
                    self.sparse_empty.insert(buffer.clone());
                }
                for &dst in destinations {
                    let words = match at {
                        Some(at) => sparse_grid_pointer(dst, u32::try_from(at / 4)?),
                        None => empty,
                    };
                    r.queue.write_buffer(table, u64::from(dst) * 4, bytemuck::cast_slice(&words));
                }
            }
            Ok(())
        };
        write_descriptors(&dense.sparse_targets, Some(&lower_at), true)?;
        if has_endpoints {
            write_descriptors(&dense.sparse_current, upper.is_some().then_some(&lower_at), upper.is_some())?;
            write_descriptors(&dense.sparse_next, Some(&upper_at), upper.is_some())?;
        }
        Ok(self.sparse_sample_ranges(
            dense.sparse_targets.keys().chain(dense.sparse_current.keys()).chain(dense.sparse_next.keys()).map(String::as_str),
        ))
    }

    fn sparse_sample_ranges<'a>(&self, descriptors: impl IntoIterator<Item = &'a str>) -> BTreeMap<String, [u32; 2]> {
        let mut ranges = BTreeMap::<String, [u32; 2]>::new();
        for (buffer, channel) in self.sparse.values().flatten() {
            // The sparse shader sums eight rounded contributions without clamping.
            let (lo, hi) = crate::medium::sparse_sample_range(channel.range.0, channel.range.1);
            ranges.entry(buffer.clone()).and_modify(|range| {
                range[0] = f32::from_bits(range[0]).min(lo).to_bits();
                range[1] = f32::from_bits(range[1]).max(hi).to_bits();
            }).or_insert([lo.to_bits(), hi.to_bits()]);
        }
        // A descriptor cleared to an empty grid samples exact zero. Widen any
        // already-populated range to include zero, and certify absent buffers
        // with [0, 0] so emission proposals and extinction certificates match.
        for name in &self.sparse_empty {
            ranges.entry(name.clone()).and_modify(|range| {
                range[0] = f32::from_bits(range[0]).min(0.).to_bits();
                range[1] = f32::from_bits(range[1]).max(0.).to_bits();
            }).or_insert([0, 0]);
        }
        for name in descriptors {
            ranges.entry(name.to_owned()).or_insert([0, 0]);
        }
        ranges
    }

    /// A sample could not place the sparse generations it reads.
    pub(crate) fn needs_sparse_redo(&self) -> bool {
        self.region.largest_failed_pair != 0
    }

    /// Region bytes a frame redo needs after publication of the last sample.
    pub(crate) fn sparse_demand(&self) -> u64 {
        self.region.redo_bytes(|| self.sparse.values().flat_map(BTreeMap::values).map(channel_bytes).sum())
    }

    /// Move already-decoded sparse generations into a clean `Generations` state
    /// for the immediate replacement frame after a sparse-storage `FrameRedo`,
    /// avoiding duplicate GPU readbacks and NanoVDB encoding while resetting
    /// GPU table placement and empty-descriptor tracking.
    pub(crate) fn take_redo_sparse(&mut self) -> Self {
        let sparse_captures = std::mem::take(&mut self.sparse_captures);
        Self {
            sparse: std::mem::take(&mut self.sparse),
            recorded: std::mem::take(&mut self.recorded),
            captures: sparse_captures,
            sparse_captures,
            ..Default::default()
        }
    }

    /// Generations written into the sparse region, for tests.
    #[cfg(test)]
    pub(crate) fn sparse_uploads(&self) -> usize { self.region.uploads }

    /// Each captured generation's packed bytes, for tests.
    #[cfg(test)]
    pub(crate) fn sparse_generation_bytes(&self) -> Vec<u64> { self.sparse.keys().map(|key| self.sparse_bytes(key)).collect() }
}

/// One packed channel: count, words and finite range.
fn write_sparse_channel(r: &Renderer, table: &wgpu::Buffer, at: u64, channel: &crate::sparse_volume::Channel) -> Result<()> {
    let count = u32::try_from(channel.words.len())?;
    let range = [channel.range.0.to_bits(), channel.range.1.to_bits()];
    r.queue.write_buffer(table, at, bytemuck::bytes_of(&count));
    r.queue.write_buffer(table, at + 4, bytemuck::cast_slice(&channel.words));
    r.queue.write_buffer(table, at + channel_bytes(channel) - 8, bytemuck::cast_slice(&range));
    Ok(())
}

pub(crate) struct Certificate {
    pub material: String,
    pub shader: String,
    pub program: vork_slang::MediumProgram,
    pub words: Vec<Option<u32>>,
    pub ranges: std::collections::BTreeMap<usize, vork_slang::MediumInputRange>,
    pub grids: Vec<(String, usize)>,
    pub destination: u32,
    pub bounds: (Vec3, Vec3),
    pub world: Option<(Vec3, Vec3)>,
    pub times: [f32; 2],
    pub loose_checked: std::sync::Once,
    /// The last certified input words and their bound.
    pub certified: std::sync::Mutex<Option<(Vec<Option<u32>>, f32)>>,
}
#[path = "dense_emission.rs"]
mod emission;
pub(crate) use emission::TileCertificate;
pub(crate) struct Dense {
    fields: Vec<Field>,
    // Only installed descriptors supplied by live tile carriers need capture.
    // A missing playback channel is an empty grid, including undrawn takes.
    pub(crate) live_sparse: std::collections::BTreeSet<String>,
    pub sparse_targets: std::collections::BTreeMap<String,Vec<u32>>,
    pub sparse_next: BTreeMap<String,Vec<u32>>,
    pub sparse_current: BTreeMap<String,Vec<u32>>,
    pipeline: wgpu::ComputePipeline,
    initial: wgpu::Buffer,
    readback: wgpu::Buffer,
    certificates: Vec<Certificate>,
    motion_params: Vec<u64>,
    range_words: usize,
    pub endpoint_bytes: u64,
    endpoint_headers: Vec<(u64, [u32; 4])>,
    endpoint_links: Vec<(u64, u32)>,
    emission: emission::TiledFields,
    /// The sparse volumes a sample reads, with grid, step and shutter.
    sparse_subject: String,
    /// Sparse region bytes the binding admits, in place of the device's, for tests.
    #[cfg(test)]
    pub(crate) sparse_available: Option<u64>,
    /// Complete a frame whose samples found no room instead of redoing it, for tests.
    #[cfg(test)]
    pub(crate) sparse_unplaced_frames: bool,
}
struct Field {
    name: String,
    spans: Vec<(wgpu::Buffer, u64, u64, u64)>,
    reductions: Vec<(wgpu::BindGroup,u32)>,
    range: wgpu::Buffer,
    destinations: Vec<u64>,
    ordinary: usize,
    next: Vec<u64>,
}
impl Dense {
    pub(crate) fn install<'a>(
        r: &Renderer, scene: &Scene, buffers: Option<&ProgramBuffers>, mut destinations: Vec<(String,u32)>,
        certificates: Vec<Certificate>, emitters: Vec<TileCertificate>, motion: impl Iterator<Item = &'a MotionInputs>, medium_base: u32, table_bytes: u64,
    ) -> Result<Option<Self>> {
        let mut sparse_targets=std::collections::BTreeMap::<String,Vec<u32>>::new();
        destinations.retain(|(name,at)| {
            if !crate::sparse_volume::published(scene, name) { return true; }
            sparse_targets.entry(name.clone()).or_default().push(*at-4);
            false
        });
        let ordinary_destinations = destinations.len();
        let mut motion_params = Vec::new();
        let mut next = Vec::new();
        let mut sparse_current = BTreeMap::<String,Vec<u32>>::new();
        let mut sparse_next = BTreeMap::<String,Vec<u32>>::new();
        let mut endpoint_links = Vec::new();
        let mut endpoint_headers = Vec::new();
        let mut endpoint_bytes = 0;
        let tail = u32::try_from(table_bytes / 4)?;

        for input in motion {
            motion_params.extend(input.params.map(|p| u64::from(medium_base + p) * 4));
            endpoint_links.extend(input.links.iter().map(|&(at, relative)|
                (u64::from(medium_base + at) * 4, relative.wrapping_add(tail - medium_base))));
            for (name, offset) in input.current.iter().chain(&input.next) {
                let buffer = &scene.buffers[name];
                let start = u64::from(*offset - 4) * 4;
                if crate::sparse_volume::published(scene, name) {
                    endpoint_bytes = endpoint_bytes.max(start + 16);
                    continue;
                }
                let dims = buffer.dims.unwrap();
                endpoint_headers.push((table_bytes + start, [u32::MAX, dims[0], dims[1], dims[2]]));
                endpoint_bytes = endpoint_bytes.max(start + 24 + 4 * buffer.len().unwrap() as u64 * buffer.element_type.width() as u64);
            }
            for (name, offset) in &input.current {
                let target = tail.checked_add(*offset).context("volume grid size")?;
                if crate::sparse_volume::published(scene, name) { sparse_current.entry(name.clone()).or_default().push(target-4); }
                else { destinations.push((name.clone(),target)); }
            }
            for (name, offset) in &input.next {
                let target = tail.checked_add(*offset).context("volume grid size")?;
                if crate::sparse_volume::published(scene, name) { sparse_next.entry(name.clone()).or_default().push(target-4); }
                else { next.push((name.clone(),target)); }
            }
        }
        if destinations.is_empty() && sparse_targets.is_empty() {return Ok(None);}
        let read: std::collections::BTreeSet<&String> = sparse_targets.keys().chain(sparse_current.keys()).chain(sparse_next.keys()).collect();
        let live_sparse = crate::sparse_volume::carriers(scene, |_| true)
            .flat_map(|geometry| geometry.attributes.values())
            .filter(|name| read.contains(name)).cloned().collect();
        // A blurred sample's table also holds the endpoint descriptors.
        let sparse_subject = sparse_binding(scene, &read, if sparse_next.is_empty() { 1 } else { 2 }, table_bytes + endpoint_bytes, &r.device.limits())?;
        let buffers=buffers.context("dense fields require retained buffers")?;
        let shader=crate::timing::shader_module(&r.device,wgpu::ShaderModuleDescriptor {label:Some("dense field range"),source:wgpu::ShaderSource::Wgsl(REDUCE.replace("DENSE_GROUP", &constants::DENSE_REDUCTION_GROUP.to_string()).into())});
        let pipeline=r.compiler.compute(&wgpu::ComputePipelineDescriptor {label:Some("dense field range"),layout:None,module:&shader,entry_point:Some("reduce"),compilation_options:Default::default(),cache:None});
        let layout=pipeline.get_bind_group_layout(0);
        let initial=init(&r.device,"dense range identity",bytemuck::cast_slice(&[u32::MAX,0u32,0u32]),wgpu::BufferUsages::COPY_SRC);
        let mut fields=Vec::new();
        for (name,_) in scene.buffers.iter().filter(|(_,b)|b.dims.is_some()) {
            let ordinary = destinations[..ordinary_destinations].iter().filter(|(n, _)| n == name).count();
            let destinations=destinations.iter().filter(|(n,_)|n==name).map(|(_,at)|u64::from(*at)*4).collect::<Vec<_>>();
            if destinations.is_empty() {continue;}
            let next = next.iter().filter(|(n,_)|n==name).map(|(_,at)|u64::from(*at)*4).collect();
            let range=init(&r.device,"dense finite range",&[0;12],wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC|wgpu::BufferUsages::COPY_DST);
            let binding=&buffers.bindings[name];
            let mut spans=Vec::new(); let mut reductions=Vec::new();
            for span in &binding.spans {
                let count=span.count*binding.width;
                let params=init(&r.device,"dense range span",bytemuck::cast_slice(&[span.offset,count,0,0]),wgpu::BufferUsages::UNIFORM);
                let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("dense range span"),layout:&layout,entries:&[
                    wgpu::BindGroupEntry {binding:0,resource:buffers.storage[span.page as usize].as_entire_binding()},
                    wgpu::BindGroupEntry {binding:1,resource:range.as_entire_binding()},
                    wgpu::BindGroupEntry {binding:2,resource:params.as_entire_binding()},
                ]});
                // Each workgroup loops over a strided span, so arbitrarily large
                // retained pages do not exceed backend dispatch dimensions.
                reductions.push((bind,count.div_ceil(constants::DENSE_REDUCTION_GROUP).min(r.device.limits().max_compute_workgroups_per_dimension)));
                spans.push((buffers.storage[span.page as usize].clone(),u64::from(span.offset)*4,u64::from(span.first*binding.width)*4,u64::from(count)*4));
            }
            fields.push(Field {name:name.clone(),spans,reductions,range,destinations,ordinary,next});
        }
        let range_words = if motion_params.is_empty() { 3 } else { 6 };
        let (emission,bytes)=emission::TiledFields::install(r,scene,buffers,&fields,range_words,emitters)?;
        let readback=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:Some("dense finite ranges"),size:bytes.max(4),usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
        Ok(Some(Self {fields,live_sparse,sparse_targets,sparse_current,sparse_next,pipeline,initial,readback,certificates,emission,motion_params,range_words,endpoint_headers,endpoint_bytes,endpoint_links,sparse_subject,
            #[cfg(test)] sparse_available: None, #[cfg(test)] sparse_unplaced_frames: false}))
    }
    /// Worst-case frame storage for one generation of every live sparse channel
    /// a sample reads (`full_bytes` per channel). Returns `None` when any read
    /// sparse carrier is a recorded take without a fixed tile grid.
    pub(crate) fn sparse_full_generation_bytes(&self, scene: &Scene, endpoints: bool) -> Result<Option<u64>> {
        let read = |buffer: &String| self.sparse_targets.contains_key(buffer)
            || endpoints && (self.sparse_current.contains_key(buffer) || self.sparse_next.contains_key(buffer));
        let mut bytes = 0u64;
        for geometry in scene.geometry.values().filter(|g| g.publishes_sparse_grids()) {
            let mut channels = geometry.attributes.values().filter(|buffer| read(buffer)).peekable();
            if channels.peek().is_none() { continue; }
            let Some(grid) = &geometry.tile_grid else { return Ok(None); };
            for buffer in channels {
                let width = scene.buffers[buffer].element_type.width();
                let channel = crate::vdb::tiles::full_bytes(grid.dimensions, width)? + 12;
                bytes = bytes.checked_add(channel).context("sparse volume storage size")?;
            }
        }
        Ok(Some(bytes))
    }
    pub(crate) fn has_motion(&self) -> bool {
        !self.motion_params.is_empty()
    }

    pub(crate) fn initialize_endpoints(&self, queue: &wgpu::Queue, records: &wgpu::Buffer) {
        for (at, header) in &self.endpoint_headers { queue.write_buffer(records, *at, bytemuck::cast_slice(header)); }
        for (at, value) in &self.endpoint_links { queue.write_buffer(records, *at, bytemuck::bytes_of(value)); }
    }

    /// Only dense descriptors read the presentation pages. Sparse fields,
    /// including directory and status, are staged while the solver owns them.
    pub(crate) fn frame_columns(&self) -> impl Iterator<Item = &String> {
        self.fields.iter().map(|field| &field.name)
    }

    pub(crate) fn has_dense_next(&self) -> bool {
        self.fields.iter().any(|field| !field.next.is_empty())
    }

    /// Sparse buffers a sample's lower generation feeds: the ordinary rows and,
    /// with an open shutter, the left endpoint descriptors.
    pub(crate) fn sparse_lower(&self, shutter: bool) -> impl Iterator<Item = &String> {
        self.sparse_targets.keys().chain(self.sparse_current.keys().filter(move |_| shutter))
    }

    /// Whether any descriptor reads the sparse buffer.
    pub(crate) fn reads_sparse(&self, buffer: &str) -> bool {
        [&self.sparse_targets, &self.sparse_current, &self.sparse_next].iter().any(|map| map.contains_key(buffer))
    }

    /// Copy the upper generation's dense cells. Its ranges are reduced only
    /// when this exposure has not published both of the sample's generations.
    pub(crate) fn capture_next(&self, encoder: &mut wgpu::CommandEncoder, table: &wgpu::Buffer,
        generations: &Generations, lower: Option<&crate::compute::ComputeTimeKey>, upper: Option<&crate::compute::ComputeTimeKey>,
    ) {
        let reduce = !generations.dense_known(lower, upper, true);
        for (i, field) in self.fields.iter().enumerate().filter(|(_, field)| !field.next.is_empty()) {
            self.capture(encoder, table, field, &field.next, reduce.then_some((i * self.range_words * 4 + 12) as u64));
        }
    }

    fn capture(&self, encoder: &mut wgpu::CommandEncoder, table: &wgpu::Buffer, field: &Field,
        destinations: &[u64], readback: Option<u64>,
    ) {
        if readback.is_some() {
            encoder.copy_buffer_to_buffer(&self.initial,0,&field.range,0,12);
            for (bind,groups) in &field.reductions {
                let mut pass=encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);pass.set_bind_group(0,bind,&[]);pass.dispatch_workgroups(*groups,1,1);
            }
        }
        for &destination in destinations {
            for (source,offset,first,bytes) in &field.spans {
                encoder.copy_buffer_to_buffer(source,*offset,table,destination+8+first,*bytes);
            }
        }
        if let Some(readback) = readback {
            encoder.copy_buffer_to_buffer(&field.range,0,&self.readback,readback,12);
        }
    }

    /// Publish one sample's generations. A pair this exposure has already read
    /// back only copies its cells; ranges, emission tiles and majorants reuse
    /// the earlier readback, so the frame waits for the GPU once per bracket.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn publish(&self,r:&Renderer,encoder:&mut wgpu::CommandEncoder,segments:&mut crate::command_finish::Segments,table:&wgpu::Buffer,
        motion: Option<[f32; 2]>,
        sparse_ranges: &BTreeMap<String,[u32;2]>,
        generations: &mut Generations,
        lower: Option<&crate::compute::ComputeTimeKey>,
        upper: Option<&crate::compute::ComputeTimeKey>,
    )->Result<()> {
        let destinations = |field: &'_ Field| if motion.is_some() { field.destinations.len() } else { field.ordinary };
        let upper = upper.filter(|_| motion.is_some());
        let fields = self.fields.len() * self.range_words;
        let known = self.fields.is_empty() || generations.dense_known(lower, upper, motion.is_some());
        for (i,field) in self.fields.iter().enumerate() {
            let count = destinations(field);
            if count == 0 { continue; }
            self.capture(encoder, table, field, &field.destinations[..count], (!known).then_some((i * self.range_words * 4) as u64));
        }
        let ranges = if known {
            let mut ranges = vec![0; self.readback.size() as usize / 4];
            if let Some(low) = lower.and_then(|key| generations.lower.get(key)) {
                for (i, chunk) in ranges[..fields].chunks_exact_mut(self.range_words).enumerate() {
                    chunk[..3].copy_from_slice(&low.words[i * 3..i * 3 + 3]);
                }
                ranges[fields..].copy_from_slice(&low.words[self.fields.len() * 3..]);
            }
            if let Some(up) = upper.and_then(|key| generations.upper.get(key)) {
                for (i, chunk) in ranges[..fields].chunks_exact_mut(self.range_words).enumerate() {
                    chunk[3..6].copy_from_slice(&up[i * 3..i * 3 + 3]);
                }
            }
            ranges
        } else {
            self.emission.encode(r,encoder,table,&self.readback);
            // The same submission owner drains earlier simulation chunks and value
            // uploads before range collection. Dense scenes use streaming samples.
            let (submission,_)=segments.interop(r,encoder,"after dense publication");
            let (tx,rx)=std::sync::mpsc::channel();
            self.readback.map_async(wgpu::MapMode::Read,..,move |result|{let _=tx.send(result);});
            if let Err(error) = r.wait(submission) {
                self.readback.unmap();
                return Err(error);
            }
            rx.recv()??;
            let ranges=bytemuck::cast_slice::<u8,u32>(&self.readback.get_mapped_range(..)).to_vec();
            self.readback.unmap();
            generations.captures += 1;
            if let Some(key) = lower {
                let mut words = ranges[..fields].chunks_exact(self.range_words).flat_map(|chunk| chunk[..3].to_vec()).collect::<Vec<_>>();
                words.extend_from_slice(&ranges[fields..]);
                let motion_fields = motion.is_some() || self.fields.iter().all(|field| field.ordinary > 0);
                generations.lower.insert(key.clone(), LowerRanges { words, motion_fields });
            }
            if let Some(key) = upper {
                generations.upper.insert(key.clone(), ranges[..fields].chunks_exact(self.range_words).flat_map(|chunk| chunk[3..6].to_vec()).collect());
            }
            ranges
        };
        let decode=|ordered:u32|f32::from_bits(if ordered&0x80000000!=0 {ordered^0x80000000}else{!ordered});
        let mut values: BTreeMap<_,_>=sparse_ranges.iter().map(|(name,&range)|(name.as_str(),range)).collect();
        for (field, range) in self.fields.iter().zip(ranges.chunks_exact(self.range_words)) {
            let publish_range = |range: &[u32], destinations: &[u64]| -> Result<(f32, f32)> {
                ensure!(range[2]==0,"dense grid {} published nonfinite values",field.name);
                let (lo,hi)=(decode(range[0]),decode(range[1]));
                ensure!(lo.is_finite() && hi.is_finite() && lo<=hi,"dense grid {} has no finite range",field.name);
                let words=[lo.to_bits(),hi.to_bits()];
                for &destination in destinations {
                    r.queue.write_buffer(table,destination,bytemuck::cast_slice(&words));
                }
                Ok((lo, hi))
            };
            let count = destinations(field);
            if count == 0 { continue; }
            let (mut lo, mut hi) = publish_range(&range[..3], &field.destinations[..count])?;
            if motion.is_some() && !field.next.is_empty() {
                let (next_lo, next_hi) = publish_range(&range[3..], &field.next)?;
                lo = lo.min(next_lo);
                hi = hi.max(next_hi);
            }
            values.insert(field.name.as_str(),generations.widen(&field.name, lo, hi));
        }
        for &params in &self.motion_params {
            r.queue.write_buffer(table, params, bytemuck::cast_slice(&motion.unwrap_or_default()));
        }
        // Path dispatches are skipped once sparse storage overflows; defer
        // emission proposals and majorant certification to the replacement
        // frame so the discarded exposure neither duplicates tile proofs nor
        // caches zero-widened ranges from cleared descriptors.
        if generations.needs_sparse_redo() {
            return Ok(());
        }
        self.emission.publish(r,table,&ranges,&values, lower.and_then(|key| generations.sparse.get(key)), &mut generations.emission_proposals);
        for certificate in &self.certificates {
            let mut words=certificate.words.clone();
            for (name,slot) in &certificate.grids {
                let range=values[name.as_str()];words[slot+4]=Some(range[0]);words[slot+5]=Some(range[1]);
            }
            let mut certified = certificate.certified.lock().unwrap();
            let bound = match certified.as_ref() {
                Some((previous, bound)) if *previous == words => *bound,
                _ => {
                    let bound=crate::medium::bound::certify(&certificate.material,&certificate.shader,&certificate.program,&words,&certificate.ranges,certificate.bounds,certificate.world,certificate.times)?;
                    *certified = Some((words.clone(), bound));
                    bound
                }
            };
            drop(certified);
            vork_slang::progress::medium_majorant(&certificate.material,bound);
            // The first published ranges stand for the run; later frames do not repeat the warning.
            certificate.loose_checked.call_once(|| {
                let cells = self.emission.emitters.iter().find(|e| e.extinction && e.material == certificate.material)
                    .and_then(|e| {
                        let cache = e.cache.lock().unwrap();
                        let (_, Ok(emission::TilePayload::Extinction(bounds))) = cache.as_ref()? else { return None };
                        use vork_slang::registry::{SPATIAL_DATA, SPATIAL_TABLE_WORDS};
                        let mut table = vec![0; SPATIAL_TABLE_WORDS];
                        crate::medium::init_dense(&mut table);
                        table[SPATIAL_DATA..SPATIAL_DATA + bounds.len()].copy_from_slice(bounds);
                        Some(table)
                    });
                crate::medium::bound::warn_if_loose(&certificate.material,&certificate.shader,
                &certificate.program,&words,&certificate.ranges,certificate.bounds,certificate.world,certificate.times,bound,cells.as_deref());
            });
            r.queue.write_buffer(table,u64::from(certificate.destination)*4,bytemuck::bytes_of(&bound));
        }
        Ok(())
    }
}
const REDUCE:&str=r#"
@group(0) @binding(0) var<storage,read> cells:array<u32>;
struct Range {lo:atomic<u32>,hi:atomic<u32>,invalid:atomic<u32>}
@group(0) @binding(1) var<storage,read_write> range:Range;
@group(0) @binding(2) var<uniform> span:vec4<u32>;
@compute @workgroup_size(DENSE_GROUP)
fn reduce(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    for(var i=id.x;i<span.y;i+=groups.x*DENSE_GROUP) {
        let bits=cells[span.x+i];
        if (bits&0x7f800000u)==0x7f800000u {atomicOr(&range.invalid,1u);continue;}
        let ordered=select(bits^0x80000000u,~bits,(bits&0x80000000u)!=0u);
        atomicMin(&range.lo,ordered);atomicMax(&range.hi,ordered);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use vork_scene::v2;

    #[test]
    fn dynamic_sparse_ranges_cover_rounded_samples_across_generations() {
        let mut generations = Generations::default();
        // At the center of eight equal voxels, each subnormal contribution
        // rounds to one unit and their sum exceeds the seven-unit voxel.
        let voxel = f32::from_bits(7);
        for (tick, value) in [(0, -voxel), (1, voxel)] {
            let channel = crate::sparse_volume::Channel {
                live_scalar_dims: None, emission_ranges: Default::default(),
                name: "density".into(), words: Vec::new(), range: (value.min(0.), value.max(0.)),
            };
            generations.insert_sparse(Some(crate::compute::ComputeTimeKey::nominal(tick, 0)),
                vec![("density".into(), channel)]);
        }
        let ranges = generations.sparse_sample_ranges(["density", "inactive"]);
        assert_eq!(ranges["inactive"], [0, 0]);
        let [lo, hi] = ranges["density"].map(f32::from_bits);
        let half = std::hint::black_box(0.5f32);
        let sample: f32 = (0..8).map(|_| voxel * half * half * half).sum();
        assert!(sample > voxel);
        assert!(lo <= -sample && hi >= sample, "range [{lo}, {hi}] misses ±{sample}");
    }

    #[test]
    fn sparse_ranges_certify_empty_and_partially_active_descriptors() {
        let mut generations = Generations::default();
        let ranges = generations.sparse_sample_ranges(["density", "temperature"]);
        assert_eq!(ranges["density"], [0, 0]);
        assert_eq!(ranges["temperature"], [0, 0]);

        let positive = crate::sparse_volume::Channel {
            live_scalar_dims: None, emission_ranges: Default::default(),
            name: "temperature".into(), words: Vec::new(), range: (1.0, 2.0),
        };
        generations.insert_sparse(
            Some(crate::compute::ComputeTimeKey::nominal(1, 0)),
            vec![("temperature".into(), positive)],
        );
        let active_only = generations.sparse_sample_ranges(["density", "temperature"]);
        assert_eq!(active_only["density"], [0, 0]);
        let [lo, hi] = active_only["temperature"].map(f32::from_bits);
        assert!(lo > 0.0 && lo < 1.0 && hi > 2.0, "active-only range should stay tight: [{lo}, {hi}]");

        // An empty read on another sample of the exposure widens the range to include 0.
        generations.sparse_empty.insert("temperature".into());
        let mixed = generations.sparse_sample_ranges(["density", "temperature"]);
        let [lo, hi] = mixed["temperature"].map(f32::from_bits);
        assert!(lo <= 0.0 && hi > 2.0, "mixed empty+active range must include 0: [{lo}, {hi}]");
    }

    #[cfg(vork_private_tests)]
    #[test]
    #[ignore = "requires the Vulkan wait-injection layer and a GPU"]
    fn dense_readback_reports_hung_fence() -> Result<()> {
        let r = crate::test_renderer()?;
        let scene = v2::from_test_value(serde_json::from_str(include_str!(
            "../../../scenes/greenlight/scene/sim-grid-scalar.json"
        ))?)?;
        let installed = r.install(scene, Path::new("."))?;
        let dense = installed.dense.as_ref().context("expected dense publication")?;
        let table = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dense readback loss test"),
            size: 4096,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = r.device.create_command_encoder(&Default::default());
        let mut segments = crate::command_finish::Segments::default();
        let _marker = crate::arm_hung_fence(&r)?;
        let error = dense.publish(&r, &mut encoder, &mut segments, &table, None, &Default::default(), &mut Default::default(), None, None)
            .expect_err("the hung readback must fail");
        assert!(error.is::<crate::failure::GpuLost>(), "{error:#}");
        assert!(r.errors.health().session.is_lost());
        Ok(())
    }
    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn surface_dense_scalar_vector_publication_and_seek()->Result<()> {
        let r=Renderer::new()?;
        for (vector,animated) in [(false,false),(true,false),(false,true),(true,true)] {
            let (ty,grid,sample,store)=if vector {("vec3","VectorGrid","sample_grid(i.field,float3(0))","float3(q,q*.5,q*.25)")}
                else {("f32","FloatGrid","float3(sample_grid(i.field,float3(0)))","q")};
            let mut value=serde_json::json!({"version":2,
                "buffers":{"field":{"type":ty,"dims":[2,2,2]}},
                "programs":{
                    "surface":{"source":format!("import vork;import std.grid;struct Inputs {{{grid} field;float gain=1.;}};Closure surface(ShadingContext c,Inputs i) {{return unlit(({sample})*i.gain);}}")},
                    "write":{"source":format!("struct Inputs {{}};void compute(ComputeContext c,Inputs i) {{float q=c.dt==0?.75:2.;field_store(c.id.x,{store});}}"),"dispatch":8,"schedule":"simulation"}},
                "materials":{"write":{"program":"write","inputs":{"field":{"buffer":"field"}}},"m":{"program":"surface","inputs":{"field":{"grid":"field"}}}},
                "geometry":{"quad":{"attributes":{"POSITION":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]}},"indices":{"type":"u32","data":[0,1,2,0,2,3]}}},
                "nodes":[{"type":"mesh","name":"screen","geometry":"quad","materials":["m"]},{"type":"camera","name":"camera","translation":[0,0,3],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2.2}}}],
                "composition":{"space":"3d","view":{"program":"std/standard"}},"render":{"resolution":[32,32],"duration":2},
                "animation":[{"tracks":[{"path":["materials","m","inputs","gain"],"keys":[[0,1],[1,0.5]]}]}],
                "simulation":{"t0":0,"dt":0.125,"seed":155,"state":["field","other"],"init":["write"],"steps":["write"]}});
            // Initial range [0,1]: .75 detects stale cells, 2 detects stale range.
            value["buffers"]["field"]["data"]=if vector {serde_json::json!([[0,0,0],[1,1,1],[0,0,0],[1,1,1],[0,0,0],[1,1,1],[0,0,0],[1,1,1]])} else {serde_json::json!([0,1,0,1,0,1,0,1])};
            // Different mutable grids with identical initial bytes must not alias.
            value["buffers"]["other"]=value["buffers"]["field"].clone();
            value["materials"]["write"]["inputs"]["other"]=serde_json::json!({"buffer":"other"});
            let write=value["programs"]["write"]["source"].as_str().unwrap().replace(";}",&format!(";q*=.25;other_store(c.id.x,{store});}}"));
            value["programs"]["write"]["source"]=serde_json::json!(write);
            value["materials"]["other"]=value["materials"]["m"].clone();
            value["materials"]["other"]["inputs"]["field"]["grid"]=serde_json::json!("other");
            value["nodes"][0]["translation"]=serde_json::json!([-0.5,0,0]);
            value["nodes"][0]["scale"]=serde_json::json!([0.45,0.9,1]);
            let mut other=value["nodes"][0].clone();
            other["name"]=serde_json::json!("other");other["translation"]=serde_json::json!([0.5,0,0]);other["materials"]=serde_json::json!(["other"]);
            value["nodes"].as_array_mut().unwrap().push(other);
            if !animated {value.as_object_mut().unwrap().remove("animation");}
            let scene:Scene=vork_scene::v2::from_test_value(value.clone())?;
            let installed=r.install(scene,Path::new("."))?;
            assert!(installed.dense.is_some(),"surface-only grids need publication");
            let mut slot=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
            for (time,q) in [(0.,0.75),(0.125,2.),(0.,0.75)] {
                slot.submit(&installed,&r,time)?;
                let actual=slot.collect(&r)?.linear_rgba.unwrap();
                let mut reference=value.clone();
                reference.as_object_mut().unwrap().remove("simulation");
                reference["programs"].as_object_mut().unwrap().remove("write");
                reference["materials"].as_object_mut().unwrap().remove("write");
                reference["buffers"]["field"]["data"]=if vector {serde_json::json!(vec![[q,q*0.5,q*0.25];8])} else {serde_json::json!(vec![q;8])};
                let q=q*0.25;
                reference["buffers"]["other"]["data"]=if vector {serde_json::json!(vec![[q,q*0.5,q*0.25];8])} else {serde_json::json!(vec![q;8])};
                let reference=r.install(vork_scene::v2::from_test_value(reference)?,Path::new("."))?;
                let mut expected=reference.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
                expected.submit(&reference,&r,time)?;
                crate::test_linear::assert_linear_eq(&actual,&expected.collect(&r)?.linear_rgba.unwrap());
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires pinned Slang and a real GPU"]
    fn right_endpoint_ignition_lights_terminal_volume_bounce() -> Result<()> {
        let renderer = Renderer::new()?;
        let mut scene: Scene = v2::from_test_str(include_str!("fixtures/shutter-ignition.json"))?;
        let mut path = v2::PathIntegrator::default();
        path.quality.bounces.total = 0;
        path.quality.bounces.volume = 0;
        scene.render.settings = v2::Settings::with_integrator(v2::Integrator::Path(path));
        scene.render.settings.samples = 64;
        scene.render.settings.disable_denoiser();
        let installed = renderer.install(scene, Path::new("."))?;
        let mut slot = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        // Read only beauty so the last published generation belongs to a shutter
        // sample. Geometric AOVs append a nominal-time pass at the dark endpoint.
        slot.submit_outputs(&installed, &renderer, 0., crate::ReadbackOutputs {
            float: crate::FloatOutputs { color: true, ..Default::default() },
            ..Default::default()
        })?;
        let image = slot.collect(&renderer)?.linear_rgba.unwrap();
        let emitters = &installed.dense.as_ref().unwrap().emission.emitters;
        let emitter = emitters.iter().find(|e| !e.extinction && !e.temporal_slots.is_empty())
            .context("shutter must bind a temporal temperature grid")?;
        let cache = emitter.cache.lock().unwrap();
        let (_, proposal) = cache.as_ref().context("shutter proposal was never published")?;
        let emission::TilePayload::Emission(tiles) = proposal.as_ref().expect("certified shutter emission")
            else { panic!("expected a volume emission CDF") };
        let expected: Vec<_> = (0..4).map(|tile| [tile, ((tile + 1) as f32 / 4.).to_bits()]).collect();
        assert_eq!(tiles, &expected, "each equal-sized slab has the global endpoint envelope");
        // Only the far left slab emits. Camera rays on the right see soot,
        // whose only lit term is the terminal phase vertex's direct estimate.
        let red: f32 = (14..26).flat_map(|y| (23..29).map(move |x| y * 40 + x))
            .map(|index| image[index][0]).sum();
        assert!(red > 0.01, "right-hand soot received {red} total red radiance");
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang and a real GPU"]
    fn volume_light_groups_partition_the_noisy_image() -> Result<()> {
        let renderer = Renderer::new()?;
        for (guided, spectral) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut fixture: serde_json::Value = serde_json::from_str(include_str!("fixtures/shutter-ignition.json"))?;
            fixture["materials"]["fire"]["lightgroup"] = "flame".into();
            if guided {
                fixture["nodes"].as_array_mut().unwrap().push(serde_json::json!({
                    "type":"light", "shape":"point", "translation":[1,1,2], "energy":1, "radius":0
                }));
            }
            if spectral {
                let source = &mut fixture["programs"]["fire"]["source"];
                *source = serde_json::Value::String(source.as_str().unwrap().replace(
                    "i.emission :", "i.emission * (ctx.wavelength > 500. ? 1. : .5) :",
                ));
            }
            let mut scene: Scene = v2::from_test_value(fixture)?;
            scene.render.settings = v2::Settings::with_integrator(v2::Integrator::Path(Default::default()));
            scene.render.settings.samples = 32;
            scene.render.settings.disable_denoiser();
            let outputs = crate::ReadbackOutputs {
                light_groups: true,
                float: crate::FloatOutputs { noisy_image: true, ..Default::default() },
                ..Default::default()
            };
            let options = crate::InstallOptions {
                readback: outputs,
                light_groups: vec!["flame".into(), "ungrouped".into()],
                ..Default::default()
            };
            let installed = renderer.install_with_options(scene, Path::new("."), options)?;
            assert_eq!(installed.spectral, spectral);
            let mut slot = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
            slot.submit_outputs(&installed, &renderer, 0., outputs)?;
            let frame = slot.collect(&renderer)?;
            let beauty = frame.noisy_rgba.unwrap();
            let group = &frame.light_groups["ungrouped"];
            let flame = &frame.light_groups["flame"];
            assert!(flame.iter().any(|p| p[0] > 0.1), "fixture must contain visible emission");
            assert_eq!(group.len(), beauty.len());
            assert_eq!(flame.len(), beauty.len());
            for (pixel, (source, total)) in group.iter().zip(beauty).enumerate() {
                for channel in 0..3 {
                    let error = (flame[pixel][channel] + source[channel] - total[channel]).abs();
                    assert!(error <= 2e-6 * total[channel].abs().max(1.),
                        "guided={guided} spectral={spectral} pixel {pixel} channel {channel}: ungrouped {source:?}, flame {:?}, noisy {total:?}", flame[pixel]);
                }
            }
        }
        Ok(())
    }

    fn dense_medium_fixture() -> serde_json::Value {
        serde_json::json!({"version":2,"composition":{"space":"3d","view":{"program":"std/standard"}},"render":{"resolution":[32,32],"duration":2},
            "buffers":{"d":{"type":"f32","dims":[2,2,2]},"v":{"type":"vec3","dims":[2,2,2]}},
            "geometry":{"box":{"topology":"volume","attributes":{"density":"d","colour":"v"}}},
            "programs":{
                "init":{"source":"struct Inputs {}; void compute(ComputeContext c,Inputs i) {float q=.1+float(c.id.x)*.01;d_store(c.id.x,q);v_store(c.id.x,float3(q,-q*2.,q*3.));}","schedule":"simulation","dispatch":8},
                "step":{"source":"struct Inputs {}; void compute(ComputeContext c,Inputs i) {d_store(c.id.x,d_load(c.id.x)+c.dt);v_store(c.id.x,v_load(c.id.x)+float3(c.dt,-2.*c.dt,3.*c.dt));}","schedule":"simulation","dispatch":8},
                "medium":{"source":"import std.grid;struct Inputs {FloatGrid d;VectorGrid v;}; MediumCoefficients medium(MediumContext c,Inputs i) {MediumCoefficients m;float d=sample_grid(i.d,c.position);m.absorption=float3(d*(1.-d));m.emission=abs(sample_grid(i.v,c.position));return m;}"}},
            "materials":{"init":{"program":"init","inputs":{"d":{"buffer":"d"},"v":{"buffer":"v"}}},"step":{"program":"step","inputs":{"d":{"buffer":"d"},"v":{"buffer":"v"}}},"m":{"program":"medium","inputs":{"d":{"grid":"d"},"v":{"grid":"v"}}}},
            "simulation":{"t0":0,"dt":0.125,"seed":7,"state":["d","v"],"init":["init"],"steps":["step"]},
            "nodes":[{"type":"camera","name":"camera","translation":[0,0,4],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2.5,"clip_end":10}}},{"type":"mesh","name":"volume","geometry":"box","materials":["m"],"scale":[1.2,0.8,0.5]}]})
    }

    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn shutter_grid_endpoints_follow_light_group_tables() -> Result<()> {
        let r = Renderer::new()?;
        let mut value = dense_medium_fixture();
        value["geometry"]["box"]["attributes"]["velocity"] = serde_json::json!("v");
        value["render"]["motion_blur"] = serde_json::json!({"shutter": 0.5});
        let mut scene: Scene = v2::from_test_value(value)?;
        scene.render.settings = v2::Settings::with_integrator(v2::Integrator::Path(Default::default()));
        let mut options = crate::InstallOptions::default();
        options.readback.light_groups = true;
        options.light_groups = vec!["ungrouped".into()];
        let installed = r.install_with_options(scene, Path::new("."), options)?;
        let dense = installed.dense.as_ref().unwrap();
        let first_header = dense.endpoint_headers.iter().map(|(at, _)| *at).min().unwrap();
        assert!(first_header >= installed.material_table.records().size(),
            "shutter grid header overlaps the installed material table");
        Ok(())
    }

    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn volume_endpoint_storage_tracks_shutter() -> Result<()> {
        let r = Renderer::new()?;
        let value = dense_medium_fixture();
        let install = |value| -> Result<_> {
            let mut scene: Scene = v2::from_test_value(value)?;
            scene.render.settings = v2::Settings::with_integrator(v2::Integrator::Path(Default::default()));
            scene.render.settings.samples = 4;
            r.install(scene, Path::new("."))
        };
        // A velocity carrier with a closed shutter needs exactly the same
        // material-table storage as the same scene without the velocity role.
        let mut velocity_carrier = value.clone();
        velocity_carrier["geometry"]["box"]["attributes"]["velocity"] = serde_json::json!("v");
        let closed = install(velocity_carrier.clone())?;
        let ordinary = install(value.clone())?;
        assert_eq!(closed.material_table.records().size(), ordinary.material_table.records().size());
        drop((closed, ordinary));
        velocity_carrier["render"]["motion_blur"] = serde_json::json!({"shutter": 0.5});
        velocity_carrier["materials"]["second"] = velocity_carrier["materials"]["m"].clone();
        let mut second = velocity_carrier["nodes"][1].clone();
        second["name"] = serde_json::json!("second volume");
        second["materials"] = serde_json::json!(["second"]);
        velocity_carrier["nodes"].as_array_mut().unwrap().push(second);
        let open = install(velocity_carrier.clone())?;
        let dense = open.dense.as_ref().unwrap();
        assert!(dense.has_motion());
        for name in ["d", "v"] {
            let field = dense.fields.iter().find(|f| f.name == name).unwrap();
            assert_eq!(field.next.len(), 1, "{name} must have one upper snapshot for both materials");
        }
        let endpoint_bytes = dense.endpoint_bytes;
        drop(open);
        // The fixture uses absorption d * (1 - d), so keep density below one.
        velocity_carrier["animation"] = serde_json::json!([{"tracks":[{
            "path":["render","motion_blur","shutter"],"keys":[[0,0],[0.125,0.5],[0.25,0]]
        }]}]);
        let mut animated = install(velocity_carrier)?;
        let ordinary_bytes = animated.material_table.records().size();
        let mut slot = animated.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        for (time, extra) in [(0., 0), (0.125, endpoint_bytes), (0.25, 0)] {
            animated.render_frame(&r, &mut slot, time).with_context(|| format!("animated shutter at {time} s"))?;
            assert_eq!(slot.materials.as_ref().unwrap().records.size(), ordinary_bytes + extra);
        }
        Ok(())
    }

    /// A full shutter at 24 fps over a 1/96 s tick spans four brackets: frame
    /// 12 opens at tick 46 and closes at tick 50. Sixteen samples visit them in
    /// permuted order. The frame reads back each bracket's dense ranges once and
    /// captures each of the five sparse generations once, where it used to do
    /// both for every sample (16 readbacks, or 32 sparse captures).
    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn shutter_publishes_each_generation_once() -> Result<()> {
        let r = Renderer::new()?;
        let mut dense = dense_medium_fixture();
        dense["geometry"]["box"]["attributes"]["velocity"] = serde_json::json!("v");
        dense["simulation"]["dt"] = serde_json::json!("1/96");
        let smoke = vork_std::sim::evaluate("smoke", &serde_json::json!({
            "scene": {"version": 2, "nodes": [{"type": "camera", "name": "camera", "translation": [0, 0, 3]}]},
            "options": {"name": "gas", "dt": 1.0 / 96.0,
                "domain": {"center": [0, 0, 0], "size": [1, 1, 1], "voxel_size": 0.125}},
        }).to_string())?["scene"].clone();
        for (name, mut value) in [("dense", dense), ("sparse", smoke)] {
            value["render"] = serde_json::json!({"resolution": [32, 32], "duration": 2, "fps": 24, "motion_blur": {"shutter": 1}});
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("scene.json");
            std::fs::write(&path, serde_json::to_vec(&value)?)?;
            let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
            let mut scene = crate::load_with_settings_in(&path, settings, None, &Default::default())?;
            scene.render.settings.samples = 16;
            scene.render.settings.disable_denoiser();
            let mut installed = r.install(scene, dir.path())?;
            let dense = installed.dense.as_ref().context("expected a published volume")?;
            assert!(dense.has_motion(), "{name}: the volume must carry shutter endpoints");
            assert_eq!(dense.sparse_next.is_empty(), name == "dense");
            let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            // Beauty only: geometric outputs would add a nominal-time pass.
            installed.render_frame_readback(&r, &mut slot, 0.5, crate::ReadbackOutputs {
                float: crate::FloatOutputs { color: true, ..Default::default() },
                ..Default::default()
            })?;
            // Dense ranges are read back once per bracket (both endpoints at
            // once); sparse channels are captured once per generation.
            let expected = if name == "dense" { 4 } else { 5 };
            assert_eq!(slot.volume_generations.captures, expected, "{name}: captures for 16 samples over four brackets");
            // The whole exposure fits the region, so each generation is written once.
            assert_eq!(slot.volume_generations.sparse_uploads(), if name == "dense" { 0 } else { 5 });
        }
        Ok(())
    }

    /// The sparse smoke of `shutter_publishes_each_generation_once`, with a
    /// source so the frame shows smoke.
    fn sparse_smoke(edit: impl FnOnce(&mut serde_json::Value)) -> Result<serde_json::Value> {
        let mut smoke = vork_std::sim::evaluate("smoke", &serde_json::json!({
            "scene": {"version": 2, "simulation": {"dt": "1/96"}, "nodes": [{"type": "camera", "name": "camera", "translation": [0, 0, 3]}]},
            "options": {"name": "gas",
                "sources": [
                    {"shape": "sphere", "center": [0, -0.25, 0], "radius": 0.25, "field": "density", "operation": "add", "value": 4},
                    {"shape": "sphere", "center": [0, -0.25, 0], "radius": 0.25, "field": "temperature", "operation": "add", "value": 2880},
                    {"shape": "sphere", "center": [0, -0.25, 0], "radius": 0.25, "field": "fuel", "operation": "add", "value": 1}
                ],
                "domain": {"center": [0, 0, 0], "size": [1, 1, 1], "voxel_size": 0.125}},
        }).to_string())?["scene"].clone();
        smoke["render"] = serde_json::json!({"resolution": [32, 32], "duration": 2, "fps": 24, "motion_blur": {"shutter": 1}});
        edit(&mut smoke);
        Ok(smoke)
    }

    struct SparseRender { installed: crate::InstalledScene, slot: crate::frame::FrameSlot, rgba: Vec<[f32; 4]>, _dir: tempfile::TempDir }

    /// Render frame 12 (0.5 s) with 16 samples, beauty only. A reservation
    /// replaces the sparse region the first render grew to.
    fn render_sparse(r: &Renderer, value: &serde_json::Value, sparse_bytes: Option<u64>) -> Result<SparseRender> {
        render_sparse_with(r, value, sparse_bytes, |_| ())
    }

    /// As `render_sparse`, after `edit` adjusts the installed dense fields.
    fn render_sparse_with(r: &Renderer, value: &serde_json::Value, sparse_bytes: Option<u64>, edit: impl FnOnce(&mut Dense)) -> Result<SparseRender> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        std::fs::write(&path, serde_json::to_vec(value)?)?;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let mut scene = crate::load_with_settings_in(&path, settings, None, &Default::default())?;
        scene.render.settings.samples = 16;
        scene.render.settings.disable_denoiser();
        let mut installed = r.install(scene, dir.path())?;
        if let Some(bytes) = sparse_bytes { installed.reservations.sparse_volume_bytes = bytes; }
        edit(installed.dense.as_mut().context("smoke publishes dense fields")?);
        let mut slot = installed.create_frame_slot(r, crate::ReadbackPrecision::Float)?;
        let output = installed.render_frame_readback(r, &mut slot, 0.5, crate::ReadbackOutputs {
            float: crate::FloatOutputs { color: true, ..Default::default() },
            ..Default::default()
        })?.unpack()?;
        let rgba = output.linear_rgba.context("missing beauty")?;
        Ok(SparseRender { installed, slot, rgba, _dir: dir })
    }

    fn mean(rgba: &[[f32; 4]]) -> f64 { rgba.iter().flatten().map(|&v| f64::from(v)).sum::<f64>() / (4 * rgba.len()) as f64 }

    /// Every sample of a frame before the simulation's start reads its initial
    /// state: the tick clamps to zero and no sample has an upper generation, so
    /// the exposure has one generation and no snapshots. It used to panic
    /// restoring the canonical generation it never copied.
    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn shutter_before_simulation_start_holds_the_initial_grid() -> Result<()> {
        let r = crate::test_renderer()?;
        let blurred = render_sparse(&r, &sparse_smoke(|v| v["simulation"]["t0"] = serde_json::json!(10))?, None)?;
        let still = render_sparse(&r, &sparse_smoke(|v| {
            v["simulation"]["t0"] = serde_json::json!(10);
            v["render"]["motion_blur"]["shutter"] = serde_json::json!(0);
        })?, None)?;
        assert_eq!(blurred.slot.volume_generations.captures, 1, "one generation for 16 samples before t0");
        assert_eq!(blurred.slot.volume_generations.sparse_uploads(), 1);
        let (a, b) = (mean(&blurred.rgba), mean(&still.rgba));
        assert!((a - b).abs() <= 0.02 * b.abs().max(1e-3), "blurred mean {a} against still {b}");
        Ok(())
    }

    /// A shutter that opens before the simulation's start and closes after it
    /// mixes samples without an upper generation with samples bracketed by
    /// ticks 0 to 2. Frame 12 spans 23/48 to 25/48 s; t0 is 1/2 s.
    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn shutter_straddling_simulation_start_reads_three_generations() -> Result<()> {
        let r = crate::test_renderer()?;
        let frame = render_sparse(&r, &sparse_smoke(|v| v["simulation"]["t0"] = serde_json::json!("1/2"))?, None)?;
        assert_eq!(frame.slot.volume_generations.captures, 3);
        assert_eq!(frame.slot.volume_generations.sparse_uploads(), 3);
        Ok(())
    }

    /// A zero-width shutter keeps no exposure: one sample time, one generation.
    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn zero_width_shutter_publishes_one_generation() -> Result<()> {
        let r = crate::test_renderer()?;
        let frame = render_sparse(&r, &sparse_smoke(|v| v["render"]["motion_blur"]["shutter"] = serde_json::json!(0))?, None)?;
        assert_eq!(frame.slot.volume_generations.captures, 1);
        assert_eq!(frame.slot.volume_generations.sparse_uploads(), 1);
        Ok(())
    }

    /// An exposure with a single generation allocates no snapshots, so
    /// selecting and restoring it must copy nothing. With two generations,
    /// selecting the canonical one after another restores the pages.
    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn exposure_with_one_generation_copies_nothing() -> Result<()> {
        let r = crate::test_renderer()?;
        let frame = render_sparse(&r, &sparse_smoke(|_| ())?, None)?;
        let compute = frame.installed.compute.as_ref().context("smoke has a producer")?;
        let (early, late) = (vork_time::Request::Numeric(0.25), vork_time::Request::Numeric(0.5));
        let (k0, k1) = (compute.request_key(&early)?, compute.request_key(&late)?);
        assert!(k0 != k1, "two generations");
        let mut cursor = compute.cursor.lock().unwrap();
        let mut encoder = r.device.create_command_encoder(&Default::default());
        let read = crate::compute::ExposureRead::Frame;
        cursor.exposure = Some(compute.allocate_exposure(&[k1.clone()].into(), &Default::default(), k1.clone()).context("single exposure")?);
        compute.select_exposure_sample(&mut encoder, &mut cursor, &late, read)?;
        assert!(!crate::compute::Compute::exposure_holds_noncanonical(&cursor));
        compute.restore_exposure_canonical(&mut encoder, &mut cursor);
        cursor.exposure = Some(compute.allocate_exposure(&[k0, k1.clone()].into(), &Default::default(), k1).context("pair exposure")?);
        assert_eq!(cursor.test_exposure_bytes(), 0, "sparse capture must not duplicate solver pages");
        compute.select_exposure_sample(&mut encoder, &mut cursor, &early, read)?;
        assert!(crate::compute::Compute::exposure_holds_noncanonical(&cursor));
        compute.select_exposure_sample(&mut encoder, &mut cursor, &late, read)?;
        assert!(!crate::compute::Compute::exposure_holds_noncanonical(&cursor));
        compute.select_exposure_sample(&mut encoder, &mut cursor, &early, read)?;
        compute.restore_exposure_canonical(&mut encoder, &mut cursor);
        assert!(!crate::compute::Compute::exposure_holds_noncanonical(&cursor));
        cursor.exposure = None;
        drop(cursor);
        r.wait(Some(r.queue.submit([encoder.finish()])))?;
        Ok(())
    }

    /// A sparse region that admits every pair of generations but not the whole
    /// exposure streams the pairs: the frame needs no redo, and every sample
    /// reads the same generations as with the whole exposure resident.
    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn sparse_region_streams_pairs_when_the_exposure_exceeds_it() -> Result<()> {
        let r = crate::test_renderer()?;
        let smoke = sparse_smoke(|_| ())?;
        let whole = render_sparse(&r, &smoke, None)?;
        let mut sizes = whole.slot.volume_generations.sparse_generation_bytes();
        assert_eq!(sizes.len(), 5);
        let total = sizes.iter().sum::<u64>();
        assert_eq!(whole.installed.reservations.sparse_volume_bytes, total, "the redo reserves the whole exposure");
        sizes.sort_unstable();
        let pair = sizes[3] + sizes[4];
        assert!(pair < total);
        let smokeless = render_sparse(&r, &sparse_smoke(|v| v["simulation"]["t0"] = serde_json::json!(10))?, None)?;
        assert!(smokeless.rgba != whole.rgba, "the frame must show smoke");
        let streamed = render_sparse(&r, &smoke, Some(pair))?;
        let generations = &streamed.slot.volume_generations;
        assert_eq!(generations.sparse_demand(), 0);
        assert_eq!(streamed.installed.reservations.sparse_volume_bytes, pair, "no redo grew the region");
        assert_eq!(generations.captures, 5, "each generation is still captured once");
        assert!(generations.sparse_uploads() > 5, "pairs replaced one another");
        assert!(streamed.rgba == whole.rgba, "streamed pairs must select the same endpoint data");
        Ok(())
    }

    /// A sample that finds no room in the sparse region still shades before
    /// its frame is redone. Its descriptors are then the material's own: an
    /// empty sparse grid that samples zero, never cells read past the
    /// descriptor into other material data, whose NaN words (a dense header's
    /// sentinel) the cell range cannot clamp. Kept instead of redone, the
    /// frame completes and equals one without gas.
    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn unplaced_sample_reads_an_empty_grid() -> Result<()> {
        let r = crate::test_renderer()?;
        let smokeless = render_sparse(&r, &sparse_smoke(|v| v["simulation"]["t0"] = serde_json::json!(10))?, None)?;
        let smoke = sparse_smoke(|_| ())?;
        let whole = render_sparse(&r, &smoke, None)?;
        assert!(smokeless.rgba != whole.rgba, "the frame must show smoke");
        let unplaced = render_sparse_with(&r, &smoke, None, |dense| dense.sparse_unplaced_frames = true)?;
        assert_eq!(unplaced.installed.reservations.sparse_volume_bytes, 0, "no redo grew the region");
        assert_eq!(unplaced.slot.volume_generations.sparse_uploads(), 0, "no sample was placed");
        assert!(unplaced.rgba == smokeless.rgba, "an unplaced sample must sample an empty grid");
        Ok(())
    }

    /// A sample whose two generations exceed what the binding admits refuses
    /// at that sample, naming the volume, grid, step and shutter, instead of
    /// asking for a redo no table can hold. At exactly a pair it renders.
    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn sample_generations_beyond_the_binding_refuse_by_name() -> Result<()> {
        let r = crate::test_renderer()?;
        let smoke = sparse_smoke(|_| ())?;
        let whole = render_sparse(&r, &smoke, None)?;
        let mut sizes = whole.slot.volume_generations.sparse_generation_bytes();
        sizes.sort_unstable();
        let Err(error) = render_sparse_with(&r, &smoke, None, |dense| dense.sparse_available = Some(sizes[0] + sizes[1] - 4)) else {
            anyhow::bail!("generations beyond the binding rendered");
        };
        let message = format!("{error:#}");
        for part in ["sparse volume generations one sample reads", "\"gas_volume\"", "cells), simulation dt 1/96, shutter 1", "exceeds device limit", "render without motion blur"] {
            assert!(message.contains(part), "missing {part:?} in {message}");
        }
        let fits = render_sparse_with(&r, &smoke, None, |dense| dense.sparse_available = Some(sizes[3] + sizes[4]))?;
        assert!(fits.rgba == whole.rgba);
        Ok(())
    }

    /// Before any simulation runs, install warns when one sample's generations
    /// with gas in every tile exceed the binding, naming grid, step and
    /// shutter. A still reads one generation and fits where a blurred sample does not.
    #[test]
    fn install_warns_when_full_generations_exceed_the_binding() -> Result<()> {
        let value = vork_std::sim::evaluate("smoke", &serde_json::json!({
            "scene": {"version": 2, "simulation": {"dt": "1/120"}, "nodes": [{"type": "camera", "name": "camera", "translation": [0, 0, 3]}]},
            "options": {"name": "gas",
                "sources": [
                    {"shape": "sphere", "center": [0, 0, 0], "radius": 0.2, "field": "density", "operation": "add", "value": 4},
                    {"shape": "sphere", "center": [0, 0, 0], "radius": 0.2, "field": "temperature", "operation": "add", "value": 2880},
                    {"shape": "sphere", "center": [0, 0, 0], "radius": 0.2, "field": "fuel", "operation": "add", "value": 1}
                ],
                "domain": {"center": [-0.01, 0.15, -0.1], "size": [0.98, 1.3, 0.8], "voxel_size": 0.004}},
        }).to_string())?["scene"].clone();
        let mut scene: Scene = vork_scene::v2::from_test_value(value)?;
        scene.render.motion_blur = Some(vork_scene::MotionBlur { shutter: 0.5, ..Default::default() });
        let (name, volume) = scene.geometry.iter().find(|(_, g)| g.tile_grid.is_some()).context("smoke volume")?;
        let read = volume.attributes.values().collect::<std::collections::BTreeSet<_>>();
        let mut full = 0;
        for buffer in volume.attributes.values() {
            full += crate::vdb::tiles::full_bytes([245, 325, 200], scene.buffers[buffer].element_type.width())? + 12;
        }
        let other = 1 << 20;
        let warned = |scene: &Scene, per_sample, limit| -> Result<(String, Option<crate::warnings::RenderWarning>)> {
            let collector = crate::warnings::Collector::quiet();
            let _scope = collector.enter();
            let limits = wgpu::Limits { max_storage_buffer_binding_size: limit, max_buffer_size: u64::MAX, ..Default::default() };
            let subject = sparse_binding(scene, &read, per_sample, other, &limits)?;
            Ok((subject, collector.snapshot().into_iter().find(|warning| warning.code == "sparse_volume_binding")))
        };
        let (subject, fits) = warned(&scene, 2, other + 2 * full)?;
        assert_eq!(subject, format!("{name:?} (245x325x200 cells), simulation dt 1/120, shutter 0.5"));
        assert!(fits.is_none(), "a full pair that fits does not warn");
        let warning = warned(&scene, 2, other + 2 * full - 4)?.1.context("a full pair beyond the binding warns")?;
        assert!(warning.dropped.contains("245x325x200 cells") && warning.dropped.contains("two generations"), "{}", warning.dropped);
        assert!(warned(&scene, 1, other + 2 * full - 4)?.1.is_none(), "a still reads one generation");
        // A recorded take has no size before it is read: named, never warned.
        let mut take = scene.clone();
        let geometry = take.geometry.get_mut(name).context("smoke volume")?;
        geometry.tile_grid = None;
        geometry.take = Some("gas.take".into());
        let (subject, warning) = warned(&take, 2, other)?;
        assert_eq!(subject, format!("{name:?} (recorded take), simulation dt 1/120, shutter 0.5"));
        assert!(warning.is_none());
        // Logical dimensions beyond the directory refuse with the volume's name.
        let mut huge = scene.clone();
        huge.geometry.get_mut(name).and_then(|g| g.tile_grid.as_mut()).context("smoke grid")?.dimensions = [i32::MAX as u32; 3];
        let error = format!("{:#}", warned(&huge, 2, other).unwrap_err());
        assert_eq!(error, format!("volume {name:?}: sparse directory exceeds u32"));
        Ok(())
    }

    /// One sample's pair bounds the region: at a capacity of two generations a
    /// shutter over five streams every pair; below it, the redo asks for the
    /// whole exposure only when the binding admits it, and never less than a pair.
    #[test]
    fn sparse_region_admits_one_pair_at_the_binding_limit() {
        let keys = (0..5).map(|tick| crate::compute::ComputeTimeKey::nominal(tick, 0)).collect::<Vec<_>>();
        let order = [2, 0, 3, 1, 3, 3, 0, 2, 1, 0, 2, 3, 1, 1, 0, 2];
        let pairs = |region: &mut SparseRegion, capacity, available| order.iter().map(|&j| {
            let reads = [(&keys[j], 100), (&keys[j + 1], 100)];
            let placed = region.admit(&reads, capacity, available);
            if placed.is_some() {
                assert!(region.end <= capacity);
                assert!(reads.iter().all(|(key, _)| region.resident.contains_key(*key)));
            }
            placed.is_some()
        }).collect::<Vec<_>>();
        let mut region = SparseRegion::default();
        assert!(pairs(&mut region, 200, 1000).into_iter().all(|fit| fit));
        assert_eq!(region.redo_bytes(|| 500), 0);
        assert!(region.uploads > 5);
        let mut region = SparseRegion::default();
        assert!(pairs(&mut region, 500, 1000).into_iter().all(|fit| fit));
        assert_eq!(region.uploads, 5, "the whole exposure stays resident");
        for (available, demand) in [(1000, 500), (500, 500), (300, 200), (150, 200)] {
            let mut region = SparseRegion::default();
            assert!(pairs(&mut region, 199, available).into_iter().all(|fit| !fit));
            assert_eq!(region.redo_bytes(|| 500), demand, "binding admits {available}");
        }
        let mut region = SparseRegion::default();
        for (j, bytes) in [(0, 130), (1, 140), (2, 100)] {
            assert!(region.admit(&[(&keys[j], 100), (&keys[j + 1], bytes)], 199, 300).is_none());
        }
        assert_eq!(region.redo_bytes(|| 500), 240, "redo preserves the largest required pair");
    }

    #[test]
    fn sparse_region_sizes_redo_after_progressive_capture() {
        for (binding_bytes, redo_bytes) in [(350, 100), (400, 400)] {
            let mut generations = Generations::default();
            for tick in 0..4 {
                let key = crate::compute::ComputeTimeKey::nominal(tick, 0);
                let channel = crate::sparse_volume::Channel {
                live_scalar_dims: None, emission_ranges: Default::default(),
                    name: "density".into(),
                    words: vec![0; 22],
                    range: (0.0, 0.0),
                };
                generations.insert_sparse(Some(key.clone()), vec![("density".into(), channel)]);
                let bytes = generations.sparse_bytes(&key);
                assert_eq!(bytes, 100);
                assert!(generations.region.admit(&[(&key, bytes)], 0, binding_bytes).is_none());
            }
            assert_eq!(generations.sparse_demand(), redo_bytes, "binding admits {binding_bytes}");
        }
    }

    #[test]
    fn sparse_region_preserves_resident_when_pair_exceeds_capacity() {
        let keys = (0..3).map(|tick| crate::compute::ComputeTimeKey::nominal(tick, 0)).collect::<Vec<_>>();
        let mut region = SparseRegion::default();
        assert!(region.admit(&[(&keys[0], 100)], 150, 500).is_some());
        assert_eq!(region.resident.get(&keys[0]).map(|p| p.offset), Some(0));
        assert!(region.admit(&[(&keys[1], 100), (&keys[2], 100)], 150, 500).is_none());
        assert_eq!(region.largest_failed_pair, 200);
        assert_eq!(region.resident.get(&keys[0]).map(|p| p.offset), Some(0), "rejected pair must not evict resident generation");
    }

    #[test]
    fn dense_known_requires_motion_fields_for_bracketed_samples() {
        let k0 = crate::compute::ComputeTimeKey::nominal(0, 0);
        let ku = crate::compute::ComputeTimeKey::nominal(1, 3);
        let mut generations = Generations::default();
        generations.lower.insert(k0.clone(), LowerRanges { words: vec![1, 2, 0, 0, 0, 0], motion_fields: false });
        generations.upper.insert(ku.clone(), vec![1, 2, 0, 3, 4, 0]);
        assert!(generations.dense_known(Some(&k0), None, false));
        assert!(!generations.dense_known(Some(&k0), Some(&ku), true), "unreduced motion-only fields must not satisfy a bracketed sample");
        generations.lower.insert(k0.clone(), LowerRanges { words: vec![1, 2, 0, 3, 4, 0], motion_fields: true });
        assert!(generations.dense_known(Some(&k0), Some(&ku), true));
        assert!(generations.dense_known(Some(&k0), None, false));
    }

    /// Direct GPU descriptor check for `select_sparse`:
    /// 1. A placed bracket writes `SPARSE_GRID_POINTER_TAG` into targets, current and next.
    /// 2. A single-endpoint sample (`upper == None`) that evicts and overwrites the
    ///    previous upper offset clears `sparse_current` and `sparse_next` to `[0, 0]`.
    /// 3. A subsequent failed `SparseRegion::admit` clears all three descriptor sets
    ///    to `[0, 0]` so the GPU reads empty grids instead of stale/overwritten bytes.
    /// 4. When `has_endpoints == false`, only `sparse_targets` is written.
    #[test]
    #[ignore = "requires pinned Slang and a real GPU"]
    fn select_sparse_clears_stale_descriptors_on_eviction_and_failed_admit() -> Result<()> {
        let r = crate::test_renderer()?;
        let smoke = sparse_smoke(|_| ())?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        std::fs::write(&path, serde_json::to_vec(&smoke)?)?;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let scene = crate::load_with_settings_in(&path, settings, None, &Default::default())?;
        let mut installed = r.install(scene, dir.path())?;
        let dense = installed.dense.as_mut().context("expected sparse dense publication")?;
        assert!(!dense.sparse_targets.is_empty() && !dense.sparse_current.is_empty() && !dense.sparse_next.is_empty());

        let base_bytes = installed.material_table.records().size();
        let start = base_bytes + dense.endpoint_bytes;
        let mut generations = Generations::default();
        let make_channel = |name: &str, len: usize, tag: u32| crate::sparse_volume::Channel {
                live_scalar_dims: None, emission_ranges: Default::default(),
            name: name.into(),
            words: vec![tag; len],
            range: (0.0, 1.0),
        };
        let keys: Vec<_> = (0..4).map(|tick| crate::compute::ComputeTimeKey::nominal(tick, 0)).collect();
        let all_buffers: Vec<_> = dense.sparse_targets.keys().chain(dense.sparse_current.keys()).chain(dense.sparse_next.keys()).cloned()
            .collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        // K0 and K1 fit together; K2 alone overwrites K1's former offset; K2 + K3 exceeds capacity.
        for (i, words) in [(0, 4usize), (1, 4), (2, 12), (3, 12)] {
            let channels = all_buffers.iter().map(|b| (b.clone(), make_channel(b, words, (i as u32 + 1) * 0x1111))).collect();
            generations.insert_sparse(Some(keys[i].clone()), channels);
        }
        let pair_small = generations.sparse_bytes(&keys[0]) + generations.sparse_bytes(&keys[1]);
        let single_large = generations.sparse_bytes(&keys[2]);
        let pair_large = single_large + generations.sparse_bytes(&keys[3]);
        let capacity = pair_small.max(single_large);
        assert!(capacity < pair_large, "capacity={capacity} must reject [K2, K3] ({pair_large})");

        let table = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse descriptor test table"),
            size: start + capacity,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse descriptor test readback"),
            size: table.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let read_words = || -> Result<Vec<u32>> {
            let mut encoder = r.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&table, 0, &readback, 0, table.size());
            let sub = r.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            readback.map_async(wgpu::MapMode::Read, .., move |res| { let _ = tx.send(res); });
            r.wait(Some(sub))?;
            rx.recv()??;
            let words = bytemuck::cast_slice::<u8, u32>(&readback.get_mapped_range(..)).to_vec();
            readback.unmap();
            Ok(words)
        };
        let check_all = |words: &[u32], map: &BTreeMap<String, Vec<u32>>, expect_pointer: bool, label: &str| {
            for (name, dsts) in map {
                for &dst in dsts {
                    let pair = [words[dst as usize], words[dst as usize + 1]];
                    if expect_pointer {
                        assert_eq!(pair[0], abi::SPARSE_GRID_POINTER_TAG, "{label}: {name}@{dst} expected pointer tag");
                    } else {
                        assert_eq!(pair, [0, 0], "{label}: {name}@{dst} expected empty [0, 0], got {pair:?}");
                    }
                }
            }
        };

        // A channel cached for a different reader must not consume this pair's capacity.
        generations.insert_sparse(Some(keys[1].clone()), vec![("other".into(),
            make_channel("other", capacity as usize / 4, 0x5555))]);
        // 1. Placed pair [K0, K1]: all three descriptor sets hold valid pointers.
        generations.select_sparse(&r, &table, start, dense, Some(&keys[0]), Some(&keys[1]), true)?;
        let words = read_words()?;
        check_all(&words, &dense.sparse_targets, true, "placed [K0, K1] targets");
        check_all(&words, &dense.sparse_current, true, "placed [K0, K1] current");
        check_all(&words, &dense.sparse_next, true, "placed [K0, K1] next");

        for (targets, tag) in [(&dense.sparse_targets, 0x1111), (&dense.sparse_current, 0x1111), (&dense.sparse_next, 0x2222)] {
            for &dst in targets.values().flatten() {
                let payload = dst.wrapping_add(words[dst as usize + abi::SPARSE_GRID_POINTER_OFFSET]) as usize;
                assert_eq!(&words[payload..payload + 5], &[4, tag, tag, tag, tag]);
            }
        }

        // 2. Single-endpoint [K2] evicts [K0, K1] and overwrites offset 0..single_large:
        //    targets point at K2, while current and next must be cleared to [0, 0].
        generations.select_sparse(&r, &table, start, dense, Some(&keys[2]), None, true)?;
        let words = read_words()?;
        check_all(&words, &dense.sparse_targets, true, "single [K2] targets");
        check_all(&words, &dense.sparse_current, false, "single [K2] current");
        check_all(&words, &dense.sparse_next, false, "single [K2] next");

        // 3. Re-place [K0, K1], then fail admission on [K2, K3]: every descriptor clears to [0, 0].
        generations.select_sparse(&r, &table, start, dense, Some(&keys[0]), Some(&keys[1]), true)?;
        generations.select_sparse(&r, &table, start, dense, Some(&keys[2]), Some(&keys[3]), true)?;
        let words = read_words()?;
        check_all(&words, &dense.sparse_targets, false, "unplaced [K2, K3] targets");
        check_all(&words, &dense.sparse_current, false, "unplaced [K2, K3] current");
        check_all(&words, &dense.sparse_next, false, "unplaced [K2, K3] next");

        // 4. Table without endpoint storage (`has_endpoints = false`): only sparse_targets is touched.
        let closed_table = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse closed shutter table"),
            size: base_bytes + capacity,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        generations.select_sparse(&r, &closed_table, base_bytes, dense, Some(&keys[0]), None, false)?;
        generations.select_sparse(&r, &closed_table, base_bytes, dense, Some(&keys[2]), None, false)?;
        // Force subsets of the same size at one tick, using one descriptor.
        let dst = *dense.sparse_targets.values().flatten().next().unwrap();
        let mut swap = Generations::default();
        swap.insert_sparse(Some(keys[0].clone()), vec![
            ("a".into(), make_channel("a", 4, 11)),
            ("b".into(), make_channel("b", 4, 22)),
            ("unused".into(), make_channel("unused", capacity as usize / 4, 33)),
        ]);
        for (name, tag) in [("a", 11), ("b", 22), ("a", 11)] {
            dense.sparse_targets = [(name.to_owned(), vec![dst])].into();
            swap.select_sparse(&r, &table, start, dense, Some(&keys[0]), None, true)?;
            let words = read_words()?;
            let payload = dst.wrapping_add(words[dst as usize + abi::SPARSE_GRID_POINTER_OFFSET]) as usize;
            assert_eq!(&words[payload..payload + 5], &[4, tag, tag, tag, tag]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang and a GPU"]
    fn initially_empty_dense_grid_publishes_thick_extinction() -> Result<()> {
        let renderer = Renderer::new()?;
        let mut value = dense_medium_fixture();
        // Start empty. The existing step adds dt (1/8) to each density cell.
        value["programs"]["init"]["source"] = serde_json::json!(
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) { d_store(c.id.x, 0.); v_store(c.id.x, float3(0.)); }"
        );
        value["programs"]["medium"]["source"] = serde_json::json!(
            "import std.grid; struct Inputs { FloatGrid d; VectorGrid v; };
             MediumCoefficients medium(MediumContext c, Inputs i) {
                 MediumCoefficients m = {}; m.absorption = 4096. * sample_grid(i.d, c.position); return m;
             }"
        );
        value["render"]["resolution"] = serde_json::json!([8, 8]);
        let mut scene: Scene = v2::from_test_value(value)?;
        scene.render.settings = v2::Settings::with_integrator(v2::Integrator::Path(Default::default()));
        scene.render.settings.samples = 1;
        scene.render.settings.disable_denoiser();
        let installed = renderer.install_media_for_test(scene, Path::new("."))?;
        let certificate = installed.dense.as_ref().context("missing dense publication")?
            .emission.emitters.iter().find(|c| c.extinction).context("missing extinction tile certificate")?;
        let mut slot = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        for time in [0., 0.125, 0.] {
            slot.submit(&installed, &renderer, time)?;
            slot.collect(&renderer)?;
            let cache = certificate.cache.lock().unwrap();
            let Some((_, Ok(emission::TilePayload::Extinction(bounds)))) = cache.as_ref() else {
                bail!("missing published extinction bounds at {time}");
            };
            let peak = bounds.iter().map(|&bits| f32::from_bits(bits)).fold(0., f32::max);
            eprintln!("smoke time {time}, peak tile extinction {peak}");
            if time == 0. {
                assert!(peak < 1., "empty smoke published {peak}");
            } else {
                assert!(peak > 256. && peak < 4096., "thick smoke published {peak}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore="requires pinned Slang and a real GPU"]
    fn dense_scalar_vector_publication_and_seek_replay()->Result<()> {
        let r=Renderer::new()?;
        let value=dense_medium_fixture();
        // Exercise the sampled transport owner directly. Profile routing is a
        // CLI concern; the renderer's raster install cannot integrate media.
        // The medium itself consumes the published cells: each publication
        // re-certifies its majorant, the picture follows the cells, and a seek
        // back replays the earlier frame.
        let mut medium:Scene=vork_scene::v2::from_test_value(value.clone())?;
        medium.render.settings=v2::Settings::with_integrator(v2::Integrator::Path(Default::default()));
        medium.render.settings.samples=4;medium.render.settings.disable_denoiser();
        let installed=r.install(medium,Path::new("."))?;
        assert!(installed.dense.is_some(),"a grid medium needs publication");
        let mut slot=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
        // The scalar stays in [0.1,0.67] over these times, where d(1-d) is a
        // valid absorption; by time 1 it has passed one and turned negative.
        slot.submit(&installed,&r,0.)?;let first=slot.collect(&r)?.linear_rgba.unwrap();
        let emitters:Vec<_>=installed.dense.as_ref().unwrap().emission.emitters.iter().filter(|c| !c.extinction).collect();
        assert_eq!(emitters.len(),1);
        let published=|| {
            let cache=emitters[0].cache.lock().unwrap();
            let (signature, proposal)=cache.as_ref().unwrap();
            let emission::TilePayload::Emission(entries) = proposal.as_ref().expect("certified emission distribution")
                else { panic!("expected a volume emission CDF") };
            (signature.clone(), entries.clone())
        };
        let initial=published();
        assert!(!initial.1.is_empty(),"nonzero simulated RGB must publish a proposal");
        assert!(first.iter().flatten().all(|v|v.is_finite()) && first.iter().any(|v|v[0]>0.),"the medium must emit");
        slot.submit(&installed,&r,0.5)?;let later=slot.collect(&r)?.linear_rgba.unwrap();
        assert_ne!(first,later,"published cells must change the medium's picture");
        assert_ne!(initial.0,published().0,"changed simulated ranges must reach the proposal");
        slot.submit(&installed,&r,0.)?;crate::test_linear::assert_linear_eq(&first,&slot.collect(&r)?.linear_rgba.unwrap());
        assert_eq!(initial,published(),"seeking must restore the proposal");
        // The same compute-written scalar and vector grids publish to a surface
        // consumer, the supported owner of dense snapshots.
        let mut surface=value;
        surface["programs"].as_object_mut().unwrap().remove("medium");
        surface["programs"]["surface"]=serde_json::json!({"source":"import vork;import std.grid;struct Inputs {FloatGrid d;VectorGrid v;};Closure surface(ShadingContext c,Inputs i) {return unlit(float3(sample_grid(i.d,float3(0)))+abs(sample_grid(i.v,float3(0))));}"});
        surface["materials"]["m"]["program"]=serde_json::json!("surface");
        surface["geometry"]=serde_json::json!({"quad":{"attributes":{"POSITION":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]}},"indices":{"type":"u32","data":[0,1,2,0,2,3]}}});
        surface["nodes"][1]=serde_json::json!({"type":"mesh","name":"screen","geometry":"quad","materials":["m"]});
        let mut scene:Scene=vork_scene::v2::from_test_value(surface)?;
        scene.render.settings.samples=4;
        let installed=r.install(scene.clone(),Path::new("."))?;
        assert!(installed.dense.is_some(),"surface-only grids need publication");
        let mut slot=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
        slot.submit(&installed ,&r,0.5)?;let first=slot.collect(&r)?.linear_rgba.unwrap();
        slot.submit(&installed,&r,1.)?;let later=slot.collect(&r)?.linear_rgba.unwrap();
        assert_ne!(first,later,"published cells must change the picture");
        slot.submit(&installed ,&r,0.5)?;crate::test_linear::assert_linear_eq(&first,&slot.collect(&r)?.linear_rgba.unwrap());
        let fresh=r.install(scene,Path::new("."))?;let mut other=fresh.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
        other.submit(&fresh ,&r,0.5)?;crate::test_linear::assert_linear_eq(&first,&other.collect(&r)?.linear_rgba.unwrap());
        Ok(())
    }

    /// A non-motion sample skips `ordinary == 0` fields (such as a velocity
    /// grid bound only on the volume carrier). Caching that generation's lower
    /// readback must not let a later bracketed sample treat those unreduced
    /// fields as known.
    #[test]
    #[ignore = "requires pinned Slang and a real GPU"]
    fn dense_motion_only_velocity_survives_mixed_non_motion_shutter() -> Result<()> {
        let r = crate::test_renderer()?;
        let value = serde_json::json!({
            "version": 2,
            "composition": { "space": "3d", "view": { "program": "std/standard" } },
            "render": {
                "resolution": [16, 16],
                "duration": 2,
                "fps": 24,
                "motion_blur": { "shutter": 1.0, "position": "center" }
            },
            "buffers": {
                "scratch": { "type": "f32", "dims": [2, 2, 2] },
                "d": { "type": "f32", "dims": [2, 2, 2] },
                "v": { "type": "vec3", "dims": [2, 2, 2] },
                "tri_col": { "type": "vec3", "data": [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]] }
            },
            "geometry": {
                "box": { "topology": "volume", "attributes": { "density": "d", "velocity": "v" } },
                "tri": {
                    "attributes": {
                        "POSITION": { "type": "vec3", "data": [[-5, -5, -5], [-4.9, -5, -5], [-5, -4.9, -5]] },
                        "COLOR_0": "tri_col"
                    },
                    "indices": { "type": "u32", "data": [0, 1, 2] }
                }
            },
            "programs": {
                "init": { "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) { scratch_store(c.id.x, 1.0); d_store(c.id.x, 0.3); v_store(c.id.x, float3(0.5, 0.0, 0.0)); }", "schedule": "simulation", "dispatch": 8 },
                "step": { "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) { scratch_store(c.id.x, scratch_load(c.id.x) + 1.0); d_store(c.id.x, d_load(c.id.x) + 0.05); v_store(c.id.x, v_load(c.id.x) + float3(0.1, 0.0, 0.0)); }", "schedule": "simulation", "dispatch": 8 },
                "frame_tick": { "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) { tri_col_store(c.id.x, tri_col_load(c.id.x)); }", "schedule": "frame", "dispatch": 3 },
                "medium": { "source": "import std.grid; struct Inputs { FloatGrid d; }; MediumCoefficients medium(MediumContext c, Inputs i) { MediumCoefficients m; float d = sample_grid(i.d, c.position); m.absorption = float3(d); m.emission = float3(d * 0.5, d * 0.25, 0.0); return m; }" }
            },
            "materials": {
                "init": { "program": "init", "inputs": { "scratch": { "buffer": "scratch" }, "d": { "buffer": "d" }, "v": { "buffer": "v" } } },
                "step": { "program": "step", "inputs": { "scratch": { "buffer": "scratch" }, "d": { "buffer": "d" }, "v": { "buffer": "v" } } },
                "frame_tick": { "program": "frame_tick", "inputs": { "tri_col": { "buffer": "tri_col" } } },
                "m": { "program": "medium", "inputs": { "d": { "grid": "d" } } },
                "mat": { "inputs": { "base_color": { "attribute": "COLOR_0" } } }
            },
            "simulation": { "t0": "3/96", "dt": "1/8", "seed": 7, "state": ["d", "v", "scratch"], "init": ["init"], "steps": ["step"] },
            "nodes": [
                { "type": "camera", "name": "camera", "translation": [0, 0, 4], "material": { "program": "std/camera", "inputs": { "projection": "ortho", "ortho_scale": 2.5, "clip_end": 10 } } },
                { "type": "mesh", "name": "volume", "geometry": "box", "materials": ["m"], "scale": [1.2, 0.8, 0.5] },
                { "type": "mesh", "name": "marker", "geometry": "tri", "materials": ["mat"] }
            ]
        });
        let mut scene: Scene = v2::from_test_value(value)?;
        scene.render.settings = v2::Settings::with_integrator(v2::Integrator::Path(Default::default()));
        scene.render.settings.samples = 48;
        scene.render.settings.disable_denoiser();
        let mut installed = r.install(scene, Path::new("."))?;
        let dense = installed.dense.as_ref().context("expected dense publication")?;
        assert!(dense.has_motion(), "expected dense volume motion blur");
        let velocity = dense.fields.iter().find(|f| f.name == "v").context("expected velocity field")?;
        assert_eq!(velocity.ordinary, 0, "velocity must be motion-only (ordinary == 0)");
        let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        let out = installed.render_frame_readback(&r, &mut slot, 1. / 24., crate::ReadbackOutputs {
            float: crate::FloatOutputs { color: true, ..Default::default() },
            ..Default::default()
        })?.unpack()?;
        let rgba = out.linear_rgba.context("missing beauty")?;
        assert!(rgba.iter().flatten().all(|v| v.is_finite()), "rendered pixels must be finite");

        // Exercise the actual page copies. The material grid and motion-only
        // velocity move with selection. Solver scratch stays at the latest tick.
        let compute = installed.compute.as_ref().context("volume producer")?;
        let sim = installed.scene.simulation.as_ref().unwrap();
        let tick = |n| vork_time::Request::Tick(n, sim.t0.clone(), sim.dt.clone());
        let keys = [compute.request_key(&tick(0))?, compute.request_key(&tick(1))?];
        let exposure = compute.allocate_exposure(&keys.clone().into(), &Default::default(), keys[1].clone())
            .context("pair exposure")?;
        for (n, key) in keys.iter().enumerate() {
            compute.advance_to_tick(&r, sim, n as u32)?;
            let mut encoder = r.device.create_command_encoder(&Default::default());
            compute.save_exposure_sample(&mut encoder, &exposure, key);
            r.queue.submit([encoder.finish()]);
        }
        let mut cursor = compute.cursor.lock().unwrap();
        cursor.exposure = Some(exposure);
        let check = |cursor: &crate::compute::Cursor, expected: [f32; 3]| -> Result<()> {
            for (name, value) in ["d", "v", "scratch"].into_iter().zip(expected) {
                let (page, offset, _) = compute.committed_column(cursor, name)?[0];
                let actual = f32::from_bits(crate::compute::read_words(&r, page, offset, 1)?[0]);
                assert!((actual - value).abs() < 1e-6, "{name}: {actual} expected {value}");
            }
            Ok(())
        };
        let mut encoder = r.device.create_command_encoder(&Default::default());
        compute.select_exposure_sample(&mut encoder, &mut cursor, &tick(0), crate::compute::ExposureRead::Frame)?;
        r.queue.submit([encoder.finish()]);
        check(&cursor, [0.3, 0.5, 2.0])?;
        let mut encoder = r.device.create_command_encoder(&Default::default());
        compute.restore_exposure_canonical(&mut encoder, &mut cursor);
        cursor.exposure = None;
        r.queue.submit([encoder.finish()]);
        check(&cursor, [0.35, 0.6, 2.0])?;
        Ok(())
    }

    /// After an earlier frame writes `SPARSE_GRID_POINTER_TAG` descriptors into
    /// a reused `FrameSlot`, a subsequent unplaced frame (kept via
    /// `sparse_unplaced_frames` instead of redone) must sample an empty grid
    /// rather than stale prior-frame smoke; and with redo enabled, straddling
    /// `t0` with partial capacity redoes cleanly to the full-exposure reference.
    #[test]
    #[ignore = "requires pinned Slang and a real GPU"]
    fn unplaced_sample_after_placement_and_eviction_clears_stale_descriptors() -> Result<()> {
        let r = crate::test_renderer()?;
        let straddle = sparse_smoke(|v| v["simulation"]["t0"] = serde_json::json!("1/2"))?;
        let straddle_whole = render_sparse(&r, &straddle, None)?;
        let straddle_sizes = straddle_whole.slot.volume_generations.sparse_generation_bytes();
        assert_eq!(straddle_sizes.len(), 3, "expected 3 generations straddling t0");
        let cap = straddle_sizes[0].max(straddle_sizes[1]);
        assert!(cap < straddle_sizes[1] + straddle_sizes[2], "sizes={straddle_sizes:?} cap={cap}");
        let redone = render_sparse(&r, &straddle, Some(cap))?;
        assert!(redone.rgba == straddle_whole.rgba, "redone frame must match full-exposure reference");

        // Reusing a FrameSlot after a single-endpoint `nominal_controls` sample
        // placed real smoke (`SPARSE_GRID_POINTER_TAG` in `sparse_targets`): a
        // subsequent pass on the same slot where every bracketed pair fails
        // `SparseRegion::admit` (kept unplaced instead of redone) must clear
        // the stale pointers and match an empty grid (`smokeless`).
        let smokeless = render_sparse(&r, &sparse_smoke(|v| v["simulation"]["t0"] = serde_json::json!(10))?, None)?;
        let smoke = sparse_smoke(|_| ())?;
        let whole = render_sparse(&r, &smoke, None)?;
        assert!(smokeless.rgba != whole.rgba, "the frame must show smoke");
        let sizes = whole.slot.volume_generations.sparse_generation_bytes();
        let single = sizes.iter().copied().max().unwrap();
        assert!(sizes.iter().all(|&a| sizes.iter().all(|&b| a + b > single)));
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        std::fs::write(&path, serde_json::to_vec(&smoke)?)?;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let mut scene = crate::load_with_settings_in(&path, settings, None, &Default::default())?;
        scene.render.settings.samples = 16;
        scene.render.settings.disable_denoiser();
        let mut installed = r.install(scene, dir.path())?;
        installed.reservations.sparse_volume_bytes = single;
        installed.dense.as_mut().unwrap().sparse_unplaced_frames = true;
        let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        // Pass 1 includes `nominal_controls` (upper == None, 1 generation <= single),
        // which places real smoke and writes `SPARSE_GRID_POINTER_TAG` into `slot`.
        let _ = installed.render_frame_readback(&r, &mut slot, 0.5, crate::ReadbackOutputs {
            float: crate::FloatOutputs { color: true, depth: true, ..Default::default() },
            ..Default::default()
        })?.unpack()?;
        assert_eq!(slot.volume_generations.sparse_uploads(), 1, "nominal_controls must place one generation");
        // Pass 2 (beauty only) on the exact same `slot`: every bracketed sample
        // fails admission (`pair > single`), so every descriptor must clear to empty.
        let out_later = installed.render_frame_readback(&r, &mut slot, 0.5, crate::ReadbackOutputs {
            float: crate::FloatOutputs { color: true, ..Default::default() },
            ..Default::default()
        })?.unpack()?;
        let later_rgba = out_later.linear_rgba.context("missing beauty")?;
        assert_eq!(slot.volume_generations.sparse_uploads(), 0, "every bracketed pair must fail admit");
        assert!(later_rgba == smokeless.rgba, "unplaced pass on reused slot must read empty grid, not stale smoke");
        Ok(())
    }

    /// Inactive take-backed emissive volumes (`active: false` or outside an
    /// `active: [t0, t1]` window) clear their sparse descriptors to empty grids
    /// and must certify `[0, 0]` without panicking, match `visible: false`, and
    /// transition cleanly across activation boundaries and session seeks.
    #[test]
    #[ignore = "requires pinned Slang and a real GPU"]
    fn inactive_take_backed_emissive_volume_renders_cleanly() -> Result<()> {
        use vork_take::{Array, Scalar, Topology, Writer};
        use vork_time::Time;

        let r = crate::test_renderer()?;
        let dir = tempfile::tempdir()?;
        let take_path = dir.path().join("fire.vtake");
        let dims = [8, 8, 8];
        let topology = Topology::SparseVolume {
            dimensions: dims,
            ambient_kelvin: Some(295.),
            grid_to_world: [0.25, 0., 0., 0., 0., 0.25, 0., 0., 0., 0., 0.25, 0., -1., -1., -1., 1.],
        };
        let mut writer = Writer::new(dir.path(), "test-gen".into())?;
        for tick in [Time::ZERO, Time::new(1, 2)?] {
            let mut columns = Vec::new();
            for (name, value) in [("density", 2.5_f32), ("temperature", 1800.0_f32)] {
                let payload = vec![value.to_bits(); 512];
                let words = crate::vdb::tiles::encode(
                    name, dims, 1, &[0], &payload, [-1.; 3], dims.map(|n| 2. / f64::from(n)),
                )?;
                let array = Array {
                    semantic: name.into(),
                    scalar: Scalar::U32,
                    components: 1,
                    count: words.len() as u64,
                };
                columns.push((array, words));
            }
            let arrays = columns.iter().map(|(a, w)| (a.clone(), bytemuck::cast_slice(w))).collect::<Vec<_>>();
            writer.append("gas_volume", tick, topology.clone(), &arrays)?;
        }
        writer.publish(&take_path)?;

        let make_scene = |node_overrides: serde_json::Value, shutter: f64| -> Result<Scene> {
            let mut vol = serde_json::json!({
                "type": "mesh",
                "name": "gas_volume",
                "geometry": "gas_volume",
                "materials": ["fire"]
            });
            for (k, v) in node_overrides.as_object().unwrap() {
                vol[k] = v.clone();
            }
            let mut value = serde_json::json!({
                "version": 2,
                "composition": { "space": "3d", "view": { "program": "std/standard" } },
                "render": { "camera": "cam", "resolution": [16, 16], "fps": 24, "duration": 1.0 },
                "buffers": {
                    "density": { "type": "f32", "dims": [8, 8, 8] },
                    "temperature": { "type": "f32", "dims": [8, 8, 8] }
                },
                "geometry": {
                    "gas_volume": {
                        "topology": "volume",
                        "attributes": { "density": "density", "temperature": "temperature" },
                        "take": "fire.vtake",
                        "generation": "test-gen",
                        "output": "gas_volume"
                    }
                },
                "programs": {
                    "fire_medium": {
                        "source": "import std.grid;\nstruct Inputs { FloatGrid density; FloatGrid temperature; };\nMediumCoefficients medium(MediumContext c, Inputs i) {\n    float d = max(sample_grid(i.density, c.position), 0.);\n    float t = max(sample_grid(i.temperature, c.position), 0.);\n    MediumCoefficients m = {};\n    m.absorption = float3(1.5 * d);\n    m.emission = t > 500. ? float3(45., 18., 4.) : float3(0.);\n    return m;\n}"
                    }
                },
                "materials": {
                    "fire": {
                        "program": "fire_medium",
                        "inputs": {
                            "density": { "grid": "density" },
                            "temperature": { "grid": "temperature" }
                        }
                    }
                },
                "nodes": [
                    { "type": "camera", "name": "cam", "translation": [0, 0, 4.0], "target": [0, 0, 0] },
                    vol
                ]
            });
            if shutter > 0.0 {
                value["render"]["motion_blur"] = serde_json::json!({ "shutter": shutter, "position": "center" });
            }
            if value["nodes"][1]["geometry"] == "box" {
                // The medium still binds both take grids, but only a separate
                // dense box is drawn. A frame program drives shutter selection.
                value["buffers"]["cells"] = serde_json::json!({"type":"f32","dims":[2,2,2]});
                value["geometry"]["box"] = serde_json::json!({"topology":"volume","attributes":{"density":"cells"}});
                value["programs"]["tick"] = serde_json::json!({
                    "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { cells_store(c.id.x, 0.0); }",
                    "schedule":"frame","dispatch":8
                });
                value["materials"]["tick"] = serde_json::json!({"program":"tick","inputs":{"cells":{"buffer":"cells"}}});
            }
            let mut scene: Scene = v2::from_test_value(value)?;
            scene.render.settings = v2::Settings::with_integrator(v2::Integrator::Path(Default::default()));
            scene.render.settings.samples = 4;
            scene.render.settings.disable_denoiser();
            Ok(scene)
        };

        let render_at = |scene: Scene, time: f32| -> Result<Vec<[f32; 4]>> {
            let mut installed = r.install(scene, dir.path())?;
            let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let out = installed.render_frame_readback(&r, &mut slot, time, crate::ReadbackOutputs {
                float: crate::FloatOutputs { color: true, ..Default::default() },
                ..Default::default()
            })?.unpack()?;
            out.linear_rgba.context("missing beauty")
        };

        let hidden = render_at(make_scene(serde_json::json!({ "active": true, "visible": false }), 0.0)?, 0.25)?;
        let active = render_at(make_scene(serde_json::json!({ "active": true, "visible": true }), 0.0)?, 0.5)?;
        assert_ne!(active, hidden, "active emissive volume must illuminate the frame");
        assert!(active.iter().any(|p| p[0] > 0.1), "expected emission in active frame");

        let drawless = render_at(make_scene(serde_json::json!({"geometry":"box"}), 1.0)?, 0.5)?;
        crate::test_linear::assert_linear_eq(&drawless, &hidden);

        // Static active: false must render without panicking and match visible: false.
        let inactive = render_at(make_scene(serde_json::json!({ "active": false }), 0.0)?, 0.25)?;
        crate::test_linear::assert_linear_eq(&inactive, &hidden);

        // Active window [0.5, 1.0] in one kept-alive session: inactive -> active -> inactive.
        let mut window_installed = r.install(make_scene(serde_json::json!({ "active": [0.5, 1.0] }), 0.0)?, dir.path())?;
        let mut slot = window_installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        let read_beauty = |installed: &mut InstalledScene, slot: &mut FrameSlot, time: f32| -> Result<Vec<[f32; 4]>> {
            let out = installed.render_frame_readback(&r, slot, time, crate::ReadbackOutputs {
                float: crate::FloatOutputs { color: true, ..Default::default() },
                ..Default::default()
            })?.unpack()?;
            out.linear_rgba.context("missing beauty")
        };
        let before = read_beauty(&mut window_installed, &mut slot, 0.25)?;
        crate::test_linear::assert_linear_eq(&before, &hidden);
        let during = read_beauty(&mut window_installed, &mut slot, 0.5)?;
        crate::test_linear::assert_linear_eq(&during, &active);
        let after_seek = read_beauty(&mut window_installed, &mut slot, 0.25)?;
        crate::test_linear::assert_linear_eq(&after_seek, &hidden);

        // Motion blur straddling the activation window boundary (t=0.5, shutter=1.0).
        let straddle = render_at(make_scene(serde_json::json!({ "active": [0.5, 1.0] }), 1.0)?, 0.5)?;
        assert!(straddle.iter().flatten().all(|v| v.is_finite()), "straddle pixels must be finite");
        Ok(())
    }

    #[test]
    fn redo_sparse_carryover_preserves_channels_and_resets_region() {
        let key = crate::compute::ComputeTimeKey::nominal(12, 0);
        let channel = crate::sparse_volume::Channel {
            name: "density".into(),
            words: vec![1; 22],
            range: (0.0, 2.0),
            live_scalar_dims: None,
            emission_ranges: Default::default(),
        };
        let mut generations = Generations::default();
        generations.insert_sparse(Some(key.clone()), vec![("density".into(), channel)]);
        generations.recorded.insert(key.clone());
        generations.sparse_empty.insert("density".into());
        let bytes = generations.sparse_bytes(&key);
        assert!(generations.region.admit(&[(&key, bytes)], 0, 1024).is_none());
        assert!(generations.needs_sparse_redo());
        assert_eq!(generations.sparse_demand(), bytes);
        assert_eq!(generations.captures, 1);

        let carried = generations.take_redo_sparse();
        assert!(!carried.needs_sparse_redo(), "replacement starts with a fresh region");
        assert_eq!(carried.sparse_demand(), 0);
        assert!(carried.sparse_empty.is_empty(), "empty-descriptor tracking must reset for the retry");
        assert_eq!(carried.captures, 1, "carried sparse capture count stays exact");
        let live = std::collections::BTreeSet::from(["density".to_string(), "velocity".to_string()]);
        let names = ["density".to_string(), "velocity".to_string(), "recorded".to_string()];
        assert_eq!(carried.missing_sparse(&live, Some(&key), &names),
            std::collections::BTreeSet::from(["velocity".to_string()]),
            "reuse decoded density and leave absent playback empty");
        assert!(carried.recorded.contains(&key), "recorded-take keys stay deduplicated");
        assert_eq!(carried.sparse_bytes(&key), bytes);
    }

    /// A growing multi-frame sparse smoke film holds successors when an
    /// exposure overflows sparse storage (replaying zero simulation ticks),
    /// stops non-shutter overflowing exposures after the second sample, and
    /// carries decoded sparse channels across the redo without recapturing.
    #[test]
    #[ignore = "requires pinned Slang and a real GPU"]
    fn growing_sparse_film_redoes_without_simulation_replay() -> Result<()> {
        let mut value = vork_std::sim::evaluate("smoke", &serde_json::json!({
            "scene": {"version": 2, "simulation": {"dt": "1/48"},
                "nodes": [{"type": "camera", "name": "camera", "translation": [0, 0.5, 2.5]}]},
            "options": {"name": "gas",
                "sources": [
                    {"shape": "sphere", "center": [0, -0.3, 0], "radius": 0.15, "field": "density", "operation": "add", "value": 4},
                    {"shape": "sphere", "center": [0, -0.3, 0], "radius": 0.15, "field": "temperature", "operation": "add", "value": 2880},
                    {"shape": "sphere", "center": [0, -0.3, 0], "radius": 0.15, "field": "fuel", "operation": "add", "value": 1}
                ],
                "domain": {"center": [0, 0, 0], "size": [0.75, 1.0, 0.75], "voxel_size": 0.03125}},
        }).to_string())?["scene"].clone();
        // 12 frames at 12 fps with dt = 1/48: 4 ticks per frame, 44 ticks total
        // (frames 0..=11). Fewer than one checkpoint interval so any rewind
        // would visibly inflate `test_simulation_ticks`.
        value["render"] = serde_json::json!({
            "resolution": [32, 32], "duration": 1, "fps": 12,
            "settings": {"integrator": "path", "samples": 4, "denoiser": null}
        });
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        let profile = v2::write_authored(&path, &value)?;
        let shot = crate::shot::Shot {
            test_techniques: value["render"]["settings"].as_object().unwrap().clone(),
            profile, scene: path.clone(), out: vec![dir.path().join("frames").into()],
            outputs: vec![crate::shot::Output::Color], ..Default::default()
        }.render()?;
        let report = &shot.report;
        assert!(report["frame_redos"].as_u64().unwrap() >= 1, "fresh install starts at 0 sparse bytes");
        assert!(report["frame_redo_reservations"].is_string(), "redos must name grown reservations");
        assert_eq!(report["test_simulation_ticks"].as_u64(), Some(44),
            "holding successors on sparse redo must replay zero simulation ticks (report: {report})");

        // Non-shutter overflowing exposure stops at sample 2 and carries its
        // decoded sparse generation into the retry without recapturing.
        let r = crate::test_renderer()?;
        let mut scene_value = value.clone();
        scene_value["render"].as_object_mut().unwrap().remove("settings");
        let single_path = dir.path().join("single.json");
        std::fs::write(&single_path, serde_json::to_vec(&scene_value)?)?;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let mut scene = crate::load_with_settings_in(&single_path, settings, None, &Default::default())?;
        scene.render.settings.samples = 4;
        scene.render.settings.disable_denoiser();
        let mut installed = r.install(scene, dir.path())?;
        let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        let beauty = crate::ReadbackOutputs {
            float: crate::FloatOutputs { color: true, ..Default::default() },
            ..Default::default()
        };
        slot.submit_outputs(&installed, &r, 0.5, beauty)?;
        assert!(slot.redo_known(), "zero sparse reservation must overflow on sample 0");
        assert_eq!(slot.view.sample_count, 2, "non-shutter sparse redo stops after sample 2");
        assert_eq!(slot.volume_generations.captures, 1);
        let error = slot.collect(&r).err().context("overflowing exposure must redo")?;
        let redo = error.downcast_ref::<crate::FrameRedo>().context("expected FrameRedo")?;
        let expected_bytes = redo.0.sparse_volume_bytes;
        assert!(expected_bytes > 0);
        installed.redo_frame(&r, std::slice::from_mut(&mut slot), redo.0, 6)?;
        assert_eq!(installed.reservations.sparse_volume_bytes, expected_bytes);
        slot.submit_outputs(&installed, &r, 0.5, beauty)?;
        let _ = slot.collect_readback(&r)?;
        assert_eq!(slot.volume_generations.captures, 1, "redo must reuse carried sparse channels without recapturing");
        assert_eq!(slot.volume_generations.sparse_uploads(), 1);

        // Shutter generation bound check: 4 ticks/frame at shutter 0.5 -> 2 ticks + endpoints.
        scene_value["render"]["motion_blur"] = serde_json::json!({"shutter": 0.5});
        std::fs::write(&single_path, serde_json::to_vec(&scene_value)?)?;
        let settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let mut scene = crate::load_with_settings_in(&single_path, settings, None, &Default::default())?;
        scene.render.settings.samples = 16;
        let installed = r.install(scene, dir.path())?;
        assert_eq!(installed.exposure_generations(true)?, 4);
        assert_eq!(installed.exposure_generations(false)?, 3);
        Ok(())
    }
}
