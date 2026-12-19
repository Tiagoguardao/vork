//! GPU-time feedback for independent raster workgroups.
use std::io::Write as _;
use std::{collections::{HashMap, VecDeque}, sync::{Arc, Mutex, atomic::{AtomicBool, AtomicU64, Ordering}, mpsc}, time::Instant};

use crate::{Renderer, timing};

pub(crate) const MIN_GROUPS: u32 = 16;
// One fifth of the 2 s watchdog window used to size the work, leaving room
// for content changes, timestamp error and work outside the covered dispatches.
pub(crate) const TARGET_MS: f64 = 400.;
/// Target GPU time for a single paced submission batch so two overlapping
/// submissions stay within `TARGET_MS`.
pub(crate) const DISPATCH_TARGET_MS: f64 = TARGET_MS * 0.5;
/// Target per-chunk GPU duration inside the live pacer so individual Metal
/// compute dispatches stay well below macOS's interactivity preemption limit
/// on both hardware-RT and software-RT Apple Silicon GPUs.
pub(crate) const PACED_CHUNK_TARGET_MS: f64 = 100.;
/// Smallest camera evaluation or composition workload that justifies cold
/// live-pacer calibration on Metal; tiny views stay unsplit on the first frame.
pub(crate) const COLD_CAMERA_UNSPLIT_GROUPS: u32 = 1024;
/// Target workgroups per stripe when cold-calibrating camera composition.
pub(crate) const COLD_COMPOSE_STRIPE_GROUPS: u32 = 4096;
/// Conservative cold per-group rate used only inside the live pacer for
/// unmeasured camera material bins (~1024 groups on the first 100 ms probe),
/// protecting against arbitrarily expensive custom surface programs before
/// real per-device timings arrive.
const COLD_EVAL_PACER_MS: f64 = 0.095;
pub(crate) const GI_COLD_MS: f64 = 0.030;
pub(crate) const REFLECTION_COLD_MS: f64 = 0.20;
const CALIBRATION_MIN_MS: f64 = 10.;
const HEAVY_CHUNK_MS: f64 = 40.;
const FAST_IN_FLIGHT_LIMIT: usize = 3;
const HEAVY_IN_FLIGHT_LIMIT: usize = 2;

/// Conservative cold per-group reflection cost scaled by per-pixel sample count
/// so unmeasured multi-sample passes start small enough for software-RT GPUs
/// until live timings calibrate the real hardware rate.
pub(crate) fn reflection_cold_ms(samples: u32) -> f64 {
    REFLECTION_COLD_MS * f64::from(samples.max(1))
}

/// The L4 captures put one-sample camera work at about 0.01 ms per
/// full-image workgroup and eight-sample composition at 0.20 ms per group.
/// Account for the extra coverage, closure and transport work per sample.
pub(crate) fn camera_cold_ms(samples: u32) -> f64 {
    0.010 + 0.028 * f64::from(samples.saturating_sub(1))
}

/// Water took two seconds for thirteen interface-tracing groups. Start
/// with one or two groups until this material supplies a device timestamp.
pub(crate) fn camera_evaluation_cold_ms(samples: u32, ray_refraction: bool) -> f64 {
    if ray_refraction { camera_cold_ms(samples).max(160.) } else { camera_cold_ms(samples) }
}

/// Conservative cold per-group rate for live-paced camera material evaluation.
/// Unlike the unsplit fast-path estimate, this starts an unmeasured material at
/// a bounded probe (~1024 groups for 1 sample, smaller for multi-sample or ray
/// refraction) so an expensive custom surface or slow GPU cannot exceed the
/// watchdog before the first live timing arrives.
pub(crate) fn camera_evaluation_pacer_cold_ms(samples: u32, ray_refraction: bool) -> f64 {
    camera_evaluation_cold_ms(samples, ray_refraction).max(COLD_EVAL_PACER_MS)
}
pub(crate) const QUERY_PAIRS: u32 = 256;

#[derive(Default)]
struct BudgetState {
    rate_bits: AtomicU64,
    observed_empty: AtomicBool,
}

#[derive(Clone, Default)]
pub(crate) struct Budget(Arc<BudgetState>);

impl Budget {
    fn id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    pub(crate) fn measured(&self) -> bool {
        self.0.rate_bits.load(Ordering::Relaxed) != 0
    }

    pub(crate) fn observed_empty(&self) -> bool {
        self.0.observed_empty.load(Ordering::Relaxed)
    }

    pub(crate) fn unit_ms(&self, cold_ms: f64) -> f64 {
        let measured = f64::from_bits(self.0.rate_bits.load(Ordering::Relaxed));
        if measured > 0. { measured } else { cold_ms }
    }

    pub(crate) fn groups(&self, cold_ms: f64) -> u32 {
        ((TARGET_MS / self.unit_ms(cold_ms)) as u32).max(1)
    }

    pub(crate) fn groups_for_rate(rate: f64) -> u32 {
        ((TARGET_MS / rate) as u32).max(1)
    }

    pub(crate) fn stripes(&self, workgroups: u32, limit: u32, cold_ms: f64) -> u32 {
        workgroups.div_ceil(self.groups(cold_ms).min(65535)).max(1).next_power_of_two().min(limit)
    }

    pub(crate) fn stripes_for_rate(workgroups: u32, limit: u32, rate: f64, target_ms: f64) -> u32 {
        let groups = ((target_ms / rate) as u32).clamp(1, 65535);
        workgroups.div_ceil(groups).max(1).next_power_of_two().min(limit)
    }

    fn update(&self, ms_per_group: f64) {
        if ms_per_group > 0. {
            self.0.rate_bits.store(ms_per_group.to_bits(), Ordering::Relaxed);
            self.0.observed_empty.store(false, Ordering::Relaxed);
        } else if ms_per_group < 0. {
            self.0.rate_bits.store(0, Ordering::Relaxed);
            self.0.observed_empty.store(false, Ordering::Relaxed);
        }
    }

    fn mark_empty(&self) {
        if !self.measured() {
            self.0.observed_empty.store(true, Ordering::Relaxed);
        }
    }
}

type Costs = Vec<(Budget, f64)>;

struct FrameSpan {
    queries: wgpu::QuerySet,
    sample: usize,
    name: &'static str,
    replace_begin: bool,
}

type SpanReadback = (FrameSpan, mpsc::Receiver<(u64, u64)>);
type MeasuredSpans = HashMap<(usize, &'static str), Option<(Option<u64>, u64)>>;

/// Readbacks can finish before collection discovers that an exposure must be
/// retried. Keep their costs private to the attempt until collection accepts it.
#[derive(Default)]
pub(crate) struct Feedback {
    pending: Mutex<Vec<mpsc::Receiver<Costs>>>,
    observed: HashMap<usize, (Budget, f64)>,
    empty: HashMap<usize, Budget>,
    spans: Mutex<Vec<SpanReadback>>,
}

impl Feedback {
    fn record(&mut self) -> mpsc::Sender<Costs> {
        let (send, receive) = mpsc::channel();
        self.pending.get_mut().unwrap().push(receive);
        send
    }

    fn record_span(&mut self, span: FrameSpan) -> mpsc::Sender<(u64, u64)> {
        let (send, receive) = mpsc::channel();
        self.spans.get_mut().unwrap().push((span, receive));
        send
    }

    /// The frame fence covers these readbacks. A registered span with any
    /// missing dispatch timing stays missing, even if another part measured it.
    pub(crate) fn measured_spans(&mut self, queries: &wgpu::QuerySet) -> MeasuredSpans {
        let mut measured = HashMap::new();
        for (span, receive) in self.spans.get_mut().unwrap().drain(..) {
            if span.queries != *queries { continue; }
            let interval = measured.entry((span.sample, span.name)).or_insert(Some((None, 0)));
            let Ok((begin, end)) = receive.try_recv() else {
                *interval = None;
                continue;
            };
            if let Some((earliest, latest)) = interval {
                if span.replace_begin {
                    *earliest = Some(earliest.map_or(begin, |value: u64| value.min(begin)));
                }
                *latest = (*latest).max(end);
            }
        }
        measured
    }

    pub(crate) fn observe(&mut self, budget: &Budget, rate: f64) {
        let entry = self.observed.entry(budget.id())
            .or_insert_with(|| (budget.clone(), 0.));
        entry.1 = entry.1.max(rate);
    }

    pub(crate) fn observe_empty(&mut self, budget: &Budget) {
        self.empty.entry(budget.id()).or_insert_with(|| budget.clone());
    }

    pub(crate) fn effective_rate(&self, budget: &Budget) -> Option<f64> {
        let live = self.observed.get(&budget.id()).map(|(_, r)| *r).filter(|r| *r > 0.);
        match (budget.measured().then(|| budget.unit_ms(0.)), live) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    pub(crate) fn is_observed_empty(&self, budget: &Budget) -> bool {
        self.effective_rate(budget).is_none()
            && (budget.observed_empty() || self.empty.contains_key(&budget.id()))
    }

    pub(crate) fn accept(self) {
        let mut worst = self.observed;
        for (budget, cost) in self.pending.into_inner().unwrap().into_iter().filter_map(|read| read.recv().ok()).flatten() {
            let entry = worst.entry(budget.id()).or_insert((budget, 0.0f64));
            if cost < 0. && entry.1 == 0. { entry.1 = cost; } else { entry.1 = entry.1.max(cost); }
        }
        for (_, (budget, cost)) in &worst {
            budget.update(*cost);
        }
        for (id, budget) in self.empty {
            if !worst.contains_key(&id) {
                budget.mark_empty();
            }
        }
    }
}

// Leave native counter buffers available for frame, simulation and pass queries.
const METAL_DISPATCH_PAGES: usize = 8;

#[derive(Default)]
pub(crate) struct QueryPool {
    allocated: usize,
    idle: Vec<wgpu::QuerySet>,
}

struct QueryPage {
    set: wgpu::QuerySet,
    pool: Option<Arc<Mutex<QueryPool>>>,
}

#[cfg(test)]
thread_local! { pub(crate) static REFUSE_NEXT_QUERY_PAGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

impl QueryPage {
    fn take(r: &Renderer, label: &str) -> Option<Self> {
        #[cfg(test)]
        if REFUSE_NEXT_QUERY_PAGE.replace(false) { return None; }
        let descriptor = wgpu::QuerySetDescriptor {
            label: Some(label), ty: wgpu::QueryType::Timestamp, count: 2 * QUERY_PAIRS,
        };
        if r.adapter_info.backend != wgpu::Backend::Metal {
            return Some(Self { set: r.device.create_query_set(&descriptor), pool: None });
        }
        let pool = &r.raster_query_pool;
        let mut state = pool.lock().unwrap();
        if let Some(set) = state.idle.pop() {
            return Some(Self { set, pool: Some(pool.clone()) });
        }
        if state.allocated == METAL_DISPATCH_PAGES { return None; }
        state.allocated += 1;
        drop(state);
        let scope = r.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let set = r.device.create_query_set(&descriptor);
        let page = Self { set, pool: Some(pool.clone()) };
        pollster::block_on(scope.pop()).is_none().then_some(page)
    }

    fn recycle(mut self) {
        if let Some(pool) = self.pool.take() {
            pool.lock().unwrap().idle.push(self.set.clone());
        }
    }
}

// A recording or map callback can be discarded. Retire its reservation and
// let wgpu release that set when its commands retire. Only recycle on success.
impl Drop for QueryPage {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            pool.lock().unwrap().allocated -= 1;
        }
    }
}

struct Queries {
    page: QueryPage,
    groups: Vec<(Budget, DispatchGroups)>,
}

#[derive(Clone, Copy)]
pub(crate) enum DispatchGroups {
    Known(u32),
    Pilot { groups: u32, last: bool },
    CameraBin { word: usize, first: u32, length: u32 },
    CombinedPass,
    SpanOnly,
}

impl DispatchGroups {
    fn resolve(self, counts: &[u32]) -> u32 {
        match self {
            Self::Known(groups) | Self::Pilot { groups, .. } => groups,
            Self::CameraBin { word, first, length } => {
                crate::passes::decoupled::camera_bin_groups(counts, word).saturating_sub(first).min(length)
            }
            Self::CombinedPass | Self::SpanOnly => 0,
        }
    }

    fn cost(groups: u32, ms: f64) -> Option<f64> {
        (groups != 0).then(|| ms.max(0.05) / f64::from(groups))
    }
}

/// Cold pilots partition a single material bin. If all its work fits, use
/// its total cost just as for an unsplit bin. Otherwise keep the worst stripe.
#[derive(Default)]
struct PilotCost {
    groups: u32,
    ms: f64,
    peak_rate: f64,
    incomplete: bool,
}

impl PilotCost {
    fn add(&mut self, groups: u32, ms: Option<f64>, last: bool) -> Option<f64> {
        if let Some(ms) = ms {
            self.groups += groups;
            self.ms += ms;
            self.peak_rate = self.peak_rate.max(ms / f64::from(groups));
        } else {
            self.incomplete = true;
        }
        if !last { return None; }
        let pilot = std::mem::take(self);
        if pilot.incomplete { return None; }
        if pilot.ms > TARGET_MS { Some(pilot.peak_rate) }
        else { DispatchGroups::cost(pilot.groups, pilot.ms) }
    }
}

pub(crate) struct Measurements {
    started: std::time::Instant,
    label: &'static str,
    sets: Vec<Queries>,
    full: bool,
    counts: Option<wgpu::Buffer>,
    count_bytes: u64,
    frame_span: Option<FrameSpan>,
    combined_budgets: Vec<Budget>,
}

fn bounded_interval_ms(begin: u64, end: u64, period: f32, host_ms: f64) -> Option<f64> {
    timing::elapsed_ms(begin, end, period).filter(|ms| *ms <= host_ms + f64::from(period) / 1e6)
}

fn bounded_span(ticks: &[u64], period: f32, host_ms: f64) -> Option<(u64, u64)> {
    let mut begin = u64::MAX;
    let mut end = 0;
    for pair in ticks.chunks_exact(2) {
        bounded_interval_ms(pair[0], pair[1], period, host_ms)?;
        begin = begin.min(pair[0]);
        end = end.max(pair[1]);
    }
    bounded_interval_ms(begin, end, period, host_ms).map(|_| (begin, end))
}

impl Measurements {
    pub(crate) fn new(label: &'static str) -> Self {
        Self { started: std::time::Instant::now(), label, sets: Vec::new(), full: false, counts: None, count_bytes: 0, frame_span: None, combined_budgets: Vec::new() }
    }

    /// Metal can run an independent timestamp marker before a preceding
    /// dispatch finishes. Reuse counters attached to the measured work.
    pub(crate) fn report_span(&mut self, r: &Renderer, view: &crate::view::ViewState, name: &'static str, replace_begin: bool) {
        if view.reports_frame_timing && r.adapter_info.backend == wgpu::Backend::Metal {
            self.frame_span = Some(FrameSpan { queries: view.queries.clone(), sample: view.sample_index, name, replace_begin });
        }
    }

    /// Save the classified bin headers before another band can replace them.
    /// The host reads them with the timestamps after submission.
    pub(crate) fn snapshot_counts(
        &mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer, bytes: u64, bands: u32,
    ) -> usize {
        let counts = self.counts.get_or_insert_with(|| crate::gpu_memory::buffer(device, &wgpu::BufferDescriptor {
            label: Some(self.label), size: bytes * u64::from(bands),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        let offset = self.count_bytes;
        encoder.copy_buffer_to_buffer(source, 0, counts, offset, bytes);
        self.count_bytes += bytes;
        (offset / 4) as usize
    }

    pub(crate) fn writes(&mut self, r: &Renderer, budget: &Budget, groups: u32) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.writes_with_groups(r, budget, DispatchGroups::Known(groups))
    }

    /// Time a combined pass at its pass boundaries without inline dispatch
    /// timestamps. If the combined pass exceeds half the watchdog target, the
    /// listed budgets are cleared so the next frame recalibrates per material.
    pub(crate) fn writes_combined(
        &mut self, r: &Renderer, budgets: impl IntoIterator<Item = Budget>,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.combined_budgets.extend(budgets);
        self.writes_with_groups(r, &Budget::default(), DispatchGroups::CombinedPass)
    }

    /// Collect Metal pass-boundary timestamps for frame span reporting only,
    /// leaving budget rate feedback to `LivePacer`.
    pub(crate) fn writes_span_only(
        &mut self, r: &Renderer,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.frame_span.is_some().then(|| self.writes_with_groups(r, &Budget::default(), DispatchGroups::SpanOnly)).flatten()
    }

    pub(crate) fn writes_with_groups(
        &mut self, r: &Renderer, budget: &Budget, groups: DispatchGroups,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        if self.full { return None; }
        if self.sets.last().is_none_or(|q| q.groups.len() == QUERY_PAIRS as usize) {
            let Some(page) = QueryPage::take(r, self.label) else {
                // Keep a contiguous prefix so a partially sampled pilot can
                // never be combined with the end of a later material's pilot.
                self.full = true;
                return None;
            };
            self.sets.push(Queries {
                page,
                groups: Vec::new(),
            });
        }
        let queries = self.sets.last_mut().unwrap();
        let index = 2 * queries.groups.len() as u32;
        queries.groups.push((budget.clone(), groups));
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &queries.page.set,
            beginning_of_pass_write_index: Some(index),
            end_of_pass_write_index: Some(index + 1),
        })
    }

    pub(crate) fn finish(
        self, r: &Renderer, encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments,
    ) {
        // An empty stage needs no correction. A failed first allocation is
        // different: work ran without a dispatch timestamp.
        if self.sets.is_empty() && (!self.full || self.frame_span.is_none()) { return; }
        let feedback = segments.raster_feedback.get_or_insert_with(Feedback::default);
        let span = self.frame_span.map(|span| feedback.record_span(span));
        let span = span.filter(|_| !self.full);
        if self.sets.is_empty() { return; }
        let send = feedback.record();
        let size = self.sets.iter().map(|q| q.groups.len() as u64 * 16).sum();
        let buffer = |size, usage| crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some(self.label), size, usage, mapped_at_creation: false,
        });
        let stride = u64::from(QUERY_PAIRS) * 16;
        let resolve = buffer(stride * self.sets.len() as u64, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer(size + self.count_bytes, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let mut offset = 0;
        let mut groups = Vec::new();
        let mut pages = Vec::new();
        for (i, queries) in self.sets.into_iter().enumerate() {
            let count = queries.groups.len() as u32;
            let from = i as u64 * stride;
            encoder.resolve_query_set(&queries.page.set, 0..2*count, &resolve, from);
            encoder.copy_buffer_to_buffer(&resolve, from, &read, offset, u64::from(count)*16);
            offset += u64::from(count)*16;
            groups.extend(queries.groups);
            if queries.page.pool.is_some() { pages.push(queries.page); }
        }
        if let Some(counts) = self.counts {
            encoder.copy_buffer_to_buffer(&counts, 0, &read, size, self.count_bytes);
        }
        let result = read.clone();
        let period = r.queue.get_timestamp_period();
        let trace = std::env::var_os("VORK_TRACE_RASTER_DISPATCHES").is_some();
        let combined_budgets = self.combined_budgets;
        encoder.map_buffer_on_submit(&read, wgpu::MapMode::Read, .., move |status| {
            if status.is_err() { return; }
            for page in pages { page.recycle(); }
            let bytes = result.get_mapped_range(..);
            let (timestamps, counts) = bytes.split_at(size as usize);
            // A mapped range is only as aligned as its allocation; copy rather than cast.
            let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(timestamps);
            let counts: Vec<u32> = bytemuck::pod_collect_to_vec(counts);
            let counts: &[u32] = &counts;
            // Recording starts before these queries execute and mapping completes after.
            // Reject corrupt positive deltas before they can resize subsequent frames.
            let host_ms = self.started.elapsed().as_secs_f64() * 1000.;
            let elapsed = |pair: &[u64]| bounded_interval_ms(pair[0], pair[1], period, host_ms);
            if let Some(send) = span && let Some(range) = bounded_span(&ticks, period, host_ms) {
                let _ = send.send(range);
            }
            let mut costs = Vec::new();
            let mut pilot = PilotCost::default();
            for (pair, (budget, dispatch)) in ticks.chunks_exact(2).zip(groups) {
                let ms = elapsed(pair);
                if matches!(dispatch, DispatchGroups::SpanOnly) {
                    continue;
                }
                if matches!(dispatch, DispatchGroups::CombinedPass) {
                    if trace && let Some(ms) = ms {
                        let _ = writeln!(std::io::stderr(), "raster dispatch: {} combined gpu_ms={ms:.6}", self.label);
                    }
                    if ms.is_some_and(|ms| ms > TARGET_MS * 0.5) {
                        for b in &combined_budgets {
                            costs.push((b.clone(), -1.0));
                        }
                    }
                    continue;
                }
                let groups = dispatch.resolve(counts);
                if trace && let Some(ms) = ms {
                    let _ = writeln!(std::io::stderr(), "raster dispatch: {} groups={groups} gpu_ms={ms:.6}", self.label);
                }
                let rate = match dispatch {
                    DispatchGroups::Pilot { last, .. } => pilot.add(groups, ms, last),
                    _ => ms.and_then(|ms| DispatchGroups::cost(groups, ms)),
                };
                if let Some(rate) = rate { costs.push((budget, rate)); }
            }
            drop(bytes);
            result.unmap();
            let _ = send.send(costs);
        });
    }
}

/// Read an already recorded range before choosing the next part of a cold
/// material bin. Its ordinary timestamp also feeds the accepted frame history.
pub(crate) struct Probe {
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
}

impl Probe {
    pub fn new(r: &Renderer) -> Self {
        let buffer = |size, usage| crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some("submission timing pilot"), size, usage, mapped_at_creation: false,
        });
        Self {
            resolve: buffer(256, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(16, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
        }
    }

    pub fn elapsed(&self, r: &Renderer, encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments, writes: &wgpu::ComputePassTimestampWrites<'_>,
    ) -> anyhow::Result<Option<f64>> {
        let first = writes.beginning_of_pass_write_index.unwrap();
        encoder.resolve_query_set(writes.query_set, first..first+2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, 16);
        let started = std::time::Instant::now();
        let (submission, _) = segments.interop(r, encoder, "after submission timing pilot");
        let (send, recv) = mpsc::channel();
        self.read.map_async(wgpu::MapMode::Read, .., move |status| { let _ = send.send(status); });
        r.wait(submission)?;
        recv.recv()??;
        let bytes = self.read.get_mapped_range(..);
        let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(&bytes);
        let host_ms = started.elapsed().as_secs_f64() * 1000.;
        let ms = bounded_interval_ms(ticks[0], ticks[1], r.queue.get_timestamp_period(), host_ms);
        drop(bytes);
        self.read.unmap();
        Ok(ms.filter(|ms| *ms > 0.))
    }
}

// A view may first need a smaller dispatch after a preceding frame completes.
// Retain the scalar bindings that are shared by the original launch and the
// smaller versions so the latter can allocate only when recorded.
pub(crate) struct Bindings(Vec<(u32, Binding)>);

enum Binding {
    Buffer(wgpu::Buffer, u64, Option<std::num::NonZeroU64>),
    Texture(wgpu::TextureView),
    Sampler(wgpu::Sampler),
    Tlas(wgpu::Tlas),
}

impl Bindings {
    pub(crate) fn new(entries: &[wgpu::BindGroupEntry<'_>]) -> Self {
        use wgpu::BindingResource as Res;
        Self(entries.iter().map(|entry| {
            let resource = match &entry.resource {
                Res::Buffer(b) => Binding::Buffer(b.buffer.clone(), b.offset, b.size),
                Res::TextureView(t) => Binding::Texture((*t).clone()),
                Res::Sampler(s) => Binding::Sampler((*s).clone()),
                Res::AccelerationStructure(t) => Binding::Tlas((*t).clone()),
                _ => unreachable!("raster work uses scalar resources"),
            };
            (entry.binding, resource)
        }).collect())
    }

    pub(crate) fn entries(&self) -> Vec<wgpu::BindGroupEntry<'_>> {
        use wgpu::BindingResource as Res;
        self.0.iter().map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: match resource {
                Binding::Buffer(buffer, offset, size) => Res::Buffer(wgpu::BufferBinding { buffer, offset: *offset, size: *size }),
                Binding::Texture(t) => Res::TextureView(t),
                Binding::Sampler(s) => Res::Sampler(s),
                Binding::Tlas(t) => Res::AccelerationStructure(t),
            },
        }).collect()
    }
}

type Dispatches = Vec<crate::graph::Dispatch>;
type AdaptiveBuilder = Box<dyn Fn(usize, u32, u32, Option<f64>) -> Option<AdaptiveChunk> + Send + Sync>;

pub(crate) struct AdaptiveChunk {
    /// Work per physical workgroup, including the short final sample batch.
    pub(crate) weight: u32,
    pub(crate) dispatch: crate::graph::Dispatch,
    pub(crate) next_range: usize,
    pub(crate) next_offset: u32,
    pub(crate) phase_boundary: bool,
    pub(crate) repeats_pixels: bool,
}

fn adaptive_groups(rate: f64, target_ms: f64, min_groups: u32, max_groups: u32) -> u32 {
    let target = (target_ms / rate.max(1e-6)) as u32;
    dispatch_groups(target, min_groups, max_groups)
}

fn dispatch_groups(target: u32, min_groups: u32, max_groups: u32) -> u32 {
    let min_groups = min_groups.max(1);
    let max_groups = max_groups.max(min_groups);
    if target >= max_groups {
        return max_groups;
    }
    let clamped = target.clamp(min_groups, max_groups);
    (1u32 << clamped.ilog2()).clamp(min_groups, max_groups)
}

#[derive(Debug, Clone)]
pub(crate) struct PacerPolicy {
    cold_ms: f64,
    chunk_target_ms: f64,
    measured_budget: bool,
    calibrated: bool,
    /// True for pre-classified homogeneous workloads (e.g. material bins and
    /// camera composition) where fast chunks reliably represent the pass and
    /// may calibrate and ramp up quickly instead of guarding against empty sky.
    homogeneous: bool,
    worst_rate: f64,
    // Beauty must cover every band before replacing the whole-image pilot.
    // Start afresh each pass so a past peak cannot ratchet the cost upward.
    beauty_peak: Option<f64>,
    /// Worst per-group rate observed at `current_groups` (reset when `current_groups`
    /// changes so fixed single-pixel tail latency at small cold-start chunks does not
    /// prevent ramping up to larger, higher-throughput chunks or poison warm frames).
    current_size_rate: f64,
    heavy_seen: bool,
    grouped: bool,
    current_groups: u32,
    min_groups: u32,
    max_groups: u32,
    /// Upper bound on speculative 2x ramp-ups once a larger size exceeded the target
    /// and shrinking reduced execution time proportionally (prevents oscillation).
    ramp_ceiling: u32,
    /// Pending shrink probe `(previous_groups, previous_ms)` used to detect when
    /// a pass hits a single-pixel tail-latency floor where further halving fails
    /// to reduce per-submission time proportionally.
    pending_shrink: Option<(u32, f64)>,
    tail_floor_groups: u32,
}

impl PacerPolicy {
    #[cfg(test)]
    pub(crate) fn new(budget: &Budget, cold_ms: f64, chunk_target_ms: f64, min_groups: u32, max_groups: u32) -> Self {
        let rate = budget.measured().then(|| budget.unit_ms(cold_ms));
        Self::new_with_rate(rate, cold_ms, chunk_target_ms, min_groups, max_groups, false)
    }

    pub(crate) fn new_with_rate(
        effective_rate: Option<f64>,
        cold_ms: f64,
        chunk_target_ms: f64,
        min_groups: u32,
        max_groups: u32,
        homogeneous: bool,
    ) -> Self {
        let max_groups = max_groups.max(min_groups);
        let measured_budget = effective_rate.is_some();
        let worst_rate = effective_rate.unwrap_or(0.);
        let (initial_rate, initial_target) = if let Some(rate) = effective_rate {
            (rate, chunk_target_ms)
        } else {
            (cold_ms, PACED_CHUNK_TARGET_MS.min(chunk_target_ms))
        };
        let current_groups = adaptive_groups(initial_rate, initial_target, min_groups, max_groups);
        Self {
            cold_ms,
            chunk_target_ms,
            measured_budget,
            calibrated: measured_budget,
            homogeneous,
            worst_rate,
            beauty_peak: None,
            current_size_rate: worst_rate,
            heavy_seen: false,
            grouped: false,
            current_groups,
            min_groups,
            max_groups,
            ramp_ceiling: max_groups,
            pending_shrink: None,
            tail_floor_groups: min_groups,
        }
    }

    pub(crate) fn estimate_rate(&self) -> f64 {
        if self.calibrated && self.current_size_rate > 0. {
            self.current_size_rate
        } else if self.calibrated && self.worst_rate > 0. {
            self.worst_rate
        } else {
            self.cold_ms
        }
    }

    pub(crate) fn chunk_groups(&self) -> u32 {
        self.current_groups
    }

    fn exceeds_submission(&self, open: u32, tile: u32) -> bool {
        self.grouped && tile > self.current_groups.saturating_sub(open)
    }

    fn set_groups(&mut self, next: u32) {
        if next != self.current_groups {
            self.current_groups = next;
            self.current_size_rate = 0.;
        }
    }

    fn reported_rate(&self, pass_wall_ms: f64, total_groups: u64) -> f64 {
        let avg_rate = if total_groups > 0 {
            pass_wall_ms.max(0.05) / (total_groups as f64)
        } else {
            0.
        };
        if pass_wall_ms <= TARGET_MS {
            // The entire pass finished within the frame GPU budget: report its true
            // average rate so single-chunk host jitter cannot trap warm frames in
            // the live pacer instead of taking the unpaced fast path.
            return avg_rate;
        }
        if let Some(peak) = self.beauty_peak {
            return avg_rate.max(peak);
        }
        if self.current_size_rate > 0. {
            avg_rate.max(self.current_size_rate)
        } else {
            avg_rate.max(self.worst_rate)
        }
    }

    fn observe(&mut self, groups: u32, serialized_ms: f64) {
        if let Some(rate) = DispatchGroups::cost(groups, serialized_ms) {
            self.worst_rate = self.worst_rate.max(rate);
            if let Some(peak) = &mut self.beauty_peak {
                *peak = peak.max(rate);
            }
            if groups == self.current_groups {
                self.current_size_rate = self.current_size_rate.max(rate);
            }
        }
        if self.homogeneous || serialized_ms >= CALIBRATION_MIN_MS {
            self.calibrated = true;
        }
        if serialized_ms >= HEAVY_CHUNK_MS {
            self.heavy_seen = true;
        }
        if !self.calibrated {
            return;
        }
        // Always shrink below TARGET_MS for watchdog safety regardless of tail floor.
        if serialized_ms > TARGET_MS {
            self.pending_shrink = None;
            let rate = serialized_ms / f64::from(groups.max(1));
            let target = adaptive_groups(rate, self.chunk_target_ms, self.min_groups, self.max_groups);
            let next = target.min((groups / 2).max(self.min_groups));
            self.set_groups(next);
            self.tail_floor_groups = self.tail_floor_groups.min(self.current_groups);
            self.ramp_ceiling = self.ramp_ceiling.min(self.current_groups);
            return;
        }
        let soft_cap_ms = (self.chunk_target_ms * 1.5).min(TARGET_MS * 0.85);
        if let Some((prev_groups, prev_ms)) = self.pending_shrink
            && groups < prev_groups
        {
            self.pending_shrink = None;
            if serialized_ms > self.chunk_target_ms && serialized_ms > prev_ms * 0.75 {
                // Halving groups cut time by less than 25%: single-pixel tail latency
                // dominates. Stop shrinking here and restore the prior size if it was
                // already comfortably below the soft cap.
                let floor = if prev_ms <= soft_cap_ms { prev_groups } else { groups };
                self.tail_floor_groups = self.tail_floor_groups.max(floor);
                let restored = self.current_groups.max(self.tail_floor_groups);
                self.set_groups(restored);
                if restored == prev_groups && prev_groups > 0 {
                    self.current_size_rate = prev_ms / f64::from(prev_groups);
                }
                return;
            }
            if serialized_ms <= prev_ms * 0.75 {
                // Shrinking cut execution time proportionally: remember not to
                // speculatively ramp back up into the over-budget size.
                self.ramp_ceiling = self.ramp_ceiling.min(groups);
            }
        }
        if serialized_ms > self.chunk_target_ms {
            // Only honor a previously detected tail floor while dispatches stay within
            // the soft cap; heavier regions may still shrink further.
            let floor = if serialized_ms > soft_cap_ms {
                self.min_groups
            } else {
                self.tail_floor_groups.max(self.min_groups)
            };
            if groups > floor {
                let half = if groups.is_power_of_two() { groups / 2 } else { 1u32 << groups.ilog2() };
                let next = half.max(floor);
                if next < self.current_groups {
                    // A smaller batch can contain different tiles. Its duration
                    // cannot establish a fixed latency floor for the previous batch.
                    self.pending_shrink = (!self.grouped).then_some((groups, serialized_ms));
                    self.set_groups(next);
                    self.tail_floor_groups = self.tail_floor_groups.min(next);
                }
            }
        } else if groups == self.current_groups {
            // Chunk completed within target: never shrink, and allow smooth 2x ramp-up
            // based on the rate measured at this chunk size (plus speculative probe up
            // to ramp_ceiling when well below target, so fixed tail latency cannot trap
            // throughput at small cold-start chunks).
            let rate = self.current_size_rate.max(serialized_ms / f64::from(groups.max(1)));
            let mut target = adaptive_groups(rate, self.chunk_target_ms, self.tail_floor_groups, self.max_groups);
            if serialized_ms <= self.chunk_target_ms * 0.75 {
                target = target.max(self.current_groups.saturating_mul(2).min(self.ramp_ceiling));
            }
            if target > self.current_groups {
                let max_growth = if self.homogeneous && serialized_ms <= self.chunk_target_ms * 0.25 { 4 } else { 2 };
                let next = target.min(self.current_groups.saturating_mul(max_growth)).min(self.max_groups);
                self.set_groups(next);
            }
        }
    }

    fn max_in_flight(&self, next_est_ms: f64) -> usize {
        if self.heavy_seen || next_est_ms >= HEAVY_CHUNK_MS {
            HEAVY_IN_FLIGHT_LIMIT
        } else {
            FAST_IN_FLIGHT_LIMIT
        }
    }

    fn should_wait(
        &self,
        in_flight_count: usize,
        in_flight_est_ms: f64,
        oldest_age_ms: f64,
        next_est_ms: f64,
    ) -> bool {
        if in_flight_count == 0 {
            return false;
        }
        in_flight_count >= self.max_in_flight(next_est_ms)
            || in_flight_est_ms + next_est_ms > TARGET_MS * 1.5
            || oldest_age_ms >= TARGET_MS
    }
}

struct InFlightChunk {
    submission: wgpu::SubmissionIndex,
    groups: u32,
    est_ms: f64,
    submitted_at: Instant,
    done: Arc<AtomicBool>,
}

/// Bounds queued GPU work for heavy or unmeasured streaming raster passes by
/// pacing submissions in a small sliding window without per-chunk query-resolve
/// barriers, preserving wave-tail overlap between concurrent submissions while
/// using completion intervals to estimate chunk cost and pass wall time for throughput.
pub(crate) struct LivePacer {
    label: &'static str,
    in_flight: VecDeque<InFlightChunk>,
    in_flight_est_ms: f64,
    pass_started: Instant,
    completion_interval: std::ops::Range<Instant>,
    total_groups: u64,
    flushed_initial: bool,
    policy: PacerPolicy,
    trace: bool,
}

impl LivePacer {
    pub(crate) fn new(label: &'static str, policy: PacerPolicy) -> Self {
        Self::new_at(label, policy, Instant::now())
    }

    fn new_at(label: &'static str, policy: PacerPolicy, now: Instant) -> Self {
        Self {
            label,
            in_flight: VecDeque::with_capacity(FAST_IN_FLIGHT_LIMIT + 1),
            in_flight_est_ms: 0.,
            pass_started: now,
            completion_interval: now..now,
            total_groups: 0,
            flushed_initial: false,
            policy,
            trace: std::env::var_os("VORK_TRACE_RASTER_DISPATCHES").is_some(),
        }
    }

    pub(crate) fn chunk_groups(&self) -> u32 {
        self.policy.chunk_groups()
    }

    pub(crate) fn estimate_rate(&self) -> f64 {
        self.policy.estimate_rate()
    }

    fn reset_clock_at(&mut self, now: Instant) {
        self.pass_started = now;
        self.completion_interval = now..now;
    }

    /// Drain GPU work submitted before this paced pass once and start the pass
    /// clock afterward so preceding waits are never charged to this pass's wall
    /// time or next-frame budget feedback.
    pub(crate) fn flush_initial(
        &mut self,
        r: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments,
        label: &str,
    ) -> anyhow::Result<()> {
        self.flush_initial_with(
            || {
                if let Some(prev) = segments.work_boundary_labeled_paced(r, encoder, Some(label)) {
                    r.wait(Some(prev))?;
                    segments.clear_metal_in_flight();
                }
                Ok(())
            },
            Instant::now,
        )
    }

    fn flush_initial_with(
        &mut self,
        drain_preceding: impl FnOnce() -> anyhow::Result<()>,
        now: impl FnOnce() -> Instant,
    ) -> anyhow::Result<()> {
        if self.flushed_initial {
            return Ok(());
        }
        drain_preceding()?;
        self.reset_clock_at(now());
        self.flushed_initial = true;
        Ok(())
    }

    fn retire_ready(&mut self, r: &Renderer) {
        if self.in_flight.is_empty() {
            return;
        }
        let _ = r.device.poll(wgpu::PollType::Poll);
        self.retire_completed(None);
    }

    fn wait_oldest(&mut self, r: &Renderer) -> anyhow::Result<()> {
        let Some(item) = self.in_flight.pop_front() else {
            return Ok(());
        };
        r.wait(Some(item.submission.clone()))?;
        self.retire_completed(Some(item));
        Ok(())
    }

    fn retire_completed(&mut self, mut waited: Option<InFlightChunk>) {
        let now = Instant::now();
        while let Some(item) = waited.take().or_else(|| {
            self.in_flight.pop_front_if(|front| front.done.load(Ordering::Acquire))
        }) {
            self.complete_item_at(item.groups, item.est_ms, item.submitted_at, now);
        }
    }

    fn complete_item_at(&mut self, groups: u32, est_ms: f64, submitted_at: Instant, now: Instant) {
        self.in_flight_est_ms = (self.in_flight_est_ms - est_ms).max(0.);
        // Exclude queue time already charged to prior work. All completions
        // observed in one poll share a timestamp and the same interval start:
        // no callback gets a near-zero sample merely because it ran second.
        if now > self.completion_interval.end {
            self.completion_interval = self.completion_interval.end..now;
        }
        let elapsed = now.saturating_duration_since(submitted_at.max(self.completion_interval.start));
        let ms = (elapsed.as_secs_f64() * 1000.).max(0.05);
        if self.trace {
            let _ = writeln!(
                std::io::stderr(),
                "raster dispatch: {} groups={} interval_ms={ms:.6}",
                self.label,
                groups
            );
        }
        self.policy.observe(groups, ms);
    }

    fn record_submitted(&mut self, groups: u32, est_ms: f64) {
        self.in_flight_est_ms += est_ms;
        self.total_groups += u64::from(groups);
    }

    pub(crate) fn make_room(&mut self, r: &Renderer, next_est_ms: f64) -> anyhow::Result<()> {
        self.retire_ready(r);
        while self.in_flight.front().is_some_and(|oldest| {
            self.policy.should_wait(
                self.in_flight.len(),
                self.in_flight_est_ms,
                oldest.submitted_at.elapsed().as_secs_f64() * 1000.,
                next_est_ms,
            )
        }) {
            self.wait_oldest(r)?;
        }
        Ok(())
    }

    pub(crate) fn drain(&mut self, r: &Renderer) -> anyhow::Result<()> {
        while !self.in_flight.is_empty() {
            self.wait_oldest(r)?;
        }
        Ok(())
    }

    fn finish_at(
        &mut self,
        now: Instant,
        budget: &Budget,
        segments: &mut crate::command_finish::Segments,
    ) -> f64 {
        let pass_wall_ms = now.saturating_duration_since(self.pass_started).as_secs_f64() * 1000.;
        let rate = self.policy.reported_rate(pass_wall_ms, self.total_groups);
        if rate > 0. {
            segments
                .raster_feedback
                .get_or_insert_with(Feedback::default)
                .observe(budget, rate);
        }
        pass_wall_ms
    }

    pub(crate) fn finish(mut self, r: &Renderer, budget: &Budget, segments: &mut crate::command_finish::Segments) -> anyhow::Result<()> {
        self.drain(r)?;
        segments.clear_metal_in_flight();
        self.finish_at(Instant::now(), budget, segments);
        Ok(())
    }

    pub(crate) fn submit_batch(
        &mut self,
        r: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments,
        groups: u32,
        est_ms: f64,
        next_label: &str,
    ) {
        let submitted_at = Instant::now();
        let Some(submission) = segments.work_boundary_labeled_paced(r, encoder, Some(next_label)) else {
            return;
        };
        let done = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&done);
        r.queue.on_submitted_work_done(move || {
            signal.store(true, Ordering::Release);
        });
        self.record_submitted(groups, est_ms);
        self.in_flight.push_back(InFlightChunk {
            submission,
            groups,
            est_ms,
            submitted_at,
            done,
        });
    }
}

enum WorkSource {
    Levels {
        levels: Vec<std::sync::OnceLock<Vec<Dispatches>>>,
        build: Box<dyn Fn(u32) -> Vec<Dispatches> + Send + Sync>,
    },
    Adaptive {
        total_groups: u32,
        build_chunk: AdaptiveBuilder,
    },
}

/// Each subdivision preserves the original ordering between ray batches.
pub(crate) struct Work {
    source: WorkSource,
    budget: Budget,
    groups: u32,
    cold_ms: f64,
    separate: bool,
    ceiling_hint: Option<(Budget, f64, u64)>,
}

impl Work {
    pub(crate) fn new(
        groups: u32, budget: Budget, cold_ms: f64, separate: bool,
        build: impl Fn(u32) -> Vec<Dispatches> + Send + Sync + 'static,
    ) -> Self {
        let levels = (MIN_GROUPS.ilog2()..=groups.max(MIN_GROUPS).next_power_of_two().ilog2())
            .map(|_| std::sync::OnceLock::new()).collect();
        Self { source: WorkSource::Levels { levels, build: Box::new(build) }, budget, groups, cold_ms, separate, ceiling_hint: None }
    }

    /// Cap single-submission workgroups from a preceding pass's measured rate
    /// (e.g. GI pilots bounding GI beauty on Metal so easy top rows cannot ramp
    /// above a mid-frame complexity spike the pilots already observed, #6107).
    pub(crate) fn with_ceiling_hint(mut self, source: Budget, scale: f64, total_groups: u64) -> Self {
        self.ceiling_hint = Some((source, scale, total_groups));
        self
    }

    pub(crate) fn adaptive(
        groups: u32, total_groups: u32, budget: Budget, cold_ms: f64, separate: bool,
        build_chunk: impl Fn(usize, u32, u32, Option<f64>) -> Option<AdaptiveChunk> + Send + Sync + 'static,
    ) -> Self {
        Self {
            source: WorkSource::Adaptive { total_groups, build_chunk: Box::new(build_chunk) },
            budget,
            groups,
            cold_ms,
            separate,
            ceiling_hint: None,
        }
    }

    // Live feedback times the entire submission. Grouped beauty work can
    // spend the submission budget even when a tile fills it on its own.
    // Separately submitted tiles keep the individual dispatch target.
    fn pacing_target_ms(&self) -> f64 {
        if self.ceiling_hint.is_some() && !self.separate { DISPATCH_TARGET_MS } else { PACED_CHUNK_TARGET_MS }
    }

    // The pacer observes a whole submission. Its limit can span multiple
    // scratch tiles, even though each individual dispatch must still fit.
    fn level_policy(&self, rate: Option<f64>, tile: u32, submission: Option<u32>) -> PacerPolicy {
        let mut policy = PacerPolicy::new_with_rate(rate, self.cold_ms, self.pacing_target_ms(),
            MIN_GROUPS, submission.unwrap_or(tile), false);
        policy.grouped = submission.is_some();
        if self.ceiling_hint.is_some() {
            policy.beauty_peak = Some(0.);
        }
        policy
    }

    // A wavefront's scratch capacity can already limit each dispatch to a
    // small tile. The pilot still bounds how many such tiles can be submitted
    // together, even when none of them needs further subdivision.
    fn group_limits(&self, segments: &crate::command_finish::Segments) -> (u32, Option<u32>) {
        let ceiling = self.ceiling_hint.as_ref().and_then(|(hint, scale, total_groups)| {
            // A completed beauty pass directly measures the quantity the
            // pilot predicts, including spatial peaks on slow passes. Paced
            // work uses queue completion times even without query support.
            let rate = match segments.effective_budget_rate(&self.budget) {
                Some(rate) if rate * (*total_groups as f64) <= TARGET_MS => return None,
                Some(rate) => rate,
                None => segments.effective_budget_rate(hint).unwrap_or(self.cold_ms) * scale,
            };
            Some(((self.pacing_target_ms() / rate.max(1e-6)) as u32).max(MIN_GROUPS))
        });
        let tile = ceiling.map_or(self.groups, |limit| dispatch_groups(limit, MIN_GROUPS, self.groups));
        // Separate dispatches already get their own submission boundary.
        (tile.min(self.groups), if self.separate { None } else { ceiling })
    }

    pub(crate) fn encode(
        &self, r: &Renderer, encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments, label: &'static str, specialized: bool,
    ) -> anyhow::Result<()> {
        let effective = segments.effective_budget_rate(&self.budget);
        let unit_ms = effective.unwrap_or(self.cold_ms);
        let measured = effective.is_some();
        let trace_work = std::env::var_os("VORK_TRACE_RASTER_DISPATCHES").is_some()
            || std::env::var_os("VORK_METAL_SUBMISSION_TRACE").is_some();
        match &self.source {
            WorkSource::Adaptive { total_groups, build_chunk } => {
                let pass_ms = f64::from(*total_groups) * unit_ms;
                let use_pacer = segments.streaming() && (!measured || pass_ms > TARGET_MS);
                if trace_work {
                    let _ = writeln!(
                        std::io::stderr(),
                        "raster work: {label} adaptive=true paced={use_pacer} measured={measured} separate={} streaming={} total_groups={total_groups} self_groups={} unit_ms={unit_ms:.6} pass_ms={pass_ms:.3}",
                        self.separate, segments.streaming(), self.groups,
                    );
                }
                // A warm pass can fit the frame budget while still needing
                // several dispatches. Only live feedback depends on streaming.
                let policy = self.adaptive_policy(effective);
                // Keep the sample partition fixed until this packet finishes.
                let build_chunk = |i, offset, limit| build_chunk(i, offset, limit, effective);
                if use_pacer {
                    return self.encode_adaptive_paced(r, encoder, segments, label, specialized, policy, &build_chunk);
                }
                let chunk_groups = policy.chunk_groups();
                let mut dispatches = Vec::new();
                let mut cursor = (0usize, 0u32);
                while let Some(chunk) = build_chunk(cursor.0, cursor.1, chunk_groups) {
                    dispatches.push((chunk.dispatch, chunk.weight));
                    cursor = (chunk.next_range, chunk.next_offset);
                }
                let split = dispatches.len() > 1;
                let refs: Vec<_> = dispatches.iter().map(|(d, weight)| (d, *weight)).collect();
                self.encode_unpaced(r, encoder, segments, label, specialized, &refs, split, unit_ms, pass_ms, Some(chunk_groups));
                Ok(())
            }
            WorkSource::Levels { levels, build } => {
                let (max_groups, submission_groups) = self.group_limits(segments);
                let budget = Budget::groups_for_rate(unit_ms).min(max_groups).max(MIN_GROUPS);
                let split = self.groups > budget;
                let full = self.groups.max(MIN_GROUPS).next_power_of_two().ilog2();
                let exponent = if split { budget.ilog2() } else { full };
                let units = levels[(full - exponent) as usize].get_or_init(|| build(1 << exponent));
                let dispatch_count: usize = units.iter().map(Vec::len).sum();
                let pass_ms = units
                    .iter()
                    .flatten()
                    .map(|d| f64::from(d.workgroups()) * unit_ms)
                    .sum::<f64>();
                let use_pacer = segments.streaming() && (!measured || pass_ms > TARGET_MS);
                if trace_work {
                    let _ = writeln!(
                        std::io::stderr(),
                        "raster work: {label} adaptive=false paced={use_pacer} measured={measured} split={split} separate={} streaming={} dispatches={dispatch_count} self_groups={} max_groups={max_groups} budget_groups={budget} unit_ms={unit_ms:.6} pass_ms={pass_ms:.3}",
                        self.separate, segments.streaming(), self.groups,
                    );
                }
                if use_pacer {
                    return self.encode_levels_paced(r, encoder, segments, label, specialized, effective, max_groups, submission_groups, levels, build.as_ref(), full, units.len());
                }
                let dispatches: Vec<_> = units.iter().flatten().map(|d| (d, 1)).collect();
                self.encode_unpaced(r, encoder, segments, label, specialized, &dispatches, split, unit_ms, pass_ms, submission_groups);
                Ok(())
            }
        }
    }

    fn encode_unpaced(
        &self, r: &Renderer, encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments, label: &'static str, specialized: bool,
        dispatches: &[(&crate::graph::Dispatch, u32)], split: bool, unit_ms: f64, pass_ms: f64, submission_groups: Option<u32>,
    ) {
        let dispatch_label = |index: usize, dispatch: &crate::graph::Dispatch| -> String {
            if let Some(dlabel) = &dispatch.label {
                format!("{dlabel} [{}/{total}]", index + 1, total = dispatches.len())
            } else {
                format!("{label} [{}/{total}] groups={}", index + 1, dispatch.workgroups(), total = dispatches.len())
            }
        };
        if self.separate && !split {
            let first_label = dispatches.first().map(|(d, _)| dispatch_label(0, d));
            crate::command_finish::submission_boundary_labeled(r, encoder, segments, first_label.as_deref());
        }
        let mut measurements = Measurements::new(label);
        if !split && !self.separate && pass_ms <= TARGET_MS
            && let Some(total_groups) = dispatches.iter().try_fold(0u32, |n, d| n.checked_add(d.0.workgroups().checked_mul(d.1)?))
            && submission_groups.is_none_or(|limit| total_groups <= limit)
        {
            segments.admit_labeled(r, encoder, pass_ms, Some(label));
            let writes = measurements.writes(r, &self.budget, total_groups);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label), timestamp_writes: writes,
            });
            for (dispatch, _) in dispatches {
                dispatch.encode_raster(&mut pass, specialized);
            }
        } else {
            let mut open_groups = 0u32;
            for (index, &(dispatch, weight)) in dispatches.iter().enumerate() {
                let dlabel = dispatch_label(index, dispatch);
                let groups = dispatch.workgroups() * weight;
                let ms = unit_ms * f64::from(groups);
                // A Vulkan recording cut alone can be merged at submission.
                // Preserve the adaptive batch size even without live feedback.
                if open_groups > 0 && submission_groups.is_some_and(|limit| groups > limit.saturating_sub(open_groups)) {
                    segments.work_boundary_labeled(r, encoder, Some(&dlabel), ms);
                    open_groups = 0;
                } else if index != 0 && self.separate {
                    crate::command_finish::submission_boundary_labeled(r, encoder, segments, Some(&dlabel));
                }
                segments.admit_labeled(r, encoder, ms, Some(&dlabel));
                open_groups = open_groups.saturating_add(groups);
                let writes = measurements.writes(r, &self.budget, groups);
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(&dlabel), timestamp_writes: writes,
                });
                dispatch.encode_raster(&mut pass, specialized);
            }
        }
        measurements.finish(r, encoder, segments);
    }

    fn adaptive_policy(&self, effective_rate: Option<f64>) -> PacerPolicy {
        PacerPolicy::new_with_rate(effective_rate, self.cold_ms, DISPATCH_TARGET_MS, MIN_GROUPS, self.groups, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_adaptive_paced(
        &self,
        r: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments,
        label: &'static str,
        specialized: bool,
        policy: PacerPolicy,
        build_chunk: &(dyn Fn(usize, u32, u32) -> Option<AdaptiveChunk> + Send + Sync),
    ) -> anyhow::Result<()> {
        let mut pacer = LivePacer::new(label, policy);
        let mut cursor = (0usize, 0u32);
        let mut chunk_index = 0usize;
        let is_metal = r.adapter_info.backend == wgpu::Backend::Metal;
        let mut open_groups: u32 = 0;
        let mut open_est_ms: f64 = 0.;

        loop {
            let chunk_groups = pacer.policy.chunk_groups();
            let Some(chunk) = build_chunk(cursor.0, cursor.1, chunk_groups) else {
                break;
            };
            let dispatch_groups = chunk.dispatch.workgroups() * chunk.weight;
            let dispatch_est_ms = f64::from(dispatch_groups) * pacer.policy.estimate_rate();
            let dlabel = chunk.dispatch.label.as_deref().unwrap_or(label).to_string();

            if open_groups > 0
                && (chunk.phase_boundary
                    || open_est_ms + dispatch_est_ms > DISPATCH_TARGET_MS
                    || open_groups.saturating_add(dispatch_groups) > chunk_groups)
            {
                pacer.submit_batch(r, encoder, segments, open_groups, open_est_ms, &dlabel);
                open_groups = 0;
                open_est_ms = 0.;
            }

            if chunk.phase_boundary {
                pacer.drain(r)?;
                // A complete sample has covered the whole image, even when
                // no individual chunk took long enough to rule out empty sky.
                if is_metal && chunk.repeats_pixels && pacer.policy.worst_rate > 0. {
                    pacer.policy.calibrated = true;
                }
            }

            let is_first = open_groups == 0;
            if is_first {
                pacer.make_room(r, dispatch_est_ms)?;
                pacer.flush_initial(r, encoder, segments, &dlabel)?;
            }

            let next_cursor = (chunk.next_range, chunk.next_offset);
            let next_groups = pacer.policy.chunk_groups();
            let has_more_same_phase = build_chunk(next_cursor.0, next_cursor.1, next_groups)
                .is_some_and(|next| !next.phase_boundary);
            let close_now = is_metal
                || !has_more_same_phase
                || (!pacer.policy.measured_budget && chunk_index == 0)
                || (open_est_ms + dispatch_est_ms >= DISPATCH_TARGET_MS)
                || (open_groups + dispatch_groups >= chunk_groups);

            if !is_first && self.separate && !is_metal {
                encoder.submission_boundary();
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(&dlabel),
                    timestamp_writes: None,
                });
                chunk.dispatch.encode_raster(&mut pass, specialized);
            }
            open_groups += dispatch_groups;
            open_est_ms += dispatch_est_ms;

            cursor = next_cursor;
            chunk_index += 1;

            if close_now {
                let next_label = build_chunk(cursor.0, cursor.1, pacer.policy.chunk_groups())
                    .and_then(|next| next.dispatch.label)
                    .unwrap_or_else(|| format!("after {label}"));
                pacer.submit_batch(r, encoder, segments, open_groups, open_est_ms, &next_label);
                open_groups = 0;
                open_est_ms = 0.;
            }
        }
        if open_groups > 0 {
            let after_label = format!("after {label}");
            pacer.submit_batch(r, encoder, segments, open_groups, open_est_ms, &after_label);
        }
        pacer.finish(r, &self.budget, segments)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_levels_paced(
        &self,
        r: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        segments: &mut crate::command_finish::Segments,
        label: &'static str,
        specialized: bool,
        effective_rate: Option<f64>,
        max_groups: u32,
        submission_groups: Option<u32>,
        levels: &[std::sync::OnceLock<Vec<Dispatches>>],
        build: &(dyn Fn(u32) -> Vec<Dispatches> + Send + Sync),
        full_exponent: u32,
        unit_count: usize,
    ) -> anyhow::Result<()> {
        if unit_count == 0 {
            return Ok(());
        }
        let policy = self.level_policy(effective_rate, max_groups, submission_groups);
        let mut pacer = LivePacer::new(label, policy);
        let is_metal = r.adapter_info.backend == wgpu::Backend::Metal;
        let force_single = self.separate && is_metal;
        let mut open_groups: u32 = 0;
        let mut open_est_ms: f64 = 0.;
        let mut dispatch_index = 0usize;

        let level_for = |chunk_groups: u32| -> (usize, u32) {
            if chunk_groups >= self.groups {
                return (0, full_exponent);
            }
            let exp = chunk_groups.clamp(MIN_GROUPS, self.groups.max(MIN_GROUPS)).ilog2().min(full_exponent);
            let idx = (full_exponent - exp).min(levels.len() as u32 - 1) as usize;
            (idx, full_exponent - idx as u32)
        };

        for unit in 0..unit_count {
            let (level_idx, exp) = level_for(pacer.policy.chunk_groups().min(max_groups));
            let unit_dispatches = &levels[level_idx].get_or_init(|| build(1 << exp))[unit];
            let sub_count = unit_dispatches.len();
            for (sub, dispatch) in unit_dispatches.iter().enumerate() {
                let dispatch_groups = dispatch.workgroups();
                let dispatch_est_ms = f64::from(dispatch_groups) * pacer.policy.estimate_rate();
                let dlabel = if let Some(dlabel) = &dispatch.label {
                    format!("{dlabel} [{}/{unit_count}]", unit + 1)
                } else if sub_count > 1 {
                    format!("{label} [{}/{unit_count}.{}/{}] groups={dispatch_groups}", unit + 1, sub + 1, sub_count)
                } else {
                    format!("{label} [{}/{unit_count}] groups={dispatch_groups}", unit + 1)
                };

                if open_groups > 0
                    && (force_single || open_est_ms + dispatch_est_ms > DISPATCH_TARGET_MS
                        || pacer.policy.exceeds_submission(open_groups, dispatch_groups))
                {
                    pacer.submit_batch(r, encoder, segments, open_groups, open_est_ms, &dlabel);
                    open_groups = 0;
                    open_est_ms = 0.;
                }

                let is_first = open_groups == 0;
                if is_first {
                    pacer.make_room(r, dispatch_est_ms)?;
                    pacer.flush_initial(r, encoder, segments, &dlabel)?;
                }

                let is_last_overall = unit + 1 == unit_count && sub + 1 == sub_count;
                let close_now = force_single
                    || is_last_overall
                    || (!pacer.policy.measured_budget && dispatch_index == 0)
                    || (open_est_ms + dispatch_est_ms >= DISPATCH_TARGET_MS);

                if !is_first && self.separate && !is_metal {
                    encoder.submission_boundary();
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(&dlabel),
                        timestamp_writes: None,
                    });
                    dispatch.encode_raster(&mut pass, specialized);
                }
                open_groups += dispatch_groups;
                open_est_ms += dispatch_est_ms;
                dispatch_index += 1;

                if close_now {
                    let next_label = if is_last_overall {
                        format!("after {label}")
                    } else {
                        format!("{label} [{}/{unit_count}]", (unit + usize::from(sub + 1 == sub_count) + 1).min(unit_count))
                    };
                    pacer.submit_batch(r, encoder, segments, open_groups, open_est_ms, &next_label);
                    open_groups = 0;
                    open_est_ms = 0.;
                }
            }
        }
        if open_groups > 0 {
            let after_label = format!("after {label}");
            pacer.submit_batch(r, encoder, segments, open_groups, open_est_ms, &after_label);
        }
        pacer.finish(r, &self.budget, segments)
    }
}

pub(crate) fn inside_pass(device: &wgpu::Device) -> bool {
    device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
}

pub(crate) fn begin_dispatch(pass: &mut wgpu::ComputePass<'_>, writes: &wgpu::ComputePassTimestampWrites<'_>) {
    pass.write_timestamp(writes.query_set, writes.beginning_of_pass_write_index.unwrap());
}

pub(crate) fn end_dispatch(pass: &mut wgpu::ComputePass<'_>, writes: &wgpu::ComputePassTimestampWrites<'_>) {
    pass.write_timestamp(writes.query_set, writes.end_of_pass_write_index.unwrap());
}

#[cfg(test)]
mod tests {
    #[test]
    fn frame_span_requires_a_shared_plausible_clock_range() {
        assert_eq!(super::bounded_span(&[300, 400, 100, 200], 10., 1.), Some((100, 400)));
        let offset = 376035966081878800;
        assert_eq!(super::bounded_span(&[100, 200, offset, offset + 100], 10., 2519.), None);
        assert_eq!(super::bounded_span(&[100, 400, 300, 200], 10., 1.), None);
    }

    #[test]
    fn dispatch_feedback_requires_a_physically_possible_interval() {
        assert_eq!(super::bounded_interval_ms(100, 200, 10., 0.002), Some(0.001));
        assert_eq!(super::bounded_interval_ms(100, 376035966081878800, 10., 2519.), None);
        assert_eq!(super::bounded_interval_ms(200, 100, 10., 1.), None);
    }

    use super::*;

    #[test]
    #[ignore = "requires Metal and pinned Slang"]
    #[cfg(vork_private_tests)] // Uses the private multi-capture monitor scene.
    fn metal_camera_timing_excludes_capture_dispatches() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        assert_eq!(r.adapter_info.backend, wgpu::Backend::Metal);
        let mut doc: serde_json::Value = vork_scene::v2::from_test_str(include_str!(
            "../../../scenes/render-image-monitor.json" // export-fixture-private: cfg(vork_private_tests)
        ))?;
        doc["animation"] = serde_json::json!([]);
        doc["render"]["resolution"] = serde_json::json!([32, 32]);
        for image in doc["images"].as_object_mut().unwrap().values_mut() {
            image["render"]["resolution"] = serde_json::json!([16, 16]);
        }
        let root = std::path::Path::new(".");
        let installed = r.install(crate::test_scene(doc, root)?, root)?;
        let frame = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        let capture = &frame.image_views.first().expect("image capture").view;
        assert_eq!(capture.queries, frame.view.queries);
        assert_eq!(capture.sample_index, frame.view.sample_index);
        let marker = timing::Marker::new(&r);
        let mut main_segments = crate::command_finish::Segments::default();
        let mut capture_segments = crate::command_finish::Segments::default();
        let mut encoder = main_segments.encoder(&r, None);
        let capture_budget = Budget::default();
        for (view, segments, budget) in [
            (capture, &mut capture_segments, capture_budget.clone()),
            (&frame.view, &mut main_segments, Budget::default()),
        ] {
            let mut measurements = Measurements::new("camera composition");
            measurements.report_span(&r, view, "material compose", true);
            marker.encode_timestamps(&mut encoder, measurements.writes(&r, &budget, 1).unwrap());
            measurements.finish(&r, &mut encoder, segments);
        }
        let submission = crate::command_finish::Segments::submit(&r.queue, encoder);
        r.wait(Some(submission))?;
        let main = main_segments.raster_feedback.take().unwrap().measured_spans(&frame.view.queries);
        assert!(main.contains_key(&(0, "material compose")), "main dispatch timing is readable");
        let mut feedback = capture_segments.raster_feedback.take().unwrap();
        assert!(feedback.measured_spans(&frame.view.queries).is_empty(),
            "capture dispatch would change the main camera's composition interval");
        feedback.accept();
        assert!(capture_budget.measured(), "capture still contributes budget feedback");
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal and pinned Slang"]
    fn metal_camera_timing_omits_composition_when_pages_are_refused() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        assert_eq!(r.adapter_info.backend, wgpu::Backend::Metal);
        let mut doc: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/closed-glass-slab.json"
        ))?;
        doc["nodes"].as_array_mut().unwrap().remove(1);
        doc["materials"].as_object_mut().unwrap().remove("emitter");
        doc["materials"]["glass"]["inputs"]["transmission_weight"] = 0.into();
        doc["render"]["resolution"] = serde_json::json!([32, 32]);
        doc["render"]["settings"] = serde_json::json!({"integrator":"raster","samples":1,"fast_gi":null});
        doc["render"]["aovs"] = serde_json::json!([{"name":"unwritten","type":"value"}]);
        let root = std::path::Path::new(".");
        let mut installed = r.install(crate::test_scene(doc, root)?, root)?;
        let mut frame = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        frame.profile = true;
        let composition_ms = |readback: &crate::FrameOutput| readback.timing.gpu_spans_ms.iter()
            .find(|(name, _)| *name == "material compose").map(|(_, ms)| *ms);
        let measured = installed.render_frame(&r, &mut frame, 0.)?;
        assert!(composition_ms(&measured).is_some_and(|ms| ms.is_finite() && ms > 0.),
            "fixture must report a real composition span");

        let available = std::mem::replace(&mut *r.raster_query_pool.lock().unwrap(),
            QueryPool { allocated: METAL_DISPATCH_PAGES, idle: Vec::new() });
        let refused = installed.render_frame(&r, &mut frame, 0.);
        *r.raster_query_pool.lock().unwrap() = available;
        let refused = refused?;
        assert_eq!(composition_ms(&refused), None, "refused dispatch timing must be missing");
        crate::test_linear::assert_linear_eq(measured.linear_rgba.as_ref().unwrap(), refused.linear_rgba.as_ref().unwrap());
        Ok(())
    }

    #[test]
    fn cold_bin_pilots_measure_the_whole_workload() {
        let mut pilot = PilotCost::default();
        assert_eq!(pilot.add(2, Some(18.), false), None);
        assert_eq!(pilot.add(128, Some(6.), true), Some(24. / 130.));
        assert_eq!(pilot.add(2, Some(320.), false), None);
        assert_eq!(pilot.add(128, Some(120.), true), Some(160.));
        assert_eq!(pilot.add(2, None, false), None);
        assert_eq!(pilot.add(128, Some(6.), true), None);
    }

    #[test]
    fn accepted_fence_cost_bounds_short_dispatch_timestamps() {
        let budget = Budget::default();
        let mut feedback = Feedback::default();
        feedback.observe(&budget, 1.5);
        feedback.observe(&budget, 0.5);
        feedback.record().send(vec![(budget.clone(), 0.02)]).unwrap();
        assert!(!budget.measured());
        feedback.accept();
        assert_eq!(budget.unit_ms(0.025), 1.5);
    }

    #[test]
    fn only_work_above_the_gpu_time_budget_needs_stripes() {
        let budget = Budget::default();
        assert_eq!(budget.stripes(32_400, 4096, camera_cold_ms(1)), 1);
        assert_eq!(budget.stripes(5280, 4096, camera_cold_ms(8)), 4);
        budget.update(2.);
        assert_eq!(budget.groups(0.01), 200);
        budget.update(50.);
        assert_eq!(budget.groups(0.01), 8);
        budget.update(154.);
        assert_eq!(budget.stripes(13, 16, 0.01), 8);
    }

    #[test]
    fn sparse_camera_bin_teaches_the_cost_for_a_full_bin_next_frame() {
        let budget = Budget::default();
        let cold_ms = camera_cold_ms(1);
        let full = 10_000;
        assert_eq!(budget.stripes(full, 4096, cold_ms), 1);

        let counts = [full * 64, 99 * 64 + 1, 0];
        let sparse = DispatchGroups::CameraBin { word: 1, first: 0, length: full }.resolve(&counts);
        let cost = DispatchGroups::cost(sparse, 10.).unwrap();
        let mut rejected = Feedback::default();
        rejected.record().send(vec![(budget.clone(), cost / 100.)]).unwrap();
        drop(rejected);
        assert_eq!(budget.groups(cold_ms), 40_000);
        let mut feedback = Feedback::default();
        drop(feedback.record());
        feedback.record().send(vec![(budget.clone(), cost)]).unwrap();
        assert_eq!(budget.stripes(full, 4096, cold_ms), 1);
        feedback.accept();
        assert_eq!(budget.groups(cold_ms), 4_000);
        assert_eq!(budget.stripes(full, 4096, cold_ms), 4);
        let empty = DispatchGroups::CameraBin { word: 2, first: 0, length: full }.resolve(&counts);
        assert_eq!(DispatchGroups::cost(empty, 0.1), None);
        let last_range = DispatchGroups::CameraBin { word: 1, first: 88, length: 32 }.resolve(&counts);
        assert_eq!(last_range, 12);
    }

    #[test]
    fn reflection_pacer_bounds_cold_nonuniform_and_warm_workloads() {
        let cold = Budget::default();
        // Cold reflection chunk size scales down conservatively with sample count.
        assert_eq!(PacerPolicy::new(&cold, reflection_cold_ms(1), DISPATCH_TARGET_MS, MIN_GROUPS, 512).chunk_groups(), 256);
        assert_eq!(PacerPolicy::new(&cold, reflection_cold_ms(4), DISPATCH_TARGET_MS, MIN_GROUPS, 512).chunk_groups(), 64);
        assert_eq!(PacerPolicy::new(&cold, reflection_cold_ms(8), DISPATCH_TARGET_MS, MIN_GROUPS, 512).chunk_groups(), 32);
        assert_eq!(PacerPolicy::new(&cold, reflection_cold_ms(16), DISPATCH_TARGET_MS, MIN_GROUPS, 512).chunk_groups(), MIN_GROUPS);

        // Spatially non-uniform cold frame: cheap sky followed by moderate then heavy foreground.
        let mut policy = PacerPolicy::new(&cold, reflection_cold_ms(8), DISPATCH_TARGET_MS, MIN_GROUPS, 512);
        assert_eq!(policy.chunk_groups(), 32);
        assert_eq!(policy.max_in_flight(1.0), FAST_IN_FLIGHT_LIMIT);
        // Empty sky chunks (< CALIBRATION_MIN_MS) must not inflate the cold chunk cap.
        for _ in 0..30 {
            policy.observe(32, 0.04);
        }
        assert_eq!(policy.chunk_groups(), 32);
        // Even if estimated time is tiny, wall-clock age >= TARGET_MS forces a wait.
        assert!(policy.should_wait(1, 0.1, TARGET_MS, 0.1));
        assert!(!policy.should_wait(2, 0.2, 5.0, 0.1));
        assert!(policy.should_wait(FAST_IN_FLIGHT_LIMIT, 0.3, 5.0, 0.1));

        // Measuring tail-dominated work on a fast GPU (e.g. T(G) = 85 + 0.5*G) ramps smoothly
        // up through 32 -> 64 -> 128 -> 256 instead of getting stuck on T(32)/32.
        policy.observe(32, 101.0); // <= 150ms -> ramps 32 -> 64
        assert_eq!(policy.chunk_groups(), 64);
        policy.observe(64, 117.0); // <= 150ms -> ramps 64 -> 128
        assert_eq!(policy.chunk_groups(), 128);
        policy.observe(128, 149.0); // <= 150ms -> ramps 128 -> 256
        assert_eq!(policy.chunk_groups(), 256);

        // Entering heavy foreground shrinks one step and detects a single-pixel
        // tail-latency floor rather than spiraling to MIN_GROUPS.
        policy.observe(256, 260.0); // > 200ms -> tries 128
        assert_eq!(policy.chunk_groups(), 128);
        assert_eq!(policy.max_in_flight(10.0), HEAVY_IN_FLIGHT_LIMIT);
        policy.observe(128, 220.0); // dropped <25% (tail floor!) and prev 260ms <= 300ms -> restores 256
        assert_eq!(policy.chunk_groups(), 256);
        // Entering an even heavier region (> 300ms soft cap) overrides the old tail floor.
        policy.observe(256, 330.0);
        assert_eq!(policy.chunk_groups(), 128);
        assert!(!policy.should_wait(1, 280.0, 100.0, 280.0));
        assert!(policy.should_wait(2, 560.0, 100.0, 280.0));

        // Fast pass with a single host-jitter spike still reports avg_rate <= TARGET_MS
        // so warm frames return to the zero-overhead unpaced path.
        let mut fast_jitter = PacerPolicy::new(&cold, reflection_cold_ms(8), DISPATCH_TARGET_MS, MIN_GROUPS, 512);
        fast_jitter.observe(32, 12.0); // host hiccup on one chunk -> worst_rate = 0.375
        let reported = fast_jitter.reported_rate(80.0, 64_800);
        assert!(reported * 64_800.0 <= TARGET_MS);

        // Watchdog safety (> TARGET_MS) always shrinks regardless of tail floor.
        let mut slow_gpu = PacerPolicy::new(&cold, reflection_cold_ms(8), DISPATCH_TARGET_MS, MIN_GROUPS, 512);
        slow_gpu.observe(32, 450.0); // > TARGET_MS -> immediately shrinks to MIN_GROUPS
        assert_eq!(slow_gpu.chunk_groups(), MIN_GROUPS);
        assert!(slow_gpu.should_wait(1, 350.0, 50.0, 350.0));

        // Linear compute-bound pass (e.g. M2 Pro GI at 120 groups = 125ms) halves to 64
        // and stabilizes without oscillating back up to 120.
        let mut gi_m2 = PacerPolicy::new(&cold, GI_COLD_MS, PACED_CHUNK_TARGET_MS, MIN_GROUPS, 120);
        assert_eq!(gi_m2.chunk_groups(), 120);
        gi_m2.observe(120, 125.0);
        assert_eq!(gi_m2.chunk_groups(), 64);
        gi_m2.observe(64, 62.0); // dropped >25% and <= 100ms -> sets ramp_ceiling=64, holds steady
        assert_eq!(gi_m2.chunk_groups(), 64);

        // Warm fast scene keeps full 512-group dispatches with zero unnecessary splits.
        let warm_fast = Budget::default();
        warm_fast.update(0.02);
        let fast_policy = PacerPolicy::new(&warm_fast, reflection_cold_ms(8), DISPATCH_TARGET_MS, MIN_GROUPS, 512);
        assert_eq!(fast_policy.chunk_groups(), 512);
    }

    #[test]
    fn camera_evaluation_pacer_bounds_cold_heavy_and_ramps_fast_bins() {
        // Cold 1-sample material bin starts at a bounded probe (~1024 groups),
        // not an unsplit 32,400-group 1080p launch.
        let cold_1 = PacerPolicy::new_with_rate(
            None,
            camera_evaluation_pacer_cold_ms(1, false),
            PACED_CHUNK_TARGET_MS,
            1,
            32_400,
            true,
        );
        assert_eq!(cold_1.chunk_groups(), 1024);

        // Cold 8-sample material bin starts smaller; ray refraction starts at 1 group.
        let cold_8 = PacerPolicy::new_with_rate(
            None,
            camera_evaluation_pacer_cold_ms(8, false),
            PACED_CHUNK_TARGET_MS,
            1,
            32_400,
            true,
        );
        assert_eq!(cold_8.chunk_groups(), 256);
        let cold_refract = PacerPolicy::new_with_rate(
            None,
            camera_evaluation_pacer_cold_ms(1, true),
            PACED_CHUNK_TARGET_MS,
            1,
            32_400,
            true,
        );
        assert_eq!(cold_refract.chunk_groups(), 1);

        // Fast homogeneous bin (0.8 ms for 1024 groups) calibrates immediately
        // and ramps 4x so cold frames finish quickly and warm frames go unpaced.
        let mut fast = cold_1.clone();
        fast.observe(1024, 0.8);
        assert_eq!(fast.chunk_groups(), 4096);
        fast.observe(4096, 3.2);
        assert_eq!(fast.chunk_groups(), 16_384);
        assert!(fast.reported_rate(16.0, 19_866) * 19_866.0 <= TARGET_MS);

        // Heavy bin (~750 ms total at 1080p: 23.5 ms for 1024 groups) grows to
        // ~4096 groups (~94 ms/chunk) and caps in-flight concurrency at 2.
        let mut heavy = cold_1.clone();
        heavy.observe(1024, 23.5);
        assert_eq!(heavy.chunk_groups(), 4096);
        heavy.observe(4096, 94.0);
        assert_eq!(heavy.chunk_groups(), 4096);
        assert_eq!(heavy.max_in_flight(94.0), HEAVY_IN_FLIGHT_LIMIT);

        // Extreme 5-second shader (153 ms for 1024 groups) halves immediately
        // to 512 groups (~76 ms/chunk) and holds steady without oscillating.
        let mut extreme = cold_1;
        extreme.observe(1024, 153.0);
        assert_eq!(extreme.chunk_groups(), 512);
        extreme.observe(512, 76.0);
        assert_eq!(extreme.chunk_groups(), 512);
    }

    #[test]
    fn intra_frame_feedback_exposes_live_rates_and_empty_bins_without_polluting_rejected_frames() {
        let measured_bin = Budget::default();
        let empty_bin = Budget::default();
        let mut rejected = Feedback::default();
        rejected.observe(&measured_bin, 0.025);
        rejected.observe_empty(&empty_bin);
        assert_eq!(rejected.effective_rate(&measured_bin), Some(0.025));
        assert!(rejected.is_observed_empty(&empty_bin));
        assert!(!measured_bin.measured());
        assert!(!empty_bin.observed_empty());
        drop(rejected);
        assert!(!measured_bin.measured());
        assert!(!empty_bin.observed_empty());

        let mut accepted = Feedback::default();
        accepted.observe(&measured_bin, 0.025);
        accepted.observe_empty(&empty_bin);
        accepted.accept();
        assert_eq!(measured_bin.unit_ms(0.01), 0.025);
        assert!(empty_bin.observed_empty());
        assert!(!empty_bin.measured());

        // Later real measurement clears observed_empty and publishes the rate.
        let mut later = Feedback::default();
        later.observe(&empty_bin, 0.04);
        later.observe_empty(&empty_bin);
        later.accept();
        assert!(empty_bin.measured());
        assert!(!empty_bin.observed_empty());
        assert_eq!(empty_bin.unit_ms(0.01), 0.04);
    }

    #[test]
    fn slow_grouped_beauty_submission_reduces_the_next_batch() {
        let work = Work::new(64, Budget::default(), GI_COLD_MS, false, |_| Vec::new())
            .with_ceiling_hint(Budget::default(), 16., 8192);
        let mut policy = work.level_policy(Some(1.), 64, Some(192));
        assert!(!policy.exceeds_submission(128, 64));
        policy.observe(192, 350.);
        assert!(!policy.exceeds_submission(64, 64));
        assert!(policy.exceeds_submission(128, 64));
        policy.observe(128, 280.);
        assert!(policy.exceeds_submission(64, 64));
    }

    #[test]
    fn pilot_limits_submissions_even_when_tiles_already_fit() {
        let pilot = Budget::default();
        let work = Work::new(64, Budget::default(), GI_COLD_MS, false, |_| Vec::new())
            .with_ceiling_hint(pilot.clone(), 16., 8192);
        let mut segments = crate::command_finish::Segments::default();
        let feedback = segments.raster_feedback.get_or_insert_with(Feedback::default);
        feedback.observe(&pilot, DISPATCH_TARGET_MS / (128. * 16.));
        assert_eq!(work.group_limits(&segments), (64, Some(128)));
        segments.raster_feedback.as_mut().unwrap().observe(&work.budget, DISPATCH_TARGET_MS / 256.);
        assert_eq!(work.group_limits(&segments), (64, Some(256)));
        segments.raster_feedback.as_mut().unwrap().observe(&work.budget, DISPATCH_TARGET_MS / 32.);
        assert_eq!(work.group_limits(&segments), (32, Some(32)));
        // A discarded attempt cannot change the next frame.
        let segments = crate::command_finish::Segments::default();
        assert!(!work.budget.measured());
        work.budget.update(TARGET_MS / 8192.);
        assert_eq!(work.group_limits(&segments), (64, None));
    }

    #[test]
    fn beauty_peak_covers_all_chunk_sizes_but_excludes_previous_pass() {
        let mut policy = PacerPolicy::new_with_rate(Some(8.), GI_COLD_MS,
            PACED_CHUNK_TARGET_MS, MIN_GROUPS, 128, false);
        policy.beauty_peak = Some(0.);
        policy.observe(64, 128.);
        policy.observe(16, 8.);
        assert_eq!(policy.reported_rate(512., 1024), 2.);
        assert_eq!(policy.reported_rate(256., 1024), 0.25);
    }

    #[test]
    fn separate_beauty_uses_completed_pass_after_cold_pilot() {
        let pilot = Budget::default();
        let work = Work::new(120, Budget::default(), GI_COLD_MS, true, |_| Vec::new())
            .with_ceiling_hint(pilot.clone(), 16., 8192);
        let mut segments = crate::command_finish::Segments::default();
        pilot.update(PACED_CHUNK_TARGET_MS / (32. * 16.));
        assert_eq!(work.group_limits(&segments), (32, None));
        segments.raster_feedback.get_or_insert_with(Feedback::default)
            .observe(&work.budget, PACED_CHUNK_TARGET_MS / 128.);
        segments.raster_feedback.take().unwrap().accept();
        assert_eq!(work.group_limits(&segments), (120, None));
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn warm_adaptive_pass_submits_before_its_final_chunk() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        let shader = r.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage,read_write> count: atomic<u32>; @compute @workgroup_size(1) fn main() { atomicAdd(&count, 1u); }".into()),
        });
        let pipeline = r.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &shader, entry_point: Some("main"),
            compilation_options: Default::default(), cache: None,
        });
        let buffer = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 4, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
        });
        let budget = Budget::default();
        let groups = 256;
        budget.update((TARGET_MS + DISPATCH_TARGET_MS) / (2. * f64::from(groups)));
        let work = Work::adaptive(groups, groups, budget, reflection_cold_ms(1), false, move |_, offset, limit, _| {
            let n = limit.min(groups - offset);
            (n > 0).then(|| AdaptiveChunk {
                weight: 1,
                dispatch: crate::graph::Dispatch::new(&pipeline, bind.clone(), [n, 1, 1]),
                next_range: 0, next_offset: offset + n, phase_boundary: false, repeats_pixels: false,
            })
        });
        let mut segments = crate::command_finish::Segments::default();
        segments.begin(true);
        let mut encoder = segments.encoder(&r, None);
        let before = crate::command_finish::submission_count();
        work.encode(&r, &mut encoder, &mut segments, "warm adaptive", false)?;
        assert!(crate::command_finish::submission_count() > before);
        r.wait(Some(crate::command_finish::Segments::submit(&r.queue, encoder)))?;
        Ok(())
    }

    #[test]
    fn queued_chunks_do_not_charge_the_same_wait_twice() {
        use std::time::Duration;
        let start = Instant::now();
        let policy = PacerPolicy::new(&Budget::default(), 1., 100., MIN_GROUPS, 1024);
        let mut pacer = LivePacer::new_at("test", policy, start);
        let groups = pacer.chunk_groups();
        let estimate = f64::from(groups) * pacer.estimate_rate();
        for _ in 0..2 {
            pacer.record_submitted(groups, estimate);
        }
        let first = start + Duration::from_millis(90);
        pacer.complete_item_at(groups, estimate, start, first);
        pacer.complete_item_at(groups, estimate, start, first + Duration::from_millis(90));
        assert_eq!(pacer.chunk_groups(), groups);
    }

    #[test]
    fn coalesced_completions_do_not_trigger_speculative_growth() {
        let start = Instant::now();
        let policy = PacerPolicy::new(&Budget::default(), 1., 100., MIN_GROUPS, 1024);
        let mut pacer = LivePacer::new_at("reflections", policy, start);
        let groups = pacer.chunk_groups();
        let retired = start + std::time::Duration::from_millis(95);
        let estimate = f64::from(groups) * pacer.estimate_rate();
        pacer.record_submitted(groups, estimate);
        pacer.record_submitted(groups, estimate);
        for offset in [0, 1] {
            pacer.complete_item_at(groups, estimate, start + std::time::Duration::from_millis(offset), retired);
        }
        assert!(pacer.chunk_groups() <= groups);
    }

    #[test]
    fn gi_pacer_excludes_preceding_submission_wait_from_next_frame_budget() -> anyhow::Result<()> {
        use std::time::Duration;

        let budget = Budget::default();
        let policy = PacerPolicy::new(&budget, GI_COLD_MS, PACED_CHUNK_TARGET_MS, MIN_GROUPS, 120);
        let t0 = Instant::now();
        let mut pacer = LivePacer::new_at("gi beauty", policy, t0);
        let mut segments = crate::command_finish::Segments::default();

        // Preceding submission wait exceeds TARGET_MS (500 ms > 400 ms).
        let predecessor_wait_ms = TARGET_MS + 100.;
        let t_after_drain = t0 + Duration::from_secs_f64(predecessor_wait_ms / 1000.);
        let mut drain_calls = 0usize;
        pacer.flush_initial_with(|| { drain_calls += 1; Ok(()) }, || t_after_drain)?;
        assert_eq!(drain_calls, 1);

        // Subsequent calls in the same pass must not re-drain or shift pass_started forward.
        let t_mid_pass = t_after_drain + Duration::from_millis(25);
        pacer.flush_initial_with(|| { drain_calls += 1; Ok(()) }, || t_mid_pass)?;
        assert_eq!(drain_calls, 1);

        // GI work itself finishes in 50 ms across 8 x 120 = 960 groups (well below TARGET_MS).
        let chunk_groups = 120u32;
        let chunk_durations_ms = [15u64, 5, 5, 5, 5, 5, 5, 5];
        let total_groups: u32 = chunk_groups * chunk_durations_ms.len() as u32;
        let gi_total_ms: f64 = chunk_durations_ms.iter().map(|&ms| ms as f64).sum();
        assert!(predecessor_wait_ms > TARGET_MS);
        assert!(gi_total_ms < TARGET_MS);

        let mut cursor = t_after_drain;
        for &dur_ms in &chunk_durations_ms {
            let est_ms = f64::from(chunk_groups) * pacer.estimate_rate();
            pacer.record_submitted(chunk_groups, est_ms);
            let retired = cursor + Duration::from_millis(dur_ms);
            pacer.complete_item_at(chunk_groups, est_ms, cursor, retired);
            cursor = retired;
        }

        let pass_wall_ms = pacer.finish_at(cursor, &budget, &mut segments);
        assert!((pass_wall_ms - gi_total_ms).abs() < 1e-6,
            "expected GI pass_wall_ms={gi_total_ms}, got {pass_wall_ms}");
        assert!(pass_wall_ms <= TARGET_MS);

        // Without resetting pass_started, the inflated 550 ms interval would trap warm frames.
        let inflated_rate = pacer.policy.reported_rate(predecessor_wait_ms + gi_total_ms, u64::from(total_groups));
        assert!(inflated_rate * f64::from(total_groups) > TARGET_MS);

        // Next-frame feedback reflects only the 50 ms GI interval so warm frames leave the pacer.
        let expected_rate = gi_total_ms / f64::from(total_groups);
        let live_rate = segments.effective_budget_rate(&budget).expect("intra-frame GI feedback");
        assert!((live_rate - expected_rate).abs() < 1e-9);
        segments.raster_feedback.take().expect("GI feedback").accept();
        assert!(budget.measured());
        let next_frame_unit_ms = budget.unit_ms(GI_COLD_MS);
        assert!((next_frame_unit_ms - expected_rate).abs() < 1e-9);
        assert!(f64::from(total_groups) * next_frame_unit_ms <= TARGET_MS);
        Ok(())
    }
}
