//! Named diagnostic spans plus a separate internal scheduling interval.
use std::io::Write as _;
use crate::constants;

const _: () = assert!(constants::GPU_SPANS.len() <= u128::BITS as usize);

pub(crate) fn count() -> u32 {
    sample_query() + 2
}

/// Internal counters never contribute to additive diagnostic span totals.
pub(crate) fn sample_query() -> u32 {
    constants::GPU_SPANS.len() as u32 * 2
}

pub(crate) fn boundary(r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, queries: &wgpu::QuerySet, index: u32) {
    if r.adapter_info.backend == wgpu::Backend::Metal {
        r.timestamp_marker.get_or_init(|| Marker::new(r)).encode(encoder, queries, index);
    } else if r.device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS) {
        encoder.write_timestamp(queries, index);
    } else {
        drop(encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sample scheduling boundary"),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: queries,
                beginning_of_pass_write_index: Some(index),
                end_of_pass_write_index: None,
            }),
        }));
    }
}
pub(crate) fn query(name: &str) -> u32 {
    constants::GPU_SPANS
        .iter()
        .position(|&span| span == name)
        .expect("unregistered GPU timing span") as u32
        * 2
}

/// Each written pair has an aligned resolve destination; one exposure copy
/// transfers the retained results without per-span staging copies.
pub(crate) fn resolve_stride() -> u64 {
    u64::from(count() / 2 + 1) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT
}
pub(crate) fn resolve_offset(sample: usize, query: u32) -> u64 {
    debug_assert_eq!(query % 2, 0);
    sample as u64 * resolve_stride() + u64::from(query / 2) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT
}
/// A group can begin and end in different query sets. Each endpoint needs an
/// aligned destination; singleton groups resolve the ordinary adjacent pair.
pub(crate) fn group_end_offset(sample: usize) -> u64 {
    resolve_offset(sample, sample_query()) + wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT
}

pub(crate) fn mask(name: &str) -> u128 {
    1 << (query(name) / 2)
}

pub(crate) fn path_detail(name: &str) -> bool {
    name.starts_with("queue round ") || name.starts_with("pack round ")
        || name.starts_with("profile stage ") || name.starts_with("after stage ")
        || matches!(name, "queue tail" | "check terminations" | "position visibility")
}

pub(crate) struct ExposureSpans {
    totals: [f64; constants::GPU_SPANS.len()],
    worst: [Option<f64>; constants::GPU_SPANS.len()],
    missing: u128,
}

impl Default for ExposureSpans {
    fn default() -> Self {
        Self { totals: [0.; constants::GPU_SPANS.len()], worst: [None; constants::GPU_SPANS.len()], missing: 0 }
    }
}

impl ExposureSpans {
    pub(crate) fn record(&mut self, name: &str, sample: u128, ms: Option<f64>) {
        let index = (query(name) / 2) as usize;
        let derived = path_detail(name) && sample & mask("path") == 0;
        if let Some(ms) = ms {
            self.totals[index] += ms;
            self.worst[index] = Some(self.worst[index].unwrap_or(ms).max(ms));
            if derived { self.totals[(query("path") / 2) as usize] += ms; }
        } else {
            self.missing |= mask(name);
            if derived { self.missing |= mask("path"); }
        }
    }

    pub(crate) fn finish(self) -> (Vec<Option<f64>>, Vec<(&'static str, f64)>) {
        let mut history = self.worst.to_vec();
        let mut totals = Vec::new();
        for (index, &name) in constants::GPU_SPANS.iter().enumerate() {
            if self.missing & (1 << index) == 0 {
                totals.push((name, self.totals[index]));
            } else {
                history[index] = None;
            }
        }
        (history, totals)
    }
}

pub(crate) fn top_level_ms(spans: &[(&str, f64)]) -> Option<f64> {
    let top = spans.iter().filter(|(name, _)| !path_detail(name));
    let expected = constants::GPU_SPANS.iter().filter(|name| !path_detail(name)).count();
    (spans.len() == constants::GPU_SPANS.len() || top.clone().count() == expected)
        .then(|| top.map(|(_, ms)| ms).sum())
}

pub(crate) fn spans_complete(spans: &[(&str, f64)]) -> bool {
    spans.len() == constants::GPU_SPANS.len()
}

pub(crate) fn spans(mask: u128) -> impl Iterator<Item = &'static str> {
    constants::GPU_SPANS
        .iter()
        .copied()
        .enumerate()
        .filter_map(move |(index, name)| (mask & (1 << index) != 0).then_some(name))
}

/// Zero is an unwritten counter, not a zero-cost pass. Equal nonzero samples
/// are valid for work shorter than the timestamp counter's resolution.
pub(crate) fn elapsed_ms(begin: u64, end: u64, period: f32) -> Option<f64> {
    if !period.is_finite() || period <= 0. || begin == 0 || end == u64::MAX || begin == u64::MAX {
        return None;
    }
    Some(end.checked_sub(begin)? as f64 * period as f64 / 1e6)
}

/// A mapped readback range is only as aligned as its driver allocation (4 bytes
/// on AMD's proprietary Vulkan driver); read a 64-bit timestamp pair without
/// assuming 8-byte alignment.
pub(crate) fn read_pair(bytes: &[u8]) -> [u64; 2] {
    bytemuck::pod_read_unaligned(&bytes[..16])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_span_is_unknown_in_both_sample_orders() {
        let name = "queue tail";
        let index = (query(name) / 2) as usize;
        let bad = elapsed_ms(u64::MAX, 42, 1.);
        let good = elapsed_ms(1, 42, 1.);
        for samples in [[bad, good], [good, bad]] {
            for enclosing in [false, true] {
                let mut spans = ExposureSpans::default();
                let sample = mask(name) | if enclosing { mask("path") } else { 0 };
                for ms in samples {
                    spans.record(name, sample, ms);
                    if enclosing { spans.record("path", sample, Some(2.)); }
                }
                let (history, report) = spans.finish();
                assert_eq!(history[index], None);
                assert!(report.iter().all(|(span, ms)| *span != name && ms.is_finite()));
                assert_eq!(top_level_ms(&report), enclosing.then_some(4.));
                assert_eq!(spans_complete(&report), false);
                assert_eq!(report.iter().find(|(span, _)| *span == "path").map(|s| s.1), enclosing.then_some(4.));
            }
        }
    }

    #[test]
    fn spans_complete_keeps_partial_stage_instrumentation_and_rejects_any_missing_span() {
        let mut complete = ExposureSpans::default();
        let mask = mask("forward") | mask("resolve");
        complete.record("forward", mask, Some(1.5));
        complete.record("resolve", mask, Some(0.5));
        let (_, report) = complete.finish();
        assert!(spans_complete(&report));
        assert_eq!(top_level_ms(&report), Some(2.0));

        let mut missing_top = ExposureSpans::default();
        missing_top.record("forward", mask, None);
        missing_top.record("resolve", mask, Some(0.5));
        let (_, report) = missing_top.finish();
        assert!(!spans_complete(&report));
        assert_eq!(top_level_ms(&report), None);

        let mut missing_detail = ExposureSpans::default();
        let path_mask = super::mask("path") | super::mask("queue tail");
        missing_detail.record("path", path_mask, Some(5.0));
        missing_detail.record("queue tail", path_mask, None);
        let (_, report) = missing_detail.finish();
        assert!(!spans_complete(&report));
        assert_eq!(top_level_ms(&report), Some(5.0));
    }

    #[test]
    fn missing_or_reversed_timestamps_are_not_free_work() {
        assert_eq!(super::elapsed_ms(1, 2, f32::NAN), None);
        assert_eq!(super::elapsed_ms(0, 0, 1.), None);
        assert_eq!(super::elapsed_ms(0, 20, 1.), None);
        assert_eq!(super::elapsed_ms(20, 0, 1.), None);
        assert_eq!(super::elapsed_ms(20, 19, 1.), None);
        assert_eq!(super::elapsed_ms(20, u64::MAX, 1.), None);
        assert_eq!(super::elapsed_ms(u64::MAX, u64::MAX, 1.), None);
        assert_eq!(super::elapsed_ms(20, 20, 1.), Some(0.));
        assert_eq!(super::elapsed_ms(20, 1_000_020, 2.), Some(2.));
    }

    #[test]
    fn read_pair_handles_four_byte_aligned_mapped_ranges() {
        let mut backing = [0u64; 4];
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut backing);
        let unaligned = &mut bytes[4..20];
        assert_eq!((unaligned.as_ptr() as usize) % 8, 4);
        unaligned[..8].copy_from_slice(&123u64.to_ne_bytes());
        unaligned[8..16].copy_from_slice(&456u64.to_ne_bytes());
        assert_eq!(super::read_pair(unaligned), [123, 456]);
    }
}

/// Metal does not reliably sample empty compute passes or standalone blits.
/// A single real store gives a boundary marker for work spanning several views.
/// Lazily shared per renderer; its scratch value has no rendering meaning.
#[derive(Clone)]
pub(crate) struct Marker {
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
}
impl Marker {
    pub(crate) fn new(r: &crate::Renderer) -> Self {
        let device = &r.device;
        let shader=shader_module(device,wgpu::ShaderModuleDescriptor {
            label: Some("timestamp boundary marker"),
            source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage,read_write> marker:u32; @compute @workgroup_size(1) fn main() {marker=0u;}".into()),
        });
        // Through the shared compiler, like every other pipeline: counted, timed and announced there.
        let pipeline = r.compiler.compute_cached(&wgpu::ComputePipelineDescriptor {
            label: Some("timestamp boundary marker"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp marker scratch"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scratch.as_entire_binding(),
            }],
        });
        Self { pipeline, bind }
    }
    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queries: &wgpu::QuerySet,
        index: u32,
    ) {
        self.encode_timestamps(encoder, wgpu::ComputePassTimestampWrites {
            query_set: queries,
            beginning_of_pass_write_index: Some(index),
            end_of_pass_write_index: None,
        });
    }
    pub(crate) fn encode_timestamps(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: wgpu::ComputePassTimestampWrites<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("timestamp boundary marker"),
            timestamp_writes: Some(timestamps),
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

/// Process-local creation receipts. Concurrent durations overlap; retain every
/// call rather than collapsing repeated labels or mixing Slang with driver JIT.
#[derive(Clone, serde::Serialize)]
pub(crate) struct Creation {
    #[serde(skip)]
    device: u64,
    pub(crate) label: String,
    pub(crate) kind: &'static str,
    slang_ms: f64,
    driver_ms: f64,
    /// Receipts are taken as the work returns; its interval ends there.
    #[serde(skip)]
    end: std::time::Instant,
}
static CREATIONS: std::sync::Mutex<Vec<Creation>> = std::sync::Mutex::new(Vec::new());
// Device ids are unique among live devices only because every Renderer opens
// its device from one process-wide wgpu instance (Renderer::create).
fn device_id(device: &wgpu::Device) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hash=std::collections::hash_map::DefaultHasher::new();
    device.hash(&mut hash);
    hash.finish()
}
pub(crate) fn creation(device: &wgpu::Device, label: &str, kind: &'static str, slang_ms: f64, driver_ms: f64) {
    CREATIONS.lock().unwrap().push(Creation {device:device_id(device),label:label.into(),kind,slang_ms,driver_ms,end:std::time::Instant::now()});
}
pub(crate) fn creations(device: &wgpu::Device) -> Vec<Creation> {
    let id=device_id(device);
    CREATIONS.lock().unwrap().iter().filter(|c|c.device==id).cloned().collect()
}
pub(crate) fn shader_module(device: &wgpu::Device, descriptor: wgpu::ShaderModuleDescriptor<'_>) -> wgpu::ShaderModule {
    let start=std::time::Instant::now();
    let label=descriptor.label.unwrap_or("shader module").to_owned();
    let _event=vork_slang::progress::announce("shader module",&label);
    let module=device.create_shader_module(descriptor);
    creation(device,&label,"shader module",0.,start.elapsed().as_secs_f64()*1000.);
    module
}

pub(crate) fn forget(device: &wgpu::Device) {
    crate::setup_audit::forget(device);
    let id=device_id(device);
    CREATIONS.lock().unwrap().retain(|c|c.device!=id);
    cache_saves().retain(|s|s.device!=id);
}

/// One step of saving a device's pipeline cache (`pipelines::Compiler::save`). Saves run on the
/// cache persistence worker, beside or between renders. A step is logged when it begins, so a
/// render's stage breakdown counts the part that overlapped it even while the step is still
/// running; once finished, it is reported once, by the next render report on its device
/// (`pipeline_cache_saves`).
#[derive(Clone, serde::Serialize)]
pub(crate) struct CacheSave {
    #[serde(skip)]
    device: u64,
    #[serde(skip)]
    id: u64,
    /// `serialize`: the driver hands over its cache. `publish`: an entry is written to the disk store.
    step: &'static str,
    /// `pipeline` (the driver's cache), `pipeline-keys` (the known-key ledger) or `shader-warm`.
    entry: &'static str,
    ms: f64,
    bytes: usize,
    /// False when the step produced nothing: the driver gave no data, or the store refused or failed the write.
    done: bool,
    #[serde(skip)]
    start: std::time::Instant,
    /// None while the step runs.
    #[serde(skip)]
    end: Option<std::time::Instant>,
}
static CACHE_SAVES: std::sync::Mutex<Vec<CacheSave>> = std::sync::Mutex::new(Vec::new());
fn cache_saves() -> std::sync::MutexGuard<'static, Vec<CacheSave>> {
    CACHE_SAVES.lock().unwrap_or_else(|poison| poison.into_inner())
}
/// A running save step; `finish` it with what it produced. Dropped unfinished (its work
/// panicked), it ends there having produced nothing.
pub(crate) struct CacheSaveStep(u64);
pub(crate) fn begin_cache_save(device: &wgpu::Device, step: &'static str, entry: &'static str) -> CacheSaveStep {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    cache_saves().push(CacheSave { device: device_id(device), id, step, entry, ms: 0., bytes: 0, done: false, start: std::time::Instant::now(), end: None });
    CacheSaveStep(id)
}
impl CacheSaveStep {
    pub(crate) fn finish(self, bytes: usize, done: bool) {
        self.end(bytes, done);
    }
    fn end(&self, bytes: usize, done: bool) {
        let end = std::time::Instant::now();
        // A step of a forgotten device is no longer logged.
        if let Some(save) = cache_saves().iter_mut().find(|save| save.id == self.0 && save.end.is_none()) {
            (save.ms, save.bytes, save.done, save.end) = ((end - save.start).as_secs_f64() * 1000., bytes, done, Some(end));
        }
    }
}
impl Drop for CacheSaveStep {
    fn drop(&mut self) { self.end(0, false); }
}
/// The device's finished save steps that no report has carried yet.
fn take_finished(log: &mut Vec<CacheSave>, device: u64) -> Vec<CacheSave> {
    let (taken, kept): (Vec<_>, Vec<_>) = std::mem::take(log).into_iter().partition(|save| save.device == device && save.end.is_some());
    *log = kept;
    taken
}

/// Host intervals spent encoding and writing delivered frames: image-file
/// compression and writes, and handing frames to or finishing video encoders.
/// Bounded like the Slang pass timeline; renders read their own wall interval.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputStage {
    ImageEncode,
    ImageWrite,
    Other,
}
struct OutputInterval {
    start: std::time::Instant,
    end: std::time::Instant,
    stage: OutputStage,
}
struct EncodeLog { intervals: Vec<OutputInterval>, dropped_before: Option<std::time::Instant> }
static ENCODE: std::sync::Mutex<EncodeLog> = std::sync::Mutex::new(EncodeLog { intervals: Vec::new(), dropped_before: None });
const ENCODE_CAPACITY: usize = 1 << 16;

pub(crate) fn encoded(start: std::time::Instant) {
    output_interval(OutputStage::Other, start);
}

pub(crate) fn output_interval(stage: OutputStage, start: std::time::Instant) {
    let end = std::time::Instant::now();
    let mut log = ENCODE.lock().unwrap_or_else(|poison| poison.into_inner());
    if log.intervals.len() >= ENCODE_CAPACITY {
        let last = log.intervals.drain(..ENCODE_CAPACITY / 2).map(|interval| interval.end).max();
        log.dropped_before = log.dropped_before.max(last);
    }
    log.intervals.push(OutputInterval { start, end, stage });
}

/// Wall time covered by the union of intervals clipped to `[start, end]`, the
/// summed (busy) duration of the clipped intervals, and their count.
fn coverage(mut intervals: Vec<(std::time::Instant, std::time::Instant)>, start: std::time::Instant, end: std::time::Instant) -> serde_json::Value {
    intervals.retain(|&(s, e)| s < end && e > start);
    for interval in &mut intervals { *interval = (interval.0.max(start), interval.1.min(end)); }
    intervals.sort();
    // `+ 0.` turns the empty sum's -0.0 into 0.
    let busy: f64 = intervals.iter().map(|(s, e)| (*e - *s).as_secs_f64()).sum::<f64>() + 0.;
    let (mut wall, mut cursor) = (0., start);
    for &(s, e) in &intervals {
        let s = s.max(cursor);
        if e > s { wall += (e - s).as_secs_f64(); cursor = e; }
    }
    serde_json::json!({"wall_ms": wall * 1000., "busy_ms": busy * 1000., "count": intervals.len()})
}

pub(crate) fn session_compiler(start: std::time::Instant, end: std::time::Instant) -> serde_json::Value {
    use vork_slang::progress::{Pass, request_passes};
    let (passes, truncated) = request_passes(start, end);
    let work = |kind| {
        let intervals = passes.iter().filter(|p| p.0 == kind).map(|&(_, s, e)| (s, e)).collect();
        coverage(intervals, start, end)
    };
    serde_json::json!({
        "slang_front_end": work(Pass::FrontEnd),
        "slang_code_generation": work(Pass::CodeGeneration),
        "artifact_cache_hits": passes.iter().filter(|p| p.0 == Pass::ArtifactCacheHit).count(),
        "truncated": truncated,
    })
}

/// Per-render host and GPU totals the stage breakdown cannot read from the timelines.
pub(crate) struct StageTotals {
    pub(crate) setup_ms: f64,
    pub(crate) first_frame_ms: f64,
    pub(crate) frames_ms: f64,
    pub(crate) gpu_spans_ms: Vec<(&'static str, f64)>,
    pub(crate) gpu_pass_complete: bool,
    pub(crate) denoise_busy_ms: f64,
    pub(crate) denoise_wait_ms: f64,
}

/// Where one render's wall time went (`stages` in every render report). Each
/// compile and encode stage is the union of its intervals inside this render's
/// wall interval (`wall_ms`) beside their summed duration (`busy_ms`): workers
/// overlap one another and the frame loop, so stages do not add up to the wall.
/// Slang and encode intervals are process-wide; another render running
/// concurrently in the same process would be counted in both. The two
/// pipeline-cache stages are the background save's steps where they overlapped
/// this render, a step still running counted up to `end`. Also returns the
/// device's finished save steps for the report (`pipeline_cache_saves`), taken
/// from the log under the same lock as the stages read it: a step is in exactly
/// one report's list, and each render's stages hold the part inside its interval.
pub(crate) fn stages(device: &wgpu::Device, start: std::time::Instant, end: std::time::Instant, totals: StageTotals) -> (serde_json::Value, Vec<CacheSave>) {
    let (passes, slang_truncated) = vork_slang::progress::passes(start, end);
    let pass = |kind| passes.iter().filter(|p| p.0 == kind).map(|&(_, s, e)| (s, e)).collect();
    let id = device_id(device);
    let driver = CREATIONS.lock().unwrap().iter()
        .filter(|c| c.device == id && c.driver_ms > 0. && matches!(c.kind, "pipeline" | "shader module"))
        .map(|c| (c.end - std::time::Duration::from_secs_f64(c.driver_ms / 1000.), c.end)).collect();
    let (serialize, publish, saves) = {
        let mut log = cache_saves();
        let step = |step: &str| log.iter().filter(|s| s.device == id && s.step == step)
            .map(|s| (s.start, s.end.unwrap_or(end))).collect::<Vec<_>>();
        let (serialize, publish) = (step("serialize"), step("publish"));
        (serialize, publish, take_finished(&mut log, id))
    };
    let (encode, image_encode, image_write, encode_truncated) = {
        let log = ENCODE.lock().unwrap_or_else(|poison| poison.into_inner());
        let spans = |stage: Option<OutputStage>| {
            log.intervals.iter()
                .filter(|interval| stage.is_none_or(|stage| interval.stage == stage))
                .map(|interval| (interval.start, interval.end))
                .collect()
        };
        (spans(None), spans(Some(OutputStage::ImageEncode)), spans(Some(OutputStage::ImageWrite)),
            log.dropped_before.is_some_and(|dropped| dropped > start))
    };
    let gpu_pass_ms: serde_json::Map<_, _> = totals.gpu_spans_ms.iter()
        .filter(|(_, ms)| *ms > 0.).map(|(name, ms)| ((*name).to_owned(), (*ms).into())).collect();
    let gpu_pass_complete = totals.gpu_pass_complete && spans_complete(&totals.gpu_spans_ms);
    (serde_json::json!({
        "version": 1,
        "wall_ms": (end - start).as_secs_f64() * 1000.,
        "setup_ms": totals.setup_ms,
        "first_frame_ms": totals.first_frame_ms,
        "frames_ms": totals.frames_ms,
        "slang_front_end": coverage(pass(vork_slang::progress::Pass::FrontEnd), start, end),
        "slang_code_generation": coverage(pass(vork_slang::progress::Pass::CodeGeneration), start, end),
        "driver_pipeline": coverage(driver, start, end),
        "pipeline_cache_serialize": coverage(serialize, start, end),
        "pipeline_cache_publish": coverage(publish, start, end),
        "gpu_ms": top_level_ms(&totals.gpu_spans_ms),
        "gpu_pass_ms": gpu_pass_ms,
        "gpu_pass_complete": gpu_pass_complete,
        "denoise": {"busy_ms": totals.denoise_busy_ms, "wait_ms": totals.denoise_wait_ms},
        "encode": coverage(encode, start, end),
        "image_encode": coverage(image_encode, start, end),
        "image_write": coverage(image_write, start, end),
        "truncated": slang_truncated || encode_truncated,
    }), saves)
}

#[cfg(test)]
mod stage_tests {
    use std::time::{Duration, Instant};
    #[test]
    fn coverage_unions_overlaps_clips_to_the_window_and_keeps_busy_time() {
        let t = Instant::now();
        let ms = |n: u64| t + Duration::from_millis(n);
        // [0,10] and [5,15] overlap; [20,30] is disjoint; [40,60] is clipped at 50; [70,80] is outside.
        let value = super::coverage(vec![(ms(20), ms(30)), (ms(0), ms(10)), (ms(5), ms(15)), (ms(40), ms(60)), (ms(70), ms(80))], ms(0), ms(50));
        let close = |key: &str, expected: f64| assert!((value[key].as_f64().unwrap() - expected).abs() < 1e-6, "{key}: {value}");
        close("wall_ms", 35.);
        close("busy_ms", 40.);
        assert_eq!(value["count"], 4);
        let empty = super::coverage(Vec::new(), ms(0), ms(1));
        assert_eq!(empty["wall_ms"], 0.);
        assert!(empty["busy_ms"].as_f64().unwrap().is_sign_positive(), "empty busy time is 0, not -0: {empty}");
    }

    #[test]
    fn stages_records_gpu_pass_completeness_from_span_coverage() -> anyhow::Result<()> {
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        let t = Instant::now();

        let mut partial_complete = super::ExposureSpans::default();
        let mask = super::mask("forward") | super::mask("resolve");
        partial_complete.record("forward", mask, Some(1.5));
        partial_complete.record("resolve", mask, Some(0.5));
        let (_, complete_spans) = partial_complete.finish();

        let (stages, _) = super::stages(&renderer.device, t, t + Duration::from_millis(2000), super::StageTotals {
            setup_ms: 0.,
            first_frame_ms: 0.,
            frames_ms: 2000.,
            gpu_spans_ms: complete_spans.clone(),
            gpu_pass_complete: true,
            denoise_busy_ms: 0.,
            denoise_wait_ms: 0.,
        });
        assert_eq!(stages["gpu_pass_complete"], true);
        assert_eq!(stages["gpu_ms"], 2.0);
        assert_eq!(stages["gpu_pass_ms"]["forward"], 1.5);
        assert_eq!(stages["gpu_pass_ms"]["resolve"], 0.5);

        let (unobserved, _) = super::stages(&renderer.device, t, t + Duration::from_millis(10), super::StageTotals {
            setup_ms: 0.,
            first_frame_ms: 0.,
            frames_ms: 10.,
            gpu_spans_ms: complete_spans,
            gpu_pass_complete: false,
            denoise_busy_ms: 0.,
            denoise_wait_ms: 0.,
        });
        assert_eq!(unobserved["gpu_pass_complete"], false);

        let mut missing_span = super::ExposureSpans::default();
        missing_span.record("forward", mask, None);
        missing_span.record("resolve", mask, Some(0.5));
        let (_, incomplete_spans) = missing_span.finish();
        let (incomplete, _) = super::stages(&renderer.device, t, t + Duration::from_millis(10), super::StageTotals {
            setup_ms: 0.,
            first_frame_ms: 0.,
            frames_ms: 10.,
            gpu_spans_ms: incomplete_spans,
            gpu_pass_complete: true,
            denoise_busy_ms: 0.,
            denoise_wait_ms: 0.,
        });
        assert_eq!(incomplete["gpu_pass_complete"], false);
        assert!(incomplete["gpu_ms"].is_null());
        assert_eq!(incomplete["gpu_pass_ms"]["resolve"], 0.5);
        Ok(())
    }
}

fn trace_open_enabled() -> bool {
    std::env::var_os("VORK_TRACE_OPEN").is_some()
}

fn trace_open_phase(name: &str, duration: std::time::Duration) {
    let _ = writeln!(std::io::stderr(), "open phase {name}: {:.6}s", duration.as_secs_f64());
}

/// Consecutive wall intervals within one host operation, including time waiting
/// for workers it joins. Nested scopes report their own intervals.
pub(crate) fn open_phases() -> impl FnMut(&str) {
    let mut start = trace_open_enabled().then(std::time::Instant::now);
    move |name| {
        if let Some(last) = &mut start {
            let now = std::time::Instant::now();
            trace_open_phase(name, now - *last);
            *last = now;
        }
    }
}

/// Consecutive wall-clock intervals on the scene installation thread. Worker
/// jobs that run concurrently are charged to the interval in which we wait.
pub(crate) struct InstallStages {
    current: &'static str,
    enclosing: Option<&'static str>,
    since: std::time::Instant,
    trace: bool,
    entries: Vec<(&'static str, f64)>,
}

impl InstallStages {
    pub fn new(start: std::time::Instant, current: &'static str) -> Self {
        let enclosing = vork_slang::progress::install_stage(Some(current));
        Self { current, enclosing, since: start, trace: trace_open_enabled(), entries: Vec::new() }
    }
    fn record(&mut self, now: std::time::Instant) -> f64 {
        let duration = now - self.since;
        if self.trace { trace_open_phase(self.current, duration); }
        let elapsed_ms = duration.as_secs_f64() * 1000.;
        self.entries.push((self.current, elapsed_ms));
        self.since = now;
        elapsed_ms
    }
    /// Start the next stage and return the duration of the previous one in milliseconds.
    pub fn begin(&mut self, next: &'static str) -> f64 {
        let elapsed_ms = self.record(std::time::Instant::now());
        self.current = next;
        vork_slang::progress::install_stage(Some(next));
        elapsed_ms
    }
    pub fn finish(mut self, end: std::time::Instant) -> Vec<(&'static str, f64)> {
        self.record(end);
        std::mem::take(&mut self.entries)
    }
}

impl Drop for InstallStages {
    fn drop(&mut self) {
        vork_slang::progress::install_stage(self.enclosing);
    }
}
