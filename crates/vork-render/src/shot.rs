//! Complete ordered shot rendering, encoding and CPU output delivery.
use std::io::Write as _;
pub(crate) mod export_identity;
mod publication;
pub(crate) use publication::Publication;
pub mod worker;
pub use crate::png_output::Output;
use crate::png_output::{FrameOutputWriter, Outputs};
use crate::{FRAMES_IN_FLIGHT, FrameSlot, InstalledScene, Renderer, constants};
use anyhow::{Context, Result};
use vork_limits::{EXR_FRAME_FIELD, OUTPUT_FRAME_DIGITS};
use crate::failure::{FailureKind, device, panicked, scene as scene_error, setup};

macro_rules! ensure_usage {
    ($condition:expr, $($message:tt)*) => {
        if !$condition { return Err(anyhow::anyhow!($($message)*).context(FailureKind::Usage)); }
    };
}
pub mod view;
pub use view::{VIEW_CAMERA, View};
use std::{
    path::{Path, PathBuf},
    time::Instant,
    sync::Arc,
};
use vork_encode::{Backend, EncodeSettings, Encoder};
use vork_scene::Scene;
/// A still has two coordinates: the instant to sample and the integer used to
/// identify that picture in every destination.
pub(crate) struct Still {
    pub request: vork_time::Request,
    pub index: u32,
    pub time: f32,
}

/// A caller-owned stop flag, also usable through the supervisor's shared mapping.
pub trait StopSignal: Send + Sync {
    fn requested(&self) -> bool;
    /// Session replacement may retire a still before publishing its file.
    fn superseding(&self) -> bool { false }
}
impl StopSignal for std::sync::atomic::AtomicBool {
    fn requested(&self) -> bool { self.load(std::sync::atomic::Ordering::Relaxed) }
}

/// Half-open range in one declared, fixed-seed exposure.
#[derive(serde::Serialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleWindow {
    pub first: usize,
    pub end: usize,
    pub budget: usize,
    /// Override the configured filter for this delivery.
    pub denoise: Option<bool>,
}

/// Output and scheduling values for a shot; structural GPU resources stay installed.
#[derive(Clone)]
pub struct Shot {
    #[cfg(test)]
    pub(crate) test_compute_fault_frames: Vec<u32>,
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) test_settle_after_first_submit: bool,
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) test_variants_pending: Option<Arc<std::sync::Mutex<Vec<(u32, bool)>>>>,
    #[cfg(test)]
    pub(crate) test_provisional_variants: Option<crate::pipelines::VariantCompile>,
    #[cfg(test)]
    pub(crate) test_blas_triangle_limit: Option<std::num::NonZeroU32>,
    /// Finish submitted frames and close output files when requested by the caller.
    pub stop: Option<Arc<dyn StopSignal>>,
    /// Destination for a single display-referred RGBA8 still.
    pub sample_window: Option<SampleWindow>,
    pub reply_pixels: Option<Arc<std::sync::OnceLock<Vec<u8>>>>,
    /// Destination for the same still's object IDs (a session's object_index reply).
    pub reply_ids: Option<Arc<std::sync::OnceLock<ReplyIds>>>,
    pub scene: PathBuf,
    /// Empty selects the built-in control set and every scene-declared AOV.
    pub outputs: Vec<Output>,
    pub out: Vec<vork_scene::v2::OutputDestination>,
    pub at: Option<vork_time::Clock>,
    /// First and last frame index to render (inclusive, absolute; Blender's
    /// frame start/end). None selects the clip's first or last frame.
    pub frame_start: Option<usize>,
    pub frame_end: Option<usize>,
    pub resolution: Option<[u32; 2]>,
    /// Render settings: the profile (None = `std/final`) and explicit values above
    /// it (`settings`), replacing the profile's seed, samples and denoise intent.
    pub profile: Option<vork_scene::Profile>,
    /// Call fields: resolution, fps, seed, samples and denoise.
    pub settings: serde_json::Map<String, serde_json::Value>,
    #[cfg(any(test, feature = "test-support"))]
    pub test_techniques: serde_json::Map<String, serde_json::Value>,
    /// Skip the movie soundtrack while keeping scene audio available to animation.
    pub no_audio: bool,
    /// Write a chunk export identity even when no frame range was supplied.
    pub export_identity: bool,
    /// Build version embedded by the executable driving this render.
    pub build_version: Option<&'static str>,
    pub no_write: bool,
    pub gpu_only: bool,
    pub diagnostics: bool,
    /// Blender ImageFormatSettings.exr_codec; defaults to lossless ZIP (16 scanlines).
    pub exr_codec: crate::ExrCodec,
    /// Bits per component of PNG colour (still and directory frames); defaults to 8.
    pub png_depth: crate::PngDepth,
    /// A kept-alive session's first picture: one sample, no denoise, labelled in the
    /// receipt and the sidecar; never a final output. A one-shot render never sets it.
    pub provisional: bool,
    /// Optional realtime frame budget for interactive raster sessions.
    pub frame_budget: Option<crate::realtime::FrameBudget>,
    /// Per-frame realtime effect overrides selected by the session controller.
    #[doc(hidden)]
    pub realtime_overrides: crate::realtime::RealtimeOverrides,
    /// Selected resolution rung for a downscaled preview under `frame_budget`.
    #[doc(hidden)]
    pub preview_scale: Option<f64>,
    /// A kept-alive session's view camera, drawn instead of a scene camera.
    pub view: Option<View>,
    /// Rewrites loaded content with resolved settings (and the scene file's directory)
    /// before renderer-support validation and the resolution override.
    pub edit: Option<SceneEdit>,
    /// The authored scene document, when a caller holds it in memory (a kept-alive
    /// worker's patched document); `scene` then only names the file for paths and
    /// diagnostics and is not read.
    pub document: Option<Vec<u8>>,
}
/// A caller's scene rewrite, such as a caller-provided content transform.
pub type SceneEdit = fn(&mut vork_scene::Scene) -> Result<()>;

/// Only foreground owners share this handle. A compiler job may need the
/// renderer, but must never be the one to drop it and wait for its own retirement.
pub(crate) struct SessionRenderer(Arc<Renderer>);

impl SessionRenderer {
    fn new(renderer: Renderer) -> Arc<Self> {
        Arc::new(Self(Arc::new(renderer)))
    }
}

impl std::ops::Deref for SessionRenderer {
    type Target = Renderer;
    fn deref(&self) -> &Renderer { &self.0 }
}

impl Drop for SessionRenderer {
    fn drop(&mut self) {
        if Arc::strong_count(&self.0) > 1 && !self.errors.health().session.is_lost() {
            let _ = self.compiler.settle();
        }
    }
}

/// Finished files and their timings, retaining GPU ownership until dropped.
/// Library callers reclaim resources normally. A one-shot process can exit with
/// this value alive after flushing its output, avoiding redundant driver teardown.
/// External video decoders are reaped before a process exit can close their pipes.
/// With hardware video, drop this before std::process::exit/libc exit; only _exit
/// may skip the drop without running driver exit hooks.
pub struct RenderedShot {
    pub report: serde_json::Value,
    installation: Installation,
    // Drop dependent frame and scene resources before the device for library use.
    _encoders: Vec<Encoder>,
    _slots: Vec<FrameSlot>,
    /// None for a 2D canvas: it installs no 3D scene.
    _scene: Option<Box<InstalledScene>>,
    /// A 2D canvas's document and GPU side.
    _canvas: Option<Box<crate::canvas::Kept>>,
    _renderer: Option<Arc<SessionRenderer>>,
    /// The install identity this shot rendered under (delivery shape and resolved settings).
    delivery: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Installation {
    None,
    New,
    Reused,
}

impl Installation {
    fn picture(reused: bool) -> Self {
        if reused { Self::Reused } else { Self::New }
    }
}

/// A world after profile and ordered call overrides, before device-specific
/// denoise selection. Scoped to a single worker publication.
struct AdmittedLook {
    scene: Arc<Scene>,
    call: crate::canvas::LookOverrides,
    notices: crate::warnings::Notices,
    /// The files admission resolved (an asset's own buffers and images), so a render
    /// that reuses this look still refuses an output over one of them.
    files: Option<std::collections::BTreeSet<PathBuf>>,
    /// Source admission can reflect a material. A new delivery installation
    /// inherits those lookups even when the matching CPU look skips reflection.
    compiler: Option<vork_slang::InstalledInputs>,
}
impl AdmittedLook {
    fn new(scene: Arc<Scene>, files: Option<std::collections::BTreeSet<PathBuf>>, call: crate::canvas::LookOverrides,
        notices: crate::warnings::Notices) -> Self {
        let compiler = crate::programs::session_inputs::current().map(|capture| capture.lock().unwrap().clone());
        Self { scene, call, notices, files, compiler }
    }

    fn replay(&self) -> Result<(Arc<Scene>, Option<std::collections::BTreeSet<PathBuf>>, crate::warnings::Notices)> {
        if let Some(inputs) = &self.compiler && let Some(capture) = crate::programs::session_inputs::current() {
            capture.lock().unwrap().include(inputs)?;
        }
        self.notices.replay();
        Ok((self.scene.clone(), self.files.clone(), self.notices.clone()))
    }
}

/// Pass ownership through the worker and nested render scopes without putting
/// each installation result and its intermediate moves on the caller's stack.
pub(crate) struct RetainedState {
    progressive_slot: Option<Box<FrameSlot>>,
    renderer: Arc<SessionRenderer>,
    installed: Option<(Box<InstalledScene>, String)>,
    canvas: Option<Box<crate::canvas::Kept>>,
}

#[derive(Clone, Copy)]
enum SequenceRecovery<'a> {
    Off,
    Command,
    Repair(&'a crate::output_run::resume::Lease),
}

struct SessionCall<'a> {
    decoded: worker::SessionInput<'a>,
    pages: crate::install::StaticResources,
    opened: crate::footage::Opened,
}

impl RenderedShot {
    #[doc(hidden)]
    pub fn native_catalogue_cache(&self) -> Option<&Path> {
        self._renderer.as_ref()?.native_catalogue_cache()
    }

    pub(crate) fn into_retained_state(self) -> Option<RetainedState> {
        let Self { _encoders, mut _slots, mut _scene, _canvas, _renderer, delivery, .. } = self;
        drop(_encoders);
        if let Some(scene) = &mut _scene {
            if let Some(slot) = _slots.pop() {
                if slot.can_reuse_across_shots(scene) {
                    let mut slot = slot;
                    slot.prepare_for_shot_reuse();
                    scene.reusable_slot = Some(Box::new(slot));
                } else if crate::frame::RayHistory::supports(scene) {
                    scene.ray_history = slot.into_ray_history().map(Box::new);
                }
            }
        }
        drop(_slots);
        _renderer.map(|renderer| RetainedState { renderer, progressive_slot: None, installed: _scene.map(|scene| (scene, delivery)), canvas: _canvas })
    }
    /// A 2D canvas's result: no 3D installation.
    pub(crate) fn canvas(report: serde_json::Value, install_reused: bool, encoders: Vec<Encoder>, renderer: Arc<SessionRenderer>, canvas: crate::canvas::Kept) -> Self {
        Self { report, installation: Installation::picture(install_reused), _encoders: encoders, _slots: Vec::new(), _scene: None, _canvas: Some(Box::new(canvas)), _renderer: Some(renderer), delivery: String::new() }
    }
    /// End a successful one-shot process after its caller has flushed reports.
    /// File writers and encoders have finished. Reap any live video decoders
    /// at the process boundary. Library callers reclaim owners by dropping this value.
    #[doc(hidden)]
    pub fn exit_process(mut self) -> ! {
        let code = if self.report["interrupted"] == true { 130 } else { 0 };
        // Stop workers here, once the caller has chosen to exit. A completed
        // shot can otherwise transfer its installation to a retained render.
        if let Some(installed) = &mut self._scene {
            for footage in installed.footage.values_mut() { footage.finish(); }
        }
        // The output is delivered; what this process compiled reaches the disk before it ends.
        if let Some(renderer) = &self._renderer {
            renderer.finish_pipeline_save();
            if let Err(error) = renderer.errors.health().session.check() {
                let _ = writeln!(std::io::stderr(), "Error: {error:#}");
                exit_gpu_lost();
            }
        }
        if code == 0 {
            crate::slang_forward::finish_path_stage_trace();
        }
        exit_process(code)
    }
}
/// End a process that keeps GPU owners alive, after every output is delivered
/// and every Rust stream is flushed (one-shot renders and kept-alive workers).
/// The caller has finished its pipeline-cache save (`Renderer::finish_pipeline_save`);
/// a save still running here is abandoned, and the store keeps its previous entries.
#[doc(hidden)]
pub fn exit_process(code: i32) -> ! {
    // An installation can own live compositor and paint decoders. Reap them
    // before process exit bypasses their drops and closes their readers.
    crate::footage::stop_decoders_for_exit();
    // _exit skips Rust drops for ExportBytes/MediaRevision private temp copies.
    vork_inputs::remove_private_inputs_for_exit();
    // This boundary skips Rust drops; deliver queued diagnostics before exiting.
    vork_slang::progress::finish_events();
    // _exit skips the pipeline cache's destructor. Its Metal binary archive
    // backs onto temporary files (read lazily while the process runs);
    // remove them here, after every output is delivered. Live owners and
    // any unfinished background compiles keep the in-memory archive. A
    // serialization in flight finishes first, so its file is removed too;
    // nothing is serialized or published afterwards.
    #[cfg(target_os = "macos")]
    wgpu::hal::metal::release_archive_files_for_exit();
    immediate_exit(code)
}

/// After a terminal loss the archive may be in a driver call. Reap the decoder
/// children, but never acquire the archive lock or run driver exit handlers.
pub fn exit_gpu_lost() -> ! {
    if let Some(path) = std::env::var_os("VORK_DEVICE_LOSS_RECEIPT")
        && let Err(error) = std::fs::write(path, b"{\"kind\":\"device_lost\"}\n")
    {
        diagnostic!("could not record terminal GPU loss: {error}");
    }
    crate::footage::stop_decoders_for_exit();
    vork_inputs::remove_private_inputs_for_exit();
    vork_slang::progress::finish_events();
    immediate_exit(4)
}

fn immediate_exit(code: i32) -> ! {
    // libc exit can run CUDA/NVENC atexit hooks against intentionally live
    // owners. On Unix, the OS reclaims completed resources and discards
    // unfinished optional compiler work without driver teardown. Windows
    // process exit still runs main-thread TLS destructors; their GPU owners
    // must tolerate other thread-local registries already being destroyed.
    #[cfg(unix)]
    // SAFETY: Shot::render joined file writers, reaped muxers and finished
    // outputs; the caller flushed Rust streams before consuming this value.
    unsafe { libc::_exit(code) }
    #[cfg(not(unix))]
    std::process::exit(code)
}
/// A session still's object IDs: one `pass_index` per pixel (0 = background), top-down,
/// and the installation's `object_ids` table mapping each to its node, as meta.json has it.
#[derive(Clone, Debug)]
pub struct ReplyIds {
    pub ids: Vec<u16>,
    pub object_ids: Arc<serde_json::Value>,
}

impl Default for Shot {
    fn default() -> Self {
        Self {
            #[cfg(test)]
            test_compute_fault_frames: Vec::new(),
            #[cfg(all(test, target_os = "linux"))]
            test_settle_after_first_submit: false,
            #[cfg(all(test, target_os = "linux"))]
            test_variants_pending: None,
            reply_pixels: None,
            reply_ids: None,
            #[cfg(test)]
            test_provisional_variants: None,
            #[cfg(test)]
            test_blas_triangle_limit: None,
            stop: None,
            sample_window: None,
            scene: PathBuf::new(),
            outputs: vec![Output::Color],
            out: Vec::new(),
            at: None,
            frame_start: None,
            frame_end: None,
            resolution: None,
            profile: None,
            settings: Default::default(),
            #[cfg(any(test, feature = "test-support"))]
            test_techniques: Default::default(),
            no_audio: false,
            export_identity: false,
            build_version: None,
            no_write: false,
            gpu_only: false,
            diagnostics: false,
            exr_codec: Default::default(),
            png_depth: Default::default(),
            provisional: false,
            frame_budget: None,
            realtime_overrides: Default::default(),
            preview_scale: None,
            view: None,
            edit: None,
            document: None,
        }
    }
}
// Thread CPU time excludes time blocked on GPU completion or encoder backpressure.
#[cfg(unix)]
fn thread_cpu_ms() -> Option<f64> {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a valid writable timespec and the current thread's clock ID.
    let result = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    (result == 0).then_some(t.tv_sec as f64 * 1000. + t.tv_nsec as f64 / 1e6)
}
#[cfg(not(unix))]
fn thread_cpu_ms() -> Option<f64> {
    None
}
fn cpu_elapsed(start: Option<f64>) -> Option<f64> {
    start.zip(thread_cpu_ms()).map(|(a, b)| (b - a).max(0.))
}
// Deliver only accepted frames; native surfaces and portable copies belong to
// the output ring until their consumers release them.
/// The frames a sequence of per-frame files refused and skipped, for the 3D and the canvas
/// frame loops alike. A refused frame (`FrameRefused`: its values were rejected, non-finite
/// radiance or a view's non-finite colour, say) writes nothing; later frames do not depend on
/// it, so the rest of the range renders, and the render then fails with the refusals,
/// leaving its output without meta.json.
#[derive(Default)]
pub(crate) struct Refusals {
    frames: Vec<(u32, String)>,
    /// Whether any refusal was not the scene's (an authored program's): then the summary is not either.
    device: bool,
}
impl Refusals {
    /// Record `error` as output frame `index`'s refusal and warn; false when it is no refusal,
    /// and the caller's error stands.
    pub(crate) fn skip(&mut self, index: u32, error: &anyhow::Error) -> bool {
        let Some(refusal) = crate::failure::cause::<crate::FrameRefused>(error) else { return false };
        crate::warnings::scoped_diagnostic("frame_refused", serde_json::json!({"frame":index}), format!("warning: frame {index} refused and not written: {refusal}"));
        self.frames.push((index, refusal.0.clone()));
        self.device |= crate::failure::kind(error) != Some(FailureKind::Scene);
        true
    }
    pub(crate) fn count(&self) -> usize { self.frames.len() }
    /// The render's result once the other frames are written: the refusals, when there were any.
    /// Withholding meta.json leaves the output marked incomplete, and the exit status reports them.
    pub(crate) fn finish(&self, frames: usize) -> Result<()> {
        if self.frames.is_empty() { return Ok(()); }
        let mut reasons: Vec<&str> = self.frames.iter().map(|(_, reason)| reason.as_str()).collect();
        reasons.sort_unstable();
        reasons.dedup();
        let list = self.frames.iter().map(|(index, _)| index.to_string()).collect::<Vec<_>>().join(", ");
        let summary = anyhow::anyhow!("{} of {frames} frames refused and not written ({}): {list}; the other frames were written, without meta.json",
            self.frames.len(), reasons.join("; "));
        Err(if self.device { device(summary) } else { scene_error(summary) })
    }
}
/// A successor drained during redo can leave a gap in the replacement's
/// image history. Validate its capture before permitting another submission.
fn restore_deferred_capture(
    renderer: &Renderer, installed: &mut InstalledScene, slots: &mut [FrameSlot],
    exposure: (u32, vork_time::Request), outputs: crate::ReadbackOutputs,
) -> Result<()> {
    let index = exposure.0;
    replay_producers(renderer, installed, slots, [exposure], outputs)
        .with_context(|| format!("successor needs the image history refused at frame {index}"))
}
/// Restore the state at the end of a refused exposure on a fresh installation.
/// Earlier outputs have already been delivered. Only their producer history is needed.
pub(crate) fn replay_producers(
    renderer: &Renderer, installed: &mut InstalledScene, slots: &mut [FrameSlot],
    requests: impl IntoIterator<Item = (u32, vork_time::Request)>, outputs: crate::ReadbackOutputs,
) -> Result<()> {
    let count = slots.len();
    for (i, (index, request)) in requests.into_iter().enumerate() {
        expose_until_accepted(renderer, installed, slots, i % count, index, &request, outputs, |_, _| {})
            .with_context(|| format!("could not restore producer state at frame {index}"))?;
    }
    Ok(())
}

pub(crate) fn expose_until_accepted(renderer: &Renderer, installed: &mut InstalledScene, slots: &mut [FrameSlot],
    slot: usize, index: u32, request: &vork_time::Request, outputs: crate::ReadbackOutputs,
    record_redo: impl FnMut(u32, f64)) -> Result<crate::FrameReadback> {
    retry_exposure(renderer, installed, slots, slot, index, |scene, frame| {
        frame.submit_indexed_outputs(scene, renderer, index, request.clone(), outputs)?;
        frame.collect_readback(renderer)
    }, record_redo)
}

/// Refresh a resident slot before recording. A redo grows the whole slot set and
/// restores producer history at the caller's frame (zero for an embedded world).
pub(crate) fn retry_exposure(renderer: &Renderer, installed: &mut InstalledScene, slots: &mut [FrameSlot],
    slot: usize, history_frame: u32,
    mut expose: impl FnMut(&InstalledScene, &mut FrameSlot) -> Result<crate::FrameReadback>,
    mut record_redo: impl FnMut(u32, f64)) -> Result<crate::FrameReadback> {
    if slots[slot].reservations != installed.reservations {
        installed.refresh_frame_slot(renderer, &mut slots[slot])?;
    }
    loop {
        match expose(installed, &mut slots[slot]) {
            Ok(pixels) => return Ok(pixels),
            Err(error) => {
                let Some(redo) = error.downcast_ref::<crate::FrameRedo>() else { return Err(error); };
                let started = Instant::now();
                let growths = installed.redo_frame(renderer, slots, redo.0, history_frame as usize)?;
                record_redo(growths, started.elapsed().as_secs_f64() * 1000.);
            }
        }
    }
}

struct Collected {
    row: serde_json::Value,
    camera: crate::CameraRecord,
    exposure: Option<(usize, crate::Exposure)>,
    light_groups: Option<serde_json::Value>,
}
fn collected(installed: &InstalledScene, p: &crate::FrameReadback, index: u32, request: &vork_time::Request,
    invalid_count: u64) -> Result<Collected> {
    let mut row = serde_json::json!({
        "index": index, "time": request.numeric().expect("validated output time"),
        "camera": if installed.view_active() { VIEW_CAMERA } else { installed.camera_name_at_request(request)? },
        "depth_unit_m": p.camera.depth_unit_m,
        "terminated_medium_paths": p.timing.terminated_medium_paths, "discarded_medium_radiance": p.timing.discarded_medium_radiance,
        "dropped_path_samples": p.timing.dropped_path_samples, "dropped_light_samples": p.timing.dropped_light_samples,
        "invalid_pixel_count": invalid_count, "invalid_pixels": &p.timing.invalid_pixels, "exposure": p.exposure.map(|e| e.json())
    });
    if let Some(stats) = p.crypto_stats {
        row["cryptomatte"] = serde_json::json!({
            "truncated_pixels": stats.truncated_pixels,
            "max_discarded_coverage": stats.max_discarded_coverage,
        });
    }
    let light_groups = (!installed.light_groups.is_empty())
        .then(|| installed.light_groups_meta_at_request(request))
        .transpose()?;
    Ok(Collected { row, camera: p.camera, exposure: p.exposure.map(|e| (index as usize, e)), light_groups })
}

fn push_encoders(encoders: &mut [Encoder], slot: &mut FrameSlot, frame: usize, submission: &wgpu::SubmissionIndex) -> Result<f64> {
    if encoders.is_empty() {
        slot.ring.frame = Some(frame);
        return Ok(0.);
    }
    let start = Instant::now();
    let output = slot.view.output.clone();
    for (encoder, surface) in encoders.iter_mut().zip(&mut slot.ring.encoder_surfaces) {
        encoder.push(frame as u64, output.clone(), surface, submission).map_err(device)?;
    }
    slot.ring.frame = Some(frame);
    crate::timing::encoded(start);
    Ok(start.elapsed().as_secs_f64() * 1000.)
}
pub(crate) fn report_adapter(info: &wgpu::AdapterInfo) {
    let identity = serde_json::json!({
        "name": info.name,
        "driver": info.driver,
        "driver_info": info.driver_info,
        "backend": format!("{:?}", info.backend),
    });
    vork_slang::progress::line(format!("adapter: {identity}"));
}

pub(crate) use crate::output_run::{Destination, directory_marked};
use crate::output_run::sidecar;
pub(crate) fn video_destination(path: &Path) -> bool { Destination::of(path) == Destination::Video }
pub(crate) fn mp4_destination(path: &Path) -> bool {
    video_destination(path) && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
}
pub(crate) fn recognized_destination(path: &Path) -> bool { Destination::of(path) != Destination::Unknown }
pub(crate) fn still_image_destination(path: &Path) -> bool { matches!(Destination::of(path), Destination::Png | Destination::Jpeg) }
pub(crate) fn exr_destination(path: &Path) -> bool { Destination::of(path) == Destination::Exr }

fn validate_still_time(at: Option<&vork_time::Clock>, frame_start: Option<usize>, frame_end: Option<usize>) -> Result<()> {
    ensure_usage!(at.is_none_or(|t| t.exact() >= Default::default()), "--at must be nonnegative and finite");
    ensure_usage!(at.is_none() || (frame_start.is_none() && frame_end.is_none()),
        "--at selects one still; it cannot be combined with --frame-start or --frame-end");
    Ok(())
}

fn selected_range(render: &DeliveryScene, start: Option<usize>, end: Option<usize>) -> Result<(usize, usize, usize)> {
    let frames = frame_count(&render.duration, render.fps).map_err(scene_error)?;
    let first = start.unwrap_or(0);
    let last = end.unwrap_or(frames - 1);
    ensure_usage!(first <= last && last < frames,
        "frame range {first}..{last} must lie within the clip's frames 0..{} (render.fps x render.duration) with start <= end",
        frames - 1);
    Ok((frames, first, last))
}

fn validate_still_image_count(path: &Path, multiple: bool) -> Result<()> {
    ensure_usage!(!still_image_destination(path) || !multiple,
        "--out {}: a PNG or JPEG file is one still; add --at SECONDS, or use a directory for every frame",
        path.display());
    Ok(())
}

fn validate_world_outputs(outputs: &[Output], render: &DeliveryScene, paths: &[PathBuf], reply_pixels: bool, exr_codec: crate::ExrCodec) -> Result<()> {
    let has_exr = paths.iter().any(|p| exr_destination(p));
    let has_non_exr = reply_pixels || paths.iter().any(|p| !exr_destination(p));
    for output in outputs {
        match output {
            Output::Aov(name) => {
                ensure_usage!(name == "shadow_catcher" || render.aovs.iter().any(|a| &a.name == name), "unknown AOV output {name}");
            }
            Output::LightGroup(name) => {
                if name != vork_scene::v2::LIGHTGROUP_UNGROUPED {
                    ensure_usage!(
                        render.light_groups.contains(name),
                        "unknown lightgroup {name:?}; known light groups: {}",
                        vork_scene::v2::format_known_lightgroups(&render.light_groups)
                    );
                }
                ensure_usage!(
                    render.is_path,
                    "lightgroup:{name} requires std/path; {} cannot attribute light to sources yet; choose --profile std/path or remove it",
                    render.profile_name
                );
                ensure_usage!(
                    !render.has_catchers,
                    "lightgroup:{name} is not supported in shots with shadow catchers in v1; remove shadow catchers or lightgroup channels"
                );
                ensure_usage!(
                    !render.has_holdouts,
                    "lightgroup:{name} is not supported in shots with holdouts in v1; remove holdouts or lightgroup channels"
                );
                ensure_usage!(
                    has_exr && !has_non_exr,
                    "lightgroup:{name} requires EXR output (e.g. --out frames/%06d.exr); PNG and video have no light-group encoding"
                );
                ensure_usage!(
                    exr_codec.is_lossless(),
                    "lightgroup:{name} requires a lossless EXR codec (none, rle, zips, zip, piz)"
                );
            }
            Output::NoisyImage => {
                ensure_usage!(
                    has_exr && !has_non_exr,
                    "noisy_image requires EXR output (e.g. --out frames/%06d.exr); PNG and video have no raw noisy_image encoding"
                );
                ensure_usage!(
                    exr_codec.is_lossless(),
                    "noisy_image requires a lossless EXR codec (none, rle, zips, zip, piz)"
                );
            }
            Output::CryptoObject | Output::CryptoMaterial | Output::CryptoAsset => {
                let token = output.token();
                ensure_usage!(
                    render.is_path,
                    "{token} requires std/path in this build; {} cannot produce path-traced Cryptomatte coverage yet; choose --profile std/path or remove it",
                    render.profile_name
                );
                ensure_usage!(
                    has_exr && !has_non_exr,
                    "{token} requires EXR output (e.g. --out frames/%06d.exr); PNG and video have no Cryptomatte encoding"
                );
                ensure_usage!(
                    exr_codec.is_lossless(),
                    "{token} requires a lossless EXR codec (none, rle, zips, zip, piz) to preserve exact float32 ID bit patterns"
                );
            }
            o if o.is_path_pass() => {
                let token = o.token();
                ensure_usage!(
                    render.is_path || *o == Output::MaterialIndex,
                    "{token} requires std/path in this build; {} supports object_index and material_index for discrete IDs; choose --profile std/path or remove {token}",
                    render.profile_name
                );
                if o.is_lighting_layer() {
                    ensure_usage!(
                        !render.has_catchers,
                        "{token} is not supported in shots with shadow catchers in v1; remove shadow catchers or lighting layer channels"
                    );
                    ensure_usage!(
                        !render.has_holdouts,
                        "{token} is not supported in shots with holdouts in v1; remove holdouts or lighting layer channels"
                    );
                }
                ensure_usage!(
                    has_exr && !has_non_exr,
                    "{token} requires EXR output (e.g. --out frames/%06d.exr); PNG and video have no encoding for this pass"
                );
                ensure_usage!(
                    exr_codec.is_lossless(),
                    "{token} requires a lossless EXR codec (none, rle, zips, zip, piz)"
                );
            }
            _ => {}
        }
    }
    Ok(())
}

/// Delivery facts published by the worker for read-ahead admission.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct DeliveryScene {
    fps: vork_scene::Time,
    duration: vork_time::Clock,
    resolution: [u32; 2],
    aovs: Vec<vork_scene::v2::Aov>,
    light_groups: std::collections::BTreeSet<String>,
    is_path: bool,
    profile_name: String,
    has_catchers: bool,
    has_holdouts: bool,
    omitted_delivery: vork_scene::v2::DeliveryOmissions,
    canvas: bool,
    needs_camera_selection: bool,
    // The largest relative stage suffices: each extent is monotone in the scale.
    relative_stage: Option<vork_scene::v2::CompositeResolution>,
    #[serde(default)]
    motion_blur_shutter: Option<f32>,
    #[serde(default)]
    has_shutter_animation: bool,
    #[serde(default)]
    has_propagation: bool,
    #[serde(default)]
    pinhole_instant: bool,
}

impl DeliveryScene {
    fn validate_vector_request(&self, outputs: &[Output]) -> Result<()> {
        if outputs.contains(&Output::Vector) && self.has_propagation && self.is_path {
            ensure_usage!(!self.pinhole_instant && (self.has_shutter_animation
                || self.motion_blur_shutter.is_some_and(|shutter| shutter > 0.)),
                "Vector requires straight propagation; remove authored propagation or omit the Vector pass");
        }
        Ok(())
    }

    fn from_scene(scene: &Scene) -> Self {
        let has_holdouts = {
            let mut stack: Vec<&vork_scene::v2::Node> = scene.nodes.iter().collect();
            let mut found = false;
            while let Some(node) = stack.pop() {
                if node.is_holdout { found = true; break; }
                stack.extend(&node.children);
            }
            found
        };
        Self { fps: scene.render.fps, duration: scene.render.duration.clone(),
            resolution: scene.render.resolution, aovs: scene.render.aovs.clone(),
            light_groups: scene.light_groups(),
            is_path: scene.render.settings.integrator.is_path(),
            profile_name: "the selected profile".into(),
            has_catchers: crate::catcher::has_catchers(scene),
            has_holdouts,
            omitted_delivery: scene.omitted_delivery(), canvas: scene.is_canvas(), needs_camera_selection: false, relative_stage: None,
            motion_blur_shutter: scene.render.motion_blur.as_ref().map(|m| m.shutter),
            has_shutter_animation: has_shutter_animation(scene), has_propagation: scene.propagation.is_some(),
            pinhole_instant: scene.render.settings.pinhole_instant }
    }

    fn for_read_ahead(scene: &Scene, needs_camera_selection: bool) -> Self {
        use vork_scene::v2::{CompositeEntry, CompositeResolution};
        let largest = |entries: &[CompositeEntry]| entries.iter().filter_map(|entry| match entry {
            CompositeEntry::Node(node) => match node.resolution {
                Some(CompositeResolution::Relative(scale)) => Some(scale),
                _ => None,
            },
            _ => None,
        }).fold(1.0, f64::max);
        let mut scale = largest(scene.compositor());
        // Canvas groups draw on the output grid. Embedded pictures have their own grid.
        if scene.is_canvas() {
            scene.visit_space_nodes(|node, boundary| {
                if !boundary && let Some(group) = &node.composition {
                    scale = scale.max(largest(&group.compositor));
                }
            });
        }
        Self { needs_camera_selection,
            relative_stage: (scale > 1.).then_some(CompositeResolution::Relative(scale)),
            ..Self::from_scene(scene) }
    }
}

struct DeliveryPlan {
    first: usize,
    last: usize,
    still: Option<Still>,
    implicit_still: bool,
    exr_rate: (i32, u32),
    fps: vork_scene::Time,
}

/// Output requirements that form part of the installation identity.
struct PictureDelivery<'a> {
    video_paths: Vec<&'a PathBuf>,
    directory_paths: Vec<&'a PathBuf>,
    frames: usize,
    still_pass: bool,
    readback: crate::ReadbackOutputs,
    install_readback: crate::ReadbackOutputs,
}

impl DeliveryPlan {
    fn picture<'a>(&self, paths: &'a [PathBuf], outputs: &Outputs, reply: bool, gpu_only: bool,
        depth: crate::PngDepth) -> PictureDelivery<'a> {
        let (video_paths, directory_paths): (Vec<_>, Vec<_>) = paths.iter().partition(|p| video_destination(p));
        let video = !video_paths.is_empty();
        let frames = if self.still.is_some() && !video { 1 } else { self.last + 1 - self.first };
        let still_pass = video && self.still.is_some() && !directory_paths.is_empty();
        let readback = outputs.readback(reply || directory_paths.iter().any(|p| !exr_destination(p)),
            directory_paths.iter().any(|p| exr_destination(p)), depth);
        let install_readback = if still_pass || !(gpu_only || (video && directory_paths.is_empty())) {
            readback
        } else { Default::default() };
        PictureDelivery { video_paths, directory_paths, frames, still_pass, readback, install_readback }
    }

    fn frame_request(&self, index: usize, video: bool) -> vork_time::Request {
        match self.still.as_ref().filter(|_| !video) {
            Some(still) => still.request.clone(),
            None => vork_time::Request::Frame((self.first + index) as u32, self.fps),
        }
    }

    fn medium_requests(&self, picture: &PictureDelivery<'_>, gpu_only: bool)
        -> impl Iterator<Item = (vork_time::Request, crate::ReadbackOutputs)> + '_ {
        let video = !picture.video_paths.is_empty();
        let outputs = picture.frame_outputs(gpu_only);
        let still = self.still.as_ref().filter(|_| picture.still_pass)
            .map(|still| (still.request.clone(), picture.readback));
        (0..picture.frames).map(move |index| (self.frame_request(index, video), outputs)).chain(still)
    }
}

impl PictureDelivery<'_> {
    fn frame_outputs(&self, gpu_only: bool) -> crate::ReadbackOutputs {
        if gpu_only || (!self.video_paths.is_empty() && (self.directory_paths.is_empty() || self.still_pass)) {
            Default::default()
        } else { self.readback }
    }
}

fn exr_rate(fps: vork_scene::Time) -> Result<(i32, u32)> {
    let convert = || {
        let numerator = i32::try_from(fps.numerator()).context("EXR rate numerator exceeds i32")?;
        let denominator = u32::try_from(fps.denominator()).context("EXR rate denominator exceeds u32")?;
        Ok((numerator, denominator))
    };
    convert().map_err(scene_error)
}

fn plan_delivery(render: &DeliveryScene, paths: &[PathBuf], outputs: &[Output],
    at: Option<&vork_time::Clock>, start: Option<usize>, end: Option<usize>, reply_pixels: bool,
    depth: crate::PngDepth, exr_codec: crate::ExrCodec) -> Result<DeliveryPlan> {
    let (frames, first, last) = selected_range(render, start, end)?;
    if paths.iter().any(|path| Destination::of(path) == Destination::Audio) {
        return Ok(DeliveryPlan {first, last, still: None, implicit_still: false, exr_rate: (1, 1), fps: render.fps});
    }
    let mut pictures = paths.iter().filter(|path| !video_destination(path)).peekable();
    let implicit = at.is_none() && start.is_none() && end.is_none() && frames > 1
        && (reply_pixels || (pictures.peek().is_some() && pictures.all(|path| still_image_destination(path))));
    validate_still_time(at, start, end)?;
    let still = at.cloned().map(vork_time::Request::Authored)
        .or_else(|| implicit.then_some(vork_time::Request::Frame(0, render.fps)))
        .map(|request| -> Result<Still> {
            Ok(Still { time: request.numeric()?, index: request.nearest_frame(render.fps)?, request })
        }).transpose().context(FailureKind::Usage)?;
    let video = paths.iter().any(|path| video_destination(path));
    if render.canvas {
        anyhow::ensure!(
            outputs.iter().all(|o| *o == Output::Color),
            anyhow::anyhow!("a 2D canvas has one channel, color; depth, motion, object IDs, AOVs, light groups and Cryptomatte are 3D outputs")
                .context(FailureKind::Requires3dScene)
        );
        ensure_usage!(depth == crate::PngDepth::Eight, "--png-depth 16: a 2D canvas is 8-bit");
        ensure_usage!(!video || still.is_none(), "--at selects one still; a video renders every frame");
    } else {
        validate_world_outputs(outputs, render, paths, reply_pixels, exr_codec)?;
    }
    let mut rate = (1, 1);
    for path in paths {
        if Destination::of(path) == Destination::Jpeg {
            // An empty selection means all channels, including control planes in a world.
            ensure_usage!((render.canvas || !outputs.is_empty()) && outputs.iter().all(|o| *o == Output::Color)
                && depth == crate::PngDepth::Eight, "JPEG requires 8-bit color output");
        }
        validate_still_image_count(path, first != last && still.is_none())?;
        if exr_destination(path) {
            rate = exr_rate(render.fps)?;
        }
        if video_destination(path) {
            let [w, h] = render.resolution;
            ensure_usage!(w % 2 == 0 && h % 2 == 0, "video output requires even dimensions");
            ensure_usage!(!path.is_dir(), "video output path is a directory: {}", path.display());
        }
    }
    for path in paths.iter().filter(|path| video_destination(path)) {
        vork_encode::validate_video_rate(render.fps, path).context(FailureKind::Usage)?;
        vork_encode::validate_video_clock(render.fps, (last + 1 - first) as u64, path).map_err(device)?;
    }
    Ok(DeliveryPlan {first, last, still, implicit_still: implicit, exr_rate: rate, fps: render.fps})
}

fn validate_sample_window(
    window: Option<SampleWindow>,
    settings: &vork_scene::Settings,
    scene: &DeliveryScene,
) -> Result<()> {
    let Some(window) = window else { return Ok(()); };
    let has_per_sample = settings.integrator.is_path()
        || (!settings.pinhole_instant
            && (scene.has_shutter_animation
                || scene.motion_blur_shutter.is_some_and(|shutter| shutter > 0.)));
    ensure_usage!(
        has_per_sample
            && window.budget == settings.samples as usize
            && window.first < window.end
            && window.end <= window.budget,
        "requested sample range requires a per-sample exposure with the declared budget"
    );
    Ok(())
}

fn validate_video_options(at: bool, has_picture: bool, no_write: bool, gpu_only: bool) -> Result<()> {
    ensure_usage!(!at || has_picture, "--at with video requires a PNG, JPEG, directory or EXR still destination");
    ensure_usage!(!no_write && !gpu_only, "video output cannot be combined with --no-write or --gpu-only");
    Ok(())
}

fn validate_audio_options(all_audio: bool, at: bool, gpu_only: bool, outputs: &[Output], provisional: bool, depth: crate::PngDepth) -> Result<()> {
    ensure_usage!(all_audio, "mixed WAV and picture destinations are not built yet; render them in separate calls");
    ensure_usage!(!at && !gpu_only, "WAV renders a frame range; omit --at and --gpu-only");
    ensure_usage!(outputs.is_empty() && !provisional && depth != crate::PngDepth::Sixteen,
        "WAV does not accept picture outputs, provisional output or PNG depth");
    Ok(())
}

fn validate_png_depth(depth: crate::PngDepth, no_write: bool, gpu_only: bool, paths: &[PathBuf], outputs: &[Output]) -> Result<()> {
    ensure_usage!(depth != crate::PngDepth::Sixteen
        || (!no_write && !gpu_only && paths.iter().any(|p| !video_destination(p) && !exr_destination(p) && Destination::of(p) != Destination::Jpeg)
            && (outputs.is_empty() || outputs.contains(&Output::Color))),
        "--png-depth 16 requires PNG colour output");
    Ok(())
}

fn validate_picture_name(path: &Path) -> Result<()> {
    ensure_usage!(recognized_destination(path),
        "--out {}: unrecognized extension; use .png, .jpg or .jpeg (one still), .exr (with {EXR_FRAME_FIELD}), .mp4, .mov, or a directory (no extension, or end the path with /)",
        path.display());
    ensure_usage!(!still_image_destination(path) || !has_frame_pattern(path),
        "--out {}: PNG and JPEG file destinations require a single filename; use a directory (every frame as {}.png) or {EXR_FRAME_FIELD}.exr",
        path.display(), "N".repeat(OUTPUT_FRAME_DIGITS));
    ensure_usage!(!exr_destination(path) || path.file_name().is_some_and(|n| n.to_string_lossy().contains(EXR_FRAME_FIELD)),
        "EXR destination requires a {EXR_FRAME_FIELD} frame placeholder");
    Ok(())
}

pub(crate) fn validate_unique_destinations(out: &[PathBuf]) -> Result<()> {
    for (i, path) in out.iter().enumerate() {
        ensure_usage!(
            !out[..i].contains(path),
            "duplicate output path: {}",
            path.display()
        );
    }
    Ok(())
}

/// Frame placeholders belong to the basename; parent directories are literal.
pub(crate) fn has_frame_pattern(path: &Path) -> bool {
    let Some(name) = path.file_name() else { return false; };
    let name = name.to_string_lossy();
    if name.contains("##") {
        return true;
    }
    let bytes = name.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            i += 1;
            continue;
        }
        i += 1;
        // A doubled percent is a literal percent in printf syntax.
        if bytes.get(i) == Some(&b'%') {
            i += 1;
            continue;
        }
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if bytes.get(i) == Some(&b'd') {
            return true;
        }
    }
    false
}

fn resolve_outputs(mut outputs: Vec<Output>, aovs: &[vork_scene::v2::Aov]) -> Result<Vec<Output>> {
    if !outputs.is_empty() {
        for (direct, indirect, color) in [
            (Output::DiffuseDirect, Output::DiffuseIndirect, Output::DiffuseColor),
            (Output::GlossyDirect, Output::GlossyIndirect, Output::GlossyColor),
            (Output::TransmissionDirect, Output::TransmissionIndirect, Output::TransmissionColor),
        ] {
            if (outputs.contains(&direct) || outputs.contains(&indirect)) && !outputs.contains(&color) {
                outputs.push(color);
            }
        }
        // Lighting and light groups deliver raw beauty for reconstruction checks.
        if outputs.iter().any(|o| matches!(o, Output::LightGroup(_)) || o.is_lighting_layer()) && !outputs.contains(&Output::NoisyImage) {
            outputs.push(Output::NoisyImage);
        }
        for layer in outputs.iter().filter_map(Output::optional_layer) {
            anyhow::ensure!(!outputs.contains(&Output::Aov(layer.into())),
                "authored AOV {layer} collides with the requested {layer} EXR layer; select one or rename the authored AOV");
        }
        return Ok(outputs);
    }
    Ok(Output::builtins()
        .chain(aovs.iter().map(|aov| Output::Aov(aov.name.clone())))
        .collect())
}

impl Shot {
    /// Resolve a shot before selecting a device or taking ownership of a kept installation.
    fn resolve_call(&self) -> Result<ResolvedCall> {
        let profile = match self.profile.clone() {
            Some(profile) => profile,
            None => vork_scene::Profile::load(vork_scene::DEFAULT_PROFILE)?,
        };
        let overrides = vork_scene::CallOverrides::resolve(self.settings.clone()).context(FailureKind::Usage)?;
        let settings = profile.resolve(&overrides.settings).context(FailureKind::Usage)?;
        #[cfg(any(test, feature = "test-support"))]
        let settings = vork_scene::test_settings(&settings, &self.test_techniques)?;
        self.validate_destinations()?;
        Ok(ResolvedCall { profile, overrides, settings })
    }

    fn validate_destinations(&self) -> Result<()> {
        let paths: Vec<_> = self.out.iter().map(|d| d.file.clone()).collect();
        ensure_usage!(!paths.is_empty() || self.reply_pixels.is_some() || self.reply_ids.is_some(), "at least one output destination is required");
        crate::output_device::target(&self.out)?;
        validate_png_depth(self.png_depth, self.no_write, self.gpu_only, &paths, &self.outputs)?;
        let audio = |path: &PathBuf| Destination::of(path) == Destination::Audio;
        if paths.iter().any(audio) {
            // A caller-supplied edit must be admitted before reporting WAV options.
            if self.edit.is_some() { return Ok(()); }
            return validate_audio_options(paths.iter().all(audio), self.at.is_some(), self.gpu_only,
                &self.outputs, self.provisional, self.png_depth);
        }
        for path in &paths { validate_picture_name(path)?; }
        validate_unique_destinations(&paths)?;
        if paths.iter().any(|p| video_destination(p)) {
            validate_video_options(self.at.is_some(), paths.iter().any(|p| !video_destination(p)), self.no_write, self.gpu_only)?;
        }
        Ok(())
    }

    /// Only a plain color still can interrupt without consulting the worker's
    /// scene, installed camera and encoder. Other requests run in arrival order.
    /// The still goes to the caller in memory: RGBA8 pixels, object IDs, or both.
    pub fn replies(&self) -> bool {
        self.reply_pixels.is_some() || self.reply_ids.is_some()
    }

    pub fn admits_eager_replacement(&self, scene: &DeliveryScene) -> bool {
        (self.view.is_some() || !scene.needs_camera_selection)
            && !self.settings.contains_key("camera")
            && self.outputs == [Output::Color]
            && self.png_depth == crate::PngDepth::Eight
            && self.out.iter().all(|d| still_image_destination(&d.file)
                && d.display.is_none() && d.color_space.is_none())
            && self.resolve_call().and_then(|call| self.validate_scene_options(scene.clone(), None, &call)).is_ok()
    }

    /// Validate the requested delivery against the decoded publication, before
    /// the worker gives the shot ownership of its installation and sample prefix.
    fn validate_scene_options(&self, mut scene: DeliveryScene, decoded: Option<&worker::Decoded>, resolved: &ResolvedCall) -> Result<DeliveryPlan> {
        let call = &resolved.overrides;
        let defaults = resolved.profile.delivery_defaults();
        let effective = defaults.resolve(call, scene.omitted_delivery);
        scene.fps = effective.fps.unwrap_or(scene.fps);
        scene.resolution = self.resolution.or(effective.resolution).unwrap_or(scene.resolution);
        scene.is_path = resolved.settings.integrator.is_path();
        scene.pinhole_instant = resolved.settings.pinhole_instant;
        scene.profile_name = resolved.profile.name.clone();
        let paths = self.out.iter().map(|d| d.file.clone()).collect::<Vec<_>>();
        scene.validate_vector_request(&self.outputs)?;
        let delivery = plan_delivery(&scene, &paths, &self.outputs, self.at.as_ref(), self.frame_start,
            self.frame_end, self.replies(), self.png_depth, self.exr_codec)?;
        view::require_compatible_scene(self.view.as_ref(), scene.canvas)?;
        if let Some(budget) = self.frame_budget {
            budget.validate().context(FailureKind::Usage)?;
            anyhow::ensure!(!scene.canvas, anyhow::anyhow!("frame_budget applies to 3D scenes").context(FailureKind::Requires3dScene));
        }
        validate_sample_window(self.sample_window, &resolved.settings, &scene)?;
        if let Some(decoded) = decoded {
            let audio_only = !paths.is_empty() && paths.iter().all(|p| Destination::of(p) == Destination::Audio);
            decoded.validate_overrides(call, defaults, self.resolution, audio_only, self.view.is_some())?;
        } else if let (Some(size), Some(stage)) = (effective.resolution, scene.relative_stage) {
            stage.extent(size).map_err(scene_error)?;
        }
        Ok(delivery)
    }

    fn validate_retained_exposures(&self, world: &InstalledScene, scene: &Scene,
        delivery: &DeliveryPlan, resolved: &ResolvedCall,
        target: crate::output_device::Target) -> Result<()> {
        let call = &resolved.overrides;
        let paths: Vec<_> = self.out.iter().map(|destination| destination.file.clone()).collect();
        if paths.iter().any(|path| Destination::of(path) == Destination::Audio) { return Ok(()); }
        let camera = call.camera.as_deref().or(scene.render.camera.as_deref());
        // Camera changes can affect shutter times through cuts and active windows.
        let plays_cuts = call.camera.is_none() && has_camera_cuts(scene);
        if world.render().fps != delivery.fps || world.animation.plays_camera_cuts() != plays_cuts
            || (world.scene().render.camera.as_deref() != camera
            && (world.animation.plays_camera_cuts() || world.animation.has_clocks()))
        {
            return Ok(());
        }
        let settings = &resolved.settings;
        if !matches!(settings.integrator, vork_scene::Integrator::Path(_)) { return Ok(()); }
        if world.render().settings.pinhole_instant != settings.pinhole_instant { return Ok(()); }
        let outputs = Outputs::new(resolve_outputs(self.outputs.clone(), &scene.render.aovs)?);
        let picture = delivery.picture(&paths, &outputs, self.replies(), self.gpu_only, target.png_depth(self.png_depth));
        // This check uses the current view only for medium coverage. Vector
        // needs the resolved camera and dimensions of the incoming installation.
        let requests = delivery.medium_requests(&picture, self.gpu_only).map(|(request, mut outputs)| {
            outputs.path_passes.vector = false;
            (request, outputs)
        });
        world.validate_output_exposures(requests, settings.samples, self.sample_window)
            .map_err(scene_error)
    }

    fn sequence_key(&self, profile: &serde_json::Value, overrides: &vork_scene::CallOverrides,
        channels: &[Output], frames: &std::ops::RangeInclusive<u32>) -> Result<String> {
        // Keep native path bytes: sequence destinations need not be UTF-8.
        let destinations: Vec<_> = self.out.iter().map(|d| (
            d.file.as_os_str().as_encoded_bytes(), d.display, d.peak_luminance,
            d.reference_white, d.color_space,
        )).collect();
        let request = (
            self.scene.as_os_str().as_encoded_bytes(), destinations, channels, frames, profile,
            overrides, self.resolution, &self.view, self.sample_window,
            (self.build_version, self.exr_codec, self.png_depth, self.no_audio, self.diagnostics, self.provisional),
        );
        Ok(blake3::hash(&serde_json::to_vec(&request)?).to_hex().to_string())
    }

    fn render_missing(&self, repair: crate::output_run::resume::Repair, wall: Instant) -> Result<RenderedShot> {
        let mut result = RenderedShot {
            report: serde_json::json!({"warnings": [], "sidecars": [], "interrupted": false}),
            installation: Installation::None, _encoders: Vec::new(), _slots: Vec::new(),
            _scene: None, _canvas: None, _renderer: None, delivery: String::new(),
        };
        let mut count = 0u64;
        let mut sidecars = Vec::new();
        let mut warnings = Vec::new();
        for span in repair.missing.chunk_by(|a, b| a.checked_add(1) == Some(*b)) {
            let mut shot = self.clone();
            if !repair.whole_selection(span) {
                shot.frame_start = Some(span[0] as usize);
                shot.frame_end = Some(*span.last().unwrap() as usize);
            }
            let loss = crate::failure::SessionLoss::default();
            let rendered = shot.render_under(None, loss.clone(), crate::warnings::Collector::for_receipt(), SequenceRecovery::Repair(&repair.lease));
            result = crate::failure::after_gpu(&loss, rendered)?;
            count += result.report["frames"].as_u64().context("missing repaired frame count")?;
            sidecars.extend(result.report["sidecars"].as_array().into_iter().flatten().cloned());
            warnings.extend(result.report["warnings"].as_array().into_iter().flatten().cloned());
            if result.report["interrupted"] == true { break; }
        }
        if repair.missing.is_empty() { sidecars = repair.completed_sidecars()?; }
        if result.report["interrupted"] != true { repair.finish()?; }
        result.report["frames"] = count.into();
        result.report["wall_ms"] = (wall.elapsed().as_secs_f64() * 1000.).into();
        result.report["sidecars"] = sidecars.into();
        result.report["warnings"] = warnings.into();
        Ok(result)
    }

    fn requests_export(&self) -> bool {
        let requests_identity = self.export_identity || self.frame_start.is_some() || self.frame_end.is_some();
        requests_identity && !self.no_write && !self.gpu_only && self.out.iter()
            .any(|out| mp4_destination(&out.file) || Destination::of(&out.file) == Destination::Audio)
    }

    pub fn render_cli_with_profile(mut self, spec: &str) -> Result<RenderedShot> {
        let _command = self.requests_export().then(vork_inputs::ExportCommand::enter).transpose()?;
        self.profile = Some(vork_scene::Profile::load_with(spec, |path| match vork_inputs::ExportBytes::current() {
            Some(inputs) => inputs.parsed_document(path),
            None => std::fs::read(path).map(Arc::from),
        })
            .map_err(|error| error.context(FailureKind::Usage))?);
        let loss = crate::failure::SessionLoss::default();
        let result = self.render_under(None, loss.clone(), crate::warnings::Collector::for_receipt(), SequenceRecovery::Command);
        crate::failure::after_gpu(&loss, result)
    }

    pub fn render(self) -> Result<RenderedShot> {
        self.render_with_warnings(Default::default())
    }

    fn render_with_warnings(self, warnings: crate::warnings::Collector) -> Result<RenderedShot> {
        // Device work must finish before any error can return to the caller
        // and tear down the process or GPU runtime.
        let loss = crate::failure::SessionLoss::default();
        let result = self.render_independent(None, loss.clone(), warnings);
        crate::failure::after_gpu(&loss, result)
    }

    fn render_independent(self, renderer: Option<Arc<SessionRenderer>>, loss: crate::failure::SessionLoss,
        warnings: crate::warnings::Collector) -> Result<RenderedShot> {
        self.render_under(renderer, loss, warnings, SequenceRecovery::Off)
    }

    fn render_under(self, renderer: Option<Arc<SessionRenderer>>, loss: crate::failure::SessionLoss,
        warnings: crate::warnings::Collector, recovery: SequenceRecovery<'_>) -> Result<RenderedShot> {
        let call = self.resolve_call()?;
        let retained = renderer.map(|renderer| RetainedState { renderer, installed: None, canvas: None, progressive_slot: None });
        std::thread::scope(|scope| self.render_scoped_with(scope, call, None, retained, loss, warnings, recovery))
    }

    /// Render the exact expansion against which the worker established identity,
    /// with what the worker holds: nothing before its first device.
    fn render_session(self, call: ResolvedCall, session: SessionCall<'_>, retained: Option<RetainedState>,
        loss: crate::failure::SessionLoss) -> Result<RenderedShot> {
        std::thread::scope(|scope| self.render_scoped_with(scope, call, Some(session), retained, loss,
            crate::warnings::Collector::for_receipt(), SequenceRecovery::Off))
    }

    fn render_scoped_with<'scope>(self, scope: &'scope std::thread::Scope<'scope, '_>, call: ResolvedCall,
        session: Option<SessionCall<'_>>, retained: Option<RetainedState>, loss: crate::failure::SessionLoss,
        warnings: crate::warnings::Collector, recovery: SequenceRecovery<'_>) -> Result<RenderedShot> {
        let _warning_scope = warnings.enter();
        let wall = Instant::now();
        let kept = session.is_some();
        let retry = (matches!(recovery, SequenceRecovery::Command) && !kept && self.at.is_none() && !self.no_write && !self.gpu_only
            && self.document.is_none() && self.edit.is_none() && self.build_version.is_some()
            && !self.out.is_empty() && self.out.iter().all(|d| crate::output_run::numbered_sequence(&d.file))).then(|| self.clone());
        let (mut decoded, pages, mut opened) = match session {
            Some(SessionCall { decoded, pages, opened }) => (Some(decoded), Some(pages), opened),
            None => (None, None, Default::default()),
        };
        let (mut previous_renderer, mut previous_install, mut previous_canvas, progressive_slot) = match retained {
            Some(RetainedState { renderer, installed, canvas, progressive_slot }) => (Some(renderer), installed, canvas, progressive_slot),
            None => (None, None, None, None),
        };
        let Self {
            #[cfg(test)]
            test_compute_fault_frames,
            #[cfg(all(test, target_os = "linux"))]
            test_settle_after_first_submit,
            #[cfg(all(test, target_os = "linux"))]
            test_variants_pending,
            scene: scene_path,
            outputs,
            out,
            at,
            frame_start,
            frame_end,
            resolution,
            profile: _, settings: _,
            #[cfg(any(test, feature = "test-support"))]
            test_techniques: _,
            no_audio,
            export_identity: requested_identity,
            build_version,
            no_write,
            gpu_only,
            diagnostics,
            exr_codec,
            png_depth,
            provisional,
            frame_budget,
            realtime_overrides,
            preview_scale,
            view,
            edit,
            #[cfg(test)]
            test_provisional_variants,
            #[cfg(test)]
            test_blas_triangle_limit,
            stop,
            document,
            reply_pixels, reply_ids, sample_window,
        } = self;
        let destinations = out;
        let out: Vec<PathBuf> = destinations.iter().map(|d| d.file.clone()).collect();
        let target = crate::output_device::target(&destinations)?;
        if !no_write && !gpu_only {
            for path in &out {
                if video_destination(path) {
                    let dependency = vork_encode::validate_video_output(path).map_err(device)?;
                    vork_encode::validate_video_clock_capabilities(|| {
                        crate::ffmpeg_cache::clock_help(&dependency)
                    }).map_err(device)?;
                }
            }
        }
        let audio_only = !out.is_empty() && out.iter().all(|p| Destination::of(p) == Destination::Audio);
        let erosion = (!audio_only && decoded.is_none()).then(|| {
            crate::terrain_erosion::ErosionDevice::new(previous_renderer.as_deref().map(|r| &**r), crate::DeviceNeeds::ALL, loss.clone())
        });
        let parse_start = Instant::now();
        let ResolvedCall { profile, overrides, settings } = call;
        let profile_record = serde_json::json!({"name": profile.name, "version": profile.blocks.version, "blocks": profile.blocks});
        // Until the device is asked for, everything that fails is the document, its files or
        // the call: each refusal below is the scene's unless it says otherwise.
        let base = decoded.as_ref().map_or_else(|| scene_path.parent().unwrap_or(Path::new(".")), |input| input.base);
        // Only independently admitted inputs can be certified. A kept device
        // is fine, but preview installations can read private revision files.
        let writable_export = !kept && !no_write && !gpu_only
            && (audio_only || out.iter().any(|path| mp4_destination(path)));
        ensure_usage!(!requested_identity || writable_export,
            "--export-identity requires a one-shot render that writes MP4 or WAV");
        let identify_export = writable_export
            && (requested_identity || frame_start.is_some() || frame_end.is_some());
        let export_inputs = identify_export.then(|| {
            let inputs = crate::programs::session_inputs::Capture::default();
            let files = vork_inputs::ExportBytes::current().unwrap_or_default();
            inputs.lock().unwrap().host = vork_inputs::Receipt::for_export(files);
            inputs
        });
        let _export_inputs = export_inputs.as_ref().map(|inputs| crate::programs::session_inputs::enter(Some(inputs.clone())));
        if identify_export { opened.files.export = vork_inputs::ExportBytes::current(); }
        let warnings = warnings.with_sources(&opened.files);
        let _warning_scope = warnings.enter();
        let identity = if identify_export { crate::InputIdentity::Export } else { crate::InputIdentity::Reuse };
        // Picture admission validates the edited scene. Audio admission validates before an edit.
        // Only a subsequent change can invalidate the content checks for this render.
        let edited_audio = audio_only && edit.is_some();
        let defaults = profile.delivery_defaults();
        let call = crate::canvas::LookOverrides::new(&overrides, defaults, resolution);
        let camera = overrides.camera.as_deref();
        let camera_validated = decoded.as_ref().is_some_and(|input| input.camera_validated);
        let select_camera = |scene: &mut Arc<Scene>, validated: bool| -> Result<()> {
            if let Some(camera) = crate::camera_program::camera_change(scene, base, camera, validated)? {
                Arc::make_mut(scene).render.camera = Some(camera.to_owned());
            }
            Ok(())
        };
        let published_canvas = decoded.as_ref().is_some_and(|input| input.published_canvas) && edit.is_none();
        let retained_canvas_files = decoded.as_ref().filter(|_| published_canvas && !audio_only && camera.is_none())
            .and_then(|input| input.admitted_files());
        let world_look = decoded.as_mut().and_then(|input| input.world_look.take()).filter(|_| !audio_only);
        // Resolve the grid only after edits and delivery overrides establish
        // the film. Cache the pair so a moving preview can replay the same Arc.
        let sample_grid = |film| match (frame_budget, preview_scale) {
            (Some(budget), Some(scale)) => crate::realtime::scaled_resolution(film, scale, budget.effective_min_scale()).0,
            _ => film,
        };
        let admitted = if let Some(look) = world_look.as_deref().and_then(Option::as_ref)
            .filter(|look| look.call == call && look.scene.render.settings == settings
                && sample_grid(look.scene.render.camera_film()) == look.scene.render.resolution)
        {
            let (mut scene, files, notices) = look.replay()?;
            // The worker validated the selector against the same source revision.
            // When it is omitted, restore the open document's authored choice.
            let selected = camera.or_else(|| decoded.as_ref().and_then(|input| input.authored_camera()));
            if scene.render.camera.as_deref() != selected {
                Arc::make_mut(&mut scene).render.camera = selected.map(str::to_owned);
            }
            Some((scene, files, notices))
        } else {
            decoded.as_ref().filter(|input| input.published_canvas && !audio_only && camera.is_none())
                .and_then(|_| previous_canvas.as_ref()?.admitted(base, &settings, call))
                .map(|(scene, notices)| (scene, None, notices))
        };
        let reused_canvas_admission = admitted.as_ref().is_some_and(|(scene, ..)| scene.is_canvas());
        let ((scene, files), admission_warnings) = if let Some((scene, files, notices)) = admitted {
            ((scene, files), notices)
        } else {
            let admitted = crate::warnings::Notices::capture(|| {
                let validated = decoded.is_some();
                let mut scene = match decoded {
                    Some(input) => input.scene()?,
                    None => load_document(&scene_path, document.as_deref(), erosion.as_ref())?,
                };
                let (mut scene, files) = if audio_only {
                    if scene.render.settings != settings { Arc::make_mut(&mut scene).render.settings = settings; }
                    scene.validate_content(false).map_err(scene_error)?;
                    if let Some(edit) = edit { edit(Arc::make_mut(&mut scene)).map_err(scene_error)?; }
                    select_camera(&mut scene, camera_validated)?;
                    (effective_scene(scene, &overrides, defaults, resolution, true, edited_audio, false)?, None)
                } else {
                    admit_picture(scene, &scene_path, &profile, settings, &overrides, resolution,
                        edit, validated, camera_validated, view.is_none(), identity, &opened)?
                };
                let film = scene.render.resolution;
                let grid = sample_grid(film);
                if grid != film {
                    let render = Arc::make_mut(&mut scene).render_mut();
                    render.preview_film = Some(film);
                    render.resolution = grid;
                }
                if let Some(inputs) = &export_inputs {
                    let bytes = opened.files.export.as_ref().context("missing export snapshot")?;
                    let mut capture = || -> Result<()> {
                        if audio_only {
                            export_identity::capture_sound(&mut scene, base, bytes)
                        } else {
                            export_identity::resolve_programs(&scene, base, inputs)
                        }
                    };
                    capture().context("cannot establish export identity").map_err(scene_error)?;
                }
                Ok((scene, files))
            })?;
            if let Some(slot) = world_look {
                let ((scene, files), notices) = &admitted;
                *slot = Some(AdmittedLook::new(scene.clone(), files.clone(), call, notices.clone()));
            }
            admitted
        };
        let expansion_renderer = erosion.and_then(crate::terrain_erosion::ErosionDevice::into_opened);
        view::require_compatible_scene(view.as_ref(), scene.is_canvas())?;
        // An identified export hashes the effective camera. Session look admission
        // keeps the authored scene shared until a new device installation needs the view.
        let (scene, install_view) = match view.as_ref() {
            Some(view) if identify_export => (view.apply(scene)?, None),
            view => (scene, view),
        };
        let selects_camera = camera.is_some() || view.is_some();
        // Validate display output before device installation.
        crate::output_device::admit(&scene, &destinations, target).map_err(scene_error)?;
        // No output may replace a file the scene reads: the authored file, not a
        // session's private revision of it.
        let mut inputs = if no_write { Default::default() } else {
            let retained = retained_canvas_files.as_deref().filter(|_| reused_canvas_admission)
                .into_iter().flatten().map(|(path, _)| path.as_path());
            let dependencies = files.iter().flatten().map(PathBuf::as_path).chain(retained);
            crate::output_run::Inputs::of_scene(&scene, &scene_path, dependencies, &opened.files).map_err(scene_error)?
        };
        let raw_colors: std::collections::BTreeMap<_, _> = destinations.iter()
            .map(|destination| (destination.file.clone(), crate::output_device::RawColor::of(&scene, destination))).collect();
        let delivery_scene = DeliveryScene::from_scene(&scene);
        delivery_scene.validate_vector_request(&outputs)?;
        let delivery_plan = plan_delivery(&delivery_scene, &out, &outputs, at.as_ref(),
            frame_start, frame_end, reply_pixels.is_some() || reply_ids.is_some(), png_depth, exr_codec)?;
        validate_sample_window(sample_window, &scene.render.settings, &delivery_scene)?;
        let DeliveryPlan { first: first_frame, last: last_frame, ref still, implicit_still, exr_rate, fps } = delivery_plan;
        if let SequenceRecovery::Repair(lease) = recovery { inputs.lease = Some(lease.clone()); }
        if let Some(retry) = retry {
            let channels = resolve_outputs(outputs.clone(), &scene.render.aovs)?;
            let range = first_frame as u32..=last_frame as u32;
            let command = retry.sequence_key(&profile_record, &overrides, &channels, &range)?;
            inputs.request = Some(crate::output_run::resume::Request::new(command));
            let selection = crate::output_run::Selection::of(false, frame_start.is_some() || frame_end.is_some());
            if let Some(repair) = crate::output_run::resume::restore(&out, range, selection, &channels, &inputs)? {
                return retry.render_missing(repair, wall);
            }
        }
        let suppress_camera_cuts = selects_camera && has_camera_cuts(&scene);
        let mut scene = scene;
        if frame_budget.is_some() && install_view.is_none() && !scene.render.settings.integrator.is_path()
            && let Some(camera) = crate::camera_program::budget_ray_camera(&scene, base,
                &delivery_plan.frame_request(0, false), &opened, suppress_camera_cuts)?
        {
            let settings = &mut Arc::make_mut(&mut scene).render_mut().settings;
            settings.use_primary_rays(&profile.blocks.secondary);
            crate::warnings::approximated("budget_camera_rays", serde_json::json!({"camera": camera}),
                format!("frame budget: using authored camera rays for {camera:?} without projective calibration"));
        }
        let picture_identity = if let Some(inputs) = export_inputs.as_ref().filter(|_| !audio_only) {
            let proof = || export_identity::picture(&scene, base,
                files.context("scene input enumeration is incomplete")?,
                &profile, build_version, inputs, &opened, suppress_camera_cuts);
            Some(proof().context("cannot establish picture export identity").map_err(scene_error)?)
        } else {
            None
        };
        // Use fresh decoder lookup tables to observe all sound inputs, sharing
        // the picture's pinned bytes for any source that both streams consume.
        let mut sound_opened = crate::footage::Opened::default();
        sound_opened.files = opened.files.clone();
        let wav = |p: &PathBuf| {
            Destination::of(p) == Destination::Audio
        };
        if out.iter().any(wav) {
            drop(pages);
            if edit.is_some() {
                validate_audio_options(out.iter().all(wav), at.is_some(), gpu_only, &outputs, provisional, png_depth)?;
            }
            let mix = || {
                let mix = crate::audio::Mix::new_in(&scene, base, if identify_export { &sound_opened } else { &opened })?;
                let root = scene.render.root.as_deref().map(|n| mix.node(n)).transpose()?;
                mix.render_range(first_frame, last_frame, scene.render.fps, root)
            };
            let (frames, export_identity) = if identify_export {
                let (frames, audio) = export_identity::sound(&scene, base, build_version, mix)
                    .context("cannot establish audio export identity").map_err(scene_error)?;
                (frames, Some(export_identity::Identity { picture: None, audio: Some(audio) }))
            } else {
                (mix().map_err(scene_error)?, None)
            };
            let render_settings = serde_json::json!({
                "profile": profile_record, "samples": null, "adaptive": false, "denoise": false, "seed": null,
            });
            let mut sidecars = Vec::new();
            if !no_write {
                for path in &out {
                    std::fs::create_dir_all(
                        path.parent()
                            .filter(|p| !p.as_os_str().is_empty())
                            .unwrap_or(Path::new(".")),
                    )?;
                }
                // The owner picture delivery uses: lock the destinations, refuse sidecar
                // names it does not own, publish the new completion record last.
                let run = crate::output_run::OutputRun::begin(&out, &[], first_frame as u32..=last_frame as u32, crate::output_run::Selection::Clip, &inputs)?;
                for path in &out {
                    run.write_wav(path, &frames)?;
                }
                let mut metadata = Vec::new();
                for path in &out {
                    let meta = sidecar(path, "meta.json", None);
                    let timings = sidecar(path, "timings.json", None);
                    let mut record = serde_json::json!({"version":1,"kind":"audio","fps":scene.render.fps,"frame_start":first_frame,"frame_end":last_frame,"warnings":[],"render_settings":render_settings,"audio":{"sample_rate":vork_audio::SAMPLE_RATE,"channels":["L","R"],"samples":frames.len()}});
                    if let Some(identity) = &export_identity {
                        export_identity::record(&mut record, identity, path)?;
                    }
                    metadata.push((meta.clone(), serde_json::to_vec(&record)?));
                    run.write_sidecar(
                        &timings,
                        &serde_json::to_vec(
                            &serde_json::json!({"version":1,"audio":true,"wall_ms":wall.elapsed().as_secs_f64()*1000.}),
                        )?,
                    )?;
                    sidecars.extend([meta, timings]);
                }
                run.complete(&metadata)?;
            }
            return Ok(RenderedShot {
                report: serde_json::json!({"audio":true,"sample_rate":vork_audio::SAMPLE_RATE,"samples":frames.len(),"frames":last_frame+1-first_frame,"wall_ms":wall.elapsed().as_secs_f64()*1000.,"render_settings":render_settings,"warnings":[],"sidecars":sidecars,"interrupted":false}),
                installation: Installation::None,
                _encoders: Vec::new(),
                _slots: Vec::new(),
                _scene: None,
                _canvas: None,
                _renderer: previous_renderer,
                delivery: String::new(),
            });
        }
        // Explicit selections replace only their numbered files. A still alongside video has its own index.
        let still_index = still.as_ref().map(|still| still.index);
        let selected = if let Some(index) = still_index {
            Some(index..=index)
        } else if frame_start.is_some() || frame_end.is_some() {
            Some(first_frame as u32..=last_frame as u32)
        } else {
            None
        };
        // A range of a sequence is a chunk: it names its own sidecars. A still keeps the output's.
        let chunk = selected.clone().filter(|_| still_index.is_none());
        let (sound, audio_identity) = if !no_audio && !no_write && !gpu_only && out.iter().any(|p| video_destination(p)) {
            let prepare = || crate::audio::MovieSound::prepare(
                &scene, base, first_frame, last_frame, &out,
                if identify_export { &sound_opened } else { &opened },
            );
            if identify_export && crate::audio::may_have_audio(&scene) {
                let (sound, identity) = export_identity::sound(&scene, base, build_version, prepare)
                    .context("cannot establish audio export identity").map_err(scene_error)?;
                let audio = sound.as_ref().map(|_| identity);
                (sound, audio)
            } else {
                (prepare().map_err(scene_error)?, None)
            }
        } else {
            (None, None)
        };
        let export_identity = picture_identity.map(|picture| export_identity::Identity {
            picture: Some(picture), audio: audio_identity,
        });
        if identify_export {
            opened.files.export.as_ref().context("missing export snapshot")?.seal();
        }
        // Retain the device if it covers the scene's needs. A replacement
        // always discards installations created on the previous device.
        let needs = crate::rt::device_needs(&scene).map_err(scene_error)?;
        let device_reused = previous_renderer.as_ref().is_some_and(|renderer| renderer.provides(needs));
        if !device_reused {
            previous_install = None;
            previous_canvas = None;
        }
        // Receipts describe this request: creations and timings from earlier shots
        // on a retained device are excluded.
        let pipeline_timings_before: std::collections::BTreeMap<_, _> = previous_renderer.as_ref().filter(|_| device_reused)
            .map(|r| r.pipeline_timings().into_iter().collect()).unwrap_or_default();
        let shader_creation_start = previous_renderer.as_ref().filter(|_| device_reused).map_or(0, |r| crate::timing::creations(&r.device).len());
        previous_renderer = previous_renderer.or_else(|| expansion_renderer.map(SessionRenderer::new));
        let device_worker = scope.spawn(move || {
            loss.check()?;
            let needs = match previous_renderer {
                Some(renderer) if renderer.provides(needs) => return Ok(renderer),
                Some(renderer) if Arc::strong_count(&renderer) == 1 && Arc::strong_count(&renderer.0) == 1 => {
                    let combined = renderer.needs.with(needs);
                    drop(renderer);
                    combined
                }
                Some(renderer) => return renderer.beside(needs).map(SessionRenderer::new).map_err(setup),
                None => needs,
            };
            Renderer::providing_in(None, needs, loss).map(SessionRenderer::new).map_err(setup)
        });

        let loop_still = still_index.filter(|_| !out.iter().any(|p| video_destination(p)));
        let output_start = loop_still.map_or(first_frame, |i| i as usize);
        let output_index = |frame: usize| (output_start + frame) as u32;
        let cancellable_still = reply_pixels.is_some() || reply_ids.is_some() || (loop_still.is_some() && stop.as_ref().is_some_and(|s| s.superseding()));
        // A 2D canvas (composition: {space: "2d"}) renders through the canvas stage.
        if scene.is_canvas() {
            anyhow::ensure!(
                reply_ids.is_none(),
                anyhow::anyhow!("an object_index reply requires a 3D world; the open scene is a 2D canvas")
                    .context(FailureKind::Requires3dScene)
            );
            drop(pages);
            return crate::canvas::render(crate::canvas::Request {
                base: base.to_path_buf(),
                reply_pixels, sample_window, scene, call, out, outputs, still: delivery_plan.still, first_frame, last_frame, selected, chunk, output_start, cancellable_still, pipeline_timings_before, png_depth, exr_codec, raw_colors, display: target, no_write, gpu_only, diagnostics, stop, profile_record, export_identity, device_reused,
                sound, opened, kept: previous_canvas, published_canvas, admission_warnings, inputs,
            }, device_worker, &warnings, wall);
        }
        // HDR code values are written in 16 bits, whatever depth was asked for.
        let png_depth = target.png_depth(png_depth);
        let outputs = Outputs::new(resolve_outputs(outputs, &scene.render.aovs)?);
        let scene_parse_ms = parse_start.elapsed().as_secs_f64() * 1000.;
        let at = still.as_ref().map(|still| still.time);
        let [w, h] = scene.render.resolution;
        // A trailing separator always names a directory, whatever its extension.
        let mut picture = delivery_plan.picture(&out, &outputs, reply_pixels.is_some() || reply_ids.is_some(), gpu_only, png_depth);
        let sequence_denoise_requested = picture.frames > 1
            && scene.render.settings.integrator.denoiser().is_some_and(|d| d.sequence);
        if sequence_denoise_requested {
            picture.install_readback.depth_ids = true;
            picture.install_readback.float.depth = true;
            picture.install_readback.float.motion = true;
        }
        let PictureDelivery { ref video_paths, ref directory_paths, frames, still_pass, readback, install_readback } = picture;
        let video = !video_paths.is_empty();
        let in_flight = FRAMES_IN_FLIGHT.min(frames);
        let ring_depth = constants::OUTPUT_RING_DEPTH;
        let ring_entries = (in_flight * ring_depth).min(frames);
        // Loop positions count from the range's first frame; files, sidecars and
        // times use absolute frame indices.

        let frame_request = |frame: usize| delivery_plan.frame_request(frame, video);
        let frame_time = |frame: usize| frame_request(frame).numeric().expect("validated output time");
        if video {
            i64::try_from(last_frame - first_frame).ok().and_then(|frames| frames.checked_mul(fps.denominator())).context("video timestamp overflow").map_err(scene_error)?;
        }
        for path in &out {
            let directory = if video_destination(path) || still_image_destination(path) || exr_destination(path) {
                path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
            } else { path };
            std::fs::create_dir_all(directory)?;
        }
        // A failed recording invalidates the installation, including its retained
        // simulation and image producers. Replay from the admitted source exactly once.
        let default_denoise = scene.render.settings.fallback.is_some();
        let mut recovery_source = default_denoise.then(|| scene.clone());
        let (renderer, installed, mut encoders, encoder_prepare_ms, encoder_attach_ms, output_run) =
            std::thread::scope(|prepare_scope| -> Result<_> {
                // Device-independent encoder preparation can begin
                // before joining device creation; stills spawn no worker.
                let prepare = video.then(|| {
                    prepare_scope.spawn(|| -> Result<_> {
                        let start = Instant::now();
                        let prepared = video_paths
                            .iter()
                            .map(|path| {
                                Encoder::prepare(
                                    Backend::Auto,
                                    w,
                                    h,
                                    fps,
                                    EncodeSettings { diagnostics, primaries: target.video_primaries(), ..EncodeSettings::default() },
                                    path,
                                ).map_err(device)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        Ok((prepared, start.elapsed().as_secs_f64() * 1000.))
                    })
                });
                vork_slang::progress::phase(vork_slang::progress::Phase::Render("Render: preparing scene, shaders and encoder"), 0);
                let renderer = match device_worker
                    .join()
                    .map_err(|panic| panicked("device creation worker", panic))
                    .and_then(|result| result)
                {
                    Ok(renderer) => renderer,
                    Err(error) => {
                        // Consume the scoped handle even on device failure so a
                        // preparation panic cannot replace the original error.
                        if let Some(worker) = prepare {
                            let _ = worker.join();
                        }
                        return Err(error);
                    }
                };
                if diagnostics {
                    report_adapter(&renderer.adapter_info);
                }
                let revision = vork_slang::RevisionFiles::current();
                let (installed, encoders, encoder_prepare_ms, encoder_attach_ms, output_run) =
                    std::thread::scope(|scope| -> Result<_> {
                        // The install worker owns the scene: it walks its nodes and drops it, so it has the stack
                        // a scene nested to its limit needs.
                        let compiler_inputs = crate::programs::session_inputs::current();
                        let install = vork_scene::scene_thread().spawn_scoped(scope, || -> Result<_> {
                            let _revision = revision.enter();
                            let _inputs = crate::programs::session_inputs::enter(compiler_inputs);
                            let _warning_scope = warnings.enter();
                            let mut plan = install_plan(&renderer, &scene, install_readback, outputs.light_groups(), outputs.cryptomatte(),
                                frames, video || gpu_only, frame_request(0), target, kept.then(|| pages.unwrap_or_default()), &opened, suppress_camera_cuts)?;
                            #[cfg(test)]
                            {
                                plan.options.test_blas_triangle_limit = test_blas_triangle_limit;
                            }
                            if cfg!(target_os = "macos") || kept || frame_budget.is_some() {
                                plan.options.renderer_arc = Some(renderer.0.clone());
                            }
                            if frame_budget.is_some() {
                                plan.options.provisional_shaders = true;
                                #[cfg(test)]
                                {
                                    plan.options.variants = test_provisional_variants
                                        .clone()
                                        .unwrap_or(crate::pipelines::VariantCompile::Background);
                                }
                                #[cfg(not(test))]
                                {
                                    plan.options.variants = crate::pipelines::VariantCompile::Background;
                                }
                                plan.requires_pinned = false;
                            }
                            let delivery_wants_denoise = !realtime_overrides.skip_denoise
                                && !sample_window.is_some_and(|window| window.denoise == Some(false));
                            let denoiser_unavailable = plan.denoiser_unavailable.take();
                            let result = 'install: {
                                if let Some((mut installed, key)) = previous_install.take() {
                                    let camera = view.as_ref().map(|_| vork_scene::v2::Node::SESSION_VIEW_NAME)
                                        .or(scene.render.camera.as_deref());
                                    let changed_view = installed.scene().render.camera.as_deref() != camera;
                                    let diagnostic = plan.options.diagnose_camera.then_some(&plan.options.initial_time);
                                    // Multi-frame variants can also draw a still. Keep the
                                    // multi-frame installation available for the next clip.
                                    let view_update = match (view.as_ref(), installed.view_node()) {
                                        (Some(view), Some(index)) => Some(Some((view, index))),
                                        (None, _) => Some(None),
                                        (Some(_), None) => None,
                                    };
                                    if let Some(view_update) = view_update
                                        && key == plan.delivery && (!plan.requires_pinned || installed.pinned_variants)
                                        && installed.select_camera(camera, diagnostic)
                                        && installed.resize_view(&renderer, &scene, frame_budget.is_some())?
                                        && match view_update {
                                            Some((view, index)) => installed.set_view(view, index, &renderer.uploads)?,
                                            None => true,
                                        }
                                        && installed.set_request_denoise(&renderer, &plan.options.render.as_ref().unwrap_or(&scene.render).settings)? {
                                        installed.check_deferred_shaders()?;
                                        if frame_budget.is_none() && installed.pending_shaders() > 0 {
                                            renderer.compiler.wait_while_pending(|| {
                                                installed.check_deferred_shaders().is_ok() && installed.pending_shaders() > 0
                                            })?;
                                            installed.check_deferred_shaders()?;
                                        }
                                        if installed.promote_provisional_path() {
                                            installed.release_reusable_slot();
                                        }
                                        installed.warnings.replay();
                                        installed.set_sampling(&renderer, plan.samples, scene.render.settings.seed)
                                            .with_context(|| format!("update samples for {}", scene_path.display()))?;
                                        break 'install Ok((installed, plan.delivery, true, changed_view));
                                    }
                                    drop(installed);
                                }
                                // Only fresh file-range installations can restore their producer
                                // history. Keep their pre-normalization input after ruling out reuse.
                                if recovery_source.is_none() && !video && frames > 1 && sample_window.is_none()
                                    && scene.compute_materials().next().is_some()
                                {
                                    recovery_source = Some(scene.clone());
                                }
                                install_requested_world(&renderer, scene, base, plan.options, install_view)
                                .with_context(|| format!("install scene {}", scene_path.display()))
                                .map(|installed| (installed, plan.delivery, false, true))
                            }?;
                            if let Some(error) = denoiser_unavailable.filter(|_| delivery_wants_denoise) {
                                crate::denoise::warn_unavailable(&error);
                            }
                            Ok(result)
                        }).expect("start the scene install worker");
                        let (prepared, preparation_ms) = match prepare {
                            Some(worker) => worker.join().map_err(|panic| panicked("encoder preparation worker", panic))??,
                            None => (Vec::new(), 0.),
                        };
                        for prepared in &prepared {
                            prepared.validate_fallback_with_health(frames as u64, Some(&renderer.device), renderer.errors.health()).map_err(device)?;
                        }
                        let output_run = if no_write || gpu_only { None } else {
                            Some(crate::output_run::OutputRun::begin(&out, &outputs.0,
                                selected.clone().unwrap_or(first_frame as u32..=last_frame as u32),
                                crate::output_run::Selection::of(still_index.is_some(), chunk.is_some()), &inputs)?)
                        };
                        let attach_start = Instant::now();
                        // Attach is the longer branch; keep pipeline creation from contending.
                        renderer.compiler.set_critical(!prepared.is_empty());
                        let encoders = prepared
                            .into_iter()
                            .map(|prepared| {
                                prepared.open_with_health(
                                    renderer.errors.health().clone(),
                                    renderer.device.clone(),
                                    renderer.queue.clone(),
                                    frames as u64,
                                    ring_entries,
                                ).map_err(device)
                            })
                            .collect::<Result<Vec<_>>>();
                        renderer.compiler.set_critical(false);
                        let encoders = encoders?;
                        let encoder_attach_ms = attach_start.elapsed().as_secs_f64() * 1000.;
                        let installed = install
                            .join()
                            .map_err(|panic| panicked("scene install worker", panic))??;
                        if video || gpu_only || readback.color || readback.color16 || readback.float.color {
                            installed.0.warn_shutter_copies(&profile.name, shutter_probe_indices(frames).map(&frame_request)
                                .chain(still.as_ref().filter(|_| still_pass).map(|still| still.request.clone())));
                        }
                        installed.0.validate_output_exposures(delivery_plan.medium_requests(&picture, gpu_only),
                            installed.0.render().settings.samples, sample_window).map_err(scene_error)?;
                        validate_simulation_requests(&installed.0, (0..frames).map(&frame_request)
                            .chain(still.as_ref().filter(|_| still_pass).map(|still| still.request.clone()))).map_err(scene_error)?;
                        Ok((installed, encoders, preparation_ms, encoder_attach_ms, output_run))
                    })?;
                if diagnostics {
                    vork_slang::progress::line(format!(
                        "pipeline cache supported: {}",
                        renderer.pipeline_cache_supported()
                    ));
                }
                Ok((
                    renderer,
                    installed,
                    encoders,
                    encoder_prepare_ms,
                    encoder_attach_ms,
                    output_run,
                ))
            })?;
        #[cfg(test)]
        { *renderer.test_compute_fault_frames.lock().unwrap() = test_compute_fault_frames; }
        let (mut installed, mut delivery, install_reused, diagnose_view) = installed;
        let effective = &installed.render().settings;
        let adaptive = installed.path.as_ref().is_some_and(|path| path.adaptive());
        let delivery_settings = |settings: &vork_scene::Settings| {
            world_render_settings(settings, adaptive, [w, h], &profile_record, frames, sample_window)
        };
        let mut render_settings = delivery_settings(effective);
        vork_slang::progress::line(format!("render: {}; {}; {} frames",
            profile.name, world_settings_summary(&render_settings), frames));
        let encoder_readback = video.then(|| encoders.iter().any(|e| e.uses_pixel_readback()));
        let sequence_denoise = frames > 1
            && effective.integrator.denoiser().is_some_and(|d| d.sequence)
            && installed.plan.effects.denoise
            && installed.main_outputs.beauty;
        let precision = if sequence_denoise || directory_paths.iter().any(|p| exr_destination(p)) {
            crate::ReadbackPrecision::Float
        } else {
            crate::ReadbackPrecision::Packed
        };
        let in_flight = if sequence_denoise { 1 } else { in_flight };
        // One slot can render the whole shot. Measure its actual allocations,
        // including the driver's BLAS sizes, before admitting overlapping frames.
        // Admission measures a fresh slot's full cost for overlapping frames.
        let reusable = if in_flight == 1 && encoders.is_empty()
            && installed.reusable_slot.as_ref().is_some_and(|slot| slot.matches_shot(&installed, precision))
        {
            installed.reusable_slot.take().map(|slot| *slot)
        } else {
            installed.release_reusable_slot();
            None
        };
        let history = installed.ray_history.take().filter(|_| in_flight == 1 && reusable.is_none());
        let budget_before = (in_flight > 1).then(|| crate::residency::gpu_usage_headroom(&renderer.device)).flatten();
        let first_slot = if sample_window.is_some_and(|window| window.first != 0) {
            *progressive_slot.context("previous sample accumulation expired")?
        } else if let Some(slot) = reusable {
            slot
        } else { match history {
            Some(history) => FrameSlot::resume_ray_history(&installed, &renderer, precision, Some(*history)),
            None => installed.create_frame_slot(&renderer, precision),
        }.map_err(device)? };
        let in_flight = match budget_before.zip(crate::residency::gpu_usage_headroom(&renderer.device)) {
            Some(((before,_),(after,free))) if after.saturating_sub(before)
                .saturating_mul((in_flight - 1) as u64) > free => 1,
            _ => in_flight,
        };
        let mut slots = Vec::with_capacity(in_flight);
        slots.push(first_slot);
        for _ in 1..in_flight {
            slots.push(installed.create_frame_slot(&renderer, precision).map_err(device)?);
        }
        // Encoder entries are attached before installation. A serialized shot
        // cycles through the same output ring with its one geometry slot.
        for phase in 0..ring_entries.div_ceil(in_flight) {
            for (index, slot) in slots.iter_mut().enumerate() {
                if phase * in_flight + index >= ring_entries {
                    continue;
                }
                if phase != 0 {
                    let spare = crate::ring::Entry::new(
                        &renderer.device,
                        &slot.view.post.pixels,
                        u64::from(w) * u64::from(h) * 4,
                        slot.view.float_output,
                        installed.readback,
                        slot.view.aovs.len(),
                        slot.view.post.planes,
                    );
                    let previous = std::mem::replace(&mut slot.ring, spare);
                    slot.spare_ring.push_back(previous);
                }
                for encoder in &mut encoders {
                    slot.ring.encoder_surfaces.push(encoder.create_surface().map_err(setup)?);
                }
                if let Some(output) = slot
                    .ring
                    .encoder_surfaces
                    .first()
                    .and_then(|s| s.texture.as_ref())
                {
                    if output.format() == renderer.output_format() {
                        slot.set_output(&installed, &renderer, output.clone()).map_err(device)?;
                        slot.ring.output =
                            Some((slot.view.output.clone(), slot.view.output_bind.clone()));
                    }
                }
            }
        }
        for slot in &mut slots {
            slot.advance_ring();
        }
        let png_outputs: Vec<_> = if no_write || gpu_only {
            Vec::new()
        } else {
            directory_paths
                .iter()
                .map(|path| {
                    FrameOutputWriter::new(
                        (*path).clone(),
                        output_run.as_ref().expect("picture output run").sink(path),
                        w,
                        h,
                        outputs.clone(),
                        exr_destination(path),
                        exr_codec,
                        png_depth,
                        if still_pass { 1 } else { ring_entries },
                        still_index.map_or(first_frame, |index| index as usize),
                        if exr_destination(path) {exr_rate} else {(1,1)},
                        target.display,
                        raw_colors[*path],
                        if exr_destination(path) { installed.cryptomatte.exr_attributes() } else { Vec::new() },
                    )
                })
                .collect()
        };
        let png_workers: usize = png_outputs.iter().map(|p| p.worker_count).sum();
        // Frames whose display image is delivered report its exposure.
        if video || gpu_only || readback.color || readback.color16 {
            crate::display_stats::prepare(&renderer);
        }
        installed.warn_view_enclosures(&frame_request(0));
        if still_pass && let Some(still) = &still {
            installed.warn_view_enclosures(&still.request);
        }
        // Preparation is complete: install's and the frame slots' pipelines all exist, and a cold 3D
        // install has spent seconds in the driver for them. Save them now, in the background, so a
        // render that is killed before it ends does not cost the next process that compile again.
        renderer.save_pipelines_soon();
        let ready_ms = wall.elapsed().as_secs_f64() * 1000.;
        vork_slang::progress::phase(vork_slang::progress::Phase::Render("Rendering frames"), frames);
        let loop_start = Instant::now();
        let mut samples = Vec::new();
        let mut metadata_frames = Vec::new();
        let mut frame_light_groups = Vec::new();
        let mut camera_frames = Vec::new();
        let mut selected_picture = None;
        let mut invalid_pixel_count = 0u64;
        let mut first_invalid_pixel: Option<(u32, String, [u32; 2])> = None;
        let mut frame_exposures = Vec::new();
        let mut warned_camera = false;
        let obstruction = diagnose_view.then(|| installed.obstruction_at(&frame_request(0))).flatten();
        let mut first_frame_ms = 0.;
        // Stage totals over every collected exposure, including a selected still.
        let mut gpu_spans_total = vec![Some(0.); constants::GPU_SPANS.len()];
        let mut observed_gpu_exposures = 0usize;
        let (mut denoise_busy_ms, mut denoise_wait_ms) = (0., 0.);
        let (mut subsurface_walks, mut capped_walks) = (0u64, 0u64);
        let mut stage_totals = |timing: &crate::frame::FrameTiming| {
            observed_gpu_exposures += 1;
            let mut spans = timing.gpu_spans_ms.iter().peekable();
            for (&name, total) in constants::GPU_SPANS.iter().zip(&mut gpu_spans_total) {
                let measured = spans.next_if(|(span, _)| *span == name);
                *total = total.zip(measured).map(|(sum, (_, ms))| sum + ms);
            }
            denoise_busy_ms += timing.denoise_pack_ms + timing.denoise_filter_ms + timing.denoise_upload_ms;
            denoise_wait_ms += timing.denoise_wait_ms;
            subsurface_walks += timing.subsurface_walks;
            capped_walks += timing.capped_subsurface_walks;
        };

        let expect_full_coverage = !installed.render().background.transparent()
            && installed.scene().compositor().is_empty();
        let mut observe = |p: &crate::FrameReadback, index, request: &vork_time::Request| {
            stage_totals(&p.timing);
            let count = p.timing.invalid_pixels.values().map(|pixels| pixels.count).sum::<u64>();
            invalid_pixel_count += count;
            if first_invalid_pixel.is_none() {
                first_invalid_pixel = p.timing.invalid_pixels.iter().find_map(|(view, pixels)|
                    pixels.coordinates.first().map(|&xy| (index, view.clone(), xy)));
            }
            if !warned_camera {
                warned_camera = crate::mesh_obstruction::warn_frame(p.exposure, index, request, obstruction.as_ref());
            }
            warn_incomplete_coverage(p.exposure, p.uncovered_pixels, expect_full_coverage, index);
            count
        };
        let mut submit_cpu = vec![None; slots.len()];
        let mut output_release_ms = vec![0.; slots.len()];
        // A video cannot skip a frame; per-frame files can, so the rest of the range renders.
        let mut refused = Refusals::default();
        let mut redos = 0u32;
        let mut redo_ms = 0.;
        for slot in &mut slots {
            slot.sample_window = sample_window;
            if sample_window.is_some() { slot.advance_ring(); }
            slot.profile = diagnostics;
            if cancellable_still { slot.stop_still = stop.clone(); }
            slot.realtime = realtime_overrides;
            slot.sequence_capture = sequence_denoise;
            slot.write_color = !sequence_denoise && (video || gpu_only);
        }
        let producer_times = |installed: &InstalledScene| installed.compute.as_ref().map_or((Default::default(), 0.), |compute| {
            (compute.simulation_time(), compute.takes.as_ref().map_or(0., |takes| takes.load_ms()))
        });
        // Replay time is kept per render request: a reused install starts this
        // render's own account, and late pairs of earlier renders stay theirs.
        let load_before = if install_reused {
            if let Some(compute) = &installed.compute { compute.begin_render_timing(); }
            producer_times(&installed).1
        } else { 0. };
        // Producer time of installs this render replaced, and the share of the
        // current install's take load total that predates this render.
        let prior = std::cell::Cell::new((crate::compute::ReplayTime::default(), -load_before));
        #[cfg(all(test, target_os = "linux"))]
        let settle_next_submit = std::cell::Cell::new(test_settle_after_first_submit);
        let mut recover = |installed: &mut Box<InstalledScene>, slots: &mut [FrameSlot], time: vork_time::Request| -> Result<()> {
            renderer.errors.check()?;
            let source = recovery_source.as_ref().context("no admitted source for recovery")?.clone();
            renderer.device.poll(wgpu::PollType::wait_indefinitely())?;
            let mut plan = install_plan(&renderer, &source, install_readback, outputs.light_groups(), outputs.cryptomatte(),
                frames, video || gpu_only, time, target, kept.then(|| installed.static_resources.clone()), &opened, suppress_camera_cuts)?;
            #[cfg(test)]
            {
                plan.options.test_blas_triangle_limit = test_blas_triangle_limit;
            }
            #[cfg(test)]
            assert_eq!(plan.delivery.ends_with("|generic-path-clip"), delivery.ends_with("|generic-path-clip"), "recovery changed clip policy");
            plan.options.reservations = installed.reservations;
            let revision = vork_slang::RevisionFiles::current();
            let inputs = crate::programs::session_inputs::current();
            let replacement = std::thread::scope(|scope| -> Result<_> {
                vork_scene::scene_thread().spawn_scoped(scope, || {
                    let _revision = revision.enter();
                    let _inputs = crate::programs::session_inputs::enter(inputs);
                    let _warnings = warnings.enter();
                    install_requested_world(&renderer, source, base, plan.options, install_view)
                })?.join().map_err(|panic| panicked("fallback install worker", panic))?
            })?;
            let (replay, load) = producer_times(installed);
            let (previous_replay, previous_load) = prior.get();
            prior.set((previous_replay.plus(replay), previous_load + load));
            *installed = replacement;
            #[cfg(all(test, target_os = "linux"))]
            settle_next_submit.set(test_settle_after_first_submit);
            delivery = plan.delivery;
            render_settings = delivery_settings(&installed.render().settings);
            for slot in slots {
                // The entire old queue was fenced above. Drop the invalid recording
                // and keep only its delivery ring when constructing the replacement.
                slot.pending = false;
                slot.completed = None;
                let stop = slot.stop_still.clone();
                installed.refresh_frame_slot(&renderer, slot)?;
                slot.stop_still = stop;
            }
            Ok(())
        };
        let mut can_recover = default_denoise && renderer.failed_gpu_denoiser.get().is_none();
        let mut fallback_first_frame = None;
        let mut interrupted = false;
        let rendered = (|| -> Result<_> {
        let mut seq_denoise_busy_ms = 0.;
        let mut seq_denoise_wait_ms = 0.;
        let mut seq_warned_camera = false;
        let mut memory_frames = Vec::new();
        let mut frame = 0;
        let mut next_submit = 0;
        let mut refused_successors = std::collections::BTreeMap::new();
        let mut redo_started = None;
        struct PendingSequenceFrame {
            frame_idx: usize,
            output_index: u32,
            request: vork_time::Request,
            time: f32,
            uniform: crate::Uniform,
            compositor_snapshot: Option<crate::compositor::SequenceSnapshot>,
            camera: crate::CameraRecord,
            timing: crate::frame::FrameTiming,
            output: crate::FrameOutput,
            invalid_count: u64,
            cpu_thread_ms: Option<f64>,
            collect_wall_ms: f64,
            output_release_wall_ms: f64,
            encode_pipe_wait_wall_ms: f64,
        }
        let seq_radius = crate::denoise::sequence::DEFAULT_WINDOW_RADIUS;
        let mut seq_window = crate::denoise::sequence::SequenceWindow::new(seq_radius);
        let mut seq_pending: std::collections::VecDeque<PendingSequenceFrame> = std::collections::VecDeque::new();
        let mut seq_window_first: usize = 0;
        let seq_shutter = installed.render().motion_blur.as_ref().map_or(0., |m| m.shutter);
        let seq_capture_outputs = crate::ReadbackOutputs {
            color: false,
            color16: false,
            depth_ids: true,
            normals: readback.normals,
            motion: readback.motion,
            aovs: readback.aovs,
            light_groups: readback.light_groups,
            cryptomatte: readback.cryptomatte,
            path_passes: readback.path_passes,
            float: crate::FloatOutputs {
                color: false,
                noisy_image: readback.float.noisy_image,
                depth: true,
                normals: readback.float.normals,
                motion: true,
            },
        };
        let seq_delivery_color_readback = if gpu_only || (video && (directory_paths.is_empty() || still_pass)) {
            crate::ReadbackOutputs::default()
        } else {
            crate::ReadbackOutputs {
                color: readback.color,
                color16: readback.color16,
                float: crate::FloatOutputs { color: readback.float.color, ..crate::FloatOutputs::NONE },
                ..Default::default()
            }
        };
        let deliver_sequence_one = |
            seq_window: &mut crate::denoise::sequence::SequenceWindow,
            seq_pending: &mut std::collections::VecDeque<PendingSequenceFrame>,
            seq_window_first: &mut usize,
            installed: &InstalledScene,
            slots: &mut [FrameSlot],
            encoders: &mut [Encoder],
            metadata_frames: &mut Vec<serde_json::Value>,
            frame_light_groups: &mut Vec<serde_json::Value>,
            frame_exposures: &mut Vec<(usize, crate::Exposure)>,
            camera_frames: &mut Vec<crate::CameraRecord>,
            samples_log: &mut Vec<serde_json::Value>,
            denoise_busy_ms: &mut f64,
            denoise_wait_ms: &mut f64,
            first_frame_ms: &mut f64,
            warned_camera: &mut bool,
        | -> Result<()> {
            let mut pending = seq_pending.pop_front().expect("pending sequence frame");
            let center = pending.frame_idx - *seq_window_first;
            let (accumulated, seq_stats) = seq_window.accumulate(center, seq_shutter);
            let sample_count = seq_window.frame(center).sample_count;

            let slot = &mut slots[0];
            let release_start = Instant::now();
            if slot.ring.frame.is_some() {
                slot.advance_ring();
                if let Some(previous) = slot.ring.frame.take() {
                    for (encoder, surface) in encoders.iter_mut().zip(&mut slot.ring.encoder_surfaces) {
                        encoder.release(previous as u64, surface).map_err(device)?;
                    }
                }
            }
            let release_ms = release_start.elapsed().as_secs_f64() * 1000.;

            let delivered = slot.deliver_sequence_frame(
                installed,
                &renderer,
                pending.time,
                &pending.request,
                pending.uniform,
                &accumulated,
                sample_count,
                pending.compositor_snapshot.as_ref(),
                video || gpu_only,
                seq_delivery_color_readback,
            ).map_err(device)?;
            if let Some(snapshot) = pending.compositor_snapshot.take() {
                slot.recycle_compositor_snapshot(snapshot);
            }

            if !*warned_camera {
                *warned_camera = crate::mesh_obstruction::warn_frame(
                    delivered.exposure,
                    pending.output_index,
                    &pending.request,
                    obstruction.as_ref(),
                );
            }
            warn_incomplete_coverage(
                delivered.exposure,
                delivered.uncovered_pixels,
                expect_full_coverage,
                pending.output_index,
            );
            if video_paths.iter().any(|path| mp4_destination(path)) {
                ensure_usage!(
                    delivered.exposure.is_some_and(|e| e.coverage == 1.),
                    "MP4 requires an opaque final image; transparency requires .mov (ProRes 4444)"
                );
            }
            let encode_push_ms = push_encoders(encoders, slot, pending.frame_idx, &delivered.submission)?;

            pending.timing.denoise_wait_ms += delivered.denoise_ms.wait_ms;
            pending.timing.denoise_pack_ms += delivered.denoise_ms.pack_ms + seq_stats.temporal_ms;
            pending.timing.denoise_filter_ms += delivered.denoise_ms.filter_ms;
            pending.timing.denoise_upload_ms += delivered.denoise_ms.upload_ms;
            *denoise_busy_ms += delivered.denoise_ms.pack_ms
                + seq_stats.temporal_ms
                + delivered.denoise_ms.filter_ms
                + delivered.denoise_ms.upload_ms;
            *denoise_wait_ms += delivered.denoise_ms.wait_ms;

            if video || outputs.has(Output::Camera) {
                camera_frames.push(pending.camera);
            }
            if samples_log.is_empty() {
                *first_frame_ms = loop_start.elapsed().as_secs_f64() * 1000.;
            }
            if let Some(exposure) = delivered.exposure {
                frame_exposures.push((pending.output_index as usize, exposure));
            }
            let mut row = serde_json::json!({
                "index": pending.output_index,
                "time": pending.request.numeric().expect("validated output time"),
                "camera": if installed.view_active() { VIEW_CAMERA } else { installed.camera_name_at_request(&pending.request)? },
                "depth_unit_m": pending.camera.depth_unit_m,
                "terminated_medium_paths": pending.timing.terminated_medium_paths,
                "discarded_medium_radiance": pending.timing.discarded_medium_radiance,
                "dropped_path_samples": pending.timing.dropped_path_samples,
                "dropped_light_samples": pending.timing.dropped_light_samples,
                "invalid_pixel_count": pending.invalid_count,
                "invalid_pixels": &pending.timing.invalid_pixels,
                "exposure": delivered.exposure.map(|e| e.json()),
            });
            if let Some(stats) = pending.output.crypto_stats {
                row["cryptomatte"] = serde_json::json!({
                    "truncated_pixels": stats.truncated_pixels,
                    "max_discarded_coverage": stats.max_discarded_coverage,
                });
            }
            metadata_frames.push(row);
            if !installed.light_groups.is_empty() {
                frame_light_groups.push(installed.light_groups_meta_at_request(&pending.request)?);
            }
            samples_log.push(serde_json::json!({
                "frame": pending.output_index,
                "time": pending.time,
                "cpu_thread_ms": pending.cpu_thread_ms,
                "encode_push_wall_ms": encode_push_ms,
                "output_release_wall_ms": pending.output_release_wall_ms + release_ms,
                "encode_pipe_wait_wall_ms": pending.encode_pipe_wait_wall_ms + slot.ring.encoder_surfaces.iter().map(|s| s.pipe_wait_ms()).sum::<f64>(),
                "collect_wall_ms": pending.collect_wall_ms,
                "cpu_prepare_ms": pending.timing.cpu_prepare_ms,
                "cpu_submit_ms": pending.timing.cpu_submit_ms,
                "cpu_finish_ms": pending.timing.cpu_finish_ms,
                "denoise_wait_ms": pending.timing.denoise_wait_ms,
                "denoise_pack_ms": pending.timing.denoise_pack_ms,
                "denoise_filter_ms": pending.timing.denoise_filter_ms,
                "denoise_upload_ms": pending.timing.denoise_upload_ms,
                "sequence_denoise_ms": seq_stats.temporal_ms,
                "sequence_mean_neighbors": seq_stats.mean_neighbor_weight,
                "sequence_fallback_fraction": seq_stats.fallback_fraction,
                "timing_source": pending.timing.timing_source,
                "gpu_ms": pending.timing.gpu_work_ms(),
                "gpu_elapsed_ms": pending.timing.gpu_elapsed_ms,
                "gpu_spans_ms": &pending.timing.gpu_spans_ms,
                "gpu_pass_complete": pending.timing.gpu_pass_complete(),
                "nonfinite": pending.timing.nonfinite,
                "terminated_medium_paths": pending.timing.terminated_medium_paths,
                "discarded_medium_radiance": pending.timing.discarded_medium_radiance,
                "dropped_path_samples": pending.timing.dropped_path_samples,
                "dropped_light_samples": pending.timing.dropped_light_samples,
                "invalid_pixel_count": pending.invalid_count,
                "invalid_pixels": &pending.timing.invalid_pixels,
                "sample_count": pending.timing.sample_count,
                "variants_pending": pending.timing.variants_pending,
                "path_kernel": pending.timing.path_kernel,
            }));

            pending.output.rgba = delivered.rgba;
            pending.output.rgba16 = delivered.rgba16;
            pending.output.linear_rgba = delivered.linear_rgba;
            pending.output.exposure = delivered.exposure;
            pending.output.timing = pending.timing;
            if !still_pass && !png_outputs.is_empty() {
                let ready = Arc::new(pending.output);
                for writer in &png_outputs {
                    writer.push_output(pending.output_index as usize, ready.clone())?;
                }
            }

            if center >= seq_window.radius() && seq_window.len() > 1 {
                seq_window.pop_front();
                *seq_window_first += 1;
            }
            Ok(())
        };
        while frame < frames {
            let stopping = stop.as_ref().is_some_and(|stop| stop.requested());
            if stopping && frame == next_submit && (frame > 0 || cancellable_still) { interrupted = true; break; }
            let mut deferred_capture = false;
            let attempt = (|| -> Result<_> {
                // Deliver the first accepted frame before recording successors:
                // advancing their simulations can take minutes on the host.
                // Once output has started, restore the normal overlap window.
                let submit_limit = frame + if samples.is_empty() { 1 } else { in_flight };
                while next_submit < frames && next_submit < submit_limit {
                    if stopping && next_submit > 0 { break; }
                    // An exposure that already knows it must redo holds its
                    // successors back so the simulation cursor stays at this
                    // exposure instead of advancing and rewinding on retry.
                    let held = next_submit.checked_sub(1).map(|previous| &slots[previous % slots.len()])
                        .is_some_and(|previous| previous.pending && previous.redo_known());
                    if held { break; }
                    if refused_successors.contains_key(&output_index(next_submit)) {
                        if frame == next_submit {
                            let (error, needs_images) = refused_successors.remove(&output_index(frame)).unwrap();
                            deferred_capture = needs_images;
                            return Err(error);
                        }
                        break;
                    }
                    let i = next_submit % slots.len();
                    let slot = &mut slots[i];
                    let cpu_start = thread_cpu_ms();
                    // `ring.frame` is a delivered frame the entry still holds. Advance
                    // past it once, and free the next entry's frame before reuse; a
                    // redone frame's entry was never delivered, so resubmission keeps
                    // it and frame f stays on encoder entry f % ring_entries.
                    let release_start = Instant::now();
                    if !sequence_denoise && slot.ring.frame.is_some() {
                        slot.advance_ring();
                        if let Some(previous) = slot.ring.frame.take() {
                            for (encoder, surface) in encoders.iter_mut().zip(&mut slot.ring.encoder_surfaces) {
                                encoder.release(previous as u64, surface).map_err(device)?;
                            }
                        }
                    }
                    output_release_ms[i] = release_start.elapsed().as_secs_f64() * 1000.;
                    let frame_outputs = if sequence_denoise { seq_capture_outputs } else { picture.frame_outputs(gpu_only) };
                    slot.retain_simulation_checkpoint = kept
                        || next_submit + 1 < frames
                        || still_pass
                        || sample_window.is_some_and(|window| window.end < window.budget);
                    if let Err(error) = slot.submit_indexed_outputs(&installed, &renderer, output_index(next_submit), frame_request(next_submit), frame_outputs) {
                        if !can_recover || renderer.failed_gpu_denoiser.get().is_none() { return Err(device(error)); }
                        can_recover = false;
                        // The failed recording invalidated all unpublished outputs, including
                        // earlier slots. Their encoder entries have not been delivered.
                        fallback_first_frame = Some(output_index(frame));
                        recover(&mut installed, &mut slots, frame_request(frame))?;
                        next_submit = frame;
                        continue;
                    }
                    #[cfg(all(test, target_os = "linux"))]
                    if settle_next_submit.replace(false) {
                        renderer.compiler.settle()?;
                        assert!(installed.path.as_ref().unwrap().published_distinct_surface());
                    }
                    submit_cpu[i] = cpu_elapsed(cpu_start);
                    next_submit += 1;
                }
                let slot = &mut slots[frame % in_flight];
                let aborted = slot.aborted_by_stop;
                let submission = slot.submission.clone();
                let cpu_start = thread_cpu_ms();
                let collect_start = Instant::now();
                let p = slot.collect_readback(&renderer).map_err(device)?;
                Ok((p, submission, aborted, cpu_start, collect_start))
            })();
            let (p, submission, aborted, cpu_start, collect_start) = match attempt {
                Ok(result) => result,
                Err(error) => {
                    let poisoned = installed.transients.check_recording().is_err();
                    let has_successor = frame + 1 < frames;
                    let can_restore = !install_reused && sample_window.is_none() && recovery_source.is_some()
                        && crate::frame::is_loop_exhaustion(&error);
                    if !video && (!poisoned || !has_successor || can_restore)
                        && refused.skip(output_index(frame), &error)
                    {
                        if poisoned && has_successor {
                            renderer.errors.check()?;
                            // A fresh compute cursor advances the required simulation and
                            // frame schedules to the successor, validating their diagnostics.
                            // Image feedback additionally needs the earlier rendered captures.
                            let needs_images = installed.requires_previous_images();
                            recover(&mut installed, &mut slots, frame_request(0))?;
                            if needs_images {
                                replay_producers(&renderer, &mut installed, &mut slots,
                                    (0..=frame).map(|prior| (output_index(prior), frame_request(prior))), install_readback)
                                    .with_context(|| format!("successor needs the image history refused at frame {}: {error:#}", output_index(frame)))?;
                            }
                            next_submit = frame + 1;
                        } else if deferred_capture && has_successor {
                            restore_deferred_capture(&renderer, &mut installed, &mut slots,
                                (output_index(frame), frame_request(frame)), install_readback)?;
                        }
                        if !still_pass {
                            for writer in &png_outputs { writer.skip(output_index(frame) as usize)?; }
                        }
                        next_submit = next_submit.max(frame + 1);
                        frame += 1;
                        vork_slang::progress::completed(frame);
                        continue;
                    }
                    let Some(redo) = error.downcast_ref::<crate::FrameRedo>() else { return Err(error); };
                    redo_started.get_or_insert_with(Instant::now);
                    // The exposure's own frame keys its shadow requests: a
                    // still at `at` is not loop frame `index(frame)`.
                    let exposure = output_index(frame) as usize;
                    match installed.redo_frame(&renderer, &mut slots, redo.0, exposure) {
                        Ok(growths) => redos += growths,
                        Err(error) => {
                            let Some(rejected) = error.downcast_ref::<crate::frame::RefusedDuringRedo>() else {
                                return Err(device(error));
                            };
                            if video || install_reused || recovery_source.is_none() { return Err(error); }
                            let demand = installed.reservations.max(rejected.demand);
                            anyhow::ensure!(demand != installed.reservations, "refused successor left no capacity growth for frame {exposure}");
                            installed.reservations = demand;
                            let needs_images = installed.requires_previous_images();
                            refused_successors.insert(rejected.frame, (error, needs_images));
                            recover(&mut installed, &mut slots, frame_request(0))?;
                            if needs_images {
                                replay_producers(&renderer, &mut installed, &mut slots,
                                    (0..frame).map(|prior| (output_index(prior), frame_request(prior))), install_readback)?;
                            }
                            redos += 1;
                        }
                    }
                    next_submit = frame;
                    continue;
                }
            };
            if let Some(started) = redo_started.take() { redo_ms += started.elapsed().as_secs_f64() * 1000.; }
            // Collection retired and validated the submission. Discard its output before delivery.
            if aborted || (cancellable_still && stop.as_ref().is_some_and(|flag| flag.requested())) { interrupted = true; break; }
            if reply_pixels.is_some() || reply_ids.is_some() {
                let unpacked = p.clone().unpack()?;
                if let Some(sink) = &reply_pixels {
                    sink.set(unpacked.rgba).map_err(|_| anyhow::anyhow!("pixel destination received multiple stills"))?;
                }
                if let Some(sink) = &reply_ids {
                    sink.set(ReplyIds { ids: unpacked.ids, object_ids: installed.object_ids.clone() })
                        .map_err(|_| anyhow::anyhow!("object_index destination received multiple stills"))?;
                }
            }
            if sequence_denoise {
                let i = frame % slots.len();
                let collect_wall_ms = collect_start.elapsed().as_secs_f64() * 1000.;
                let cpu_thread_ms = submit_cpu[i]
                    .zip(cpu_elapsed(cpu_start))
                    .map(|(a, b)| a + b);
                let invalid_count = observe(&p, output_index(frame), &frame_request(frame));
                let slot = &mut slots[i];
                if !slot.retain_simulation_checkpoint {
                    if let Some(compute) = &installed.compute {
                        compute.release_resident_checkpoints();
                    }
                }
                if diagnostics && (frame == 0 || frame + 1 == frames) {
                    if let Some(memory) = renderer.device.generate_allocator_report() {
                        memory_frames.push(serde_json::json!({"frame": output_index(frame),
                            "allocated_bytes": memory.total_allocated_bytes,
                            "reserved_bytes": memory.total_reserved_bytes}));
                    }
                }
                let denoised = slot.captured_denoised.take().context("sequence denoise capture missing")?;
                let captured_uniform = slot.captured_uniform.take().context("sequence denoise uniform missing")?;
                let compositor_snapshot = slot.captured_compositor.take();
                let display_exposure_gain = slot.display_exposure_gain;
                let pipe_wait = slot.ring.encoder_surfaces.iter().map(|s| s.pipe_wait_ms()).sum::<f64>();
                let camera = p.camera;
                let timing = p.timing.clone();
                let unpacked = p.unpack()?;
                let depth = unpacked.depth_f32.clone().context("sequence denoise depth missing")?;
                let motion = unpacked.motion_f32.clone().context("sequence denoise motion missing")?;
                let ids = unpacked.ids.clone();
                seq_window.push(crate::denoise::sequence::SequenceFrame {
                    size: [w, h],
                    color: denoised.color,
                    albedo: denoised.albedo,
                    normal: denoised.normal,
                    surface: denoised.surface,
                    depth,
                    motion,
                    ids,
                    camera,
                    lens_aperture_radius: captured_uniform.lens[0],
                    lens_focus_distance: captured_uniform.lens[1],
                    lens_aperture_ratio: captured_uniform.aperture[2],
                    sample_count: denoised.sample_count,
                    display_exposure_gain,
                });
                seq_pending.push_back(PendingSequenceFrame {
                    frame_idx: frame,
                    output_index: output_index(frame),
                    request: frame_request(frame),
                    time: frame_time(frame),
                    uniform: captured_uniform,
                    compositor_snapshot,
                    camera,
                    timing,
                    output: unpacked,
                    invalid_count,
                    cpu_thread_ms,
                    collect_wall_ms,
                    output_release_wall_ms: output_release_ms[i],
                    encode_pipe_wait_wall_ms: pipe_wait,
                });
                if frame >= seq_radius {
                    deliver_sequence_one(
                        &mut seq_window,
                        &mut seq_pending,
                        &mut seq_window_first,
                        &installed,
                        &mut slots,
                        &mut encoders,
                        &mut metadata_frames,
                        &mut frame_light_groups,
                        &mut frame_exposures,
                        &mut camera_frames,
                        &mut samples,
                        &mut seq_denoise_busy_ms,
                        &mut seq_denoise_wait_ms,
                        &mut first_frame_ms,
                        &mut seq_warned_camera,
                    )?;
                }
                frame += 1;
                vork_slang::progress::completed(frame);
                continue;
            }
            let invalid_count = observe(&p, output_index(frame), &frame_request(frame));
            let i = frame % slots.len();
            let slot = &mut slots[i];
            let collect_wall_ms = collect_start.elapsed().as_secs_f64() * 1000.;
            // Retain main's CPU/GPU overlap decision; measured sample-group
            // limits still apply independently to every queue submission.
            slot.stream_samples = frame >= in_flight && collect_wall_ms < p.timing.cpu_submit_ms;
            // Portable encoders map the copy already recorded in this ring entry.
            // Deliver after collection, with later frames already queued; wait only
            // for this frame rather than draining unrelated work.
            // The existing final display reduction observes the exact RGBA8
            // image delivered to the encoder, after every compositor entry.
            // Check each accepted frame, including animated alpha, before push.
            if video_paths.iter().any(|path|mp4_destination(path)) {
                ensure_usage!(p.exposure.is_some_and(|e|e.coverage==1.),
                    "MP4 requires an opaque final image; transparency requires .mov (ProRes 4444)");
            }
            let submission = submission.expect("submitted frame");
            let encode_push_ms = push_encoders(&mut encoders, slot, frame, &submission)?;
            if !slot.retain_simulation_checkpoint {
                if let Some(compute) = &installed.compute {
                    compute.release_resident_checkpoints();
                }
            }
            if diagnostics && (frame == 0 || frame + 1 == frames) {
                if let Some(memory) = renderer.device.generate_allocator_report() {
                    memory_frames.push(serde_json::json!({"frame": output_index(frame),
                        "allocated_bytes": memory.total_allocated_bytes,
                        "reserved_bytes": memory.total_reserved_bytes}));
                }
            }
            if video || outputs.has(Output::Camera) {
                camera_frames.push(p.camera);
            }
            let cpu_thread_ms = submit_cpu[i]
                .zip(cpu_elapsed(cpu_start))
                .map(|(a, b)| a + b);
            if samples.is_empty() {
                first_frame_ms = loop_start.elapsed().as_secs_f64() * 1000.;
            }
            let picture = collected(&installed, &p, output_index(frame), &frame_request(frame), invalid_count)?;
            if let Some(exposure) = picture.exposure { frame_exposures.push(exposure); }
            if let Some(lg) = picture.light_groups { frame_light_groups.push(lg); }
            metadata_frames.push(picture.row);
            #[cfg(all(test, target_os = "linux"))]
            if let Some(observed) = &test_variants_pending {
                observed.lock().unwrap().push((output_index(frame), p.timing.variants_pending));
            }
            samples.push(serde_json::json!({"frame":output_index(frame),"time":frame_time(frame),"cpu_thread_ms":cpu_thread_ms,"encode_push_wall_ms":encode_push_ms,"output_release_wall_ms":output_release_ms[i],"encode_pipe_wait_wall_ms":slot.ring.encoder_surfaces.iter().map(|s|s.pipe_wait_ms()).sum::<f64>(),"collect_wall_ms":collect_wall_ms,"cpu_prepare_ms":p.timing.cpu_prepare_ms,"cpu_submit_ms":p.timing.cpu_submit_ms,"cpu_finish_ms":p.timing.cpu_finish_ms,"denoise_wait_ms":p.timing.denoise_wait_ms,"denoise_pack_ms":p.timing.denoise_pack_ms,"denoise_filter_ms":p.timing.denoise_filter_ms,"denoise_upload_ms":p.timing.denoise_upload_ms,"timing_source":p.timing.timing_source,"gpu_ms":p.timing.gpu_work_ms(),"gpu_elapsed_ms":p.timing.gpu_elapsed_ms,"gpu_spans_ms":&p.timing.gpu_spans_ms,"gpu_pass_complete":p.timing.gpu_pass_complete(),"nonfinite":p.timing.nonfinite,"terminated_medium_paths":p.timing.terminated_medium_paths,"discarded_medium_radiance":p.timing.discarded_medium_radiance,"dropped_path_samples":p.timing.dropped_path_samples,"dropped_light_samples":p.timing.dropped_light_samples,"invalid_pixel_count":invalid_count,"invalid_pixels":&p.timing.invalid_pixels,"sample_count":p.timing.sample_count,"variants_pending":p.timing.variants_pending,"path_kernel":p.timing.path_kernel}));
            if !still_pass {
                for writer in &png_outputs { writer.push(output_index(frame) as usize, p.clone())?; }
            }
            frame += 1;
            vork_slang::progress::completed(frame);
        }
        if sequence_denoise {
            while !seq_pending.is_empty() {
                deliver_sequence_one(
                    &mut seq_window,
                    &mut seq_pending,
                    &mut seq_window_first,
                    &installed,
                    &mut slots,
                    &mut encoders,
                    &mut metadata_frames,
                    &mut frame_light_groups,
                    &mut frame_exposures,
                    &mut camera_frames,
                    &mut samples,
                    &mut seq_denoise_busy_ms,
                    &mut seq_denoise_wait_ms,
                    &mut first_frame_ms,
                    &mut seq_warned_camera,
                )?;
            }
            slots[0].clear_sequence_snapshots();
        }
        vork_slang::progress::output_phase(vork_slang::progress::Phase::Render("Render: finishing encoders and writing files"));
        let finish_start = Instant::now();
        for encoder in &mut encoders {
            encoder.finish_with(|path| {
                match &sound {
                    Some(sound) => sound.mux(path, metadata_frames.len() as u64),
                    None => Ok(()),
                }
            }).map_err(device)?;
        }
        if !encoders.is_empty() { crate::timing::encoded(finish_start); }
        let encoder_finish_ms = if video {
            finish_start.elapsed().as_secs_f64() * 1000.
        } else {
            0.
        };
        if still_pass {
            vork_slang::progress::phase(vork_slang::progress::Phase::Render("Rendering selected still"), 1);
            let still = still.as_ref().expect("mixed video and still");
            let still_frame = still.index as usize;
            let pixels = loop {
                slots[0].sequence_capture = false;
                slots[0].write_color = false;
                slots[0].retain_simulation_checkpoint = kept;
                match expose_until_accepted(&renderer, &mut installed, &mut slots, 0, still.index,
                    &still.request, readback, |growths, ms| { redos += growths; redo_ms += ms; }) {
                    Ok(pixels) => break pixels,
                    Err(_) if can_recover && renderer.failed_gpu_denoiser.get().is_some() => {
                        can_recover = false;
                        fallback_first_frame = Some(still.index);
                        recover(&mut installed, &mut slots, still.request.clone())?;
                    }
                    Err(error) => return Err(device(error)),
                }
            };
            vork_slang::progress::completed(1);
            if !kept {
                if let Some(compute) = &installed.compute {
                    compute.release_resident_checkpoints();
                }
            }
            let count = observe(&pixels, still.index, &still.request);
            selected_picture = Some(collected(&installed, &pixels, still.index, &still.request, count)?);
            for writer in &png_outputs {
                writer.push(still_frame, pixels.clone())?;
            }
        }
        Ok((encoder_finish_ms, memory_frames, seq_denoise_busy_ms, seq_denoise_wait_ms))
        })();
        let mut output_result = Ok(());
        vork_slang::progress::output_phase(vork_slang::progress::Phase::Render("Render: writing files and reports"));
        for writer in png_outputs {
            let result = writer.finish();
            if output_result.is_ok() { output_result = result; }
        }
        let result = rendered.and_then(|timing| output_result.map(|()| timing));
        let (encoder_finish_ms, memory_frames, seq_denoise_busy_ms, seq_denoise_wait_ms) = result?;
        denoise_busy_ms += seq_denoise_busy_ms;
        denoise_wait_ms += seq_denoise_wait_ms;
        renderer.errors.check().map_err(device)?;
        // Save completed pipelines without waiting for optional variants. The
        // one-shot exit finishes this save after all outputs have been delivered.
        renderer.save_pipelines_soon();
        // The other frames are written; withholding meta.json leaves the output
        // marked incomplete, and the exit status reports the refusal.
        refused.finish(frames)?;
        let frames = if interrupted { metadata_frames.len() } else { frames };
        let mut publication = Publication::default();
        for path in video_paths {
            let camera_path = sidecar(path, "camera.json", None);
            let bytes = serde_json::to_vec_pretty(&crate::camera::clip(&camera_frames, fps, Some(first_frame))?)?;
            match output_run.as_ref() {
                Some(run) => run.write_sidecar(&camera_path, &bytes)?,
                None => crate::output_run::write_atomic(&camera_path, &bytes)?,
            }
            publication.sidecars.push(camera_path);
        }
        if outputs.has(Output::Camera) && !no_write && !gpu_only {
            let frames = selected_picture.as_ref().map(|picture| std::slice::from_ref(&picture.camera))
                .unwrap_or(&camera_frames);
            let bytes = serde_json::to_vec_pretty(&crate::camera::clip(frames, fps, at.is_none().then_some(first_frame))?)?;
            for path in directory_paths {
                let camera_path = sidecar(path, "camera.json", chunk.as_ref());
                if let Some(parent) = camera_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                output_run.as_ref().expect("picture output run").write_sidecar(&camera_path, &bytes)?;
                publication.sidecars.push(camera_path);
            }
        }
        if implicit_still && !no_write && !gpu_only {
            let _ = writeln!(std::io::stderr(), "rendered t=0; use --at SECONDS for another time, or a directory for every frame");
        }
        let stages_end = Instant::now();
        let gpu_spans_ms: Vec<_> = constants::GPU_SPANS.iter().zip(gpu_spans_total)
            .filter_map(|(&name, ms)| Some((name, ms?))).collect();
        let gpu_pass_complete = observed_gpu_exposures > 0 && crate::timing::spans_complete(&gpu_spans_ms);
        let mut report = Publication::report_header(&renderer, &pipeline_timings_before, wall, stages_end, crate::timing::StageTotals {
            setup_ms: ready_ms, first_frame_ms, frames_ms: (stages_end - loop_start).as_secs_f64() * 1000.,
            gpu_spans_ms, gpu_pass_complete, denoise_busy_ms, denoise_wait_ms,
        }, device_reused,
            frames, first_frame, at, [w, h], &out, serde_json::json!({
                "png_write":!no_write && !gpu_only && !directory_paths.is_empty(),
                "video_write":video,
                "renderer_pixel_readback":readback.any() && !gpu_only && (reply_pixels.is_some() || reply_ids.is_some() || !directory_paths.is_empty()),
                "encoder_pixel_readback":encoder_readback,
                "encoder_open_ms":encoder_prepare_ms+encoder_attach_ms,
                "encoder_prepare_ms":encoder_prepare_ms,
                "encoder_attach_ms":encoder_attach_ms,
                "encoder_finish_ms":encoder_finish_ms,
                "scene_parse_ms":scene_parse_ms,
                "pipeline_ms":installed.pipeline_ms,
                "environment_install_ms":installed.environment_install_ms,
                "material_bind_ms":installed.material_bind_ms,
                "asset_decode_ms":installed.asset_decode_ms,
                "texture_upload_ms":installed.texture_upload_ms,
                "texture_cache_hits":installed.texture_cache_hits,
                "device_stages_ms":if device_reused { serde_json::json!([]) } else { serde_json::json!(renderer.startup_stages_ms) },
                "geometry_vertex_bytes":installed.geometry_vertex_bytes,
                "install_ms":installed.install_time.as_secs_f64()*1000.,
                "frames_in_flight":in_flight,
                "transient_bytes":installed.transient_bytes(),
                "gpu_timing_readback":true,
                "png_workers":png_workers,
                "samples":samples
            }))?;

        let (replay, load) = producer_times(&installed);
        let (previous_replay, previous_load) = prior.get();
        // Null when replay ran without GPU timestamps; zero only when nothing replayed.
        report["simulation_ms"] = previous_replay.plus(replay).ms().into();
        if let Some(seconds) = installed.compute.as_ref().and_then(|compute| compute.simulation_clock()) {
            report["simulation_clock_seconds"] = seconds.into();
        }
        report["take_load_ms"] = (previous_load + load).into();
        report["encoder_backend"] = common_encoder_backend(&encoders).into();
        // Background feature variants that initially drew with a superset fallback.
        report["render_settings"] = render_settings.clone();
        report["shader_creation"] = serde_json::to_value(crate::timing::creations(&renderer.device).into_iter().skip(shader_creation_start).collect::<Vec<_>>())?;
        report["install_reused"] = install_reused.into();
        report["install_stages_ms"] = if install_reused { serde_json::json!([]) } else { serde_json::to_value(&installed.install_stages_ms)? };
        if install_reused {
            for key in ["install_ms", "pipeline_ms", "environment_install_ms", "material_bind_ms", "asset_decode_ms", "texture_upload_ms"] { report[key] = 0.into(); }
        }
        if let Some(index) = fallback_first_frame { report["denoiser_fallback_frame"] = index.into(); }
        report["frame_redos"] = redos.into();
        report["frame_redo_ms"] = redo_ms.into();
        if redos > 0 { report["frame_redo_reservations"] = format!("{:?}", installed.reservations).into(); }
        #[cfg(test)]
        if let Some(compute) = &installed.compute { report["test_simulation_ticks"] = compute.cursor.lock().unwrap().replay_ticks.into(); }
        report["deferred_variants"] = installed.deferred_variants().into();
        if diagnostics {
            report["memory_frames"] = memory_frames.into();
            report["retained_gpu_bytes"] = renderer.residency.retained_bytes().into();
            if renderer.camera_memory != u64::MAX {
                report["camera_memory_bytes"] = renderer.camera_memory.into();
                report["camera_record_budget_bytes"] =
                    (renderer.camera_memory / constants::CAMERA_RECORD_MEMORY_SHARE).into();
            }
            if let Some(limit) = wgpu::hal::worker_memory::limit() {
                report["gpu_memory_budget_bytes"] = limit.into();
                if let Some((used, free)) = crate::residency::gpu_usage_headroom(&renderer.device) {
                    report["gpu_memory_used_bytes"] = used.into();
                    report["gpu_memory_available_bytes"] = free.into();
                }
            }
            report["camera_memory_override_lowered"] = renderer.camera_memory_override_lowered.into();
            report["probe_field"] = installed.probes.as_ref().map(|p| p.diagnostics()).into();
            report["compiled_pipeline_count"] = renderer.pipeline_timings().len().into();
            report["program_pipeline_count"] = renderer.program_pipelines.lock().unwrap().len().into();
        }
        report["invalid_pixel_count"] = invalid_pixel_count.into();
        if let Some((frame, view, pixel)) = first_invalid_pixel {
            let diagnostic = out.first().filter(|_| output_run.is_some()).map(|path| {
                let path = sidecar(path, "meta.json", chunk.as_ref());
                format!("{} frames[].invalid_pixels", path.to_string_lossy().escape_debug())
            }).unwrap_or_else(|| "render report samples[].invalid_pixels".into());
            let witness = format!("first frame {frame} {} ({},{}); see {diagnostic}", view.escape_debug(), pixel[0], pixel[1]);
            if let Some(warning) = invalid_samples_warning(invalid_pixel_count, &witness) {
                crate::warnings::dropped("nonfinite_samples", serde_json::json!({
                    "invalid_pixel_count":invalid_pixel_count,"first":{"frame":frame,"view":view,"pixel":pixel}
                }), warning);
            }
        }
        if capped_walks > 0 {
            let fraction = capped_walks as f64 / subsurface_walks as f64;
            crate::warnings::dropped("subsurface_walk_cap", serde_json::json!({
                "affected_walks": capped_walks, "total_walks": subsurface_walks, "fraction": fraction,
            }), format!("{capped_walks} of {subsurface_walks} subsurface walks ({:.4}%) reached the 4096-segment limit with residual weight. Their remaining transport was approximated or discarded.", fraction * 100.));
        }
        // The profile asked for intent; `settings` records the techniques this
        // device actually ran (automatic choices resolved at install).
        let simulation_growth = warnings.simulation_growth();
        if let Some(growth) = &simulation_growth {
            let _ = writeln!(std::io::stderr(), "INFO [simulation_capacity_grown] {growth}");
            report["simulation_capacity_grown"] = serde_json::to_value(growth)?;
        }
        for path in out.iter().filter(|_| output_run.is_some()) {
            let still = selected_picture.as_ref().filter(|_| !video_destination(path));
            let mut frames = still.map_or_else(|| metadata_frames.clone(), |picture| vec![picture.row.clone()]);
            let mut rows = still.map_or(frame_exposures.as_slice(), |picture| picture.exposure.as_slice());
            let lg_frames: &[serde_json::Value] = still.map_or(
                frame_light_groups.as_slice(),
                |picture| picture.light_groups.as_slice(),
            );
            // Only a destination that writes the display image gets its report: video, or PNG
            // colour. EXR holds scene-linear values; control-only directories hold no colour.
            // The report reads SDR code values (clipping at one, luma); PQ and HLG signals are not those.
            if target.display.is_hdr() || !(video_destination(path) || (!exr_destination(path) && outputs.has(Output::Color))) {
                rows = &[];
                for frame in &mut frames { frame["exposure"] = serde_json::Value::Null; }
            }
            let mut meta = serde_json::json!({
                "object_ids": &*installed.object_ids, "_internal": {"settings": installed.render().settings},
                "denoiser": installed.render().settings.integrator.denoiser().and_then(|_| crate::denoise::device_kind(&renderer)),
            });
            if outputs.has(Output::MaterialIndex) { meta["material_ids"] = serde_json::to_value(&installed.material_ids)?; }
            if !installed.light_groups.is_empty() {
                if lg_frames.is_empty() {
                    meta["light_groups"] = installed.light_groups_meta_at_request(&vork_time::Request::Numeric(0.))?;
                } else {
                    let (summary, varies) = crate::install::summarize_light_groups_meta(lg_frames);
                    meta["light_groups"] = summary;
                    if varies {
                        for (frame, lg) in frames.iter_mut().zip(lg_frames) {
                            frame["light_groups"] = lg.clone();
                        }
                    }
                }
            }
            if !installed.cryptomatte.types.is_empty() {
                meta["cryptomatte"] = installed.cryptomatte_meta();
            }
            if let Some(growth) = report.get("simulation_capacity_grown") {
                meta["simulation_capacity_grown"] = growth.clone();
            }
            let viewed = video_destination(path) || (!exr_destination(path) && outputs.has(Output::Color));
            if viewed && target.display.is_hdr() {
                meta["output_peak_luminance"] = target.peak.into();
                meta["output_reference_white"] = target.white.into();
            }
            if provisional { meta["provisional"] = true.into(); }
            publication.picture_meta(path, chunk.as_ref(), fps, frames, &warnings, &render_settings, meta,
                export_identity.as_ref(), target, png_depth, viewed, rows)?;
        }
        if !interrupted {
            installed.check_deferred_shaders()?;
            if let Some(export) = &opened.files.export {
                export.verify_pinned().map_err(|error| scene_error(error.into()))?;
            }
        }
        publication.finish(&mut report, interrupted, &warnings, &out, chunk.as_ref(), output_run.as_ref())?;
        Ok(RenderedShot {
            report,
            installation: Installation::picture(install_reused),
            _encoders: encoders,
            _slots: slots,
            _scene: Some(installed),
            _canvas: None,
            _renderer: Some(renderer),
            delivery,
        })
    }
}

/// A shared report can name a backend when every video destination uses it.
pub(crate) fn common_encoder_backend(encoders: &[Encoder]) -> Option<&str> {
    let (first, rest) = encoders.split_first()?;
    let backend = first.backend_name();
    rest.iter().all(|encoder| encoder.backend_name() == backend).then_some(backend)
}

/// Publish the same timing receipt for each destination before marking the run complete.
fn write_picture_timings(run: &crate::output_run::OutputRun, out: &[PathBuf], chunk: Option<&std::ops::RangeInclusive<u32>>, report: &mut serde_json::Value) -> Result<()> {
    let bytes = serde_json::value_to_vec_pretty(report)?;
    let sidecars = report["sidecars"].as_array_mut().expect("picture sidecars");
    for path in out {
        let timing = sidecar(path, "timings.json", chunk);
        run.write_sidecar(&timing, &bytes)?;
        sidecars.push(serde_json::json!(timing));
    }
    Ok(())
}

pub(crate) fn small_path_clip([width, height]: [u32; 2], frames: usize, samples: u32) -> bool {
    const MAX_PRIMARY_SAMPLES: u128 = 4 * 1024 * 1024;
    u128::from(width) * u128::from(height) * u128::from(samples) <= MAX_PRIMARY_SAMPLES / frames.max(1) as u128
}

pub(crate) fn world_render_settings(
    settings: &vork_scene::Settings,
    adaptive: bool,
    resolution: [u32; 2],
    profile: &serde_json::Value,
    frames: usize,
    sample_window: Option<SampleWindow>,
) -> serde_json::Value {
    let mut settings = std::borrow::Cow::Borrowed(settings);
    if sample_window.is_some_and(|window| window.denoise == Some(false)) {
        settings.to_mut().disable_denoiser();
    }
    let adaptive = adaptive && crate::passes::path::adaptive_pilot(settings.samples as usize).is_some();
    let sequence = settings.integrator.denoiser().is_some_and(|d| d.sequence);
    let mut profile = profile.clone();
    if let Some(blocks) = profile.get_mut("blocks") {
        blocks["sampling"]["samples"] = settings.samples.into();
        blocks["sampling"]["seed"] = settings.seed.into();
        blocks["reconstruct"] = if sequence { "sequence" }
            else if settings.integrator.denoiser().is_some() { "oidn" }
            else if settings.reconstruct { "film" } else { "none" }.into();
    }
    let denoise_value: serde_json::Value = if sequence {
        "sequence".into()
    } else {
        settings.integrator.denoiser().is_some().into()
    };
    serde_json::json!({
        "profile": profile, "samples": settings.samples,
        "adaptive": adaptive, "denoise": denoise_value, "seed": settings.seed,
        "resolution": resolution, "frames": frames,
    })
}

pub(crate) fn world_settings_summary(settings: &serde_json::Value) -> String {
    let adaptive = settings["adaptive"] == true;
    let denoise = if settings["denoise"] == "sequence" {
        "sequence"
    } else if settings["denoise"] == true {
        "on"
    } else {
        "off"
    };
    format!("{}{} samples ({}); denoise {}; {}x{}",
        if adaptive { "up to " } else { "" }, settings["samples"],
        if adaptive { "adaptive" } else { "fixed" },
        denoise,
        settings["resolution"][0], settings["resolution"][1])
}

/// The warnings belong to the installation produced here. Delivery planning
/// and frame work run in the request's own warning scope.
pub(crate) fn install_world(renderer: &Renderer, scene: Scene, base: &Path, mut options: crate::InstallOptions) -> Result<Box<InstalledScene>> {
    options.defer_sealed_glass = true;
    let (mut installed, warnings) = crate::warnings::Notices::capture(|| renderer.install_with_options_boxed(scene, base, options))?;
    installed.warnings = warnings;
    Ok(installed)
}

fn install_requested_world(renderer: &Renderer, scene: Arc<Scene>, base: &Path,
    mut options: crate::InstallOptions, view: Option<&View>) -> Result<Box<InstalledScene>> {
    let scene = match view {
        Some(view) => view.apply(scene)?,
        None if options.previous_resources.is_some() && !scene.is_canvas() => View::attach_dormant(scene)?,
        None => scene,
    };
    if let Some(render) = &mut options.render {
        render.camera.clone_from(&scene.render.camera);
    }
    install_world(renderer, Arc::unwrap_or_clone(scene), base, options)
}

/// Everything below the document that an installation depends on, and how to
/// install it. Request-time camera, extent, denoise and sample changes are checked
/// against the retained installation. The shot and worker share this plan so they
/// cannot drift.
pub(crate) struct InstallPlan {
    requires_pinned: bool,
    pub(crate) delivery: String,
    pub(crate) samples: u32,
    pub(crate) denoiser_unavailable: Option<anyhow::Error>,
    pub(crate) options: crate::InstallOptions,
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn install_plan(renderer: &Renderer, scene: &vork_scene::Scene,
    install_readback: crate::ReadbackOutputs, light_groups: Vec<String>, cryptomatte: Vec<crate::CryptoType>, frames: usize, gpu_color: bool, initial_time: vork_time::Request,
    display: crate::output_device::Target, previous_resources: Option<crate::install::StaticResources>,
    opened: &crate::footage::Opened, suppress_camera_cuts: bool) -> Result<InstallPlan> {
    let mut render = if scene.render.settings.fallback.is_some() {
        let mut render = scene.render.clone();
        crate::denoise::resolve_default(renderer, &mut render.settings)?;
        Some(render)
    } else { None };
    let denoiser_unavailable = if render.as_ref().unwrap_or(&scene.render)
        .settings.integrator.denoiser().is_some()
    {
        match crate::denoise::ensure_runtime(renderer) {
            Ok(()) => None,
            Err(error) => {
                let render = render.get_or_insert_with(|| scene.render.clone());
                render.settings.disable_denoiser();
                Some(error)
            }
        }
    } else { None };
    let effective = render.as_ref().unwrap_or(&scene.render);
    let camera_cut = !suppress_camera_cuts && scene.render.camera.is_none() && has_camera_cuts(scene);
    let start = camera_cut.then_some(&initial_time);
    let settings = &effective.settings;
    let mut denoise_policy = settings.explicit_denoise;
    let samples = settings.samples;
    let mut identity = effective.clone();
    identity.settings.samples = 1;
    identity.camera = None;
    identity.resolution = [1, 1];
    if !scene.has_composition_parts() && !scene.images.values().any(|image| image.render.is_some()) {
        identity.settings.seed = 0;
        match &mut identity.settings.integrator {
            vork_scene::Integrator::Path(path) => path.denoiser = None,
            vork_scene::Integrator::Raster(raster) => raster.denoiser = None,
        }
        identity.settings.reconstruct = false;
        denoise_policy = None;
    }
    let policy = (denoise_policy, settings.approximate_field_boundaries);
    let mut delivery = format!("{policy:?}|{start:?}|{suppress_camera_cuts}|{install_readback:?}|{light_groups:?}|{cryptomatte:?}|{gpu_color}|{display:?}|{}|{}", serde_json::to_string(&identity)?,
        serde_json::to_string(scene.compositor())?);
    let kept = previous_resources.is_some();
    let (variants, requires_pinned) = if settings.integrator.is_path() {
        // Kept sessions, multi-frame animations, and high-ray multi-sample
        // stills start on pre-built general programs and swap in specialized
        // stages as background compiles finish. Small one-shot previews and
        // 1-spp stills stay on the general path without background work.
        if kept || ((frames > 1 || samples > 1) && !small_path_clip(scene.render.resolution, frames, samples)) {
            (crate::pipelines::VariantCompile::Background, false)
        } else {
            if !kept && frames > 1 {
                delivery.push_str("|generic-path-clip");
            }
            (crate::pipelines::VariantCompile::Fallback, false)
        }
    } else {
        let variants = crate::pipelines::VariantCompile::delivery(frames == 1);
        let requires_pinned = variants.pinned();
        let variants = if requires_pinned && kept {
            crate::pipelines::VariantCompile::Fallback
        } else {
            variants
        };
        (variants, requires_pinned)
    };
    Ok(InstallPlan { delivery, samples, requires_pinned, denoiser_unavailable, options: crate::InstallOptions {
        render, initial_time, suppress_camera_cuts,
        diagnose_camera: gpu_color || install_readback.color || install_readback.color16 || install_readback.float.color,
        readback: install_readback,
        light_groups,
        cryptomatte,
        gpu_color,
        display,
        variants,
        previous_resources,
        opened: opened.clone(),
        request_denoise: kept,
        keep_camera_diagnostics: kept,
        ..Default::default()
    } })
}

pub(crate) fn has_camera_cuts(scene: &Scene) -> bool {
    scene.animation.iter().flat_map(|layer| layer.tracks.iter().flatten())
        .any(|track| track.path == ["render", "camera"])
}

fn has_shutter_animation(scene: &Scene) -> bool {
    scene.animation.iter().flat_map(|layer| layer.tracks.iter().flatten())
        .any(|track| track.path == ["render", "motion_blur", "shutter"])
}

fn effective_scene(mut scene: Arc<Scene>, call: &vork_scene::CallOverrides, defaults: vork_scene::v2::DeliveryDefaults,
    delivery: Option<[u32; 2]>, audio_only: bool, edited_audio: bool, camera_preflight: bool) -> Result<Arc<Scene>> {
    let changed = apply_delivery(&mut scene, call, defaults, delivery, audio_only)?;
    if changed || edited_audio {
        if !audio_only && (camera_preflight || call.camera.is_some()) {
            scene.validate_for_session_open().map_err(scene_error)?;
        } else {
            scene.validate_content(!audio_only).map_err(scene_error)?;
        }
    }
    Ok(scene)
}

fn apply_delivery(scene: &mut Arc<Scene>, call: &vork_scene::CallOverrides, defaults: vork_scene::v2::DeliveryDefaults,
    delivery: Option<[u32; 2]>, audio_only: bool) -> Result<bool> {
    let effective = defaults.resolve(call, scene.omitted_delivery());
    let resolution = delivery.filter(|_| !audio_only).or(effective.resolution);
    let mut changed = false;
    if let Some(size) = resolution.filter(|&size| size != scene.render.resolution) {
        ensure_usage!(size.iter().all(|&v| v > 0), "resolution must be positive");
        set_output_resolution(Arc::make_mut(scene), size);
        changed = true;
    }
    if let Some(fps) = effective.fps.filter(|&fps| fps != scene.render.fps) {
        Arc::make_mut(scene).render_mut().fps = fps;
        changed = true;
    }
    Ok(changed)
}

/// A delivery size changes pixel density. Preserve the authored coordinate
/// system when the canvas implicitly takes its view box from its resolution.
pub(super) fn set_output_resolution(scene: &mut Scene, resolution: [u32; 2]) {
    if scene.render.resolution != resolution && scene.is_canvas() {
        let authored = scene.canvas_view_box();
        scene.composition.as_mut().expect("canvas composition").view_box.get_or_insert(authored);
    }
    scene.render_mut().resolution = resolution;
}

struct ResolvedCall {
    profile: vork_scene::Profile,
    overrides: vork_scene::CallOverrides,
    settings: vork_scene::Settings,
}

pub(super) fn load_document(path: &Path, bytes: Option<&[u8]>, erosion: Option<&crate::terrain_erosion::ErosionDevice<'_>>) -> Result<Arc<Scene>> {
    match bytes {
        Some(bytes) => crate::decode_scene_document_with_erosion(bytes, path, erosion),
        None => crate::load_scene_document_with_erosion(path, erosion),
    }.map(Arc::new).with_context(|| format!("load scene {}", path.display())).map_err(scene_error)
}

pub(super) fn admit_picture(mut scene: Arc<Scene>, path: &Path, profile: &vork_scene::Profile,
    settings: vork_scene::Settings, call: &vork_scene::CallOverrides, resolution: Option<[u32; 2]>,
    edit: Option<SceneEdit>, validated: bool, camera_validated: bool, use_default_camera: bool, identity: crate::InputIdentity,
    opened: &crate::footage::Opened) -> Result<(Arc<Scene>, Option<std::collections::BTreeSet<PathBuf>>)> {
    let base = path.parent().unwrap_or(Path::new("."));
    let camera = call.camera.as_deref();
    if edit.is_none() && let Some(name) = crate::camera_program::camera_change(&scene, base, camera, camera_validated)? {
        Arc::make_mut(&mut scene).render_mut().camera = Some(name.to_owned());
    }
    let changed_settings = scene.render.settings != settings;
    if changed_settings { Arc::make_mut(&mut scene).render_mut().settings = settings; }
    let edited = edit.is_some();
    let changed_delivery = !edited && apply_delivery(&mut scene, call, profile.delivery_defaults(), resolution, false)?;
    let check_default = use_default_camera && camera.is_none() && !validated && !edited;
    let edit = edit.map(|edit| move |scene: &mut Scene| {
        edit(scene)?;
        crate::camera_program::apply_selection(scene, base, camera)
    });
    // Publication already checked these immutable facts. Sources are still inspected below.
    let check: fn(&Scene) -> Result<()> = if validated && !changed_settings && !changed_delivery {
        |_| Ok(())
    } else if check_default {
        |scene| {
            crate::validate_revision(scene)?;
            scene.validate_default_camera()
        }
    } else { crate::validate_revision };
    let (scene, files) = crate::admit_scene(scene, path, edit, identity, opened, check)?;
    let scene = if edited { effective_scene(scene, call, profile.delivery_defaults(), resolution, false, false, false)? } else { scene };
    Ok((scene, files))
}

fn invalid_samples_warning(count: u64, diagnostic: &str) -> Option<String> {
    (count != 0).then(|| format!("{count} pixel{} had non-finite camera/light samples; marked magenta; {diagnostic}", if count == 1 { "" } else { "s" }))
}

pub(crate) fn warn_incomplete_coverage(exposure: Option<crate::Exposure>, uncovered_pixels: u64, expect_full: bool, frame: u32) {
    if expect_full && uncovered_pixels != 0 && let Some(exposure) = exposure {
        let pixels = if uncovered_pixels == 1 { "pixel" } else { "pixels" };
        crate::warnings::dropped_once("incomplete_picture_coverage",
            serde_json::json!({"frame": frame, "expected": 1., "coverage": exposure.coverage, "uncovered_pixels": uncovered_pixels}),
            format!("frame {frame} has {uncovered_pixels} {pixels} below full coverage despite an opaque background"));
    }
}

/// An output's exposure over its frames: mean shares and luma, and the worst frame for
/// clipping and near-black. None when no frame wrote colour. Clipping is null for a picture
/// no view made (`Exposure::clipped`); one output's frames are all of one kind.
pub(crate) fn exposure_summary(rows: &[(usize, crate::Exposure)]) -> Option<serde_json::Value> {
    if rows.is_empty() { return None; }
    let coverage = rows.iter().map(|(_, e)| e.coverage).sum::<f64>() / rows.len() as f64;
    let frames = rows.len();
    let rows: Vec<_> = rows.iter().filter(|(_, e)| e.coverage > 0.).copied().collect();
    if rows.is_empty() {
        return Some(serde_json::json!({"frames": frames, "coverage": 0., "clipped": null, "near_black": null, "mean": null, "worst_clipped": null, "worst_near_black": null}));
    }
    let n = rows.len() as f64;
    let mean = |f: fn(&crate::Exposure) -> f64| rows.iter().map(|(_, e)| f(e)).sum::<f64>() / n;
    let worst = |f: fn(&crate::Exposure) -> f64| {
        let (frame, e) = rows.iter().max_by(|a, b| f(&a.1).total_cmp(&f(&b.1))).unwrap();
        serde_json::json!({"share": f(e), "frame": frame})
    };
    let viewed = rows.iter().all(|(_, e)| e.clipped.is_some());
    let clipped = viewed.then(|| mean(|e| e.clipped.unwrap_or(f64::NAN)));
    let worst_clipped = viewed.then(|| worst(|e| e.clipped.unwrap_or(f64::NAN)));
    Some(serde_json::json!({
        "frames": frames, "coverage": coverage,
        "clipped": clipped, "near_black": mean(|e| e.near_black), "mean": mean(|e| e.mean),
        "worst_clipped": worst_clipped, "worst_near_black": worst(|e| e.near_black),
    }))
}

#[cfg(test)]
mod refusal_tests {
    use super::*;
    use crate::failure::exit_code;

    #[test]
    fn previs_delivery_preserves_authored_fields_and_fills_omissions() -> Result<()> {
        let profile = vork_scene::Profile::load("std/previs")?;
        let defaults = profile.delivery_defaults();
        let cases = [
            (serde_json::json!({"resolution": [1080, 1920], "fps": 30}), [1080, 1920], 30),
            (serde_json::json!({}), [1280, 720], 24),
            (serde_json::json!({"fps": 30}), [1280, 720], 30),
            (serde_json::json!({"resolution": [1920, 1080]}), [1920, 1080], 24),
        ];
        for (render, size, fps) in cases {
            let scene = Arc::new(Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                "version": 2, "render": render, "nodes": [{"type": "camera"}]
            }))?)?);
            let effective = effective_scene(scene.clone(), &Default::default(), defaults, None, false, false, false)?;
            assert_eq!(effective.render.resolution, size);
            assert_eq!(effective.render.fps, vork_scene::Time::integer(fps));
            let call = vork_scene::CallOverrides {
                resolution: Some([640, 360]), fps: Some(vork_scene::Time::integer(60)), ..Default::default()
            };
            let effective = effective_scene(scene, &call, defaults, None, false, false, false)?;
            assert_eq!(effective.render.resolution, [640, 360]);
            assert_eq!(effective.render.fps, vork_scene::Time::integer(60));
        }
        for name in ["std/final", "std/path"] {
            assert_eq!(vork_scene::Profile::load(name)?.delivery_defaults(), Default::default());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn deferred_refusal_replays_the_published_image_after_redo() -> Result<()> {
        let r = crate::test_renderer()?;
        let base = Path::new(".");
        let scene = crate::test_scene(serde_json::json!({
            "version":2, "composition":{"space":"3d","compositor":["copy"]},
            "render":{"camera":"main","resolution":[16,16],"fps":1,"duration":4,"background":"environment",
                "settings":{"samples":1,"fast_gi":null,"reflections":"environment","denoiser":null}},
            "images":{"capture":{"render":{"camera":"main","resolution":[16,16],"background":"environment"}}},
            "programs":{
                "world":{"source":"struct Inputs {}; float3 environment(EnvironmentContext c,Inputs i){return float3(1.+c.time,0.3,0.4);}"},
                "copy":{"source":"struct Inputs {Image source;}; float4 composite(CompositeContext c,Inputs i){return compositor_load(i.source,int2(c.uv*c.size));}"}},
            "materials":{"world":{"program":"world"},"copy":{"program":"copy","inputs":{"source":{"image":"capture"}}}},
            "nodes":[{"type":"camera","name":"main"},{"type":"light","shape":"environment","material":"world"}]
        }), base)?;
        // Sample the retained texture exactly as a pre-capture reader would.
        let source = r#"
            [[vk::binding(0,0)]] Texture2D<float4> capture : register(t0);
            [[vk::binding(1,0)]] RWStructuredBuffer<float4> pixel : register(u1);
            [shader("compute")][numthreads(1,1,1)] void numerical_test() {pixel[0]=capture.Load(int3(8,8,0));}
        "#;
        let mut texture = crate::pipelines::texture_entry(0,wgpu::TextureSampleType::Float {filterable:false},false);
        texture.visibility = wgpu::ShaderStages::COMPUTE;
        let pipeline = crate::medium::test_pipeline(&r,source,&Default::default(),&[
            texture,crate::pipelines::buffer_entry(1,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false})
        ],(1,1,1))?;
        let pixel = crate::init(&r.device,"retained image pixel",&[0u8;16],wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC);
        let read_capture = |installed: &InstalledScene| -> Result<Vec<f32>> {
            let image = installed.graph.views.image_renders().next().context("expected capture")?;
            let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),
                entries:&[crate::entry(0,wgpu::BindingResource::TextureView(&image.level_zero)),crate::entry(1,pixel.as_entire_binding())]});
            let mut encoder = r.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0,&bind,&[]);
                pass.dispatch_workgroups(1,1,1);
            }
            r.queue.submit([encoder.finish()]);
            crate::emitter_weights::tests::read(&r,&pixel)
        };
        let install = || -> Result<_> {
            let installed = r.install(scene.clone(),base)?;
            let slot = installed.create_frame_slot(&r,Default::default())?;
            Ok((installed,[slot]))
        };
        let request = |frame| (frame,vork_time::Request::Frame(frame,scene.render.fps));
        let outputs = crate::ReadbackOutputs::ALL;
        let (mut original,mut queued) = install()?;
        // A resident recording can outlive storage growth on another slot.
        let mut active = original.create_frame_slot(&r, Default::default())?;
        let demand = crate::Reservations { dielectric_spill: original.reservations.dielectric_spill + 65536, ..original.reservations };
        original.redo_frame(&r, std::slice::from_mut(&mut active), demand, 0)?;
        drop(active);
        replay_producers(&r,&mut original,&mut queued,[request(0)],outputs)?;
        assert_eq!(queued[0].reservations, original.reservations, "replay must refresh the resident slot");
        let before = read_capture(&original)?;
        let receipt = r.device.create_buffer(&wgpu::BufferDescriptor {
            label:Some("refused image producer"),size:crate::materials::SHADER_DIAGNOSTICS_BYTES,
            usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false,
        });
        r.queue.write_buffer(&receipt,u64::from(vork_slang::registry::LOOP_SITE_WORD)*4,
            &vork_slang::registry::LOOP_SITE_GEOMETRIC_TRACE.to_le_bytes());
        let submission = crate::command_finish::Segments::flush(&r.queue);
        original.transients.publication_checks.lock().unwrap().push((submission,vec![(crate::graph::PublicationDiagnostic::Shader { height: 1, band_rows: 1 },receipt)]));
        queued[0].submit_indexed_outputs(&original,&r,1,request(1).1,outputs)?;
        let demand = crate::Reservations {dielectric_spill:original.reservations.dielectric_spill+65536,..original.reservations};
        let refused = original.redo_frame(&r,&mut queued,demand,0).expect_err("draining a refused producer must fail");
        assert_eq!(refused.downcast_ref::<crate::frame::RefusedDuringRedo>().context("expected deferred refusal")?.frame,1);

        let (mut reference,mut slots) = install()?;
        replay_producers(&r,&mut reference,&mut slots,[request(0),request(1)],outputs)?;
        let expected = read_capture(&reference)?;
        assert_ne!(before,expected,"the reader must distinguish the two captures");
        let (mut replacement,mut slots) = install()?;
        replay_producers(&r,&mut replacement,&mut slots,[request(0)],outputs)?;
        restore_deferred_capture(&r,&mut replacement,&mut slots,request(1),outputs)?;
        assert_eq!(read_capture(&replacement)?,expected);
        Ok(())
    }

    #[test]
    fn picture_selects_camera_added_by_edit() -> Result<()> {
        if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return Ok(()); }
        let dir = tempfile::tempdir()?;
        Shot {
            at: Some(0f32.into()),
            scene: dir.path().join("scene.json"),
            document: Some(br#"{"version":2,"render":{"resolution":[16,16]},"nodes":[{"type":"camera","name":"first"}]}"#.to_vec()),
            out: vec![dir.path().join("frame.png").into()],
            settings: [("camera".into(), serde_json::json!("second"))].into_iter().collect(),
            edit: Some(|scene| {
                let mut second = scene.nodes[0].clone();
                second.name = "second".into();
                scene.nodes.push(second);
                Ok(())
            }),
            ..Default::default()
        }.render()?;
        assert!(dir.path().join("frame.png").is_file());
        Ok(())
    }

    #[test]
    #[cfg(vork_private_tests)] // Reads private scenes/compute-scatter.json.
    #[ignore = "requires GPU and pinned Slang"]
    fn range_writes_the_clean_successor_of_a_refused_compute_frame() -> Result<()> {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes");
        let destination = tempfile::tempdir()?;
        let mut scene: serde_json::Value = serde_json::from_slice(&std::fs::read(base.join("compute-scatter.json"))?)?;
        let program = scene["programs"]["advance"].as_object_mut().unwrap();
        program.remove("file");
        program.insert("schedule".into(), serde_json::json!("frame"));
        program.insert("source".into(), serde_json::json!(r#"
            struct Inputs {};
            void compute(ComputeContext ctx, Inputs inputs) {
                uint i = ctx.id.x;
                scale_store(i, float3(4, 4, 4));
                if (i == 0) live_store(0, ctx.frame == 3 ? 0 : translation_count);
            }"#));
        let reference = tempfile::tempdir()?;
        let shot = Shot {
            scene: base.join("compute-scatter.json"),
            profile: Some(vork_scene::Profile::load("std/path")?),
            document: Some(serde_json::to_vec(&scene)?),
            frame_start: Some(0), frame_end: Some(4), resolution: Some([16, 16]),
            settings: serde_json::from_value(serde_json::json!({"samples":1,"seed":19,"denoise":false}))?,
            ..Default::default()
        };
        Shot { out: vec![reference.path().to_owned().into()], ..shot.clone() }.render()?;
        let error = Shot {
            out: vec![destination.path().to_owned().into()],
            test_compute_fault_frames: vec![2, 4],
            ..shot
        }.render().err().expect("the range reports both refused frames");
        let reason = format!("{error:#}");
        assert!(reason.contains("2 of 5 frames refused") && reason.contains("2, 4") && reason.contains("geometric_trace"), "{reason}");
        assert_ne!(image::open(reference.path().join("000001.png"))?.to_rgba8(),
            image::open(reference.path().join("000003.png"))?.to_rgba8(), "the fixture must expose stale placement");
        for index in 0..5 {
            let file = format!("{index:06}.png");
            let result = destination.path().join(&file);
            if [2, 4].contains(&index) {
                assert!(!result.exists());
            } else {
                assert_eq!(image::open(result)?.to_rgba8(), image::open(reference.path().join(file))?.to_rgba8(), "frame {index}");
            }
        }
        Ok(())
    }

    #[test]
    fn audio_export_validates_the_result_of_a_scene_edit() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let destination = dir.path().join("mix.wav");
        let error = Shot {
            scene: dir.path().join("scene.json"),
            document: Some(br#"{"version":2,"nodes":[]}"#.to_vec()),
            out: vec![destination.clone().into()],
            edit: Some(|scene| { scene.version = 1; Ok(()) }),
            ..Default::default()
        }.render().err().expect("edited scene is invalid");

        assert!(format!("{error:#}").contains("only scene version 2"), "{error:#}");
        assert_eq!(exit_code(&error), 3);
        assert!(!destination.exists());
        Ok(())
    }

    #[test]
    fn a_sequence_skips_refused_frames_and_reports_them_with_their_category() {
        let scene = |message: &str| scene_error(anyhow::Error::new(crate::FrameRefused(message.into())));
        let mut refused = Refusals::default();
        refused.finish(8).unwrap();
        // Only a refusal is skipped: any other error stands.
        assert!(!refused.skip(0, &device(anyhow::anyhow!("GPU device lost"))));
        assert!(!refused.skip(0, &scene_error(anyhow::anyhow!("view returned code values for another display"))));
        refused.finish(8).unwrap();
        // The scene's refusals, through a frame boundary as the loops see them: the summary is the scene's.
        assert!(refused.skip(2, &device(scene("view returned a non-finite colour"))));
        assert!(refused.skip(5, &scene("view returned a non-finite colour").context("frame 5")));
        assert_eq!(refused.count(), 2);
        let error = refused.finish(8).unwrap_err();
        assert_eq!(exit_code(&error), 3);
        assert_eq!(error.to_string(), "2 of 8 frames refused and not written (view returned a non-finite colour): 2, 5; the other frames were written, without meta.json");
        // One refusal that is not the scene's makes the summary a device failure.
        assert!(refused.skip(6, &device(anyhow::Error::new(crate::FrameRefused("non-finite scene-linear radiance; frame refused".into())))));
        assert_eq!(exit_code(&refused.finish(8).unwrap_err()), 4);
    }
}
#[cfg(test)]
mod sidecar_tests {
    use super::*;

    #[test]
    fn sequence_recovery_matches_the_shot_across_processes() -> Result<()> {
        let mut shot = Shot::default();
        let key = |shot: &Shot| {
            let overrides = vork_scene::CallOverrides::resolve(shot.settings.clone())?;
            shot.sequence_key(&serde_json::Value::Null, &overrides, &[Output::Color], &(1..=2))
        };
        let original = key(&shot)?;
        const PARENT_KEY: &str = "VORK_TEST_SEQUENCE_PARENT_KEY";
        if let Some(parent) = std::env::var_os(PARENT_KEY) {
            assert_eq!(parent, original.as_str());
            return Ok(());
        }
        let child = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "shot::sidecar_tests::sequence_recovery_matches_the_shot_across_processes", "--test-threads=1"])
            .env(PARENT_KEY, &original)
            .status()?;
        assert!(child.success());
        shot.png_depth = crate::PngDepth::Sixteen;
        assert_ne!(original, key(&shot)?);
        shot.png_depth = crate::PngDepth::Eight;
        shot.settings.insert("camera".into(), "Closeup".into());
        assert_ne!(original, key(&shot)?);
        shot.settings.remove("camera");
        assert_eq!(original, key(&shot)?);
        shot.settings.insert("fps".into(), 24.into());
        let fps_key = key(&shot)?;
        shot.settings.insert("fps".into(), "24/1".into());
        assert_eq!(fps_key, key(&shot)?);
        Ok(())
    }

    #[test]
    fn path_install_plan_uses_background_specialization_for_sessions_clips_and_high_spp_stills() -> Result<()> {
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        let mut scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2,
            "nodes": [{"type": "camera", "translation": [0, 0, 3]}]
        }))?;
        scene.render.settings = vork_scene::Profile::load("std/path")?.resolve(&Default::default())?;
        let opened = crate::footage::Opened::default();
        let display = crate::output_device::Target::default();
        let time = vork_time::Request::Frame(0, scene.render.fps);
        let plan_for = |res: [u32; 2], frames: usize, samples: u32, kept: bool| -> Result<InstallPlan> {
            let mut s = scene.clone();
            s.render.resolution = res;
            s.render.settings.samples = samples;
            install_plan(
                &renderer, &s, crate::ReadbackOutputs::default(), Vec::new(), Vec::new(),
                frames, false, time.clone(), display,
                kept.then(crate::install::StaticResources::default), &opened, false,
            )
        };

        // Kept session still or clip always enables background specialization.
        let kept_still = plan_for([640, 360], 1, 4, true)?;
        assert!(matches!(kept_still.options.variants, crate::pipelines::VariantCompile::Background));
        assert!(!kept_still.requires_pinned);
        assert!(kept_still.options.variants.specialize_path_calls(true));

        // One-shot animation above small_path_clip enables background specialization.
        let anim = plan_for([640, 360], 30, 16, false)?;
        assert!(matches!(anim.options.variants, crate::pipelines::VariantCompile::Background));
        assert!(anim.options.variants.specialize_path_calls(false));

        // One-shot multi-sample high-ray still enables background specialization.
        let still = plan_for([1920, 1080], 1, 64, false)?;
        assert!(matches!(still.options.variants, crate::pipelines::VariantCompile::Background));
        assert!(still.options.variants.specialize_path_calls(false));

        // Small one-shot preview and 1-spp still stay on Fallback with zero background compile.
        let preview = plan_for([640, 360], 1, 16, false)?;
        assert!(matches!(preview.options.variants, crate::pipelines::VariantCompile::Fallback));
        assert!(!preview.options.variants.specialize_path_calls(false));

        let one_spp_4k = plan_for([3840, 2160], 1, 1, false)?;
        assert!(matches!(one_spp_4k.options.variants, crate::pipelines::VariantCompile::Fallback));
        assert!(!one_spp_4k.options.variants.specialize_path_calls(false));

        let tiny_clip = plan_for([16, 16], 2, 1, false)?;
        assert!(matches!(tiny_clip.options.variants, crate::pipelines::VariantCompile::Fallback));
        assert!(tiny_clip.delivery.ends_with("|generic-path-clip"));
        Ok(())
    }

    #[test]
    #[cfg(all(target_os = "linux", vork_private_tests))]
    #[ignore = "requires Vulkan RT and pinned Slang"]
    fn authored_surface_dispatch_preserves_exr_bytes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let scene = Path::new("../../scenes/agent-bench/glassworks/shot.json");
        let mut session = worker::Worker::new();
        session.open(worker::Source::File(scene))?;
        // Glassworks is static. Submit one sample on the generic pipeline,
        // then wait for a distinct surface executable before recording frame 1.
        let (receipt, _) = session.render(Shot {
            out: vec![dir.path().join("%06d.exr").into()],
            profile: Some(vork_scene::Profile::load("std/path")?),
            settings: serde_json::from_value(serde_json::json!({"samples":1,"seed":1,"denoise":false}))?,
            frame_start: Some(0),
            frame_end: Some(1),
            test_settle_after_first_submit: true,
            ..Default::default()
        })?;
        assert_eq!(receipt["samples"][0]["variants_pending"], true);
        assert_eq!(receipt["samples"][1]["variants_pending"], false);
        let generic = std::fs::read(dir.path().join("000000.exr"))?;
        let direct = std::fs::read(dir.path().join("000001.exr"))?;
        assert!(generic == direct, "authored surface specialization changed the EXR");
        Ok(())
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "requires Vulkan RT and pinned Slang"]
    fn kept_clip_adopts_published_surface_on_the_next_frame() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut scene: serde_json::Value = serde_json::from_str(include_str!("fixtures/path-callables.json"))?;
        scene["render"]["duration"] = serde_json::json!(1);
        let nodes = scene["nodes"].as_array_mut().unwrap();
        nodes.pop();
        nodes[0].as_object_mut().unwrap().remove("material");
        nodes[2].as_object_mut().unwrap().remove("material");
        let mut session = worker::Worker::new();
        session.open(worker::Source::Document { document: scene, base: dir.path() })?;
        let shot = Shot {
            out: vec![dir.path().join("frames").into()],
            resolution: Some([16, 16]),
            profile: Some(vork_scene::Profile::load("std/path")?),
            settings: serde_json::from_value(serde_json::json!({"samples":1,"denoise":false}))?,
            frame_start: Some(0),
            frame_end: Some(2),
            no_write: true,
            test_settle_after_first_submit: true,
            ..Default::default()
        };
        for first_pending in [true, false] {
            let (receipt, _) = session.render(shot.clone())?;
            assert!(receipt["deferred_variants"].as_u64().unwrap() >= 1);
            let frames = receipt["samples"].as_array().unwrap();
            assert_eq!(frames.len(), 3);
            for (i, frame) in frames.iter().enumerate() {
                assert_eq!(frame["variants_pending"], first_pending && i == 0);
            }
        }
        assert_eq!(session.installs(), 1);
        Ok(())
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "requires Vulkan RT and pinned Slang"]
    fn kept_clip_adopts_published_surface_after_mid_clip_recovery() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut scene: serde_json::Value = serde_json::from_str(include_str!("fixtures/path-callables.json"))?;
        scene["render"]["duration"] = serde_json::json!(1);
        let nodes = scene["nodes"].as_array_mut().unwrap();
        nodes.pop();
        nodes[0].as_object_mut().unwrap().remove("material");
        nodes[2].as_object_mut().unwrap().remove("material");
        scene["buffers"] = serde_json::json!({ "tick": { "type": "u32", "data": [0] } });
        scene["programs"]["advance"] = serde_json::json!({
            "schedule": "frame",
            "dispatch": 1,
            "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) { tick_store(0, c.frame); }"
        });
        scene["materials"]["advance"] = serde_json::json!({
            "program": "advance",
            "inputs": { "tick": { "buffer": "tick" } }
        });
        let mut session = worker::Worker::new();
        session.open(worker::Source::Document { document: scene, base: dir.path() })?;
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let error = session.render(Shot {
            out: vec![dir.path().join("frames").into()],
            resolution: Some([16, 16]),
            profile: Some(vork_scene::Profile::load("std/path")?),
            settings: serde_json::from_value(serde_json::json!({"samples":1,"denoise":false}))?,
            frame_start: Some(0),
            frame_end: Some(3),
            no_write: true,
            test_compute_fault_frames: vec![1],
            test_settle_after_first_submit: true,
            test_variants_pending: Some(observed.clone()),
            ..Default::default()
        }).err().expect("refused frame must report the refusal");
        let reason = format!("{error:#}");
        assert!(reason.contains("1 of 4 frames refused") && reason.contains("geometric_trace"), "{reason}");
        assert_eq!(*observed.lock().unwrap(), vec![(0, true), (2, true), (3, false)]);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn clip_pins_medium_and_surface_stages_before_frame_one() -> Result<()> {
        drop(crate::test_renderer()?);
        let dir = tempfile::tempdir()?;
        for authored_surface in [false, true] {
            let mut scene: serde_json::Value = serde_json::from_str(include_str!("fixtures/path-callables.json"))?;
            scene["render"]["resolution"] = serde_json::json!([16, 16]);
            scene["render"]["duration"] = serde_json::json!(1);
            let nodes = scene["nodes"].as_array_mut().unwrap();
            // The camera and environment callables are unrelated to the stages
            // under test. Keep the medium and optionally the authored triangle.
            nodes[0].as_object_mut().unwrap().remove("material");
            nodes[2].as_object_mut().unwrap().remove("material");
            if !authored_surface {
                nodes.remove(1);
            }
            let shot = Shot {
                scene: dir.path().join("deferred-stages.json"),
                document: Some(serde_json::to_vec(&scene)?),
                out: vec![dir.path().join(if authored_surface { "surface" } else { "medium" }).into()],
                profile: Some(vork_scene::Profile::load("std/path")?),
                settings: serde_json::from_value(serde_json::json!({"samples":1,"denoise":false}))?,
                frame_start: Some(0),
                frame_end: Some(1),
                no_write: true,
                ..Default::default()
            }.render()?;
            assert_eq!(shot.report["deferred_variants"], 0, "authored_surface={authored_surface}");
            for frame in shot.report["samples"].as_array().unwrap() {
                assert_eq!(frame["variants_pending"], false, "authored_surface={authored_surface}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a supported GPU, pinned Slang and ffmpeg; scheduled explicitly in main CI"]
    fn cancellation_closes_a_partial_sequence_and_records_only_saved_frames() -> Result<()> {
        crate::test_renderer()?;
        let root = std::env::temp_dir().join(format!("vork-cancel-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let scene = root.join("scene.json");
        std::fs::write(&scene, vork_scene::STARTER_SCENE)?;
        let destination = root.join("frames");
        let rendered = Shot {
            stop: Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true))),
            scene, out: vec![destination.clone().into(), root.join("clip.mov").into()], resolution: Some([32, 24]),
            frame_start: Some(0), frame_end: Some(3),
            settings: [("samples".into(), serde_json::json!(1)), ("denoise".into(), serde_json::json!(false))].into_iter().collect(),
            ..Default::default()
        }.render()?;
        assert_eq!(rendered.report["interrupted"], true);
        assert_eq!(rendered.report["frames"], 1);
        let metadata: serde_json::Value = serde_json::from_slice(&std::fs::read(destination.join("000000-000003.meta.json"))?)?;
        assert_eq!(metadata["frames"].as_array().unwrap().len(), 1);
        assert_eq!(metadata["render_settings"], rendered.report["render_settings"]);
        let settings = &rendered.report["render_settings"];
        assert_eq!(settings["samples"], 1);
        assert_eq!(settings["denoise"], false);
        assert_eq!(settings["resolution"], serde_json::json!([32,24]));
        assert_eq!(settings["frames"], 4); // Requested budget, including on interruption.
        assert_eq!(settings["profile"], metadata["profile"]);

        let probe = std::process::Command::new("ffprobe").args([
            "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
            "-of", "default=noprint_wrappers=1:nokey=1",
        ]).arg(root.join("clip.mov")).output()?;
        assert!(probe.status.success(), "{}", String::from_utf8_lossy(&probe.stderr));
        assert_eq!(String::from_utf8_lossy(&probe.stdout).trim(), "1");
        // Match the CLI ownership contract: files are finished before GPU owners
        // are discarded by process exit. Dropping here would also wait for optional
        // pipeline preparation, which is separate from cancellation/file closure.
        std::mem::forget(rendered);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU, pinned Slang and OIDN; set VORK_GPU_TESTS=1"]
    fn sequence_denoise_preserves_moving_compositor_controls_across_window_and_flush() -> Result<()> {
        drop(crate::test_renderer()?);
        let dir = tempfile::tempdir()?;
        let scene = serde_json::json!({
            "version": 2,
            "render": {
                "resolution": [96, 16],
                "fps": 1,
                "duration": 6,
                "background": [0.1, 0.1, 0.1]
            },
            "composition": {
                "space": "3d",
                "view": { "program": "std/standard", "inputs": {} },
                "compositor": [{
                    "material": {
                        "program": "id_matte",
                        "inputs": {
                            "beauty": { "channel": "color" },
                            "ids": { "channel": "object_index" },
                            "depth": { "channel": "depth" }
                        }
                    }
                }]
            },
            "programs": {
                "id_matte": {
                    "source": "import vork;\nstruct Inputs { Image beauty; Image ids; Image depth; };\nfloat4 composite(CompositeContext ctx, Inputs i) {\n  int2 p = int2(ctx.uv * ctx.size);\n  float4 c = compositor_load(i.beauty, p);\n  uint id = uint(round(compositor_load(i.ids, p).x));\n  float d = compositor_load(i.depth, p).x;\n  if (id == 7u) {\n    return float4(0.0, 1.0, saturate((d - 4.5) / 3.5), 1.0);\n  }\n  return float4(c.r * 0.25, 0.0, 0.0, 1.0);\n}\n"
                }
            },
            "materials": {
                "red": {
                    "inputs": {
                        "base_color": [0.8, 0.2, 0.2],
                        "emission_color": [0.8, 0.2, 0.2],
                        "emission_luminance": 1.0
                    }
                }
            },
            "geometry": {
                "quad": {
                    "attributes": {
                        "POSITION": {
                            "type": "vec3",
                            "data": [[-0.6, -0.8, 0.0], [0.6, -0.8, 0.0], [0.6, 0.8, 0.0], [-0.6, 0.8, 0.0]]
                        },
                        "NORMAL": {
                            "type": "vec3",
                            "data": [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
                        }
                    },
                    "indices": { "type": "u32", "data": [0, 1, 2, 0, 2, 3] }
                }
            },
            "nodes": [
                {
                    "type": "camera",
                    "name": "cam",
                    "translation": [0.0, 0.0, 5.0],
                    "material": {
                        "program": "std/camera",
                        "inputs": { "projection": "ortho", "ortho_scale": 12.0 }
                    }
                },
                {
                    "type": "mesh",
                    "name": "mover",
                    "geometry": "quad",
                    "materials": ["red"],
                    "pass_index": 7,
                    "translation": [-5.0, 0.0, 0.0]
                },
                { "type": "light", "shape": "environment", "color": [1.0, 1.0, 1.0], "energy": 0.5 }
            ],
            "animation": [{
                "tracks": [{
                    "path": ["nodes", "mover", "translation"],
                    "interpolation": "LINEAR",
                    "keys": [
                        [0.0, [-5.0, 0.0, 0.0]],
                        [5.0, [5.0, 0.0, -2.5]]
                    ]
                }]
            }]
        });
        let out_dir = dir.path().join("frames");
        let mut session = worker::Worker::new();
        session.open(worker::Source::Document { document: scene, base: dir.path() })?;
        let (receipt, _) = session.render(Shot {
            out: vec![out_dir.clone().into()],
            profile: Some(vork_scene::Profile::load("std/path")?),
            settings: serde_json::from_value(serde_json::json!({"samples": 4, "denoise": "sequence"}))?,
            frame_start: Some(0),
            frame_end: Some(5),
            ..Default::default()
        })?;
        assert!(
            !receipt["warnings"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|w| w.as_str())
                .any(|w| w.contains("sequence denoising runs its compositor")),
            "unexpected stale-controls warning: {:?}",
            receipt["warnings"]
        );
        let samples = receipt["samples"].as_array().context("samples report")?;
        assert_eq!(samples.len(), 6);
        let bands = [8u32, 24, 40, 56, 72, 88];
        let mut prev_depth_code = 0u8;
        for (frame, sample) in samples.iter().enumerate() {
            assert!(
                sample.get("sequence_denoise_ms").is_some(),
                "frame {frame} did not run sequence denoising: {sample}"
            );
            let picture = image::open(out_dir.join(format!("{frame:06}.png")))?.to_rgba8();
            for (band, &x) in bands.iter().enumerate() {
                let pixel = picture.get_pixel(x, 8).0;
                if band == frame {
                    assert!(
                        pixel[1] > 200,
                        "frame {frame} band {band} (x={x}) expected moving ID matte, got {pixel:?}"
                    );
                    assert!(
                        pixel[2] > prev_depth_code,
                        "frame {frame} depth channel did not advance (prev={prev_depth_code}, pixel={pixel:?})"
                    );
                    prev_depth_code = pixel[2];
                } else {
                    assert!(
                        pixel[1] < 20,
                        "frame {frame} band {band} (x={x}) unexpectedly matched another frame's ID matte: {pixel:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_sample_warning_is_one_line_with_count_and_pixel_diagnostic() {
        let diagnostic = "frame.png.meta.json frames[].invalid_pixels";
        assert_eq!(invalid_samples_warning(0, diagnostic), None);
        let warning = invalid_samples_warning(4294967299, diagnostic).unwrap();
        assert_eq!(warning.lines().count(), 1);
        assert!(warning.contains("4294967299 pixels"));
        assert!(warning.contains(diagnostic));
    }

    #[test]
    fn incomplete_coverage_warns_only_when_opacity_is_expected() {
        let warnings = crate::warnings::Collector::quiet();
        let _scope = warnings.enter();
        let coverage = 1. - 1. / (1920. * 1080.);
        let incomplete = crate::Exposure { coverage, clipped: None, near_black: 0., mean: 0. };
        warn_incomplete_coverage(Some(incomplete), 1, false, 0);
        warn_incomplete_coverage(None, 0, true, 1);
        warn_incomplete_coverage(Some(crate::Exposure { coverage: 1., ..incomplete }), 0, true, 2);
        assert!(warnings.snapshot().is_empty());

        warn_incomplete_coverage(Some(incomplete), 1, true, 3);
        warn_incomplete_coverage(Some(incomplete), 1, true, 4);
        let warnings = warnings.snapshot();
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, "incomplete_picture_coverage");
        assert_eq!(warnings[0].requested, serde_json::json!({"frame": 3, "expected": 1., "coverage": coverage, "uncovered_pixels": 1}));
        assert_eq!(warnings[0].dropped, "frame 3 has 1 pixel below full coverage despite an opaque background");
    }

    #[test]
    fn exposure_summary_excludes_empty_frames() {
        let empty = crate::Exposure { coverage: 0., clipped: Some(f64::NAN), near_black: f64::NAN, mean: f64::NAN };
        let covered = crate::Exposure { coverage: 0.5, clipped: Some(0.2), near_black: 0.1, mean: 0.6 };
        let e = exposure_summary(&[(1, empty), (2, covered)]).unwrap();
        assert_eq!(e["frames"], 2);
        assert_eq!(e["coverage"], 0.25);
        assert_eq!(e["mean"], 0.6);
        assert_eq!(e["worst_clipped"]["frame"], 2);
        assert!(exposure_summary(&[(1, empty)]).unwrap()["mean"].is_null());
        assert!(exposure_summary(&[]).is_none());
        // A picture no view made reports no clipping; its other statistics stand.
        let authored = exposure_summary(&[(3, crate::Exposure { clipped: None, ..covered })]).unwrap();
        assert!(authored["clipped"].is_null() && authored["worst_clipped"].is_null());
        assert_eq!((&authored["near_black"], &authored["worst_near_black"]["frame"]), (&serde_json::json!(0.1), &serde_json::json!(3)));
    }

    #[test]
    fn frame_patterns_only_match_filename_placeholders() {
        for path in ["renders/review#2/still.png", "renders/100%/still.png",
            "renders/####/still.png", "renders/%04d/still.png", "part#1.png",
            "100%.png", "frame_%%04d.png"] {
            assert!(!has_frame_pattern(Path::new(path)), "{path}");
        }
        for path in ["frame_####.png", "frame_%04d.png", "frame_##.png", "frame_%d.png"] {
            assert!(has_frame_pattern(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn output_formats_have_distinct_sidecars() {
        for suffix in ["camera.json", "meta.json", "timings.json"] {
            let mp4 = sidecar(Path::new("out/x.mp4"), suffix, None);
            let mov = sidecar(Path::new("out/x.mov"), suffix, None);
            let exr = sidecar(Path::new("out/x.%06d.exr"), suffix, None);
            assert_eq!(mp4, PathBuf::from(format!("out/x.mp4.{suffix}")));
            assert_eq!(mov, PathBuf::from(format!("out/x.mov.{suffix}")));
            assert_eq!(exr, PathBuf::from(format!("out/x.exr.{suffix}")));
            assert_eq!(sidecar(Path::new("exr/%06d.exr"), suffix, None), PathBuf::from(format!("exr/{suffix}")));
            assert_eq!(sidecar(Path::new("shot_%06d.exr"), suffix, None), PathBuf::from(format!("shot.exr.{suffix}")));
            assert_eq!(sidecar(Path::new("out/still.png"), suffix, None), PathBuf::from(format!("out/still.png.{suffix}")));
            assert_ne!(mp4, mov);
        }
    }

    #[test]
    fn unknown_extensions_are_not_directories() {
        for ok in ["out", "out/frames", "out/still.PNG", "x.jpg", "x.JPEG", "x.%06d.exr", "a.mp4", "a.MOV", "frames.v2/", ".", "..", "out/.hidden"] {
            assert!(recognized_destination(Path::new(ok)), "{ok}");
        }
        for bad in ["frames.v2", "clip.mp5", "out/x.webp", "shot.json"] {
            assert!(!recognized_destination(Path::new(bad)), "{bad}");
        }
        assert!(directory_marked(Path::new("frames.png/")) && !directory_marked(Path::new("frames.png")));
        for directory in ["frames.mp4/", "frames.MOV/", "frames"] {
            assert!(!video_destination(Path::new(directory)), "{directory}");
        }
        assert!(video_destination(Path::new("clip.MP4")) && video_destination(Path::new("clip.mov")));
    }
}

#[cfg(test)]
mod channel_tests {
    use super::*;
    #[test]
    fn authored_world_layer_names_only_collide_when_selected_together() {
        let mist = "aov:mist".parse::<Output>().unwrap();
        let declared = [vork_scene::v2::Aov { name: "mist".into(), kind: vork_scene::v2::AovType::Value }];
        assert!(resolve_outputs(vec![Output::Mist, mist], &declared).is_ok());
        for (name, pass) in [("Normal", Output::Normal), ("Position", Output::Position), ("Vector", Output::Vector), ("UV", Output::Uv), ("AO", Output::Ao), ("Mist", Output::Mist)] {
            let authored = Output::Aov(name.into());
            let aovs = [vork_scene::v2::Aov { name: name.into(), kind: vork_scene::v2::AovType::Value }];
            assert!(resolve_outputs(vec![authored.clone()], &aovs).is_ok());
            assert!(resolve_outputs(vec![pass.clone()], &aovs).is_ok());
            assert!(resolve_outputs(vec![pass, authored], &aovs).unwrap_err().to_string().contains(name));
        }
    }
    #[test]
    fn default_is_color_and_all_includes_declared_aovs() {
        let aovs = vec![
            vork_scene::v2::Aov { name: "heat".into(), kind: vork_scene::v2::AovType::Value },
            vork_scene::v2::Aov { name: "tint".into(), kind: vork_scene::v2::AovType::Color },
        ];
        let mut expected: Vec<Output> = Output::builtins().collect();
        assert_eq!(resolve_outputs(Shot::default().outputs, &aovs).unwrap(), vec![Output::Color]);
        expected.extend([Output::Aov("heat".into()), Output::Aov("tint".into())]);
        assert_eq!(resolve_outputs(Vec::new(), &aovs).unwrap(), expected);
        for explicit in [vec![Output::Color], vec![Output::Aov("heat".into())]] {
            assert_eq!(resolve_outputs(explicit.clone(), &aovs).unwrap(), explicit);
        }
    }
}

/// Simulation admits its entire shutter envelope because replay can cross
/// transitions between the recorded samples.
fn validate_simulation_requests(scene:&InstalledScene,requests:impl Iterator<Item=vork_time::Request>)->Result<()> {
    let Some(compute) = scene.compute.as_ref().filter(|compute| compute.has_simulation()) else { return Ok(()); };
    let shutter = crate::plan::effective_shutter(&scene.render);
    let animated_shutter = !scene.render.settings.pinhole_instant && scene.animation.has_shutter_animation();
    let has_exposure = animated_shutter || shutter.is_some_and(|m| m.shutter > 0.);
    use vork_time::exact::{Germ,decimal,ieee};
    let mut samples=scene.animation.samples();
    let rate=decimal(&scene.render.fps.to_string())?;
    for request in requests {
        let time = request.numeric()?;
        compute.validate_request(&request)?;
        if !has_exposure { continue; }
        let nominal=request.exact()?;
        let cut=scene.exposure_has_cut(&request)?;
        if animated_shutter {scene.animation.sample_shutter(time,&mut samples,&scene.render);}
        let shutter=if animated_shutter {samples.render.as_ref().unwrap().motion_blur.as_ref()}else{shutter};
        let span=ieee(shutter.map_or(0.,|s|s.shutter))?/&rate;
        anyhow::ensure!(span>=Default::default(),"animated shutter must be nonnegative");
        let offset=ieee(shutter.map_or(0.,|s|s.position.offset()))?;
        for position in [decimal("-1/2")?,decimal("1/2")?] {
            let endpoint=nominal.add(&Germ::point((&position+&offset)*&span));
            let endpoint=scene.shutter_request(&nominal,endpoint,cut)?;
            compute.validate_request(&endpoint)?;
        }
    }
    Ok(())
}

/// Check the installed scene's clocks across its authored clip.
pub(crate) fn check_timeline(scene: &InstalledScene) -> Result<()> {
    let frames = clip_frame_count(&scene.render)?;
    let requests = || (0..frames).map(|index| vork_time::Request::Frame(index as u32, scene.render.fps));
    // Allocation inherited from the last delivery is a preparation hint. Only
    // an explicit delivery request certifies Vector for its selected frames.
    let mut outputs = scene.readback;
    outputs.path_passes.vector = false;
    scene.validate_output_exposures(requests().map(|request| (request, outputs)),
        scene.render.settings.samples, None).map_err(scene_error)?;
    validate_simulation_requests(scene, requests()).map_err(scene_error)
}

pub(crate) fn clip_frame_count(render: &vork_scene::Render) -> Result<usize> {
    frame_count(&render.duration, render.fps)
}

/// Bound the install cost for a long clip while checking both ends and interior motion.
pub(super) fn shutter_probe_indices(frames: usize) -> impl Iterator<Item = usize> {
    let last = frames.saturating_sub(1);
    let steps = last.min(4);
    (0..=steps).map(move |step| {
        let divisor = steps.max(1);
        step * (last / divisor) + step * (last % divisor) / divisor
    })
}

fn frame_count(duration: &vork_time::Clock, fps: vork_scene::Time) -> Result<usize> {
    let count = duration.exact() * vork_time::exact::decimal(&fps.to_string()).map_err(scene_error)?;
    let frames: usize = count.ceil().to_integer().try_into().context("output frame count exceeds usize").map_err(scene_error)?;
    ensure_usage!(frames > 0 && frames <= u32::MAX as usize, "output frame count exceeds u32");
    Ok(frames)
}
