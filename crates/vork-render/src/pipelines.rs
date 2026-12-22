//! Pipelines and bind-group layouts, compiled once per Renderer and shared by scenes.
use super::*;
use crate::forward_variant::FeatureMask;

type GeometrySlot = std::sync::Arc<OnceLock<wgpu::RenderPipeline>>;

type ComputeSlot = std::sync::Arc<OnceLock<wgpu::ComputePipeline>>;

/// One owner for device pipeline slots and the shared installed-scene set.
#[derive(Default)]
pub(crate) struct Registry {
    compute_by_content: Mutex<std::collections::HashMap<blake3::Hash, ComputeSlot>>,
    geometry_by_content: Mutex<std::collections::HashMap<blake3::Hash, GeometrySlot>>,
    pub(crate) scene: [OnceLock<std::sync::Arc<CachedPipelines>>; 2],
    pub(crate) environment: OnceLock<wgpu::ComputePipeline>,
    pub(crate) environment_reduce: OnceLock<wgpu::ComputePipeline>,
    pub(crate) display_stats: OnceLock<[wgpu::ComputePipeline; 2]>,
    pub(crate) light_temperature: OnceLock<wgpu::ComputePipeline>,
    pub(crate) aov_resolve: OnceLock<wgpu::ComputePipeline>,
    pub(crate) cryptomatte: OnceLock<(wgpu::ComputePipeline, wgpu::ComputePipeline)>,
    pub(crate) path_variance: OnceLock<wgpu::ComputePipeline>,
    pub(crate) fragment_clear: OnceLock<wgpu::RenderPipeline>,
    pub(crate) camera_indirect_args: OnceLock<wgpu::ComputePipeline>,
    pub(crate) decoupled_merge: OnceLock<wgpu::ComputePipeline>,
    pub(crate) cluster_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) denoise_io: OnceLock<std::sync::Arc<crate::denoise::gpu::Stage>>,
    pub(crate) mips: OnceLock<([wgpu::RenderPipeline; 3], wgpu::Sampler)>,
    pub(crate) high_precision_mips: [OnceLock<wgpu::RenderPipeline>; 5],
    pub(crate) movie_transfer: std::sync::Arc<OnceLock<wgpu::Buffer>>,
    pub(crate) movie_paint: std::sync::Arc<OnceLock<[wgpu::ComputePipeline; 2]>>,
    pub(crate) movie_upload: OnceLock<(wgpu::ComputePipeline, wgpu::Buffer)>,
    pub(crate) reconstruction: OnceLock<std::sync::Arc<crate::denoise::spatial::Pipelines>>,
    pub(crate) bc7: OnceLock<crate::gpu_bc7::Codec>,
    pub(crate) photon_bounds: OnceLock<crate::photon_bounds::Pipelines>,
}

/// Prewarm only a registry this scene can use. Media, denoising and ray
/// refraction own scene-specific layouts even without a material program.
/// The final registry is selected after material and medium installation.
pub(crate) fn prewarm_builtin(scene: &Scene, effects: EffectPlan) -> Result<bool> {
    Ok(scene.render.aovs.is_empty()
        && scene.images.is_empty()
        && crate::attributes::names(scene)?.is_empty()
        && !programs::has_programs(scene)
        && !crate::rt::ray_shadows(scene)
        && !crate::rt::ray_refraction(scene)
        && !effects.denoise
        && !effects.probes
        && environment_node::Settings::from_scene(scene)?.medium.is_none())
}

pub(crate) fn control_formats(denoise: bool) -> &'static [Option<wgpu::TextureFormat>] {
    const FORMATS: [Option<wgpu::TextureFormat>;5] = [
        Some(wgpu::TextureFormat::Rgba32Uint),
        Some(wgpu::TextureFormat::Rgba16Float),Some(wgpu::TextureFormat::Rgba16Float),
        Some(wgpu::TextureFormat::Rgba16Float),Some(wgpu::TextureFormat::Rgba32Float),
    ];
    &FORMATS[..if denoise {5} else {4}]
}

/// All lazy descriptor jobs use the same compile-once and scoped-worker path.
/// A failed build (a scene shader that does not compile) leaves its slot empty
/// and returns the error through the job's handle.
type Job<'scope> = std::thread::ScopedJoinHandle<'scope, Result<()>>;
fn compile<'scope, T: Send + Sync + 'scope, F: FnOnce() -> Result<T> + Send + 'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    slot: &'scope OnceLock<T>,
    needed: bool,
    build: F,
) -> Option<Job<'scope>> {
    (needed && slot.get().is_none()).then(|| scope.spawn(move || try_init(slot, build).map(drop)))
}
/// `OnceLock::get_or_init` for a fallible build: concurrent callers still wait for
/// one build; a failure leaves the slot empty and returns its error to that caller.
pub(crate) fn try_init<T>(slot: &OnceLock<T>, build: impl FnOnce() -> Result<T>) -> Result<&T> {
    struct Failed;
    let mut failure = None;
    // OnceLock is not poisoned by an unwinding initializer; resume_unwind skips the panic hook.
    let init = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| slot.get_or_init(|| {
        build().unwrap_or_else(|error| {
            failure = Some(error);
            std::panic::resume_unwind(Box::new(Failed))
        })
    })));
    match (init, failure) {
        (Ok(value), _) => Ok(value),
        (Err(_), Some(error)) => Err(error),
        (Err(panic), None) => std::panic::resume_unwind(panic),
    }
}
/// A scoped worker's result, re-raising its panic.
pub(crate) fn join<T>(job: std::thread::ScopedJoinHandle<'_, T>) -> T {
    job.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}
/// Join lazy descriptor jobs, returning the first failure.
fn joined<'scope>(jobs: impl IntoIterator<Item = Option<Job<'scope>>>) -> Result<()> {
    jobs.into_iter().flatten().try_for_each(join)
}

/// A single loader owns the driver cache until admission and its ledger are complete.
pub(crate) struct CacheLoad<T> {
    ready: OnceLock<T>,
    worker: Mutex<Option<std::thread::JoinHandle<T>>>,
    family: &'static str,
}

impl<T: Send + 'static> CacheLoad<T> {
    fn ready(value: T) -> Self {
        Self { ready: OnceLock::from(value), worker: Mutex::new(None), family: "" }
    }

    pub(crate) fn start(family: &'static str, open: impl FnOnce() -> T + Send + 'static) -> Self {
        let worker = std::thread::spawn(move || {
            let start = Instant::now();
            let value = open();
            if std::env::var_os("VORK_TRACE_OPEN").is_some() {
                let _ = writeln!(std::io::stderr(), "native pipeline cache {family}: open {:.3} ms", start.elapsed().as_secs_f64() * 1000.);
            }
            value
        });
        Self { ready: OnceLock::new(), worker: Mutex::new(Some(worker)), family }
    }

    pub(crate) fn opened(&self) -> Option<&T> {
        self.ready.get()
    }

    pub(crate) fn get(&self) -> &T {
        self.ready.get_or_init(|| {
            let start = Instant::now();
            let worker = self.worker.lock().unwrap().take().expect("native cache loader");
            let value = worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            if std::env::var_os("VORK_TRACE_OPEN").is_some() {
                let _ = writeln!(std::io::stderr(), "native pipeline cache {}: join {:.3} ms", self.family, start.elapsed().as_secs_f64() * 1000.);
            }
            value
        })
    }
}

impl<T> Drop for CacheLoad<T> {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.get_mut().unwrap().take() {
            let _ = worker.join();
        }
    }
}

/// Owned pipeline-creation handle: background variant workers outlive the install
/// call that started them, so they cannot borrow the Renderer.
#[derive(Clone)]
pub(crate) struct Compiler(std::sync::Arc<CompilerState>);

impl std::ops::Deref for Compiler {
    type Target = CompilerState;
    fn deref(&self) -> &Self::Target { &self.0 }
}

pub(crate) struct CompilerState {
    loss: crate::failure::SessionLoss,
    #[cfg(test)]
    pub(crate) hit_selections: Mutex<Vec<(ProgramKernel, ProgramKernel)>>,
    device: wgpu::Device,
    target: vork_slang::compile_memory::DriverTarget,
    cache: CacheLoad<CacheState>,
    scheduler: std::sync::Arc<PipelineScheduler>,
    pending: std::sync::Arc<(Mutex<Pending>, std::sync::Condvar)>,
    /// Concurrent creations of identical compute recipes share one driver build.
    in_flight_compute: Mutex<std::collections::HashMap<blake3::Hash, std::sync::Weak<OnceLock<wgpu::ComputePipeline>>>>,
    /// Driver creations so far; unchanged since the last save means nothing to persist.
    created: std::sync::atomic::AtomicUsize,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[derive(Default)]
struct DeferredSegments {
    by_recipe: std::collections::HashMap<[u8; 32], Vec<Arc<DeferredSegment>>>,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
struct DeferredSegment {
    rank: usize,
    path: PathBuf,
    loaded: OnceLock<()>,
}

struct CacheState {
    #[cfg(target_os = "macos")]
    archive_recipes: Option<Mutex<Vec<ArchiveRecipe>>>,
    cache: Option<wgpu::PipelineCache>,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    segmented: bool,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    has_deferred_segments: std::sync::atomic::AtomicBool,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    deferred_segments: Mutex<DeferredSegments>,
    known: Mutex<Known>,
    persistence: std::sync::Arc<Persistence>,
    report: CacheReport,
    // Keeps the generation's writer alive until its last compiler drops.
    _store: Option<disk_cache::Store>,
}

#[cfg_attr(test, derive(Clone))]
pub(crate) struct CacheReport {
    pub(crate) path: PathBuf,
    pub(crate) admission: Admission,
}

/// The driver pipeline cache input admitted when this renderer opened its cache.
#[cfg_attr(test, derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
pub enum Admission {
    Unsupported(UnsupportedReason),
    Empty,
    Accepted { bytes: usize, source: CacheSource },
    Rejected { bytes: usize, reason: String },
}

#[cfg_attr(test, derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
pub enum UnsupportedReason {
    NoopDevice,
    LavapipeDriver,
    MetalWithoutArchives,
    Driver,
}

#[cfg_attr(test, derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
pub enum CacheSource {
    Donor { populated: bool },
    Local { covers_seed: bool },
}

impl Admission {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Unsupported(_) => "unsupported",
            Self::Empty => "empty",
            Self::Accepted { .. } => "accepted",
            Self::Rejected { .. } => "rejected",
        }
    }

    pub fn input_bytes(&self) -> usize {
        match self {
            Self::Accepted { bytes, .. } | Self::Rejected { bytes, .. } => *bytes,
            Self::Unsupported(_) | Self::Empty => 0,
        }
    }

    pub fn rejection(&self) -> Option<&str> {
        match self {
            Self::Rejected { reason, .. } => Some(reason),
            _ => None,
        }
    }
}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub(crate) enum Mode {
    Native,
    SystemCacheMarker,
    Unsaved(UnsupportedReason),
}

impl Mode {
    pub(crate) fn for_device(
        mode: crate::DeviceMode, backend: wgpu::Backend, device: &wgpu::Device,
    ) -> Self {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let lavapipe_bug = backend == wgpu::Backend::Vulkan
            && crate::vulkan_runtime::device_has_lavapipe_cache_bug(device);
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let lavapipe_bug = false;
        Self::classify(mode, backend, device.features(), lavapipe_bug)
    }

    fn classify(
        mode: crate::DeviceMode,
        backend: wgpu::Backend,
        features: wgpu::Features,
        lavapipe_bug: bool,
    ) -> Self {
        if mode.noop() {
            return Self::Unsaved(UnsupportedReason::NoopDevice);
        }
        // Mesa lavapipe before 26.2 (upstream 63b89856) can segfault in Gallivm
        // when pipelines are created with a VkPipelineCache
        // (`sorted_glass_keeps_ray_boundary_identity`).
        if lavapipe_bug {
            return Self::Unsaved(UnsupportedReason::LavapipeDriver);
        }
        if features.contains(wgpu::Features::PIPELINE_CACHE) {
            return Self::Native;
        }
        if backend == wgpu::Backend::Metal {
            return Self::SystemCacheMarker;
        }
        Self::Unsaved(UnsupportedReason::Driver)
    }
}

/// Native blobs and ledgers must be published by the compiler generation
/// that produced them. Ledger-only backends use ordinary cache entries.
#[derive(Clone)]
pub(crate) enum PipelineTarget {
    Native(std::sync::Weak<disk_cache::NativeWriter>),
    File(PathBuf),
}

impl From<PathBuf> for PipelineTarget {
    fn from(path: PathBuf) -> Self { Self::File(path) }
}

impl PipelineTarget {
    fn keys(&self) -> Option<Vec<u8>> {
        match self {
            Self::Native(writer) => writer.upgrade().map(|writer| writer.keys()),
            Self::File(path) => disk_cache::read(path),
        }
    }

    fn publish_blob(&self, bytes: &[u8]) -> std::io::Result<bool> {
        match self {
            Self::Native(writer) => writer.upgrade().map_or(Ok(false), |writer| writer.publish_blob(bytes)),
            Self::File(path) => disk_cache::write_entry(path, bytes),
        }
    }

    pub(crate) fn publish_keys(&self, bytes: &[u8]) -> std::io::Result<bool> {
        match self {
            Self::Native(writer) => writer.upgrade().map_or(Ok(false), |writer| writer.publish_keys(bytes)),
            Self::File(path) => disk_cache::write_entry(path, bytes),
        }
    }
}

/// A driver cache admitted by the backend, with its matching persistence target.
pub(crate) struct NativeCache {
    pub(crate) cache: wgpu::PipelineCache,
    pub(crate) report: CacheReport,
    target: PipelineTarget,
    loaded: Option<blake3::Hash>,
}

impl NativeCache {
    pub(crate) fn open(
        store: &mut disk_cache::Store,
        device: &wgpu::Device,
        adapter: &wgpu::AdapterInfo,
        family: disk_cache::PipelineFamily,
        accepts: Option<&dyn Fn(&disk_cache::PipelineInput) -> bool>,
    ) -> Option<Self> {
        let probe = accepts.is_some();
        let (path, writer, mut input) = store.open_pipeline(device, adapter, family)?;
        let target = PipelineTarget::Native(writer);
        let mut retry_input = true;
        let health = crate::gpu_memory::device_health(device);
        loop {
            if health.session.is_lost() || (probe && input.is_none()) { return None; }
            let input_bytes = input.as_ref().map_or(0, |data| data.len());
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            // SAFETY: the store verified the identity, the blob and its bound ledger.
            let cache = unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("vork disk cache"),
                    data: input.as_deref(),
                    fallback: false,
                })
            };
            let Some(error) = pollster::block_on(scope.pop()) else {
                let admission = match &input {
                    Some(input) => {
                        let eligible = accepts.is_some_and(|check| check(input));
                        let source = match input {
                            disk_cache::PipelineInput::Donor(_) => CacheSource::Donor {
                                populated: eligible && input.is_populated_donor(),
                            },
                            disk_cache::PipelineInput::Local { .. } => CacheSource::Local {
                                covers_seed: eligible && input.covers_packaged_seed(),
                            },
                        };
                        if !probe { store.accepted_pipeline(input); }
                        Admission::Accepted { bytes: input_bytes, source }
                    }
                    None => Admission::Empty,
                };
                return Some(Self {
                    cache, target,
                    report: CacheReport { path, admission },
                    loaded: if probe { None } else { input.as_deref().map(blake3::hash) },
                });
            };
            health.observe_source(&error);
            if health.session.is_lost() { return None; }
            // An intact envelope can contain a driver-rejected archive. Try the
            // other source once before opening an empty cache.
            let permanent = std::iter::successors(
                Some(&error as &dyn std::error::Error),
                |cause| cause.source(),
            ).any(|cause| matches!(
                cause.downcast_ref(),
                Some(wgpu::wgc::pipeline::CreatePipelineCacheError::Rejected(_))
            ));
            input = input.as_ref().and_then(|failed| {
                store.rejected_pipeline(failed, permanent && !probe, retry_input)
            });
            if input.is_some() {
                retry_input = false;
                continue;
            }
            if probe { return None; }
            // SAFETY: no opaque data supplied to this empty cache.
            let cache = unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("vork recovered cache"),
                    data: None,
                    fallback: true,
                })
            };
            return Some(Self {
                cache, target, loaded: None,
                report: CacheReport {
                    path,
                    admission: Admission::Rejected { bytes: input_bytes, reason: error.to_string() },
                },
            });
        }
    }

    /// Check whether a family has a driver-admitted donor seed, local blob,
    /// retained generation, or importable segment without persisting cache state.
    #[cfg(target_os = "linux")]
    pub(crate) fn probe_donor_admission(
        store: &mut disk_cache::Store,
        device: &wgpu::Device,
        adapter: &wgpu::AdapterInfo,
        family: disk_cache::PipelineFamily,
    ) -> bool {
        if let Some(native) = Self::open(store, device, adapter, family, Some(&|_| true))
            && matches!(
                native.report.admission,
                Admission::Accepted {
                    source: CacheSource::Donor { populated: true } | CacheSource::Local { .. },
                    ..
                }
            )
        {
            return true;
        }
        if disk_cache::configured_budget() > 0
            && let Some(writer) = store.native_writer()
            && let Some(hal) = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }
            && hal.supports_pipeline_cache_segments()
        {
            let paths = writer.list_segment_paths();
            if !paths.is_empty() {
                // SAFETY: empty cache used solely to verify driver segment import.
                let cache = unsafe {
                    device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                        label: Some("vork donor segment probe"),
                        data: None,
                        fallback: true,
                    })
                };
                let mut imported = false;
                cache.with_hal_cache::<wgpu::hal::api::Vulkan, _>(|cache| {
                    hal.enable_pipeline_cache_segments(cache, std::iter::empty());
                    for path in paths {
                        if writer.load_segment(&path, |data, recipes| unsafe {
                            hal.import_pipeline_cache_segment(cache, data, recipes, 1)
                        }).is_some() {
                            imported = true;
                            break;
                        }
                    }
                });
                if imported {
                    return true;
                }
            }
        }
        false
    }

    fn state(self, device: &wgpu::Device, store: disk_cache::Store) -> CacheState {
        self.state_with_segments(device, store, true)
    }

    fn state_with_segments(
        self,
        _device: &wgpu::Device,
        store: disk_cache::Store,
        _allow_segments: bool,
    ) -> CacheState {
        let known = Known::load(self.target.clone(), matches!(self.report.admission, Admission::Accepted { .. }));
        let mut state = CacheState::new(Some(&self.cache), known, Blob::Native {
            target: self.target,
            loaded: self.loaded,
        }, self.report);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if _allow_segments
            && let Some(hal) = unsafe { _device.as_hal::<wgpu::hal::api::Vulkan>() }
            && hal.supports_pipeline_cache_segments()
        {
            let cache = state.cache.as_ref().unwrap();
            let known = state.known.get_mut().unwrap();
            let mut bytes = 0;
            let prepared_empty = !matches!(state.report.admission, Admission::Accepted { .. });
            let mut deferred = DeferredSegments::default();
            state.segmented = cache.with_hal_cache::<wgpu::hal::api::Vulkan, _>(|cache| {
                hal.enable_pipeline_cache_segments(cache, known.keys.iter().copied());
                if let PipelineTarget::Native(writer) = &known.target && let Some(writer) = writer.upgrade() {
                    let mut rank = 0;
                    let indexed = writer.index_segments(prepared_empty, |data, recipes| {
                        // The writer bounds these validated entries to this driver and device.
                        rank += 1;
                        if unsafe { hal.import_pipeline_cache_segment(cache, data, recipes, rank) } {
                            bytes += data.len();
                            known.keys.extend(recipes);
                            true
                        } else {
                            false
                        }
                    });
                    for (path, recipes) in indexed {
                        rank += 1;
                        let segment = Arc::new(DeferredSegment { rank, path, loaded: OnceLock::new() });
                        for recipe in recipes {
                            // An index entry is a lookup hint, not part of the prepared archive.
                            deferred.by_recipe.entry(recipe).or_default().push(segment.clone());
                        }
                    }
                }
            }).is_some();
            state.has_deferred_segments.store(!deferred.by_recipe.is_empty(), std::sync::atomic::Ordering::Release);
            *state.deferred_segments.get_mut().unwrap() = deferred;
            match &mut state.report.admission {
                Admission::Accepted { bytes: previous, .. } => *previous += bytes,
                admission @ Admission::Empty if bytes > 0 => {
                    *admission = Admission::Accepted { bytes, source: CacheSource::Local { covers_seed: false } };
                }
                _ => {}
            }
        }
        state._store = Some(store);
        state
    }
}

/// Where a compiler's finished driver work is saved in the disk store.
#[derive(Clone)]
pub(crate) enum Blob {
    Native {
        target: PipelineTarget,
        /// Unchanged native blobs do not need to be rewritten.
        loaded: Option<blake3::Hash>,
    },
    /// Records that driver work reached Metal's system shader cache.
    SystemCacheMarker(PathBuf),
    Unsaved,
    #[cfg(test)]
    LedgerOnly,
}

/// What of a compiler's driver work is on disk; one state for all its clones.
struct Persistence {
    blob: Blob,
    /// Driver creations counted at the last save, and the blob content on disk. Held for a whole
    /// save, so saves never interleave.
    saved: Mutex<Option<Saved>>, // None after renderer teardown.
    /// A background save waits for the cache persistence worker. Set until that save holds `saved`,
    /// so a save asked for is never neither queued nor running.
    queued: std::sync::atomic::AtomicBool,
}
struct Saved {
    created: usize,
    hash: Option<blake3::Hash>,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    segments: Vec<wgpu::hal::vulkan::PipelineCacheSegment>,
    #[cfg(target_os = "macos")]
    archive: Option<SavedArchive>,
    #[cfg(target_os = "macos")]
    first_archive_error: Option<String>,
}

#[cfg(target_os = "macos")]
struct SavedArchive {
    all_excluded: bool,
    coverage: wgpu::hal::metal::ArchiveCoverage,
}

#[cfg(target_os = "macos")]
fn archive_checkpoint_error(error: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("Metal pipeline cache checkpoint failed: {error}")
        .context(disk_cache::PersistenceFailure)
}

#[cfg(target_os = "macos")]
struct ArchiveRecipe {
    key: blake3::Hash,
    pipelines: Vec<wgpu::hal::metal::ArchivePipeline>,
}

#[cfg(target_os = "macos")]
fn acknowledge_archive_recipes(recipes: &mut Vec<ArchiveRecipe>, known: &mut Known) {
    use wgpu::hal::metal::ArchiveAdmission;
    recipes.retain(|recipe| {
        let mut pending = false;
        for pipeline in &recipe.pipelines {
            match pipeline.admission() {
                ArchiveAdmission::Excluded => return false,
                ArchiveAdmission::Pending => pending = true,
                ArchiveAdmission::Archived => {}
            }
        }
        if !pending {
            known.remember(recipe.key);
        }
        pending
    });
}

/// Background variant workers still compiling (or queued for path admission),
/// and the first one that failed.
#[derive(Default)]
struct Pending {
    workers: usize,
    deferred: usize,
    failure: Option<String>,
}

impl Pending {
    fn active(&self) -> bool {
        self.workers > 0 || self.deferred > 0
    }
}

struct DeferredPathGuard {
    pending: std::sync::Arc<(Mutex<Pending>, std::sync::Condvar)>,
}

impl DeferredPathGuard {
    fn new(pending: &std::sync::Arc<(Mutex<Pending>, std::sync::Condvar)>) -> Self {
        pending.0.lock().unwrap().deferred += 1;
        Self { pending: pending.clone() }
    }
}

impl Drop for DeferredPathGuard {
    fn drop(&mut self) {
        let (pending, done) = &*self.pending;
        let mut pending = pending.lock().unwrap();
        pending.deferred -= 1;
        done.notify_all();
    }
}

/// A background shader variant or provisional pipeline failed to compile.
#[derive(Debug)]
pub(crate) struct DeferredShaderError(String);

impl std::fmt::Display for DeferredShaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "pipeline variant: {}", self.0)
    }
}

impl std::error::Error for DeferredShaderError {}

#[derive(Clone, Debug)]
struct VariantFailure {
    message: String,
    kind: Option<crate::failure::FailureKind>,
}

impl VariantFailure {
    fn from_error(error: &anyhow::Error) -> Self {
        Self {
            message: format!("{error:#}"),
            kind: crate::failure::kind(error),
        }
    }

    fn panicked() -> Self {
        Self {
            message: "worker panicked".into(),
            kind: None,
        }
    }

    fn to_error(&self) -> anyhow::Error {
        let error = anyhow::Error::new(DeferredShaderError(self.message.clone()));
        match self.kind {
            Some(kind) => error.context(kind),
            None => error,
        }
    }
}

type VariantOutcome = std::sync::Arc<OnceLock<std::result::Result<(), VariantFailure>>>;
/// Metal's general and path archives share creation and checkpoint policy on one device.
#[derive(Default)]
struct PipelineScheduler {
    admission: (Mutex<Schedule>, std::sync::Condvar),
    save_at_finish: std::sync::atomic::AtomicUsize,
    background_checkpoint: Mutex<()>,
    // Wall time in each pipeline creation call, including the HAL's compiler admission.
    timings: Mutex<std::collections::BTreeMap<String, f64>>,
}

impl PipelineScheduler {
    fn batch_at_finish(&self) {
        self.save_at_finish.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        // Every archive family on this scheduler uses the same gate. Wait for
        // a checkpoint that entered before the flag changed to finish.
        drop(self.background_checkpoint.lock().unwrap());
    }

    fn background_checkpoint(&self, save: impl FnOnce()) {
        let _checkpoint = self.background_checkpoint.lock().unwrap();
        if !self.batches_at_finish() {
            save();
        }
    }

    fn batches_at_finish(&self) -> bool {
        self.save_at_finish.load(std::sync::atomic::Ordering::Acquire) != 0
    }
}

/// Driver pipeline creation around critical-path work (the hardware encoder attach)
/// and host CPU concurrency (preventing oversubscribed parallel driver compiles).
fn driver_pipeline_concurrency() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .max(crate::constants::CRITICAL_PIPELINE_THREADS)
    })
}
#[derive(Default)]
struct Schedule {
    critical: bool,
    background_deferred: usize,
    foreground_creations: usize,
    active_creations: usize,
}
impl Schedule {
    fn blocks(&self, background: bool) -> bool {
        if self.critical && (background || self.foreground_creations >= crate::constants::CRITICAL_PIPELINE_THREADS) {
            return true;
        }
        self.active_creations >= driver_pipeline_concurrency()
    }
}
/// Holds background variant workers until foreground Frame 0 install completes.
pub(crate) struct BackgroundDeferGuard<'a>(&'a (Mutex<Schedule>, std::sync::Condvar));
impl Drop for BackgroundDeferGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.0.0.lock().unwrap();
        state.background_deferred = state.background_deferred.saturating_sub(1);
        if state.background_deferred == 0 {
            self.0.1.notify_all();
        }
    }
}
/// One admitted driver pipeline creation; frees its place when dropped.
struct Permit<'a> { schedule: &'a (Mutex<Schedule>, std::sync::Condvar), background: bool }
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut state = self.schedule.0.lock().unwrap();
        state.active_creations -= 1;
        if !self.background {
            state.foreground_creations -= 1;
        }
        self.schedule.1.notify_all();
    }
}
impl<'a> Permit<'a> {
    fn new(schedule: &'a (Mutex<Schedule>, std::sync::Condvar), background: bool) -> Self {
        let (state, signal) = schedule;
        let mut state = signal.wait_while(state.lock().unwrap(), |s| s.blocks(background)).unwrap();
        state.active_creations += 1;
        if !background { state.foreground_creations += 1; }
        Self { schedule, background }
    }
}
impl CacheState {
    fn unsaved(store: &disk_cache::Store, admission: Admission) -> Self {
        Self::new(None, Known::load(PathBuf::new(), false), Blob::Unsaved, CacheReport {
            path: store.path("shader-warm", 1, blake3::hash(b"")),
            admission,
        })
    }

    fn new(
        cache: Option<&wgpu::PipelineCache>,
        known: Known,
        blob: Blob,
        report: CacheReport,
    ) -> Self {
        let hash = match &blob {
            Blob::Native { loaded, .. } => *loaded,
            _ => None,
        };
        let persistence = std::sync::Arc::new(Persistence {
            saved: Mutex::new(Some(Saved {
                created: 0,
                hash,
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                segments: Vec::new(),
                #[cfg(target_os = "macos")]
                archive: None,
                #[cfg(target_os = "macos")]
                first_archive_error: None,
            })),
            blob,
            queued: Default::default(),
        });
        Self {
            #[cfg(target_os = "macos")]
            archive_recipes: cache.and_then(|cache|
                cache.with_hal_cache::<wgpu::hal::api::Metal, _>(|_| Mutex::default())),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            segmented: false,
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            has_deferred_segments: std::sync::atomic::AtomicBool::new(false),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            deferred_segments: Mutex::default(),
            cache: cache.cloned(), known: Mutex::new(known), persistence, report, _store: None,
        }
    }
}

impl Compiler {
    #[cfg(test)]
    pub(crate) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>, known: Known, blob: Blob) -> Self {
        let admission = if cache.is_some() {
            Admission::Empty
        } else {
            Admission::Unsupported(UnsupportedReason::NoopDevice)
        };
        let report = CacheReport { path: PathBuf::new(), admission };
        #[cfg(target_os = "macos")]
        let metal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.is_some();
        #[cfg(not(target_os = "macos"))]
        let metal = false;
        let target = vork_slang::compile_memory::DriverTarget::from_metal(metal);
        Self::with_cache(device, target, CacheLoad::ready(CacheState::new(cache, known, blob, report)), Default::default())
    }

    pub(crate) fn general(
        device: &wgpu::Device,
        store: &disk_cache::Store,
        adapter: &wgpu::AdapterInfo,
        mode: Mode,
    ) -> Self {
        let target = vork_slang::compile_memory::DriverTarget::from_metal(adapter.backend == wgpu::Backend::Metal);
        let cache = match mode {
            Mode::Native => {
                let (device, mut store, adapter) = (device.clone(), store.clone(), adapter.clone());
                CacheLoad::start("general", move || {
                    match NativeCache::open(&mut store, &device, &adapter, disk_cache::PipelineFamily::General, None) {
                        Some(native) => native.state(&device, store),
                        // Preserve the empty-input report if no native cache could open.
                        None => CacheState::unsaved(&store, Admission::Empty),
                    }
                })
            }
            Mode::SystemCacheMarker => {
                let marker = store.path("shader-warm", 1, blake3::hash(b""));
                let ledger = store.path("pipeline-keys", 1, blake3::hash(b""));
                let known = Known::load(ledger, disk_cache::read(&marker).is_some());
                let report = CacheReport {
                    path: marker.clone(),
                    admission: Admission::Unsupported(UnsupportedReason::MetalWithoutArchives),
                };
                CacheLoad::ready(CacheState::new(None, known, Blob::SystemCacheMarker(marker), report))
            }
            Mode::Unsaved(reason) => CacheLoad::ready(CacheState::unsaved(store, Admission::Unsupported(reason))),
        };
        Self::with_cache(device, target, cache, Default::default())
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn queued_path(device: wgpu::Device, store: disk_cache::Store, adapter: wgpu::AdapterInfo) -> Option<Self> {
        Self::open_path_cache(&device, store, &adapter, Default::default())
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn queued_path_archive(&self, store: disk_cache::Store, adapter: &wgpu::AdapterInfo) -> Option<Self> {
        Self::open_path_cache(&self.device, store, adapter, self.scheduler.clone())
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn metal_path_archive(&self, store: disk_cache::Store, adapter: &wgpu::AdapterInfo) -> Option<Self> {
        Self::open_path_cache(&self.device, store, adapter, self.scheduler.clone())
    }

    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    fn open_path_cache(
        device: &wgpu::Device,
        mut store: disk_cache::Store,
        adapter: &wgpu::AdapterInfo,
        scheduler: std::sync::Arc<PipelineScheduler>,
    ) -> Option<Self> {
        let target = vork_slang::compile_memory::DriverTarget::from_metal(adapter.backend == wgpu::Backend::Metal);
        let native = NativeCache::open(&mut store, device, adapter, disk_cache::PipelineFamily::QueuedPath, None)?;
        Some(Self::with_cache(device, target, CacheLoad::ready(native.state(device, store)), scheduler))
    }

    fn with_cache(
        device: &wgpu::Device,
        target: vork_slang::compile_memory::DriverTarget,
        cache: CacheLoad<CacheState>,
        scheduler: std::sync::Arc<PipelineScheduler>,
    ) -> Self {
        Self(std::sync::Arc::new(CompilerState {
            loss: crate::gpu_memory::session_loss(device),
            #[cfg(test)]
            hit_selections: Default::default(),
            device: device.clone(),
            target,
            cache,
            scheduler,
            pending: Default::default(),
            in_flight_compute: Default::default(),
            created: Default::default(),
        }))
    }

    pub(crate) fn cache(&self) -> Option<&wgpu::PipelineCache> {
        self.cache.get().cache.as_ref()
    }

    pub(crate) fn cache_report(&self) -> &CacheReport {
        &self.cache.get().report
    }
    /// Import the on-disk Vulkan segment indexed for `recipe` once, on demand,
    /// before probing the driver cache. Distinct segment files load in parallel
    /// via per-path `OnceLock` gates while stale segments for unrequested
    /// recipes stay untouched on disk so they neither bloat the live driver
    /// cache nor refresh their LRU mtimes.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn ensure_segment_loaded(&self, recipe: Option<blake3::Hash>) {
        let Some(recipe) = recipe else { return; };
        let state = self.cache.get();
        if !state.segmented || !state.has_deferred_segments.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let key = *recipe.as_bytes();
        let Some(segments) = state.deferred_segments.lock().unwrap().by_recipe.get(&key).cloned() else {
            return;
        };
        for segment in segments { self.load_deferred_segment(state, &segment); }
        let mut deferred = state.deferred_segments.lock().unwrap();
        deferred.by_recipe.remove(&key);
        if deferred.by_recipe.is_empty() {
            state.has_deferred_segments.store(false, std::sync::atomic::Ordering::Release);
        }
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn load_deferred_segment(&self, state: &CacheState, segment: &DeferredSegment) {
        segment.loaded.get_or_init(|| {
            if let Blob::Native { target: PipelineTarget::Native(writer), .. } = &state.persistence.blob
                && let (Some(writer), Some(cache), Some(hal)) = (
                    writer.upgrade(),
                    state.cache.as_ref(),
                    unsafe { self.device.as_hal::<wgpu::hal::api::Vulkan>() },
                )
            {
                cache.with_hal_cache::<wgpu::hal::api::Vulkan, _>(|cache| {
                    writer.load_segment(&segment.path, |data, recipes| {
                        // The writer bounds these validated entries to this driver and device.
                        let loaded = unsafe { hal.import_pipeline_cache_segment(cache, data, recipes, segment.rank) };
                        if loaded {
                            state.known.lock().unwrap().keys.extend(recipes);
                        }
                        loaded
                    });
                });
            }
        });
    }

    /// Record each raw Vulkan creation in this compiler's save generation.
    #[cfg(not(target_os = "macos"))]
    pub(crate) fn path_pipeline<T>(
        &self,
        recipe: Option<blake3::Hash>,
        create: impl FnOnce(Option<&wgpu::PipelineCache>) -> Result<T>,
    ) -> Result<T> {
        let _permit = self.permit(false);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        self.ensure_segment_loaded(recipe);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let pipeline = wgpu::hal::vulkan::with_pipeline_cache_recipe(recipe.map(|key| *key.as_bytes()), || create(self.cache()))?;
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let pipeline = create(self.cache())?;
        // A save snapshots the counter and ledger together. Publish the recipe
        // only after the driver has completed the creation.
        self.record_created(recipe, true);
        self.checkpoint(self.cache());
        Ok(pipeline)
    }
    pub(crate) fn created(&self) -> usize {
        self.created.load(std::sync::atomic::Ordering::Acquire)
    }
    /// Mark critical-path driver work (encoder attach) in flight or finished. While it
    /// runs, install creations are throttled and background variants wait.
    pub(crate) fn set_critical(&self, critical: bool) {
        self.scheduler.admission.0.lock().unwrap().critical = critical;
        self.scheduler.admission.1.notify_all();
    }
    /// Hold newly spawned background shader workers until foreground install
    /// finishes texture decoding and Frame 0 pipeline creation, so background
    /// `slangc` invocations do not contend with Frame 0's CPU work.
    pub(crate) fn defer_background_guard(&self) -> BackgroundDeferGuard<'_> {
        let mut state = self.scheduler.admission.0.lock().unwrap();
        state.background_deferred += 1;
        BackgroundDeferGuard(&self.scheduler.admission)
    }
    fn wait_while_background_deferred(&self) {
        let (state, signal) = &self.scheduler.admission;
        let _guard = signal
            .wait_while(state.lock().unwrap(), |s| s.background_deferred > 0)
            .unwrap();
    }
    /// Admit one creation: at most CRITICAL_PIPELINE_THREADS at once during critical
    /// work; background variants only once it has finished.
    fn permit(&self, background: bool) -> Permit<'_> {
        Permit::new(&self.scheduler.admission, background)
    }
    #[cfg(test)]
    pub(crate) fn is_idle(&self) -> bool {
        self.pending.0.lock().unwrap().workers == 0
    }
    /// Save the driver's pipeline cache and the known-key ledger to the disk store, on the calling
    /// thread. Setup, a dropped library renderer and `settle_pipelines` need the cache on disk
    /// before they return; renders never do, and call `save_soon`.
    ///
    /// Vulkan serializes completed batches in isolation. Metal defers additions that
    /// meet serialization. Work finishing during a save can be included in the next one.
    pub(crate) fn save(&self) -> Result<()> {
        let persistence = &*self.cache.get().persistence;
        if self.loss.is_lost() || matches!(persistence.blob, Blob::Unsaved) {
            return Ok(());
        }
        // Serialize encoding and publication together so an older save cannot
        // overwrite a newer ledger or acknowledge its dirty state.
        let mut saved = persistence.saved.lock().unwrap();
        match saved.as_mut() {
            Some(saved) => self.save_holding(saved),
            None => Ok(()),
        }
    }

    /// Wait for an active save to release its device and disarm queued saves.
    pub(crate) fn close_saves(&self) {
        *self.cache.get().persistence.saved.lock().unwrap() = None;
    }
    fn save_holding(&self, saved: &mut Saved) -> Result<()> {
        if self.loss.is_lost() { return Ok(()); }
        #[cfg(target_os = "macos")]
        if let Some(recipes) = &self.cache.get().archive_recipes {
            return self.save_archive(saved, recipes);
        }
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if self.cache.get().segmented {
            return self.save_segments(saved).map(|_| ());
        }
        let persistence = &*self.cache.get().persistence;
        // Snapshot the keys before the blob: a variant finishing during serialization must not
        // be recorded as warm unless its binary is in the saved blob.
        let (known, created) = {
            let known = self.cache.get().known.lock().unwrap();
            (known.snapshot(), self.created())
        };
        if created != saved.created {
            if let Blob::SystemCacheMarker(marker) = &persistence.blob {
                if !self.publish("shader-warm", 4, || disk_cache::write_entry(marker, b"warm"))? {
                    return Ok(());
                }
            }
            if let Some(cache) = self.cache() {
                let step = crate::timing::begin_cache_save(&self.device, "serialize", "pipeline");
                if self.loss.is_lost() { return Ok(()); }
                let data = cache.get_data();
                step.finish(data.as_ref().map_or(0, Vec::len), data.is_some());
                let Some(data) = data else { return Ok(()); };
                if !self.save_blob(saved, &data)? { return Ok(()); }
            }
            saved.created = created;
        }
        self.publish_known(known)
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn save_segments(&self, saved: &mut Saved) -> Result<bool> {
        use wgpu::hal::api::Vulkan;

        let cache = self.cache().unwrap();
        let Some(hal) = (unsafe { self.device.as_hal::<Vulkan>() }) else { return Ok(true); };
        let Blob::Native { target: PipelineTarget::Native(writer), .. } = &self.cache.get().persistence.blob
        else { unreachable!("segmented cache without a writer"); };
        let Some(writer) = writer.upgrade() else { return Ok(true); };
        let created = self.created();
        let publish = |saved: &mut Saved| -> Result<bool> {
            while let Some(segment) = saved.segments.last() {
                let written = self.publish("pipeline-segment", segment.data.len(), ||
                    writer.publish_segment(&segment.data, &segment.recipes))?;
                saved.segments.pop();
                if !written {
                    static WARNED: std::sync::Once = std::sync::Once::new();
                    WARNED.call_once(|| diagnostic!(
                        "WARNING: Pipeline cache store budget refused a Vulkan cache segment. New entries remain available in this process."
                    ));
                    saved.segments.clear();
                    return Ok(false);
                }
            }
            Ok(true)
        };
        // Retain one serialized batch for an I/O retry. Even if the retry
        // fails, merge newly completed work and release its driver handles.
        let retry = publish(saved);
        let capture = matches!(retry, Ok(true));
        let segment = cache.with_hal_cache::<Vulkan, _>(|cache| {
            if !hal.pipeline_cache_segment_pending(cache) {
                return Ok(Vec::new());
            }
            let step = capture.then(|| crate::timing::begin_cache_save(&self.device, "serialize", "pipeline-segment"));
            // The HAL device and cache both belong to this compiler.
            let segment = unsafe { hal.take_pipeline_cache_segment(cache, capture) };
            if let Some(step) = step {
                step.finish(segment.as_ref().map_or(0, |items| items.iter().map(|s| s.data.len()).sum()), segment.is_ok());
            }
            segment
        }).transpose()?;
        if !retry? {
            return Ok(false);
        }
        saved.segments = segment.unwrap_or_default();
        let written = publish(saved)?;
        if written {
            saved.created = created;
        }
        Ok(written)
    }

    #[cfg(target_os = "macos")]
    fn save_archive(&self, saved: &mut Saved, recipes: &Mutex<Vec<ArchiveRecipe>>) -> Result<()> {
        use wgpu::hal::metal::ArchiveData;

        let created = self.created();
        if created != saved.created {
            let published = saved.hash.map(|_| saved.archive.as_ref().map_or(0, |archive| archive.coverage.archived));
            let step = crate::timing::begin_cache_save(&self.device, "serialize", "pipeline");
            let checkpoint = self.cache().unwrap().metal_archive_checkpoint(published);
            let bytes = match &checkpoint {
                Ok(checkpoint) => match &checkpoint.data {
                    ArchiveData::Archived(data) => data.len(),
                    ArchiveData::Empty | ArchiveData::AllExcluded | ArchiveData::Unchanged => 0,
                },
                Err(_) => 0,
            };
            step.finish(bytes, checkpoint.is_ok());
            let checkpoint = checkpoint.map_err(|error| {
                // Setup also verifies after background checkpoints. Preserve a
                // failure for that check even if a later save seals the batch.
                saved.first_archive_error.get_or_insert_with(|| error.clone());
                archive_checkpoint_error(error)
            })?;

            let all_excluded = matches!(checkpoint.data, ArchiveData::AllExcluded);
            if let ArchiveData::Archived(data) = &checkpoint.data {
                if !self.save_blob(saved, data)? { return Ok(()); }
            }
            saved.archive = Some(SavedArchive { all_excluded, coverage: checkpoint.coverage });
            saved.created = created;
        }
        // Only admit hints after their sealed generation has reached disk.
        // Excluded recipes never enter the dirty ledger.
        let known = {
            let mut recipes = recipes.lock().unwrap();
            let mut known = self.cache.get().known.lock().unwrap();
            acknowledge_archive_recipes(&mut recipes, &mut known);
            known.snapshot()
        };
        self.publish_known(known)
    }

    fn save_blob(&self, saved: &mut Saved, data: &[u8]) -> Result<bool> {
        let hash = blake3::hash(data);
        if saved.hash != Some(hash) {
            let Blob::Native { target, .. } = &self.cache.get().persistence.blob else {
                unreachable!("driver cache without a native save target");
            };
            if !self.publish("pipeline", data.len(), || target.publish_blob(data))? {
                return Ok(false);
            }
            saved.hash = Some(hash);
        }
        Ok(true)
    }

    fn publish_known(&self, known: Option<Known>) -> Result<()> {
        if let Some(known) = known {
            let (step, bytes) = (crate::timing::begin_cache_save(&self.device, "publish", "pipeline-keys"), known.keys.len() * 32);
            let written = self.save_known(known);
            step.finish(bytes, matches!(written, Ok(true)));
            written?;
        }
        Ok(())
    }

    /// Write one entry of a save; false when the store's budget refused it.
    fn publish(&self, entry: &'static str, bytes: usize, write: impl FnOnce() -> std::io::Result<bool>) -> Result<bool> {
        let step = crate::timing::begin_cache_save(&self.device, "publish", entry);
        let written = write();
        step.finish(bytes, matches!(written, Ok(true)));
        written.context(disk_cache::PersistenceFailure)
    }
    /// Before a setup batch creates pipelines, disable background saves for
    /// every archive on its scheduler. The final explicit save seals each archive.
    pub(crate) fn save_batch_at_finish(&self) {
        self.scheduler.batch_at_finish();
    }

    /// Save in the background, on the cache persistence worker: the caller never waits for the
    /// driver's serialization or for the filesystem. Requests coalesce, and one made when no driver
    /// work is new does nothing. Pipeline completions request a save immediately, so a long creation
    /// that is still in flight does not delay publication of earlier work. A process that ends mid-save leaves the previous entries, which stay
    /// valid: entries are published by atomic rename, and the next writer removes an abandoned
    /// temporary file. A failed save is retried by the next request, as its dirty state is kept.
    pub(crate) fn save_soon(&self) {
        let persistence = &*self.cache.get().persistence;
        if self.loss.is_lost() || matches!(persistence.blob, Blob::Unsaved)
            || self.scheduler.batches_at_finish() {
            return;
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let segmented = false;
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let segmented = self.cache.get().segmented;
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if segmented {
            type Vulkan = wgpu::hal::api::Vulkan;
            let pending = unsafe { self.device.as_hal::<Vulkan>() }.is_some_and(|hal| {
                self.cache().unwrap().with_hal_cache::<Vulkan, _>(|cache| hal.pipeline_cache_segment_pending(cache))
                    .unwrap_or(false)
            });
            // A serialized batch is retained across a failed write, after its
            // driver handles have been drained. Retry it at the next milestone.
            if !pending && !persistence.saved.try_lock().ok()
                .is_some_and(|saved| saved.as_ref().is_some_and(|saved| !saved.segments.is_empty())) {
                return;
            }
        }
        // A save in flight holds `saved`: work finished since it began needs the save queued behind it.
        if let Ok(saved) = persistence.saved.try_lock() {
            let Some(saved) = saved.as_ref() else { return; };
            if !segmented && saved.created == self.created() && !self.cache.get().known.lock().unwrap().added {
                return;
            }
        }
        if persistence.queued.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        // A queued save owns only CPU state. Borrow the live compiler under the save
        // lock, so close_saves can wait for exactly this device even on a shared worker.
        let compiler = std::sync::Arc::downgrade(&self.0);
        let persistence = self.cache.get().persistence.clone();
        crate::disk_cache::persist(move || {
            // Queued until this save holds `saved`: a request is always visible as one or the other
            // (`save_pending`), and one made from here on queues the save after this one.
            let mut saved = persistence.saved.lock().unwrap();
            persistence.queued.store(false, std::sync::atomic::Ordering::Release);
            // Cache availability never controls rendering; the save's receipts say what was written.
            if let (Some(saved), Some(compiler)) = (saved.as_mut(), compiler.upgrade()) {
                let compiler = Compiler(compiler);
                compiler.scheduler.background_checkpoint(|| {
                    let _ = compiler.save_holding(saved);
                });
            }
        });
    }
    /// Leave on disk whatever this compiler has finished, on the calling thread: wait for a save
    /// that is running, then save what is still new. That includes a background variant that
    /// finished after the last request; one still compiling is not waited for. A process about to
    /// exit calls this once its output is delivered. Nothing new, nothing is done.
    pub(crate) fn finish_save(&self) {
        // Cache availability never controls the exit status.
        let _ = self.save();
    }
    /// Whether a background save is queued or running.
    pub(crate) fn save_pending(&self) -> bool {
        self.cache.get().persistence.queued.load(std::sync::atomic::Ordering::Acquire) || self.cache.get().persistence.saved.try_lock().is_err()
    }
    /// Driver creations counted at the last save and the blob content on disk, once any save in
    /// flight has finished.
    #[cfg(test)]
    pub(crate) fn saved(&self) -> (usize, Option<blake3::Hash>) {
        let saved = self.cache.get().persistence.saved.lock().unwrap();
        let saved = saved.as_ref().expect("live compiler");
        (saved.created, saved.hash)
    }

    /// Explicit setup checkpoints consolidate incremental Vulkan segments into
    /// the single-archive interchange consumed by seed packaging, removing only
    /// the segments already absorbed into this compiler generation.
    pub(crate) fn checkpoint_setup_cache(&self) -> Result<()> {
        self.checkpoint_setup_cache_with(|| {})
    }

    fn checkpoint_setup_cache_with(&self, _after_drain: impl FnOnce()) -> Result<()> {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if self.cache.get().segmented {
            // Keyed captures survive consolidation. Leave unused captures on
            // disk: importing every past scene here retains all driver handles
            // alongside the live pipelines, merged cache and serialized bytes.
            let mut saved = self.cache.get().persistence.saved.lock().unwrap();
            let saved = saved.as_mut().expect("live compiler");
            let cache = self.cache().expect("segmented Vulkan cache");
            let Blob::Native { target: PipelineTarget::Native(writer), .. } = &self.cache.get().persistence.blob
            else { unreachable!("segmented cache without a writer"); };
            let writer = writer.upgrade().context("retired setup pipeline cache writer")?;
            // Snapshot the recipe ledger and creation count before draining
            // completed caches: every recorded recipe already pushed its driver
            // handle into `completed`, so every persisted key is backed by the
            // exported archive bytes below.
            let (keys, created) = {
                let known = self.cache.get().known.lock().unwrap();
                (known.sorted_bytes(), self.created())
            };
            // A checkpoint may win the save lock before the background writer.
            // Preserve the standalone capture before exporting the merged archive.
            let previous = saved.created;
            if let Err(error) = self.save_segments(saved) {
                // Publication uses a separate staging directory. A failed write
                // leaves the drained handles live for the consolidated export.
                if !error.is::<std::io::Error>() { return Err(error); }
                diagnostic!("WARNING: Could not write a standalone Vulkan cache segment: {error:#}. Continuing with the setup archive.");
            }
            saved.created = previous;
            #[cfg(test)]
            _after_drain();
            let data = cache.get_data().context("driver refused to export the setup cache")
                .context(disk_cache::PersistenceFailure)?;
            let hash = blake3::hash(&data);
            let keys_only = saved.hash == Some(hash) && !writer.has_absorbed_segments()
                && self.publish("pipeline-keys", keys.len(), || writer.publish_keys(&keys))?;
            if !keys_only {
                if !self.publish("pipeline", data.len(), || writer.publish_consolidated(&data, &keys))? {
                    return Err(anyhow::anyhow!("insufficient space for the driver cache")
                        .context(disk_cache::PersistenceFailure));
                }
                saved.hash = Some(hash);
            }
            {
                let mut known = self.cache.get().known.lock().unwrap();
                known.added = known.keys.len() * 32 != keys.len();
            }
            saved.created = created;
            return Ok(());
        }
        self.save()?;
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if self.cache().is_some()
            && (self.created() > 0 || matches!(self.cache_report().admission, Admission::Accepted { .. }))
        {
            self.verify_saved(&self.cache_report().path)?;
        }
        Ok(())
    }

    pub(crate) fn verify_saved(&self, path: &std::path::Path) -> Result<()> {
        let saved = self.cache.get().persistence.saved.lock().unwrap();
        let saved = saved.as_ref().expect("live compiler");
        #[cfg(target_os = "macos")]
        if let Some(error) = &saved.first_archive_error {
            return Err(archive_checkpoint_error(error));
        }
        #[cfg(target_os = "macos")]
        let only_exclusions = saved.archive.as_ref().is_some_and(|archive| archive.all_excluded);
        #[cfg(not(target_os = "macos"))]
        let only_exclusions = false;
        #[cfg(target_os = "macos")]
        let opaque_cache = self.cache.get().archive_recipes.is_none();
        #[cfg(not(target_os = "macos"))]
        let opaque_cache = true;
        if opaque_cache && saved.created != self.created() && self.cache().is_some_and(|cache| cache.get_data().is_none()) {
            return Err(anyhow::anyhow!("driver refused to serialize the pipeline cache ({} of {} creations persisted)", saved.created, self.created())
                .context(disk_cache::PersistenceFailure));
        }
        // The archive and its ledger publish separately. A refused ledger
        // leaves dirty keys even when the driver blob was written in full.
        if self.cache.get().known.lock().unwrap().added {
            return Err(anyhow::anyhow!("setup could not persist the pipeline recipe ledger; increase VORK_CACHE_BYTES or free disk space")
                .context(disk_cache::PersistenceFailure));
        }
        if saved.created != self.created() || (!only_exclusions
            && !disk_cache::read_mapped(path).is_some_and(|data| Some(blake3::hash(&data)) == saved.hash))
        {
            return Err(anyhow::anyhow!("setup could not persist the complete driver cache; increase VORK_CACHE_BYTES or free disk space")
                .context(disk_cache::PersistenceFailure));
        }
        #[cfg(target_os = "macos")]
        if let Some(archive) = &saved.archive {
            let coverage = archive.coverage;
            if coverage.archived != 0 || coverage.excluded != 0 {
                let _ = writeln!(std::io::stderr(), "Metal pipeline cache archived {} new pipelines and excluded {}.", coverage.archived, coverage.excluded);
                if coverage.excluded != 0 {
                    let _ = writeln!(std::io::stderr(), "Rendering will compile excluded pipelines on demand.");
                }
            }
        }
        Ok(())
    }
    /// Replace the recipe hints for a test and keep the current native generation.
    #[cfg(test)]
    pub(crate) fn with_known(&self, known: Known) -> Self {
        let current = self.cache.get();
        let mut blob = current.persistence.blob.clone();
        if let Blob::Native { loaded, .. } = &mut blob {
            *loaded = self.saved().1;
        }
        let mut state = CacheState::new(self.cache(), known, blob, current.report.clone());
        state._store = current._store.clone();
        Self::with_cache(&self.device, self.target, CacheLoad::ready(state), self.scheduler.clone())
    }
    /// Block until every background variant has finished; a failed worker is an error.
    pub(crate) fn settle(&self) -> Result<()> {
        let (pending, done) = &*self.pending;
        let mut pending = pending.lock().unwrap();
        while pending.active() {
            self.loss.check()?;
            pending = done.wait_timeout(pending, std::time::Duration::from_millis(100)).unwrap().0;
        }
        match &pending.failure {
            Some(failure) => Err(anyhow::anyhow!("pipeline variant: {failure}")),
            None => Ok(()),
        }
    }
    /// Wait until `still_pending()` is false (or no workers remain) without
    /// waiting on unrelated background workers once the caller's condition clears.
    pub(crate) fn wait_while_pending(&self, mut still_pending: impl FnMut() -> bool) -> Result<()> {
        let (pending, done) = &*self.pending;
        let mut pending = pending.lock().unwrap();
        while still_pending() && pending.active() {
            self.loss.check()?;
            pending = done.wait_timeout(pending, std::time::Duration::from_millis(100)).unwrap().0;
        }
        Ok(())
    }
    /// Run an optional variant compilation. A failure or panic still retires
    /// the worker so settling reports it instead of waiting forever.
    #[cfg(test)]
    pub(crate) fn spawn_variant(&self, mode: VariantCompile, build: impl FnOnce() -> Result<()> + Send + 'static) {
        self.spawn_variant_outcome(mode, None, build);
    }

    fn spawn_variant_outcome(
        &self,
        mode: VariantCompile,
        outcome: Option<VariantOutcome>,
        build: impl FnOnce() -> Result<()> + Send + 'static,
    ) {
        self.spawn_variant_outcome_with_context(
            mode,
            outcome,
            vork_slang::RevisionFiles::current(),
            crate::programs::session_inputs::current(),
            build,
        );
    }

    fn spawn_variant_outcome_with_context(
        &self,
        mode: VariantCompile,
        outcome: Option<VariantOutcome>,
        revision: vork_slang::RevisionFiles,
        compiler_inputs: Option<crate::programs::session_inputs::Capture>,
        build: impl FnOnce() -> Result<()> + Send + 'static,
    ) {
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        crate::compile_idle::started();
        self.pending.0.lock().unwrap().workers += 1;
        let c = self.clone();
        std::thread::spawn(move || {
            let _revision = revision.enter();
            let _inputs = crate::programs::session_inputs::enter(compiler_inputs);
            vork_slang::progress::background_worker();
            if matches!(mode, VariantCompile::Background) {
                c.wait_while_background_deferred();
            }
            let injected_error: Option<String> = match &mode {
                #[cfg(test)]
                VariantCompile::Gated(gate) => {
                    let (open, signal) = &**gate;
                    let _open = signal.wait_while(open.lock().unwrap(), |open| !*open);
                    None
                }
                #[cfg(test)]
                VariantCompile::GatedFail(gate, message) => {
                    let (open, signal) = &**gate;
                    let _open = signal.wait_while(open.lock().unwrap(), |open| !*open);
                    Some(message.clone())
                }
                _ => None,
            };
            let failure = if let Some(message) = injected_error {
                Some(VariantFailure::from_error(&anyhow::anyhow!("{message}")))
            } else {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(build)) {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(VariantFailure::from_error(&error)),
                    Err(_) => Some(VariantFailure::panicked()),
                }
            };
            if let Some(outcome) = outcome {
                let _ = outcome.set(match &failure {
                    None => Ok(()),
                    Some(failure) => Err(failure.clone()),
                });
            }
            // A settling renderer may drop its last device reference as soon as the count hits zero.
            let retirement = c.pending.clone();
            drop(c);
            let (pending, done) = &*retirement;
            let mut pending = pending.lock().unwrap();
            pending.workers -= 1;
            if pending.failure.is_none() { pending.failure = failure.map(|failure| failure.message); }
            done.notify_all();
            drop(pending);
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            crate::compile_idle::retired();
        });
    }
    fn time(&self, label: Option<&str>, start: std::time::Instant) {
        let ms=start.elapsed().as_secs_f64()*1000.;
        crate::timing::creation(&self.device,label.unwrap_or("pipeline"),"pipeline",0.,ms);
        *self.scheduler
            .timings
            .lock()
            .unwrap()
            .entry(label.unwrap_or("pipeline").into())
            .or_default() += ms;
    }
    pub(crate) fn pipeline_timings(&self) -> Vec<(String, f64)> {
        self.scheduler.timings.lock().unwrap().iter()
            .map(|(name, ms)| (name.clone(), *ms))
            .collect()
    }
    /// A private specialization cache is published by its owner. Only a creation through
    /// this compiler's cache can have added data to its checkpoint.
    fn checkpoint(&self, cache: Option<&wgpu::PipelineCache>) {
        if cache.is_some() && cache == self.cache() {
            self.save_soon();
        }
    }

    pub(crate) fn render(&self, descriptor: &wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline {
        self.render_with_recipe_for_stage(
            descriptor,
            None,
            vork_slang::compile_memory::DriverStage::Standard,
        )
    }

    #[cfg(test)]
    pub(crate) fn render_with_recipe(
        &self,
        descriptor: &wgpu::RenderPipelineDescriptor<'_>,
        recipe: Option<blake3::Hash>,
    ) -> wgpu::RenderPipeline {
        self.render_with_recipe_for_stage(
            descriptor,
            recipe,
            vork_slang::compile_memory::DriverStage::Standard,
        )
    }

    pub(crate) fn render_with_recipe_for_stage(
        &self,
        descriptor: &wgpu::RenderPipelineDescriptor<'_>,
        recipe: Option<blake3::Hash>,
        stage: vork_slang::compile_memory::DriverStage,
    ) -> wgpu::RenderPipeline {
        let _permit = self.permit(false);
        let start = std::time::Instant::now();
        let pipeline = self.record_creation_cached(recipe, descriptor.cache.is_some(), || {
            Ok(crate::gpu_memory::render_pipeline(&self.device, descriptor, self.target, stage))
        }).expect("unscoped render pipeline creation");
        self.time(descriptor.label, start);
        self.checkpoint(descriptor.cache);
        pipeline
    }
    pub(crate) fn compute(&self, descriptor: &wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline {
        self.compute_admitted(descriptor, false)
    }
    #[cfg(target_os = "macos")]
    pub(crate) fn compute_for_stage(
        &self,
        descriptor: &wgpu::ComputePipelineDescriptor<'_>,
        stage: vork_slang::compile_memory::DriverStage,
    ) -> wgpu::ComputePipeline {
        self.compute_with_recipe_for_stage(descriptor, false, None, self.target, stage)
    }
    /// One compute pipeline creation, admitted as foreground work or as
    /// background work: the latter enters the driver only while no critical-path
    /// work is in flight.
    fn compute_admitted(&self, descriptor: &wgpu::ComputePipelineDescriptor<'_>, background: bool) -> wgpu::ComputePipeline {
        self.compute_with_recipe(descriptor, background, None)
    }

    pub(super) fn compute_with_recipe(&self, descriptor: &wgpu::ComputePipelineDescriptor<'_>, background: bool,
        recipe: Option<blake3::Hash>) -> wgpu::ComputePipeline {
        self.compute_with_recipe_for_stage(
            descriptor,
            background,
            recipe,
            self.target,
            vork_slang::compile_memory::DriverStage::Standard,
        )
    }

    pub(super) fn compute_with_recipe_for_stage(
        &self,
        descriptor: &wgpu::ComputePipelineDescriptor<'_>,
        background: bool,
        recipe: Option<blake3::Hash>,
        target: vork_slang::compile_memory::DriverTarget,
        stage: vork_slang::compile_memory::DriverStage,
    ) -> wgpu::ComputePipeline {
        self.compute_with_recipe_using(descriptor, background, recipe, || {
            crate::gpu_memory::compute_pipeline(&self.device, descriptor, target, stage)
        })
    }

    fn compute_with_recipe_using(
        &self,
        descriptor: &wgpu::ComputePipelineDescriptor<'_>,
        background: bool,
        recipe: Option<blake3::Hash>,
        create: impl FnOnce() -> wgpu::ComputePipeline,
    ) -> wgpu::ComputePipeline {
        let build = || {
            let _permit = self.permit(background);
            let start = std::time::Instant::now();
            let pipeline = self.record_creation(recipe, || Ok(create()))
                .expect("unscoped compute pipeline creation");
            self.time(descriptor.label, start);
            self.checkpoint(descriptor.cache);
            pipeline
        };
        let Some(key) = recipe else {
            return build();
        };
        let slot = {
            let mut in_flight = self.in_flight_compute.lock().unwrap();
            if in_flight.len() >= 64 {
                in_flight.retain(|_, weak| weak.strong_count() > 0);
            }
            if let Some(existing) = in_flight.get(&key).and_then(std::sync::Weak::upgrade) {
                existing
            } else {
                let slot = std::sync::Arc::new(OnceLock::new());
                in_flight.insert(key, std::sync::Arc::downgrade(&slot));
                slot
            }
        };
        slot.get_or_init(build).clone()
    }

    fn record_creation<T>(&self, recipe: Option<blake3::Hash>, create: impl FnOnce() -> Result<T>) -> Result<T> {
        self.record_creation_cached(recipe, false, create)
    }

    fn record_creation_cached<T>(&self, recipe: Option<blake3::Hash>, cached: bool, create: impl FnOnce() -> Result<T>) -> Result<T> {
        #[cfg(target_os = "macos")]
        if let (Some(key), Some(recipes)) = (recipe, &self.cache.get().archive_recipes) {
            let (result, pipelines) = wgpu::hal::metal::capture_archive_recipe(create);
            let result = result?;
            if !pipelines.is_empty() {
                recipes.lock().unwrap().push(ArchiveRecipe { key, pipelines });
            }
            self.created.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            return Ok(result);
        }

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        self.ensure_segment_loaded(recipe);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let result = wgpu::hal::vulkan::with_pipeline_cache_recipe(recipe.map(|key| *key.as_bytes()), create)?;
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let result = create()?;
        self.record_created(recipe, cached);
        Ok(result)
    }

    /// Publish a finished driver creation under `known` so checkpoints snapshot
    /// recipes and creation counts at the same boundary before draining caches.
    fn record_created(&self, recipe: Option<blake3::Hash>, cached: bool) {
        if recipe.is_some() || cached {
            let mut known = self.cache.get().known.lock().unwrap();
            if let Some(recipe) = recipe {
                known.remember(recipe);
            }
            self.created.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        } else if let Some(state) = self.cache.opened() {
            let _known = state.known.lock().unwrap();
            self.created.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        } else {
            self.created.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
    }
    /// Publish an optional pipeline through the same retained slot for every install.
    pub(crate) fn install_variant<P:Clone+Send+Sync+'static>(&self,mode:&VariantCompile,slot:std::sync::Arc<OnceLock<P>>,fallback:Option<P>,build:impl FnOnce(&Compiler)->Result<P>+Send+'static)->Result<Drawn<P>> {
        if slot.get().is_some() {
            return Ok(Drawn { variant: slot, fallback: None, deferred: false, provisional: false, outcome: None, after_submit: None });
        }
        if let (true,Some(pipeline))=(mode.fallback(),&fallback) {return Ok(Drawn::inline(pipeline.clone()));}
        let deferred=fallback.is_some();
        let outcome = if deferred {
            let (worker,target)=(self.clone(),slot.clone());
            let outcome = std::sync::Arc::new(OnceLock::new());
            self.spawn_variant_outcome(mode.clone(), Some(outcome.clone()), move || try_init(&target,||build(&worker)).map(drop));
            Some(outcome)
        } else {
            try_init(&slot,||build(self))?;
            None
        };
        Ok(Drawn {variant:slot,fallback,deferred, provisional: false, outcome, after_submit:None})
    }
    /// Publish a provisional fallback (or `None` for optional secondary passes
    /// like GI, reflections, or occupancy) while compiling the real pipeline on
    /// a background thread. Never blocks the foreground install.
    pub(crate) fn install_provisional<P: Clone + Send + Sync + 'static>(
        &self,
        mode: &VariantCompile,
        slot: std::sync::Arc<OnceLock<P>>,
        fallback: Option<P>,
        build: impl FnOnce(&Compiler) -> Result<P> + Send + 'static,
    ) -> Result<Drawn<P>> {
        if slot.get().is_some() {
            return Ok(Drawn { variant: slot, fallback: None, deferred: false, provisional: false, outcome: None, after_submit: None });
        }
        let (worker, target) = (self.clone(), slot.clone());
        let outcome = std::sync::Arc::new(OnceLock::new());
        self.spawn_variant_outcome(mode.clone(), Some(outcome.clone()), move || try_init(&target, || build(&worker)).map(drop));
        Ok(Drawn { variant: slot, fallback, deferred: true, provisional: true, outcome: Some(outcome), after_submit: None })
    }
    /// A render pipeline whose descriptor names no cache, created through the persistent one.
    pub(crate) fn render_cached(&self, descriptor: &wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline {
        self.render(&wgpu::RenderPipelineDescriptor { cache: self.cache(), ..descriptor.clone() })
    }
    /// A compute pipeline whose descriptor names no cache, created through the persistent one.
    pub(crate) fn compute_cached(&self, descriptor: &wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline {
        self.compute(&wgpu::ComputePipelineDescriptor { cache: self.cache(), ..descriptor.clone() })
    }
    pub(crate) fn compute_entry(&self, layout:&wgpu::PipelineLayout, module:&wgpu::ShaderModule, entry:&str, label:&str)->wgpu::ComputePipeline {
        self.compute(&wgpu::ComputePipelineDescriptor {label:Some(label),layout:Some(layout),module,entry_point:Some(entry),compilation_options:Default::default(),cache:self.cache()})
    }
    #[cfg(target_os="macos")]
    pub(crate) fn background_path_stage(
        &self,
        layout: &wgpu::PipelineLayout,
        source: &str,
        materials: Option<Vec<wgpu::hal::metal::MaterialUnit>>,
        threads: u32,
        math_mode: wgpu::ShaderMathMode,
    ) -> Result<wgpu::ComputePipeline> {
        let label = "specialized path stage";
        let _permit = self.permit(true);
        let start = std::time::Instant::now();
        let _driver = vork_slang::progress::driver_guard();
        let _progress = vork_slang::progress::Job::pipeline(label);
        let scopes = [wgpu::ErrorFilter::OutOfMemory, wgpu::ErrorFilter::Internal,
            wgpu::ErrorFilter::Validation].map(|filter| self.device.push_error_scope(filter));
        let module = crate::native::module_with_stage(
            &self.device,
            label,
            None,
            Some(source),
            (threads, 1, 1),
            vork_slang::compile_memory::DriverStage::Path,
            math_mode,
        );
        let descriptor = wgpu::ComputePipelineDescriptor {
            label: Some(label), layout: Some(layout), module: &module, entry_point: Some("path_raygen"),
            compilation_options: Default::default(), cache: self.cache(),
        };
        let _memory = vork_slang::compile_memory::driver(
            vork_slang::compile_memory::DriverWork::new(
                vork_slang::compile_memory::DriverTarget::Metal,
                vork_slang::compile_memory::DriverStage::Path,
                source.len(),
            ),
        );
        let create = || self.device.create_compute_pipeline(&descriptor);
        let pipeline = if let Some(materials) = materials {
            unsafe { self.device.as_hal::<wgpu::hal::api::Metal>() }
                .unwrap()
                .with_stage_materials(materials, create)
        } else {
            create()
        };
        let errors: Vec<_> = scopes.into_iter().rev()
            .filter_map(|scope| pollster::block_on(scope.pop())).collect();
        if let Some(error) = errors.into_iter().next() { return Err(error.into()); }
        self.created.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.time(descriptor.label, start);
        self.checkpoint(descriptor.cache);
        Ok(pipeline)
    }
    pub(crate) fn is_known(&self, key: &blake3::Hash) -> bool {
        let state = self.cache.get();
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if state.has_deferred_segments.load(std::sync::atomic::Ordering::Acquire)
            && state.deferred_segments.lock().unwrap().by_recipe.contains_key(key.as_bytes())
        {
            return true;
        }
        state.known.lock().unwrap().keys.contains(key.as_bytes())
    }
    #[cfg(test)]
    #[cfg(test)]
    pub(crate) fn is_known_input(&self,key:Option<blake3::Hash>)->bool {
        key.is_some_and(|key|self.is_known(&key))
    }
    pub(crate) fn remember(&self, key: impl Into<Option<blake3::Hash>>) {
        let Some(key)=key.into() else {return;};
        self.cache.get().known.lock().unwrap().remember(key);
        // A checkpoint may already have taken its key snapshot by the time a
        // builder computes the recipe. Publish that key in the next save.
        self.checkpoint(self.cache());
    }
    /// Snapshot without consuming dirty state: every unsuccessful save can retry.
    /// The renderer serializes saves before taking this snapshot.
    #[cfg(test)]
    pub(crate) fn known_snapshot(&self) -> Option<Known> {
        self.cache.get().known.lock().unwrap().snapshot()
    }
    /// Recipe keys recorded by this compiler so far, including unsealed Metal archive recipes.
    #[cfg(test)]
    pub(crate) fn recorded_recipes(&self) -> std::collections::BTreeSet<[u8; 32]> {
        let state = self.cache.get();
        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
        let mut keys: std::collections::BTreeSet<[u8; 32]> =
            state.known.lock().unwrap().keys.iter().copied().collect();
        #[cfg(target_os = "macos")]
        if let Some(recipes) = &state.archive_recipes {
            keys.extend(recipes.lock().unwrap().iter().map(|recipe| *recipe.key.as_bytes()));
        }
        keys
    }
    /// Acknowledge only a published ledger, after its blob or system-cache marker.
    /// False when the store's budget refused it.
    pub(crate) fn save_known(&self, snapshot: Known) -> Result<bool> {
        let written = snapshot.save().context(disk_cache::PersistenceFailure)?;
        if written {
            let mut known = self.cache.get().known.lock().unwrap();
            // Keys only accumulate. A later insertion still needs another save;
            // remembering an existing key does not dirty a committed snapshot.
            known.added = known.keys.len() != snapshot.keys.len();
        }
        Ok(written)
    }
}
/// Moda's 2D pipelines are created like vork's own: through the persistent pipeline cache (a Metal binary archive
/// on macOS), admitted, timed and counted, so a save after new canvas pipelines writes them to disk.
fn canvas_recipe(hint: &str) -> blake3::Hash {
    // This usage hint only schedules construction of the current descriptor.
    // It never suppresses construction or supplies a shader, layout or slot.
    blake3::Hasher::new().update(b"canvas-usage-v1")
        .update(hint.as_bytes()).finalize()
}

impl moda_text_draw::device::PipelineHost for Compiler {
    fn gpu_lost(&self) -> bool { self.loss.is_lost() }
    fn wait_for_gpu(&self, queue: &wgpu::Queue, submission: Option<wgpu::SubmissionIndex>,
        completion_timeout: Option<std::time::Duration>) -> Option<Result<()>> {
        Some(crate::gpu_memory::wait_for_device(&self.device, queue, submission, completion_timeout))
    }
    fn creation_failed(&self, error: &wgpu::Error) {
        crate::gpu_memory::device_health(&self.device).observe_source(error);
    }
    fn poll_failed(&self, error: &wgpu::PollError) {
        crate::gpu_memory::observe_poll(&self.device, error);
    }
    fn has_capture_hint(&self, hint: &str) -> bool { self.is_known(&canvas_recipe(hint)) }

    #[cfg(not(target_arch = "wasm32"))]
    fn optional(&self, family: &'static str, hint: Option<&str>, build: moda_text_draw::device::OptionalBuild<'_>) -> Result<()> {
        // The device host serializes canvas variants on its own worker. Scene preparation
        // and required driver compiles can proceed throughout a canvas compile.
        let start = std::time::Instant::now();
        self.record_creation(hint.map(canvas_recipe), ||
            moda_text_draw::device::scoped_creation(&self.device, || build(self.cache())))?;
        self.time(Some(family), start);
        self.save_soon();
        Ok(())
    }
    fn render_pipeline(&self, descriptor: &wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline {
        self.render_cached(descriptor)
    }
    fn compute_pipeline(&self, descriptor: &wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline {
        self.compute_cached(descriptor)
    }
}
/// Content keys retained for warm compute variant selection.
pub(crate) struct Known {
    target: PipelineTarget,
    keys: std::collections::HashSet<[u8; 32]>,
    added: bool,
}
#[cfg(test)]
impl Default for Known {
    fn default() -> Self { Self::load(PathBuf::new(), false) }
}
impl Known {
    fn remember(&mut self, key: blake3::Hash) {
        if self.keys.insert(*key.as_bytes()) {
            self.added = true;
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            crate::compile_idle::compiled();
        }
    }

    fn snapshot(&self) -> Option<Self> {
        self.added.then(|| Self {
            target: self.target.clone(),
            keys: self.keys.clone(),
            added: true,
        })
    }

    pub(crate) fn load(target: impl Into<PipelineTarget>, blob_accepted: bool) -> Self {
        let target = target.into();
        let keys = blob_accepted
            .then(|| target.keys())
            .flatten()
            .map(|bytes| {
                bytes
                    .chunks_exact(32)
                    .map(|key| key.try_into().unwrap())
                    .collect()
            })
            .unwrap_or_default();
        Self {
            target,
            keys,
            added: false,
        }
    }
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
    fn sorted_bytes(&self) -> Vec<u8> {
        let mut keys: Vec<_> = self.keys.iter().collect();
        keys.sort_unstable();
        keys.into_iter().flatten().copied().collect()
    }
    fn save(&self) -> Result<bool> {
        Ok(self.target.publish_keys(&self.sorted_bytes())?)
    }
}
#[cfg(test)]
#[test]
fn batch_mode_waits_for_an_in_flight_background_checkpoint() -> Result<()> {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let scheduler = PipelineScheduler::default();
    let (entered, saving) = mpsc::channel();
    let (release, wait_for_release) = mpsc::channel();
    let (finished, switched) = mpsc::channel();
    let timeout = Duration::from_secs(5);

    std::thread::scope(|scope| -> Result<()> {
        let scheduler = &scheduler;
        scope.spawn(move || {
            scheduler.background_checkpoint(|| {
                entered.send(()).unwrap();
                wait_for_release.recv_timeout(timeout).unwrap();
            });
        });
        saving.recv_timeout(timeout)?;
        scope.spawn(move || {
            scheduler.batch_at_finish();
            finished.send(()).unwrap();
        });
        let deadline = Instant::now() + timeout;
        while !scheduler.batches_at_finish() {
            anyhow::ensure!(Instant::now() < deadline, "batch transition did not start");
            std::thread::yield_now();
        }
        let premature = switched.recv_timeout(Duration::from_millis(50));
        release.send(())?;
        assert!(matches!(premature, Err(mpsc::RecvTimeoutError::Timeout)));
        switched.recv_timeout(timeout)?;
        scheduler.background_checkpoint(|| panic!("batch mode admitted a background checkpoint"));
        Ok(())
    })
}

#[cfg(all(test, target_os = "macos"))]
mod metal_scheduler_tests {
    use super::*;

    #[test]
    #[ignore = "requires a Metal GPU with binary archives"]
    fn metal_schedulers_share_encoder_admission() -> Result<()> {
        let renderer = Renderer::new()?;
        renderer.compiler.set_critical(true);
        let path = renderer.metal_path_archive().context("Metal path archive")?;
        assert!(path.scheduler.admission.0.lock().unwrap().blocks(true));
        let general = renderer.compiler.permit(false);
        let path_permits: Vec<_> = (1..crate::constants::CRITICAL_PIPELINE_THREADS)
            .map(|_| path.permit(false)).collect();
        assert!(renderer.compiler.scheduler.admission.0.lock().unwrap().blocks(false));
        assert!(path.scheduler.admission.0.lock().unwrap().blocks(false));
        drop(path_permits);
        drop(general);
        renderer.compiler.set_critical(false);
        assert!(!path.scheduler.admission.0.lock().unwrap().blocks(true));
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal GPU with binary archives"]
    fn metal_schedulers_batch_path_checkpoint_at_finish() -> Result<()> {
        let renderer = Renderer::new()?;
        renderer.compiler.save_batch_at_finish();
        let path = renderer.metal_path_archive().context("Metal path archive")?;
        create_pipeline(&renderer.device, path, "scheduler checkpoint test");
        assert!(!path.save_pending());
        assert_eq!(path.saved().0, 0);
        path.save()?;
        path.verify_saved(&path.cache_report().path)?;
        assert_eq!(path.saved().0, 1);
        assert!(path.saved().1.is_some());
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal GPU with binary archives"]
    fn metal_schedulers_report_both_pipeline_families() -> Result<()> {
        let renderer = Renderer::new()?;
        renderer.compiler.save_batch_at_finish();
        create_pipeline(&renderer.device, &renderer.compiler, "scheduler general test");
        let before = renderer.pipeline_timings();
        assert!(before.iter().any(|(label, ms)| label == "scheduler general test" && *ms > 0.));
        assert!(renderer.metal_path.get().is_none());
        let path = renderer.metal_path_archive().context("Metal path archive")?;
        create_pipeline(&renderer.device, path, "scheduler path test");
        let after = renderer.pipeline_timings();
        assert!(before.iter().all(|entry| after.contains(entry)));
        assert!(after.iter().any(|(label, ms)| label == "scheduler path test" && *ms > 0.));
        Ok(())
    }

    fn create_pipeline(device: &wgpu::Device, compiler: &Compiler, label: &str) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage, read_write> out: array<u32>;
                 @compute @workgroup_size(1) fn main() { out[0] = 73u; }".into(),
            ),
        });
        compiler.compute_cached(&wgpu::ComputePipelineDescriptor {
            label: Some(label), layout: None, module: &module, entry_point: Some("main"),
            compilation_options: Default::default(), cache: None,
        });
    }
}

#[cfg(test)]
mod known_persistence_tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a Metal GPU with binary archives"]
    fn metal_recipe_ledger_persists_only_archived_pipelines() -> Result<()> {
        let renderer = Renderer::new()?;
        assert_eq!(renderer.adapter_info.backend, wgpu::Backend::Metal);
        let device = &renderer.device;
        let cache = unsafe {
            // A fresh archive takes no opaque input.
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: None, data: None, fallback: false,
            })
        };
        let root = tempfile::tempdir()?;
        let ledger = root.path().join("keys.entry");
        let blob = root.path().join("pipeline.entry");
        let compiler = Compiler::new(device, Some(&cache), Known::load(ledger.clone(), false), Blob::Native {
            target: blob.clone().into(), loaded: None,
        });
        compiler.save_batch_at_finish();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "@vertex fn vertex() -> @builtin(position) vec4f { return vec4f(0.0); }
                 @group(0) @binding(0) var<storage, read_write> out: array<u32>;
                 @compute @workgroup_size(1) fn compute() { out[0] = 37u; }".into(),
            ),
        });
        let excluded = blake3::hash(b"vertex-only recipe");
        let survivor = blake3::hash(b"compute recipe");
        let skip = || device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vertex-only recipe"), layout: None,
            vertex: wgpu::VertexState {
                module: &module, entry_point: Some("vertex"),
                compilation_options: Default::default(), buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(), bias: Default::default(),
            }),
            multisample: Default::default(), fragment: None, multiview_mask: None, cache: Some(&cache),
        });
        compiler.record_creation(Some(excluded), || Ok(skip()))?;
        for _ in 0..3 {
            compiler.save()?;
            compiler.verify_saved(&blob)?;
            assert!(!blob.exists());
            assert!(!ledger.exists());
            assert!(compiler.known_snapshot().is_none());
            assert!(compiler.cache.get().archive_recipes.as_ref().unwrap().lock().unwrap().is_empty());
        }

        // Put another excluded recipe in the same checkpoint as a compute recipe.
        compiler.record_creation(Some(excluded), || Ok(skip()))?;
        compiler.compute_with_recipe(&wgpu::ComputePipelineDescriptor {
            label: Some("compute recipe"), layout: None, module: &module, entry_point: Some("compute"),
            compilation_options: Default::default(), cache: Some(&cache),
        }, false, Some(survivor));
        compiler.save()?;
        compiler.verify_saved(&blob)?;
        let data = disk_cache::read_pipeline(&blob).unwrap();
        let reopened = unsafe {
            // The bytes came from the cache for this device.
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: None, data: Some(&data), fallback: false,
            })
        };
        assert!(reopened.with_hal_cache::<wgpu::hal::api::Metal, _>(|_| ()).is_some());
        let known = Known::load(ledger, true);
        assert_eq!(known.keys, [*survivor.as_bytes()].into_iter().collect());
        assert!(compiler.known_snapshot().is_none());
        renderer.errors.check()
    }

    #[test]
    fn mode_classification_gates_only_affected_lavapipe_and_retains_vulkan_whole_cache() -> Result<()> {
        let root = tempfile::tempdir()?;
        let store = disk_cache::Store::for_test(root.path().to_owned());
        let renderer = pollster::block_on(Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;

        // Affected Mesa lavapipe (< 26.2) disables driver caching while keeping
        // in-memory recipe keys and writing no driver cache files.
        let lavapipe_mode = Mode::classify(
            crate::DeviceMode::Hardware,
            wgpu::Backend::Vulkan,
            wgpu::Features::PIPELINE_CACHE,
            true,
        );
        assert_eq!(lavapipe_mode, Mode::Unsaved(UnsupportedReason::LavapipeDriver));
        let compiler = Compiler::general(&renderer.device, &store, &renderer.adapter_info, lavapipe_mode);
        let key = blake3::hash(b"lavapipe pipeline");
        compiler.record_creation(Some(key), || Ok(()))?;
        compiler.save_soon();
        assert!(!compiler.save_pending());
        compiler.save()?;
        assert_eq!(compiler.cache_report().admission, Admission::Unsupported(UnsupportedReason::LavapipeDriver));
        assert!(compiler.is_known(&key));
        assert!(root.path().read_dir()?.next().is_none());

        // Unaffected Vulkan drivers (including Vulkan 1.2 without
        // VK_EXT_pipeline_creation_cache_control, lavapipe >= 26.2, and other
        // CPU Vulkan drivers) admit native persistence whenever PIPELINE_CACHE
        // is present, regardless of cache-control extension support.
        assert_eq!(
            Mode::classify(crate::DeviceMode::Hardware, wgpu::Backend::Vulkan, wgpu::Features::PIPELINE_CACHE, false),
            Mode::Native,
        );
        assert_eq!(
            Mode::for_device(crate::DeviceMode::Hardware, wgpu::Backend::Vulkan, &renderer.device),
            if renderer.device.features().contains(wgpu::Features::PIPELINE_CACHE) {
                Mode::Native
            } else {
                Mode::Unsaved(UnsupportedReason::Driver)
            },
        );
        assert_eq!(
            Mode::classify(crate::DeviceMode::Hardware, wgpu::Backend::Vulkan, wgpu::Features::empty(), false),
            Mode::Unsaved(UnsupportedReason::Driver),
        );
        assert_eq!(
            Mode::classify(crate::DeviceMode::Hardware, wgpu::Backend::Metal, wgpu::Features::empty(), false),
            Mode::SystemCacheMarker,
        );
        assert_eq!(
            Mode::classify(crate::DeviceMode::Noop(crate::NoopWork::Compile), wgpu::Backend::Vulkan, wgpu::Features::PIPELINE_CACHE, false),
            Mode::Unsaved(UnsupportedReason::NoopDevice),
        );
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    #[ignore = "requires a Vulkan device that persists pipeline cache entries"]
    fn vulkan_without_cache_control_persists_whole_cache_snapshots() -> Result<()> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = crate::vulkan_runtime::instance(descriptor, &Default::default())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        // The package can supply a donor even to a fresh local store. Give
        // both opens a private cache identity while using the real driver.
        let mut info = adapter.get_info();
        info.name.push_str(" (whole-cache persistence fixture)");
        let open_device = || pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::PIPELINE_CACHE,
            ..Default::default()
        }));
        let open_unsegmented = |device: &wgpu::Device, store: &disk_cache::Store, family| -> Compiler {
            let mut store = store.clone();
            let native = NativeCache::open(&mut store, device, &info, family, None)
                .expect("PIPELINE_CACHE Vulkan device must open native cache");
            let state = native.state_with_segments(device, store, false);
            assert!(!state.segmented, "whole-cache fallback must not enable segmented mode");
            Compiler::with_cache(
                device,
                vork_slang::compile_memory::DriverTarget::from_metal(info.backend == wgpu::Backend::Metal),
                CacheLoad::ready(state),
                Default::default(),
            )
        };
        let compile = |device: &wgpu::Device, compiler: &Compiler, size: u32, recipe: blake3::Hash, use_path: bool| -> Result<()> {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(format!(
                    "@group(0) @binding(0) var<storage, read_write> out: array<u32>;
                     @compute @workgroup_size({size}) fn main() {{ out[0] = {size}u; }}"
                ).into()),
            });
            if use_path {
                compiler.path_pipeline(Some(recipe), |cache| {
                    Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: None, layout: None, module: &module, entry_point: Some("main"),
                        compilation_options: Default::default(), cache,
                    }))
                })?;
            } else {
                let _pipeline = compiler.compute_with_recipe(&wgpu::ComputePipelineDescriptor {
                    label: None, layout: None, module: &module, entry_point: Some("main"),
                    compilation_options: Default::default(), cache: compiler.cache(),
                }, false, Some(recipe));
            }
            Ok(())
        };

        let root = tempfile::tempdir()?;
        let store = disk_cache::Store::for_test(root.path().to_owned());
        let segment_count = || -> Result<usize> {
            let mut count = 0;
            for entry in root.path().read_dir()? {
                if entry?.file_name().to_string_lossy().contains(".pipeline-v3.segment-") {
                    count += 1;
                }
            }
            Ok(count)
        };

        let families = [
            (disk_cache::PipelineFamily::General, 5u32, blake3::hash(b"whole-cache general recipe"), false),
            (disk_cache::PipelineFamily::QueuedPath, 7u32, blake3::hash(b"whole-cache path recipe"), true),
        ];
        let mut expected_blobs = Vec::new();
        {
            let (device, _queue) = open_device()?;
            for (family, size, recipe, use_path) in families {
                let compiler = open_unsegmented(&device, &store, family);
                assert_eq!(compiler.cache_report().admission, Admission::Empty);
                compile(&device, &compiler, size, recipe, use_path)?;
                disk_cache::wait_persistence()?;
                let path = compiler.cache_report().path.clone();
                let data = disk_cache::read_pipeline(&path).expect("whole-cache save_soon must persist blob");
                assert!(!data.is_empty());
                assert_eq!(compiler.saved().0, 1);

                // Setup checkpoint succeeds and verifies the whole-cache snapshot.
                compiler.checkpoint_setup_cache()?;
                compiler.verify_saved(&path)?;
                expected_blobs.push((path, data));
            }
        }
        assert_eq!(segment_count()?, 0, "whole-cache fallback must not publish segment files");

        // Reopen in a fresh device: both families admit the persisted whole-cache
        // blob and recipe ledger, and quota refusal preserves the prior blob.
        {
            let (reopened_device, _queue) = open_device()?;
            for ((family, size, recipe, use_path), (path, initial_data)) in families.into_iter().zip(expected_blobs) {
                let compiler = open_unsegmented(&reopened_device, &store, family);
                assert!(
                    matches!(compiler.cache_report().admission, Admission::Accepted { bytes, source: CacheSource::Local { .. } } if bytes == initial_data.len()),
                    "unexpected admission: {:?}", compiler.cache_report().admission,
                );
                assert!(compiler.is_known(&recipe), "reopened whole-cache must preserve recipe ledger");
                compile(&reopened_device, &compiler, size, recipe, use_path)?;
                compiler.save()?;
                assert_eq!(compiler.saved().0, 1);
                assert_eq!(disk_cache::read_pipeline(&path).as_deref(), Some(&*initial_data));

                // Quota refusal on a new pipeline preserves the previous blob,
                // fails setup checkpoint, and recovers once space returns.
                // Disable background saves so quota injection applies on this thread.
                compiler.save_batch_at_finish();
                let extra_recipe = blake3::hash(&size.to_le_bytes());
                disk_cache::TEST_AVAILABLE_SPACE.with(|space| *space.borrow_mut() = Some(Box::new(|_| 0)));
                let blocked = (|| -> Result<()> {
                    compile(&reopened_device, &compiler, size + 4, extra_recipe, use_path)?;
                    assert!(compiler.checkpoint_setup_cache().unwrap_err().is::<disk_cache::PersistenceFailure>());
                    assert_eq!(compiler.saved().0, 1, "refused save must not advance saved count");
                    Ok(())
                })();
                disk_cache::TEST_AVAILABLE_SPACE.with(|space| *space.borrow_mut() = None);
                blocked?;
                assert_eq!(disk_cache::read_pipeline(&path).as_deref(), Some(&*initial_data));

                compiler.checkpoint_setup_cache()?;
                assert_eq!(compiler.saved().0, 2);
                compiler.verify_saved(&path)?;
                let updated = disk_cache::read_pipeline(&path).expect("updated whole-cache blob");
                assert!(updated.len() > initial_data.len(), "second compiled pipeline must grow persisted whole-cache blob ({} vs {})", updated.len(), initial_data.len());
            }
        }
        assert_eq!(segment_count()?, 0);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires Mesa lavapipe"]
    fn lavapipe_before_mesa_26_2_disables_pipeline_cache_by_driver_id() -> Result<()> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
            .into_iter()
            .find(|adapter| adapter.get_info().device_type == wgpu::DeviceType::Cpu)
            .context("no CPU Vulkan adapter found")?;
        let info = adapter.get_info();
        let features = adapter.features() & wgpu::Features::PIPELINE_CACHE;
        let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            ..Default::default()
        }))?;
        let expected_bug = crate::vulkan_runtime::adapter_has_lavapipe_cache_bug(&adapter);
        assert_eq!(expected_bug, crate::vulkan_runtime::device_has_lavapipe_cache_bug(&device));
        let mode = Mode::for_device(crate::DeviceMode::Hardware, info.backend, &device);
        if expected_bug {
            assert_eq!(mode, Mode::Unsaved(UnsupportedReason::LavapipeDriver));
        } else if features.contains(wgpu::Features::PIPELINE_CACHE) {
            assert_eq!(mode, Mode::Native);
        } else {
            assert_eq!(mode, Mode::Unsaved(UnsupportedReason::Driver));
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a Vulkan device that persists pipeline cache entries"]
    fn setup_archives_reopen_without_duplicate_segments() -> Result<()> {
        type Vulkan = wgpu::hal::api::Vulkan;
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
        let open_device = || pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::PIPELINE_CACHE,
            ..Default::default()
        }));
        let root = tempfile::tempdir()?;
        let store = disk_cache::Store::for_test(root.path().to_owned());
        let general = |device: &wgpu::Device| Compiler::general(device, &store, &adapter.get_info(), Mode::Native);
        let queued = |device: &wgpu::Device| {
            Compiler::queued_path(device.clone(), store.clone(), adapter.get_info()).unwrap()
        };
        let compile = |device: &wgpu::Device, compiler: &Compiler, size| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(format!("@compute @workgroup_size({size}) fn main() {{}}").into()),
            });
            compiler.compute_cached(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &module, entry_point: Some("main"),
                compilation_options: Default::default(), cache: None,
            })
        };
        let pending = |device: &wgpu::Device, compiler: &Compiler| {
            let hal = unsafe { device.as_hal::<Vulkan>() }.unwrap();
            compiler.cache().unwrap().with_hal_cache::<Vulkan, _>(|cache|
                hal.pipeline_cache_segment_pending(cache)).unwrap()
        };
        let segment_count = || -> Result<usize> {
            let mut count = 0;
            for entry in root.path().read_dir()? {
                if entry?.file_name().to_string_lossy().contains(".pipeline-v3.segment-") {
                    count += 1;
                }
            }
            Ok(count)
        };
        let (device, _queue) = open_device()?;
        let setup_compilers = [general(&device), queued(&device)];
        let recipes = [blake3::hash(b"general setup recipe"), blake3::hash(b"path setup recipe")];
        for ((compiler, size), recipe) in setup_compilers.iter().zip([7, 9]).zip(recipes) {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(format!("@compute @workgroup_size({size}) fn main() {{}}").into()),
            });
            let _pipeline = compiler.compute_with_recipe(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &module, entry_point: Some("main"),
                compilation_options: Default::default(), cache: compiler.cache(),
            }, false, Some(recipe));
        }
        // Incremental setup persistence publishes completed pipelines as segments
        // before any explicit checkpoint runs, surviving a deadline kill.
        disk_cache::wait_persistence()?;
        assert_eq!(segment_count()?, 2, "both families must publish segments before checkpoint");

        // Reopen before checkpoint_setup_cache to verify interrupted setup preserves work.
        {
            let (interrupted_reopen, _queue) = open_device()?;
            for ((compiler, size), recipe) in [general(&interrupted_reopen), queued(&interrupted_reopen)]
                .into_iter().zip([7, 9]).zip(recipes)
            {
                assert!(matches!(compiler.cache_report().admission, Admission::Accepted { bytes, .. } if bytes > 0));
                assert!(compiler.is_known(&recipe), "interrupted setup must preserve recipe key");
                let _pipeline = compile(&interrupted_reopen, &compiler, size);
                assert!(!pending(&interrupted_reopen, &compiler), "segment must hit after interrupted setup");
                assert!(!compiler.save_pending(), "warm segment hit must not queue publication");
            }
        }

        // Keep standalone keyed captures in case the merged archive misses.
        let mut prepared_bytes = Vec::new();
        for (compiler, size) in setup_compilers.into_iter().zip([7, 9]) {
            compiler.checkpoint_setup_cache()?;
            assert!(!pending(&device, &compiler));
            let bytes = disk_cache::read_pipeline(&compiler.cache_report().path).unwrap().len();
            prepared_bytes.push((bytes, size));
        }
        assert_eq!(segment_count()?, 2, "setup must preserve both keyed fallbacks");

        let (reopened, _queue) = open_device()?;
        for ((compiler, (expected, size)), recipe) in [general(&reopened), queued(&reopened)]
            .into_iter().zip(prepared_bytes).zip(recipes)
        {
            assert!(matches!(compiler.cache_report().admission, Admission::Accepted { bytes, .. } if bytes == expected));
            assert!(compiler.is_known(&recipe), "consolidated setup archive must preserve recipe key");
            let _pipeline = compile(&reopened, &compiler, size);
            assert!(!pending(&reopened, &compiler), "prepared pipeline must hit after reopening");
            assert!(!compiler.save_pending(), "warm pipeline hit must not queue publication");
            compiler.save()?;
            // A warm checkpoint must not import independent fallback captures.
            let state = compiler.cache.get();
            let segments = state.deferred_segments.lock().unwrap().by_recipe[recipe.as_bytes()].clone();
            compiler.checkpoint_setup_cache()?;
            assert!(segments.iter().all(|segment| segment.loaded.get().is_none()));
            compiler.ensure_segment_loaded(Some(recipe));
            assert!(segments.iter().all(|segment| segment.loaded.get().is_some()));
        }
        assert_eq!(segment_count()?, 2);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    #[ignore = "requires a Vulkan device that persists pipeline cache entries"]
    fn interrupted_setup_checkpoint_persists_only_drained_recipes() -> Result<()> {
        use std::sync::mpsc;
        use std::time::Duration;

        type Vulkan = wgpu::hal::api::Vulkan;
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
        let open_device = || pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::PIPELINE_CACHE,
            ..Default::default()
        }));
        let pending = |device: &wgpu::Device, compiler: &Compiler| {
            let hal = unsafe { device.as_hal::<Vulkan>() }.unwrap();
            compiler.cache().unwrap().with_hal_cache::<Vulkan, _>(|cache|
                hal.pipeline_cache_segment_pending(cache)).unwrap()
        };
        let compile_raw = |device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>, tag: u32| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(format!(
                    "@group(0) @binding(0) var<storage, read_write> out: array<u32>;
                     @compute @workgroup_size(1) fn main() {{ out[0] = {tag}u; }}"
                ).into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &module, entry_point: Some("main"),
                compilation_options: Default::default(), cache,
            })
        };
        let nonce = (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u32)
            ^ (std::process::id().wrapping_mul(0x9e37_79b9));

        for (case, use_path_pipeline) in [false, true].into_iter().enumerate() {
            let root = tempfile::tempdir()?;
            let store = disk_cache::Store::for_test(root.path().to_owned());
            let open_compiler = |device: &wgpu::Device| {
                if use_path_pipeline {
                    Compiler::queued_path(device.clone(), store.clone(), adapter.get_info()).unwrap()
                } else {
                    Compiler::general(device, &store, &adapter.get_info(), Mode::Native)
                }
            };
            let first_tag = nonce.wrapping_add((case as u32) * 2 + 1);
            let racing_tag = nonce.wrapping_add((case as u32) * 2 + 2);
            let first_recipe = blake3::hash(b"setup checkpoint first recipe");
            let racing_recipe = blake3::hash(b"setup checkpoint racing recipe");

            let (device, _queue) = open_device()?;
            let compiler = open_compiler(&device);
            compiler.save_batch_at_finish();

            // Drain multiple keyed creations together before the racing job.
            if use_path_pipeline {
                compiler.path_pipeline(Some(blake3::hash(b"second checkpoint recipe")), |cache|
                    Ok(compile_raw(&device, cache, first_tag.wrapping_add(10))))?;
                compiler.path_pipeline(Some(first_recipe), |cache| Ok(compile_raw(&device, cache, first_tag)))?;
            } else {
                compiler.record_creation(Some(first_recipe), || Ok(compile_raw(&device, compiler.cache(), first_tag)))?;
            }
            assert!(pending(&device, &compiler));

            let before = compiler.created();
            let (start_worker, worker_start) = mpsc::channel();
            let (worker_done_tx, worker_done_rx) = mpsc::channel();
            let timeout = Duration::from_secs(10);

            std::thread::scope(|scope| -> Result<()> {
                let (compiler_ref, device_ref) = (&compiler, &device);
                let worker = scope.spawn(move || -> Result<()> {
                    worker_start.recv_timeout(timeout)?;
                    if use_path_pipeline {
                        compiler_ref.path_pipeline(Some(racing_recipe), |cache| {
                            Ok(compile_raw(device_ref, cache, racing_tag))
                        })?;
                    } else {
                        compiler_ref.record_creation(Some(racing_recipe), || {
                            Ok(compile_raw(device_ref, compiler_ref.cache(), racing_tag))
                        })?;
                    }
                    let _ = worker_done_tx.send(());
                    Ok(())
                });

                compiler.checkpoint_setup_cache_with(|| {
                    start_worker.send(()).unwrap();
                    // Wait until the concurrent pipeline has both pushed its writable
                    // VkPipelineCache into `completed` and recorded its recipe in `known`.
                    worker_done_rx.recv_timeout(timeout).unwrap();
                })?;

                worker.join().unwrap()
            })?;

            if use_path_pipeline {
                assert_eq!(std::fs::read_dir(root.path())?.filter(|entry| entry.as_ref().is_ok_and(|e|
                    e.file_name().to_string_lossy().contains(".pipeline-v3.segment-"))).count(), 2,
                    "checkpoint must retain both standalone path captures");
            }
            // Check the on-disk checkpoint immediately as if setup were interrupted
            // here: every persisted recipe must reconstruct from the checkpoint bytes.
            {
                let (reopened_device, _queue) = open_device()?;
                let reopened = open_compiler(&reopened_device);
                assert!(reopened.is_known(&first_recipe), "drained recipe must be persisted");
                let _ = compile_raw(&reopened_device, reopened.cache(), first_tag);
                assert!(!pending(&reopened_device, &reopened),
                    "persisted first recipe must reconstruct from checkpoint bytes");

                if reopened.is_known(&racing_recipe) {
                    let _ = compile_raw(&reopened_device, reopened.cache(), racing_tag);
                    assert!(!pending(&reopened_device, &reopened),
                        "persisted racing recipe must be reconstructible from the same checkpoint bytes");
                }
                assert!(!reopened.is_known(&racing_recipe),
                    "undrained racing recipe must not be in the checkpoint ledger");
            }

            // The racing pipeline finished after the drain, so it must still be
            // pending and must not be counted in the checkpoint's saved creations.
            assert_eq!(compiler.created(), before + 1);
            assert_eq!(compiler.saved().0, before, "checkpoint must not count an undrained concurrent creation");
            assert!(pending(&device, &compiler), "undrained concurrent pipeline must remain pending");
            assert!(compiler.is_known(&racing_recipe));

            // Refuse standalone staging while keeping the archive root writable.
            let staging = root.path().join("pending-entries");
            if staging.is_dir() { std::fs::remove_dir(&staging)?; }
            std::fs::write(&staging, b"blocked")?;
            compiler.checkpoint_setup_cache()?;
            std::fs::remove_file(staging)?;
            assert_eq!(compiler.saved().0, before + 1);
            assert!(!pending(&device, &compiler));
            compiler.verify_saved(&compiler.cache_report().path)?;

            drop(compiler);
            drop(device);

            let (reopened_device, _queue) = open_device()?;
            let reopened = open_compiler(&reopened_device);
            for (recipe, tag) in [(first_recipe, first_tag), (racing_recipe, racing_tag)] {
                assert!(reopened.is_known(&recipe), "final checkpoint must persist every recipe");
                let _ = compile_raw(&reopened_device, reopened.cache(), tag);
                assert!(!pending(&reopened_device, &reopened),
                    "every persisted recipe must reconstruct from the final checkpoint bytes");
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a Vulkan device that persists pipeline cache entries"]
    fn quota_refusal_releases_completed_vulkan_caches() -> Result<()> {
        type Vulkan = wgpu::hal::api::Vulkan;
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::PIPELINE_CACHE,
            ..Default::default()
        }))?;
        let root = tempfile::tempdir()?;
        let store = disk_cache::Store::for_test(root.path().to_owned());
        let compiler = Compiler::general(&device, &store, &adapter.get_info(), Mode::Native);
        compiler.save_batch_at_finish();
        assert!(compiler.cache.get().segmented);
        let compile_and_dispatch = |size| -> Result<()> {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(format!(
                    "@compute @workgroup_size({size}) fn main() {{}}"
                ).into()),
            });
            let pipeline = compiler.compute_cached(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &module, entry_point: Some("main"),
                compilation_options: Default::default(), cache: None,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.dispatch_workgroups(1, 1, 1);
            }
            queue.submit([encoder.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely())?;
            Ok(())
        };
        let pending = || {
            let hal = unsafe { device.as_hal::<Vulkan>() }.unwrap();
            compiler.cache().unwrap().with_hal_cache::<Vulkan, _>(|cache|
                hal.pipeline_cache_segment_pending(cache)).unwrap()
        };

        compile_and_dispatch(1)?;
        compiler.checkpoint_setup_cache()?;
        let path = &compiler.cache_report().path;
        let prepared = std::fs::read(path)?;
        disk_cache::TEST_AVAILABLE_SPACE.with(|space| *space.borrow_mut() = Some(Box::new(|_| 0)));
        let result = (|| -> Result<()> {
            for size in 2..=33 {
                compile_and_dispatch(size)?;
                assert!(pending(), "workgroup size {size} must miss");
                let mut saved = compiler.cache.get().persistence.saved.lock().unwrap();
                let saved = saved.as_mut().unwrap();
                assert!(!compiler.save_segments(saved)?, "publication must hit the quota");
                assert!(saved.segments.is_empty());
                assert!(!pending(), "save must release completed Vulkan cache handles");
            }
            Ok(())
        })();
        disk_cache::TEST_AVAILABLE_SPACE.with(|space| *space.borrow_mut() = None);
        result?;
        assert_eq!(std::fs::read(path)?, prepared);
        Ok(())
    }

    #[test]
    fn committed_snapshot_preserves_later_keys() -> Result<()> {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let root = std::env::temp_dir().join(format!("vork-key-snapshot-{}", std::process::id()));
        let path = root.join("keys.entry");
        let compiler = Compiler::new(&device, None, Known::load(path.clone(), false), Blob::LedgerOnly);
        let first = blake3::hash(b"first pipeline");
        let later = blake3::hash(b"later pipeline");
        compiler.remember(first);
        let snapshot = compiler.known_snapshot().unwrap();
        compiler.remember(later);
        compiler.save_known(snapshot)?;
        let loaded = Known::load(path.clone(), true);
        assert!(loaded.keys.contains(first.as_bytes()));
        assert!(!loaded.keys.contains(later.as_bytes()));
        let snapshot = compiler.known_snapshot().expect("later key must remain dirty");
        compiler.remember(first); // Duplicate insertion needs no further save.
        compiler.save_known(snapshot)?;
        assert!(compiler.known_snapshot().is_none());
        let loaded = Known::load(path.clone(), true);
        assert_eq!(loaded.keys.len(), 2);
        assert!(loaded.keys.contains(later.as_bytes()));
        assert!(!loaded.added);
        assert!(Known::load(path, false).keys.is_empty());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn concurrent_compute_with_same_recipe_shares_one_creation() -> Result<()> {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let dir = tempfile::tempdir()?;
        let compiler = Compiler::new(
            &device,
            None,
            Known::load(dir.path().join("keys.entry"), false),
            Blob::LedgerOnly,
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}".into()),
        });
        let descriptor = wgpu::ComputePipelineDescriptor {
            label: Some("dedup test"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        };
        let key = blake3::hash(b"shared compute recipe");
        let started = std::sync::Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let release = std::sync::Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        std::thread::scope(|scope| {
            let first = scope.spawn(|| {
                compiler.compute_with_recipe_using(&descriptor, false, Some(key), || {
                    calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    *started.0.lock().unwrap() = true;
                    started.1.notify_all();
                    let mut gate = release.0.lock().unwrap();
                    while !*gate {
                        gate = release.1.wait(gate).unwrap();
                    }
                    device.create_compute_pipeline(&descriptor)
                })
            });
            let mut begun = started.0.lock().unwrap();
            while !*begun {
                begun = started.1.wait(begun).unwrap();
            }
            drop(begun);
            let second = scope.spawn(|| {
                compiler.compute_with_recipe_using(&descriptor, false, Some(key), || {
                    calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    device.create_compute_pipeline(&descriptor)
                })
            });
            // Let the second caller join the in-flight slot before releasing the first.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while std::time::Instant::now() < deadline {
                let count = compiler.in_flight_compute.lock().unwrap()
                    .get(&key).map_or(0, std::sync::Weak::strong_count);
                if count >= 2 { break; }
                std::thread::yield_now();
            }
            *release.0.lock().unwrap() = true;
            release.1.notify_all();
            let _ = first.join().unwrap();
            let _ = second.join().unwrap();
        });
        assert_eq!(calls.load(std::sync::atomic::Ordering::Acquire), 1);
        assert_eq!(compiler.created(), 1);
        assert!(compiler.is_known(&key));
        Ok(())
    }

    #[test]
    fn provisional_shader_failure_clears_pending_and_surfaces_error_without_waiting_for_other_workers() -> Result<()> {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let dir = tempfile::tempdir()?;
        let compiler = Compiler::new(
            &device,
            None,
            Known::load(dir.path().join("keys.entry"), false),
            Blob::LedgerOnly,
        );
        let fail_gate = std::sync::Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let other_gate = std::sync::Arc::new((Mutex::new(false), std::sync::Condvar::new()));

        let failing = compiler.install_provisional(
            &VariantCompile::Gated(fail_gate.clone()),
            std::sync::Arc::new(OnceLock::new()),
            Some(1u32),
            |_c| anyhow::bail!("synthetic provisional compile error"),
        )?;
        let unrelated = compiler.install_provisional(
            &VariantCompile::Gated(other_gate.clone()),
            std::sync::Arc::new(OnceLock::new()),
            Some(2u32),
            |_c| Ok(99u32),
        )?;

        assert!(failing.pending());
        assert!(failing.check().is_ok());
        assert!(unrelated.pending());

        // Release only the failing worker; the unrelated worker stays blocked.
        *fail_gate.0.lock().unwrap() = true;
        fail_gate.1.notify_all();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while failing.pending() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!failing.pending(), "failed provisional shader must not stay pending");
        let err = failing.check().expect_err("failed provisional shader must record error cause");
        assert!(format!("{err:#}").contains("synthetic provisional compile error"), "unexpected error: {err:#}");
        assert!(unrelated.pending(), "unrelated worker should still be pending");

        // Release unrelated worker so compiler finishes cleanly without blocking.
        *other_gate.0.lock().unwrap() = true;
        other_gate.1.notify_all();
        compiler.wait_while_pending(|| unrelated.pending())?;
        assert!(!unrelated.pending());
        assert_eq!(*unrelated.current(true), 99u32);
        Ok(())
    }

    #[test]
    fn render_with_recipe_records_known_key() -> Result<()> {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let dir = tempfile::tempdir()?;
        let compiler = Compiler::new(
            &device,
            None,
            Known::load(dir.path().join("keys.entry"), false),
            Blob::LedgerOnly,
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }".into(),
            ),
        });
        let key = blake3::hash(b"geometry render recipe");
        let _pipeline = compiler.render_with_recipe(
            &wgpu::RenderPipelineDescriptor {
                label: Some("test geometry"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: None,
                multiview_mask: None,
                cache: None,
            },
            Some(key),
        );
        assert!(compiler.is_known(&key), "render_with_recipe must record the recipe key");
        Ok(())
    }

    #[test]
    fn background_save_publishes_off_the_calling_thread_and_only_new_work() -> Result<()> {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let root = std::env::temp_dir().join(format!("vork-background-save-{}", std::process::id()));
        let path = root.join("keys.entry");
        let compiler = Compiler::new(&device, None, Known::load(path.clone(), false), Blob::LedgerOnly);
        let key = blake3::hash(b"pipeline");
        compiler.remember(key);
        compiler.save_soon();
        compiler.save_soon(); // Coalesces with the queued save, or finds nothing left to do.
        crate::disk_cache::wait_persistence()?;
        assert_eq!(crate::disk_cache::read(&path), Some(key.as_bytes().to_vec()));
        assert!(compiler.known_snapshot().is_none());
        // Nothing is new: no save is queued.
        compiler.save_soon();
        assert!(!compiler.save_pending());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn variant_worker_releases_compiler_before_retiring() {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let compiler = Compiler::new(&device, None, Known::default(), Blob::LedgerOnly);
        let live = std::sync::Arc::downgrade(&compiler.0);
        let (finish, gate) = std::sync::mpsc::channel();
        compiler.spawn_variant(VariantCompile::Background, move || Ok(gate.recv()?));

        // Prevent the worker from publishing completion. It must already be able to give
        // up its device reference before the settling thread can observe zero workers.
        let pending = compiler.pending.0.lock().unwrap();
        finish.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while live.strong_count() > 1 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        let owners = live.strong_count();
        drop(pending);
        compiler.settle().unwrap();
        assert_eq!(owners, 1, "worker retained the compiler while retiring");
    }

    #[test]
    fn queued_save_releases_the_compiler_before_the_persistence_worker_runs() -> Result<()> {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let compiler = Compiler::new(&device, None, Known::default(), Blob::LedgerOnly);
        let live = std::sync::Arc::downgrade(&compiler.0);
        let (release, gate) = std::sync::mpsc::channel::<()>();
        crate::disk_cache::persist(move || { let _ = gate.recv(); });

        compiler.remember(blake3::hash(b"queued pipeline"));
        compiler.save_soon();
        assert!(compiler.save_pending());
        compiler.close_saves();
        drop(compiler);
        assert!(live.upgrade().is_none());
        drop(release);
        crate::disk_cache::wait_persistence()
    }

    /// A process about to exit must not take a save for finished while the worker is between
    /// taking it off the queue and running it.
    #[test]
    fn a_requested_save_stays_pending_until_it_runs_and_exit_finishes_it() -> Result<()> {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let root = std::env::temp_dir().join(format!("vork-finish-save-{}", std::process::id()));
        let path = root.join("keys.entry");
        let compiler = Compiler::new(&device, None, Known::load(path.clone(), false), Blob::LedgerOnly);
        let key = blake3::hash(b"pipeline");
        compiler.remember(key);
        // The worker is busy, so the save stays queued: finishing runs it on this thread.
        let (release, gate) = std::sync::mpsc::channel::<()>();
        crate::disk_cache::persist(move || { let _ = gate.recv(); });
        compiler.save_soon();
        assert!(compiler.save_pending());
        compiler.finish_save();
        assert_eq!(crate::disk_cache::read(&path), Some(key.as_bytes().to_vec()));
        // The worker now takes the save off the queue but cannot run it while this thread holds the
        // saved state: wherever the worker is, the save still counts as pending.
        let later = blake3::hash(b"later pipeline");
        compiler.remember(later);
        let saved = compiler.cache.get().persistence.saved.lock().unwrap();
        compiler.save_soon();
        release.send(()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(compiler.cache.get().persistence.queued.load(std::sync::atomic::Ordering::Acquire));
        drop(saved);
        compiler.finish_save();
        assert!(Known::load(path.clone(), true).keys.contains(later.as_bytes()));
        crate::disk_cache::wait_persistence()?;
        assert!(!compiler.save_pending());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn abandoned_snapshot_keeps_keys_dirty() {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let compiler = Compiler::new(&device, None, Known::default(), Blob::LedgerOnly);
        let key = blake3::hash(b"pipeline");
        compiler.remember(key);
        drop(compiler.known_snapshot().unwrap());
        assert!(compiler.known_snapshot().unwrap().keys.contains(key.as_bytes()));
    }
}

/// How install obtains feature variants that are not yet in the persistent cache.
#[derive(Clone, Default)]
pub(crate) enum VariantCompile {
    /// Draw with the shared superset pipeline until the variant compiles in the background.
    #[default]
    Background,
    /// Draw only the generic; one-frame shots have no use for a later variant.
    Fallback,
    /// Commit to the install-time choices for a whole clip or embedded world.
    Pinned,
    /// `vork setup`: Fallback's choices, and the hit kernels compile the superset
    /// key a later Fallback install draws with (CachedPipelines::drawn_kernel).
    Setup,
    /// Exhaustive setup's ordinary tables: retain material proofs while
    /// sharing hit evaluators across light mixes. Other kernels use Setup.
    SetupPlain,
    /// Compile every variant before install returns.
    Inline,
    /// Tests: background workers start only once the gate opens, regardless of warmth.
    #[cfg(test)]
    Gated(std::sync::Arc<(Mutex<bool>, std::sync::Condvar)>),
    /// Tests: background workers wait on the gate and then terminate with the injected error.
    #[cfg(test)]
    GatedFail(std::sync::Arc<(Mutex<bool>, std::sync::Condvar)>, String),
}
impl VariantCompile {
    pub(crate) fn delivery(single_frame: bool) -> Self {
        if single_frame { Self::Fallback } else { Self::Pinned }
    }

    /// A retained callable bank can specialize after a still's first submission.
    pub(crate) fn specialize_path_calls(&self, keep_bank: bool) -> bool {
        !matches!(self, Self::Pinned) && (keep_bank || !self.fallback())
    }

    fn prefer_remembered_hit(&self) -> bool {
        match self {
            Self::Background | Self::Fallback | Self::Pinned => true,
            #[cfg(test)]
            Self::Gated(_) | Self::GatedFail(..) => true,
            _ => false,
        }
    }

    fn use_warm_hit_superset(&self) -> bool {
        matches!(self, Self::Fallback | Self::Pinned)
    }

    /// The caller admits a generic only when it is suitable for foreground use.
    /// Camera generics need a warm driver cache, otherwise their larger JIT
    /// loses to direct specialization.
    pub(crate) fn defer(&self,warm:bool,generic_ready:bool)->bool {
        match self {
            Self::Inline=>false,
            #[cfg(test)]
            Self::Gated(_)=>true,
            #[cfg(test)]
            Self::GatedFail(..)=>true,
            Self::Background|Self::Fallback|Self::Pinned|Self::Setup|Self::SetupPlain=>!warm && generic_ready,
        }
    }
    /// One-frame choices: draw generics and compile no later variant.
    pub(crate) fn fallback(&self)->bool {matches!(self,Self::Fallback|Self::Pinned|Self::Setup|Self::SetupPlain)}

    pub(crate) fn pinned(&self) -> bool {
        matches!(self, Self::Pinned)
    }
}
/// Typed error indicating that a background variant job aborted cooperatively
/// because its foreground `Drawn` owner was dropped.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VariantCancelled;

impl std::fmt::Display for VariantCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for VariantCancelled {}

pub(crate) fn is_variant_cancelled(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| cause.is::<VariantCancelled>())
}

/// Cooperative cancellation signal for background stage specialization.
/// Becomes true once every foreground owner of the target `Drawn` has dropped.
#[derive(Clone)]
pub(crate) struct VariantCancel(std::sync::Arc<dyn Fn() -> bool + Send + Sync>);
impl VariantCancel {
    pub(crate) fn is_cancelled(&self) -> bool {
        (self.0)()
    }

    pub(crate) fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(anyhow::Error::new(VariantCancelled))
        } else {
            Ok(())
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(flag: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Self {
        Self(std::sync::Arc::new(move || flag.load(std::sync::atomic::Ordering::Acquire)))
    }
}

struct AfterSubmitJob {
    compiler_pending: std::sync::Arc<(Mutex<Pending>, std::sync::Condvar)>,
    cancel: VariantCancel,
    start: Box<dyn FnOnce(vork_slang::compile_memory::PathWorker) + Send>,
    keep_generic: Box<dyn FnOnce() + Send>,
}

enum AfterSubmitState {
    Pending {
        working_set: u64,
        job: AfterSubmitJob,
    },
    Queued {
        waiter: Option<vork_slang::compile_memory::PathWaiter>,
        deferred_guard: DeferredPathGuard,
        job: AfterSubmitJob,
    },
    Done,
}

fn finish_after_submit(
    pending: &std::sync::Arc<Mutex<AfterSubmitState>>,
    decision: vork_slang::compile_memory::PathDecision,
) {
    let taken = {
        let mut state = pending.lock().unwrap();
        match std::mem::replace(&mut *state, AfterSubmitState::Done) {
            AfterSubmitState::Queued { waiter, deferred_guard, job } => {
                Some((waiter, deferred_guard, job))
            }
            other => {
                *state = other;
                None
            }
        }
    };
    let Some((waiter, deferred_guard, job)) = taken else {
        drop(decision);
        return;
    };
    drop(waiter);
    match decision {
        vork_slang::compile_memory::PathDecision::Start(permit) => {
            if !job.cancel.is_cancelled() {
                (job.start)(permit);
            } else {
                drop(permit);
            }
        }
        vork_slang::compile_memory::PathDecision::KeepGeneric => {
            (job.keep_generic)();
        }
    }
    drop(deferred_guard);
}

fn start_after_submit(pending: &std::sync::Arc<Mutex<AfterSubmitState>>) {
    use vork_slang::compile_memory::{PathDecision, PathSchedule};
    let working_set = {
        let mut state = pending.lock().unwrap();
        match std::mem::replace(&mut *state, AfterSubmitState::Done) {
            AfterSubmitState::Pending { working_set, job } => {
                let deferred_guard = DeferredPathGuard::new(&job.compiler_pending);
                *state = AfterSubmitState::Queued {
                    waiter: None,
                    deferred_guard,
                    job,
                };
                working_set
            }
            other => {
                *state = other;
                return;
            }
        }
    };
    let weak = std::sync::Arc::downgrade(pending);
    let schedule = vork_slang::compile_memory::schedule_path_driver(working_set, move |decision| {
        if let Some(pending) = weak.upgrade() {
            finish_after_submit(&pending, decision);
        }
    });
    match schedule {
        PathSchedule::Start(permit) => finish_after_submit(pending, PathDecision::Start(permit)),
        PathSchedule::KeepGeneric => finish_after_submit(pending, PathDecision::KeepGeneric),
        PathSchedule::Queued(waiter) => {
            let mut state = pending.lock().unwrap();
            if let AfterSubmitState::Queued { waiter: slot, .. } = &mut *state {
                *slot = Some(waiter);
            } else {
                drop(state);
                drop(waiter);
            }
        }
    }
}

/// A retained variant; the caller supplies a pipeline fallback or keeps its existing passes.
#[derive(Clone)]
pub(crate) struct Drawn<P = wgpu::RenderPipeline> {
    variant: std::sync::Arc<OnceLock<P>>,
    fallback: Option<P>,
    deferred: bool,
    provisional: bool,
    outcome: Option<VariantOutcome>,
    after_submit: Option<std::sync::Arc<Mutex<AfterSubmitState>>>,
}
impl<P> Drawn<P> {
    pub(crate) fn inline(pipeline:P)->Self {
        Self {variant:std::sync::Arc::new(OnceLock::from(pipeline)),fallback:None,deferred:false, provisional:false, outcome:None, after_submit:None}
    }
    pub(crate) fn after_first_submit(
        fallback: P,
        compiler: &Compiler,
        mode: u32,
        working_set: u64,
        build: impl FnOnce(&Compiler, vork_slang::compile_memory::PathWorker, VariantCancel) -> Result<P> + Send + 'static,
    ) -> Self
    where P: Clone + Send + Sync + 'static {
        let variant = std::sync::Arc::new(OnceLock::new());
        let outcome = std::sync::Arc::new(OnceLock::new());
        let target = std::sync::Arc::downgrade(&variant);
        let cancel_target = target.clone();
        let cancel = VariantCancel(std::sync::Arc::new(move || cancel_target.strong_count() == 0));
        let generic = fallback.clone();
        let keep_generic_fallback = fallback.clone();
        let compiler_pending = compiler.pending.clone();
        let revision = vork_slang::RevisionFiles::current();
        let compiler_inputs = crate::programs::session_inputs::current();
        let compiler = compiler.clone();
        let job_outcome = outcome.clone();
        let keep_target = target.clone();
        let keep_outcome = outcome.clone();
        let job_cancel = cancel.clone();
        let job = Box::new(move |permit| {
            let worker = compiler.clone();
            compiler.spawn_variant_outcome_with_context(
                VariantCompile::Background,
                Some(job_outcome),
                revision,
                compiler_inputs,
                move || {
                    if job_cancel.is_cancelled() { return Ok(()); }
                    let start = std::time::Instant::now();
                    let result = build(&worker, permit, job_cancel);
                    match result {
                        Ok(pipeline) => {
                            if let Some(target) = target.upgrade() {
                                if std::env::var_os("VORK_TRACE_OPEN").is_some() {
                                    diagnostic!("specialized path stage {mode} ready in {:.3}s", start.elapsed().as_secs_f64());
                                }
                                let _ = target.set(pipeline);
                            }
                            Ok(())
                        }
                        Err(error) if is_variant_cancelled(&error) => {
                            if let Some(target) = target.upgrade() {
                                let _ = target.set(generic);
                            }
                            Ok(())
                        }
                        Err(error) => {
                            diagnostic!("path stage {mode} specialization failed (kept generic pipeline): {error:#}");
                            if let Some(target) = target.upgrade() {
                                let _ = target.set(generic);
                            }
                            Err(error.context(format!("path stage {mode} specialization")))
                        }
                    }
                },
            );
        });
        let keep_generic = Box::new(move || {
            if let Some(target) = keep_target.upgrade() {
                let _ = target.set(keep_generic_fallback);
            }
            let _ = keep_outcome.set(Ok(()));
        });
        Self { variant, fallback: Some(fallback), deferred: true, provisional: false, outcome: Some(outcome),
            after_submit: Some(std::sync::Arc::new(Mutex::new(AfterSubmitState::Pending {
                working_set,
                job: AfterSubmitJob {
                    compiler_pending,
                    cancel,
                    start: job,
                    keep_generic,
                },
            }))) }
    }
    pub(crate) fn submitted(&self) where P: Clone {
        if let Some(pending) = &self.after_submit {
            if self.variant.get().is_some() { return; }
            start_after_submit(pending);
        }
    }
    pub(crate) fn pending_after_submit(&self) -> bool {
        self.after_submit.as_ref().is_some_and(|pending| {
            self.variant.get().is_none()
                && matches!(&*pending.lock().unwrap(), AfterSubmitState::Pending { .. })
        })
    }
    #[cfg(test)]
    fn is_deferred_queued(&self) -> bool {
        self.after_submit.as_ref().is_some_and(|pending| {
            matches!(&*pending.lock().unwrap(), AfterSubmitState::Queued { .. })
        })
    }
    pub(crate) fn current(&self, prefer_variant:bool) -> &P {
        if prefer_variant || self.provisional {self.variant.get().or(self.fallback.as_ref())} else {self.fallback.as_ref().or(self.variant.get())}.expect("installed variant or fallback")
    }
    pub(crate) fn try_current(&self, prefer_variant: bool) -> Option<&P> {
        if prefer_variant || self.provisional { self.variant.get().or(self.fallback.as_ref()) } else { self.fallback.as_ref().or(self.variant.get()) }
    }
    pub(crate) fn deferred(&self)->bool {self.deferred}
    pub(crate) fn pending(&self) -> bool {
        self.deferred
            && self.variant.get().is_none()
            && self.outcome.as_ref().is_none_or(|outcome| outcome.get().is_none())
    }
    pub(crate) fn check(&self) -> Result<()> {
        match self.outcome.as_ref().and_then(|outcome| outcome.get()) {
            Some(Err(failure)) => Err(failure.to_error()),
            _ => Ok(()),
        }
    }
    pub(crate) fn ready(&self) -> bool {
        self.variant.get().is_some()
    }
}

/// Geometry slots publish once. Remember only the keys that had to use
/// stand-ins. All other handles are immutable for the installation's lifetime.
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct GeometrySnapshot {
    fallback: std::collections::HashSet<GeometryKey>,
}

impl GeometrySnapshot {
    pub(crate) fn capture<P>(pipelines: &std::collections::HashMap<GeometryKey, Drawn<P>>) -> Self {
        let fallback = pipelines.iter().filter_map(|(&key, p)| (!p.ready()).then_some(key)).collect();
        Self { fallback }
    }

    pub(crate) fn current<'a, P>(&self, pipelines: &'a std::collections::HashMap<GeometryKey, Drawn<P>>, key: GeometryKey) -> &'a P {
        let pipeline = &pipelines[&key];
        if self.fallback.contains(&key) {
            pipeline.fallback.as_ref().expect("provisional geometry has a stand-in")
        } else {
            pipeline.variant.get().expect("published geometry remains available")
        }
    }

    pub(crate) fn stale<P>(&self, pipelines: &std::collections::HashMap<GeometryKey, Drawn<P>>) -> bool {
        self.fallback.iter().any(|key| pipelines[key].ready())
    }
}

impl crate::InstalledScene {
    /// Whether every drawn pipeline is its final variant (no superset fallback in use).
    pub(crate) fn variants_ready(&self) -> bool {
        self.decoupled.as_ref().is_none_or(|d|d.variants_ready())
            && self.gi.as_ref().is_none_or(Drawn::ready)
            && self.gi_wavefront.as_ref().is_none_or(|wf| wf.trace.ready() && wf.shade.ready())
            && self.reflections.as_ref().is_none_or(Drawn::ready)
            && self.reflections_wavefront.as_ref().is_none_or(|wf| {
                wf.trace.ready() && wf.shade.ready() && wf.continue_trace.as_ref().is_none_or(Drawn::ready)
            })
            && self.hit_eval_units.iter().all(Drawn::ready)
            && self.geometry_pipelines.values().all(Drawn::ready)
            && self.path.as_ref().is_none_or(|path| path.variants_ready())
    }
    /// Drawn pipelines installed behind a superset fallback (cold variants).
    pub(crate) fn deferred_variants(&self) -> usize {
        self.decoupled.as_ref().map_or(0,|d|d.deferred_variants())
            + usize::from(self.gi.as_ref().is_some_and(Drawn::deferred))
            + self.gi_wavefront.as_ref().map_or(0, |wf| usize::from(wf.trace.deferred()) + usize::from(wf.shade.deferred()))
            + usize::from(self.reflections.as_ref().is_some_and(Drawn::deferred))
            + self.reflections_wavefront.as_ref().map_or(0, |wf| {
                usize::from(wf.trace.deferred())
                    + usize::from(wf.shade.deferred())
                    + usize::from(wf.continue_trace.as_ref().is_some_and(Drawn::deferred))
            })
            + self.hit_eval_units.iter().filter(|u| u.deferred()).count()
            + self.geometry_pipelines.values().filter(|p| p.deferred()).count()
            + self.path.as_ref().map_or(0, |path| path.deferred_variants())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GiStage {
    Trace,
    Shade,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ReflectionsStage {
    Trace,
    Shade,
    Continue,
}

/// Compute kernels that evaluate surfaces at ray hits. GI, reflections and path
/// transport specialize over installed capabilities; other kernels compile per
/// scene when programs or attributes require it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ProgramKernel {
    /// Ray-traced diffuse indirect.
    Gi { features: FeatureMask, emitter_profiles: bool },
    /// Ray-traced reflections that shade unseen hits.
    Reflections { features: FeatureMask, emitter_profiles: bool },
    /// Per-material secondary-hit evaluation compute unit shared by GI and reflections wavefronts.
    HitProgramEval { tag: u32 },
    /// Wavefront GI stages (`gi_trace`, `gi_shade`, `gi_resolve`).
    GiWavefront { stage: GiStage, features: FeatureMask, emitter_profiles: bool },
    /// Wavefront reflections stages (`reflections_trace`, `reflections_shade`, `reflections_continue`, `reflections_resolve`).
    ReflectionsWavefront { stage: ReflectionsStage, features: FeatureMask, emitter_profiles: bool },
    /// The irradiance volume update (probes.rs).
    Probes { features:FeatureMask, directional:bool },
    /// Fixed camera stages and the scene's authored-program evaluation.
    Decoupled { stage: ShadeStage, features: FeatureMask, subsurface: bool, emitter_profiles: bool, boundaries: u32 },
}
impl ProgramKernel {
    pub(crate) fn plain_hit(self) -> Option<Self> {
        use crate::forward_variant::*;
        let lighting = FEATURE_LIGHT_TYPES | FEATURE_PUNCTUAL | FEATURE_FINITE
            | FEATURE_RECTANGLE | FEATURE_ELLIPSE | FEATURE_SHADOW_RAYS;
        let allowed = lighting | FEATURE_SPECIALIZED | FEATURE_LIT
            | FeatureMask::from(SHADING_METAL);
        // Source bounds are installed-scene proofs. Setup warms a shared
        // fallback with all source proposals available.
        let plain_compatible = |features: FeatureMask| {
            features & FEATURE_SPECIALIZED != 0
                && features & !(allowed | FEATURE_SECONDARY_SOURCE_BOUNDS) == 0
        };
        match self {
            Self::Gi { features, emitter_profiles } if plain_compatible(features) => {
                Some(Self::Gi { features: allowed, emitter_profiles })
            }
            Self::Reflections { features, emitter_profiles } if plain_compatible(features) => {
                Some(Self::Reflections { features: allowed, emitter_profiles })
            }
            _ => None,
        }
    }
    /// The same kernel over the generic feature key (variant.slang Unspecialized:
    /// layered and metallic shading kept), for kernels that otherwise specialize to
    /// the scene and have no shipped generic: ray GI, reflection and probe hits,
    /// camera indirect work, and transmissive table/occupancy stages with boundaries.
    pub(crate) fn superset(self) -> Option<Self> {
        let all = (crate::forward_variant::SHADING_LAYERS | crate::forward_variant::SHADING_METAL) as FeatureMask;
        match self {
            Self::Gi { emitter_profiles, .. } => Some(Self::Gi { features: all, emitter_profiles }),
            Self::Reflections { emitter_profiles, .. } => Some(Self::Reflections { features: all, emitter_profiles }),
            Self::Probes {directional,..} => Some(Self::Probes { features: all, directional }),
            // Evaluation and composition share the scene's record layout and diffusion storage.
            Self::Decoupled { stage: ShadeStage::Indirect | ShadeStage::Evaluate | ShadeStage::EvaluateOpaque | ShadeStage::EvaluatePrepared | ShadeStage::EvaluatePreparedOpaque | ShadeStage::Compose, .. } => {
                use crate::forward_variant::{FEATURE_EXACT_RECORD, FEATURE_RECEIVER_DIFFUSION, FEATURE_RECORD_WORDS};
                let mut superset = self;
                if let Self::Decoupled { features, .. } = &mut superset { *features = all | FEATURE_EXACT_RECORD | *features & (FEATURE_RECORD_WORDS | FEATURE_RECEIVER_DIFFUSION); }
                Some(superset)
            }
            Self::Decoupled { stage: ShadeStage::Occupancy, .. } => {
                let mut superset = self;
                if let Self::Decoupled { features, .. } = &mut superset { *features = all; }
                Some(superset)
            }
            _ => None,
        }
    }
    pub(crate) fn choices(self) -> KernelChoices {
        KernelChoices { exact: self, plain: self.plain_hit(), superset: self.superset() }
    }

    pub(crate) fn driver_stage(self) -> vork_slang::compile_memory::DriverStage {
        use vork_slang::compile_memory::DriverStage;
        match self {
            Self::Gi { .. }
            | Self::Reflections { .. }
            | Self::GiWavefront { .. }
            | Self::ReflectionsWavefront { .. }
            | Self::Probes { .. } => DriverStage::SecondaryHit,
            Self::Decoupled { .. } | Self::HitProgramEval { .. } => DriverStage::Camera,
        }
    }

    pub(crate) fn slang_stage(self, refractive: bool) -> vork_slang::compile_memory::SlangStage {
        use vork_slang::compile_memory::SlangStage;
        match self {
            Self::Gi { .. }
            | Self::Reflections { .. }
            | Self::GiWavefront { .. }
            | Self::ReflectionsWavefront { .. } => SlangStage::SecondaryHit,
            Self::Decoupled { stage, .. } => SlangStage::Camera {
                refractive: refractive
                    && !matches!(
                        stage,
                        ShadeStage::PrepareProgram(_)
                            | ShadeStage::Index
                            | ShadeStage::Classify
                            | ShadeStage::Prefix
                            | ShadeStage::Scatter
                    ),
            },
            Self::HitProgramEval { .. } | Self::Probes { .. } => SlangStage::Default,
        }
    }

    pub(crate) fn camera_label(self)->Option<String> {
        let Self::Decoupled {stage,..}=self else {return None;};
        Some(match stage {
            ShadeStage::EvaluateOpaque=>"camera material evaluate opaque table".into(),
            ShadeStage::Evaluate=>"camera material evaluate table".into(),
            ShadeStage::EvaluatePreparedOpaque=>"camera material evaluate prepared opaque".into(),
            ShadeStage::EvaluatePrepared=>"camera material evaluate prepared".into(),
            ShadeStage::PrepareProgram(id)=>format!("camera material prepare program {id}"),
            ShadeStage::EvaluateProgram(id)=>format!("camera material evaluate program {id}"),
            ShadeStage::Compose=>"camera result composition".into(),
            ShadeStage::Indirect=>"camera unsupported indirect work".into(),
            ShadeStage::Occupancy=>"camera dielectric occupancy".into(),
            ShadeStage::Index=>"camera occupied slots".into(),
            ShadeStage::Classify=>"camera material classify".into(),
            ShadeStage::Prefix=>"camera material prefix".into(),
            ShadeStage::Scatter=>"camera material scatter".into(),
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ShadeStage {
    Indirect, Occupancy, Index, Classify, Prefix, Scatter, EvaluateOpaque, Evaluate, EvaluatePreparedOpaque, EvaluatePrepared, PrepareProgram(u32), EvaluateProgram(u32), Compose }
impl ShadeStage {
    /// Stages that evaluate the built-in material table (Evaluate, EvaluateOpaque);
    /// each program evaluates its own bin.
    pub(crate) fn table(self)->bool {matches!(self,Self::Evaluate|Self::EvaluateOpaque)}
    /// Stages that shade authored material closures prepared in camera_surface_transfer.
    pub(crate) fn prepared(self)->bool {matches!(self,Self::EvaluatePrepared|Self::EvaluatePreparedOpaque)}
}
/// Kernels with an identical resource interface. Archive state chooses among
/// the declared executables without adding another layout or entry.
pub(crate) struct KernelChoices {
    pub(crate) exact: ProgramKernel,
    plain: Option<ProgramKernel>,
    superset: Option<ProgramKernel>,
}

impl KernelChoices {
    pub(crate) fn kernels(&self) -> impl Iterator<Item = ProgramKernel> {
        let plain = self.plain.filter(|&kernel| kernel != self.exact);
        let superset = self.superset.filter(|&kernel| kernel != self.exact && Some(kernel) != plain);
        std::iter::once(self.exact).chain(plain).chain(superset)
    }

    pub(crate) fn select(
        &self, mode: &VariantCompile,
        known: impl Fn(ProgramKernel) -> bool,
        stored: impl Fn(ProgramKernel) -> bool,
    ) -> ProgramKernel {
        let exact = self.exact;
        match mode {
            VariantCompile::Setup => return self.superset.unwrap_or(exact),
            VariantCompile::SetupPlain => return self.plain.or(self.superset).unwrap_or(exact),
            _ => {}
        }
        if !mode.prefer_remembered_hit() || (self.plain.is_none() && self.superset.is_none()) || known(exact) {
            return exact;
        }
        if let Some(plain) = self.plain.filter(|&plain| known(plain)) { return plain; }
        if mode.use_warm_hit_superset()
            && let Some(superset) = self.superset
            && (known(superset) || !stored(exact) && stored(superset))
        {
            return superset;
        }
        exact
    }
}

#[derive(Clone,Copy,Debug,PartialEq,Eq,Hash)]
pub(crate) enum CoverageStage {Depth,Visibility}
/// One drawn geometry pipeline: its pass role and, for shading roles, the material
/// feature mask it specializes. Install creates exactly the roles its draws record.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Role {
    ProgramCoverage {program:u32, stage:CoverageStage},
    /// Alpha-tested shadow caster.
    Fibre(crate::fibre_transport::Stage),
    /// Double-sided opaque depth, position only.
    OpaqueDepth,
    OpaqueSingleDepth,
    /// Alpha-tested depth; `hashed` for dithered coverage (its entry reads SV_PrimitiveID).
    MaskedDepth {hashed:bool},
    /// Decoupled visibility keys, double- and single-sided and alpha-tested (passes/decoupled.rs).
    Visibility,
    VisibilitySingle,
    VisibilityMasked,
    /// Transparent draws' fragment lists in front of the visibility passes' depth.
    TransparentFragments,
    Controls(FeatureMask),
    ProgramControls { program:u32, features:FeatureMask, transparent:bool },
    TransparentControls(FeatureMask),
}
impl Role {
    pub(crate) fn driver_stage(self) -> vork_slang::compile_memory::DriverStage {
        use vork_slang::compile_memory::DriverStage;
        match self {
            Self::Controls(_) | Self::TransparentControls(_) | Self::ProgramControls { .. } => {
                DriverStage::Control
            }
            Self::OpaqueDepth
            | Self::OpaqueSingleDepth
            | Self::MaskedDepth { .. }
            | Self::Visibility
            | Self::VisibilitySingle
            | Self::VisibilityMasked
            | Self::TransparentFragments
            | Self::ProgramCoverage { .. }
            | Self::Fibre(_) => DriverStage::Standard,
        }
    }

    /// Install and bundle recording share this fetch descriptor. A table
    /// control only needs the named slots that its material can read.
    pub(crate) fn geometry_key(
        kind: crate::bundles::Kind,
        flags: &crate::plan::DrawFlags,
        material: &crate::materials::Material,
        mut layout: crate::geometry::VertexLayout,
        pulled_surface: bool,
    ) -> GeometryKey {
        let role = Self::of(kind, flags, material);
        if !pulled_surface && matches!(role, Self::Controls(_) | Self::TransparentControls(_)) {
            let slots = material.table_attribute_slots;
            if usize::from(slots) <= crate::constants::PRECOMPILED_ATTRIBUTE_SLOTS {
                // Keep the stride of the original packed vertex buffer.
                layout.custom = layout.custom.min(slots);
            }
        }
        (layout, role)
    }

    pub(crate) fn remap_control_program(
        mut self,
        control_groups: &std::collections::HashMap<(bool, FeatureMask, u32), u32>,
    ) -> Self {
        if let Self::ProgramControls { program, features, transparent } = &mut self {
            if let Some(&group) = control_groups.get(&(*transparent, *features, *program)) {
                *program = group;
            }
        }
        self
    }

    pub(crate) fn of(
        kind: crate::bundles::Kind,
        flags: &crate::plan::DrawFlags,
        material: &crate::materials::Material,
    ) -> Self {
        // Program entries always read the primitive (ctx.primitive_id).
        let hashed=material.dithered && material.program==0;
        let role=Self::of_capabilities(kind, flags, material.double_sided, hashed, material.features);
        if material.program!=0 {
            match role {
                Self::MaskedDepth {..}=>return Self::ProgramCoverage {program:material.program,stage:CoverageStage::Depth},
                Self::VisibilityMasked=>return Self::ProgramCoverage {program:material.program,stage:CoverageStage::Visibility},
                Self::Controls(features)=>return Self::ProgramControls {program:material.program,features,transparent:false},
                Self::TransparentControls(features)=>return Self::ProgramControls {program:material.program,features,transparent:true},
                _=>{}
            }
        }
        role
    }
    /// `hashed` selects the masked depth entry that reads SV_PrimitiveID.
    fn of_capabilities(kind: crate::bundles::Kind, flags: &crate::plan::DrawFlags,
        double_sided: bool, hashed: bool, features: FeatureMask) -> Self {
        use crate::bundles::Kind;
        match kind {
            Kind::Fibre(stage,_) => Self::Fibre(stage),
            Kind::Depth if flags.alpha_mask => Self::MaskedDepth {hashed},
            Kind::Depth if double_sided => Self::OpaqueDepth,
            Kind::Depth => Self::OpaqueSingleDepth,
            Kind::Visibility(_) if flags.alpha_mask => Self::VisibilityMasked,
            Kind::Visibility(_) if double_sided => Self::Visibility,
            Kind::Visibility(_) => Self::VisibilitySingle,
            Kind::TransparentFragments(_) => Self::TransparentFragments,
            // Controls evaluate the surface/environment response, never finite lights,
            // shadow rays, or decoupled/secondary stage layout flags.
            Kind::Controls | Kind::TransparentControls => {
                use crate::forward_variant::*;
                let masked = features
                    & !(FEATURE_LIGHT_TYPES
                        | FEATURE_PUNCTUAL
                        | FEATURE_FINITE
                        | FEATURE_RECTANGLE
                        | FEATURE_ELLIPSE
                        | FEATURE_SHADOW_RAYS
                        | FEATURE_CAMERA_RECEIVERS
                        | FEATURE_REFLECTIONS
                        | FEATURE_INDIRECT_CONTROLS
                        | FEATURE_RECEIVER_DIFFUSION
                        | FEATURE_EXACT_RECORD
                        | FEATURE_NULL_CONNECTION
                        | FEATURE_SCATTERING
                        | FEATURE_SURFACE_COVERAGE
                        | FEATURE_SECONDARY_SOURCE_BOUNDS);
                if kind == Kind::Controls {
                    Self::Controls(masked)
                } else {
                    Self::TransparentControls(masked)
                }
            }
        }
    }
    /// The material feature mask this role specializes (0 for depth and shadow roles).
    pub(crate) fn shading(self) -> FeatureMask {
        match self {
            Self::Controls(m) | Self::TransparentControls(m) | Self::ProgramControls {features:m,..} => m,
            _ => 0,
        }
    }
    /// Bundle kinds a draw is recorded in; mirrors the recorder's draw filters.
    /// Raster colour is decoupled: opaque draws record visibility keys and
    /// controls, transparent ones fragment lists and controls, and the shade
    /// pass produces colour. Path frames record controls.
    pub(crate) fn kinds(
        flags: &crate::plan::DrawFlags,
        decoupled: bool,
    ) -> &'static [crate::bundles::Kind] {
        use crate::bundles::Kind;
        match (flags.transparent, decoupled) {
            (false, true) => &[Kind::Depth, Kind::Visibility(0), Kind::Controls],
            (false, false) => &[Kind::Depth, Kind::Controls],
            (true, true) => &[Kind::TransparentFragments(0), Kind::TransparentControls],
            (true, false) => &[Kind::TransparentControls],
        }
    }
}
const COMPUTE_IMMEDIATE_SIZE: u32 = 0;

fn compute_options() -> wgpu::PipelineCompilationOptions<'static> { Default::default() }

/// A compute pipeline's identity: its shader inputs and the entries of its bind
/// groups. Compute pipeline state is fixed: no overrides or immediate data.
pub(crate) fn compute_pipeline_key(input: blake3::Hash, groups: &[Option<Vec<wgpu::BindGroupLayoutEntry>>]) -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    let mut enc = crate::disk_cache::setup_recipes::DescriptorEncoder::new(&mut hash);
    enc.tag(b"compute-state-v2\0");
    enc.u32(COMPUTE_IMMEDIATE_SIZE);
    enc.compilation_options(&compute_options());
    enc.hash(&input);
    enc.slice(groups, |enc, group| {
        enc.option(group.as_deref(), |enc, entries| {
            enc.slice(entries, crate::disk_cache::setup_recipes::DescriptorEncoder::bind_group_layout_entry);
        });
    });
    hash.finalize()
}
pub(crate) type ComputeGroups = Vec<Option<Vec<wgpu::BindGroupLayoutEntry>>>;

pub(crate) fn camera_groups(material: Vec<wgpu::BindGroupLayoutEntry>, rays: bool, program_trace: bool, composition: bool) -> ComputeGroups {
    vec![Some(raster_global_entries()), Some(material), Some(camera_shadow_entries_for(rays, program_trace)),
        Some(passes::decoupled::camera_geometry_entries()), Some(passes::decoupled::camera_entries(composition))]
}

/// The chosen executable and the resource interface of one driver pipeline.
/// Setup has a shipped module; a scene can also select a generated module.
pub(crate) struct ComputePipeline<'a> {
    module: crate::slang_forward::ComputeProgram<'a>,
    groups: ComputeGroups,
}

impl<'a> ComputePipeline<'a> {
    pub(crate) fn shipped(r: &'a Renderer, shader: &'static crate::native::Compiled,
        groups: ComputeGroups) -> Self {
        Self::shipped_for_stage(r, shader, groups, vork_slang::compile_memory::DriverStage::Standard)
    }

    pub(crate) fn shipped_for_stage(
        r: &'a Renderer,
        shader: &'static crate::native::Compiled,
        groups: ComputeGroups,
        stage: vork_slang::compile_memory::DriverStage,
    ) -> Self {
        Self { module: crate::slang_forward::ComputeProgram::shipped_for_stage(r, shader, stage), groups }
    }

    pub(crate) fn key(&self, lookup_only: bool) -> Result<blake3::Hash> {
        Ok(self.key_for_input(self.input_key(lookup_only)?))
    }

    pub(crate) fn input_key(&self, lookup_only: bool) -> Result<blake3::Hash> {
        self.module.input_key(lookup_only)
    }

    pub(crate) fn provisional_key(&self) -> Result<blake3::Hash> {
        Ok(self.key_for_input(self.module.provisional_key()?))
    }

    pub(crate) fn key_for_input(&self, input: blake3::Hash) -> blake3::Hash {
        compute_pipeline_key(input, &self.groups)
    }

    pub(crate) fn stored(&self, input: blake3::Hash) -> bool {
        self.module.stored_input(input)
    }

    pub(crate) fn layout(&self, device: &wgpu::Device, label: &str,
        shared: &[(usize, &wgpu::BindGroupLayout)]) -> wgpu::PipelineLayout {
        build_compute_layout(device, label, &self.groups, shared)
    }

    pub(crate) fn build(&self, compiler: &Compiler, layout: &wgpu::PipelineLayout,
        label: &str, private_cache: Option<&wgpu::PipelineCache>) -> Result<wgpu::ComputePipeline> {
        let (module, entry, input) = self.module.build()?;
        let recipe = input.filter(|_| private_cache.is_none()).map(|input| self.key_for_input(input));
        if std::env::var_os("VORK_TRACE_OPEN").is_some() && let Some(key) = recipe {
            let _ = writeln!(std::io::stderr(), "compute pipeline {label}: key={key} remembered={}", compiler.is_known(&key));
        }
        let pipeline = compiler.compute_with_recipe_for_stage(&wgpu::ComputePipelineDescriptor {
            label: Some(label), layout: Some(layout), module: &module, entry_point: Some(entry),
            compilation_options: compute_options(), cache: private_cache.or_else(|| compiler.cache()),
        }, false, recipe, self.module.driver_target(), self.module.driver_stage());
        Ok(pipeline)
    }
}

/// Build exactly the ordered group descriptors consumed by compute_pipeline_key.
fn build_compute_layout(
    device: &wgpu::Device, label: &str, groups: &[Option<Vec<wgpu::BindGroupLayoutEntry>>],
    shared: &[(usize, &wgpu::BindGroupLayout)],
) -> wgpu::PipelineLayout {
    let layouts: Vec<_> = groups.iter().enumerate().map(|(index, entries)| {
        entries.as_ref().map(|entries| {
            if let Some((_, layout)) = shared.iter().find(|(slot, _)| *slot == index) { return (*layout).clone(); }
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        })
    }).collect();
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label), bind_group_layouts: &layouts.iter().map(Option::as_ref).collect::<Vec<_>>(),
        immediate_size: COMPUTE_IMMEDIATE_SIZE,
    })
}

fn layout_identity(groups: &[Option<&[wgpu::BindGroupLayoutEntry]>]) -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    let mut enc = crate::disk_cache::setup_recipes::DescriptorEncoder::new(&mut hash);
    enc.tag(b"vork-pipeline-layout-v1\0");
    enc.u32(0);
    enc.slice(groups, |enc, group| {
        enc.option(*group, |enc, entries| {
            enc.slice(entries, crate::disk_cache::setup_recipes::DescriptorEncoder::bind_group_layout_entry);
        });
    });
    hash.finalize()
}

/// Installed pipelines per (vertex layout, role), shared by every scene on this registry.
pub(crate) type GeometryKey = (crate::geometry::VertexLayout, Role);
pub(crate) type KernelInputs = std::collections::HashMap<ProgramKernel, blake3::Hash>;

/// The requested kernel, its selected executable and the layout they share.
#[derive(Clone)]
pub(crate) struct KernelRecipe {
    requested: ProgramKernel,
    selected: ProgramKernel,
    groups: ComputeGroups,
    label: &'static str,
    cold: bool,
}

impl KernelRecipe {
    pub(crate) fn declare(r: &Renderer, p: &CachedPipelines, requested: ProgramKernel,
        captured: &KernelInputs, mode: &VariantCompile, label: &'static str) -> Self {
        let groups = p.compute_groups(requested);
        let (selected, cold) = p.select_kernel(r, requested.choices(), &groups, captured, mode, |kernel, known| {
            let cold = p.camera_slot(requested).get().is_none() && !known(requested);
            (kernel, cold)
        });
        Self { requested, selected, groups, label, cold }
    }

    pub(crate) fn layout(&self, device: &wgpu::Device, p: &CachedPipelines) -> wgpu::PipelineLayout {
        p.compute_layout_for(device, self.requested, &self.groups, self.label)
    }

    pub(crate) fn build_selected(&self, compiler: &Compiler, p: &CachedPipelines,
        layout: &wgpu::PipelineLayout) -> Result<wgpu::ComputePipeline> {
        try_init(&p.camera_slot(self.selected), || {
            p.compute_pipeline_for(self.selected, self.groups.clone()).build(compiler, layout, self.label, None)
        }).cloned()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum OutputResolve {
    Color,
    Fused,
}

impl OutputResolve {
    pub(crate) fn for_effects(effects: EffectPlan) -> Self {
        if effects.fuse_controls() { Self::Fused } else { Self::Color }
    }
}


/// Packed geometry state declared before a renderer or setup worker builds it.
pub(crate) struct GeometryRecipe<'a> {
    key: GeometryKey,
    layout: &'a wgpu::PipelineLayout,
    layout_identity: blake3::Hash,
    label: &'static str,
    stages: crate::slang_forward::GeometryStages<'a>,
    samples: u32,
    depth: wgpu::DepthStencilState,
    targets: &'a [Option<wgpu::ColorTargetState>],
}

pub(crate) struct CachedPipelines {
    pub(crate) raster_samples: u32,
    pub(crate) denoise: bool,
    /// Fingerprints of the descriptor entries used to construct these layouts.
    depth_identity: blake3::Hash,
    fragments_identity: blake3::Hash,
    fibre_identity: blake3::Hash,
    shadow_identity: blake3::Hash,
    resolve_identity: blake3::Hash,
    material_entries: Vec<wgpu::BindGroupLayoutEntry>,
    probes: bool,
    /// Camera ray transport: shadows, refraction/thickness, or probes.
    pub(crate) ray_shadows: bool,
    /// Material programs provide procedural coverage to ray transport.
    geometry: Mutex<std::collections::HashMap<GeometryKey, GeometrySlot>>,
    pub(crate) camera_evaluations: Mutex<std::collections::HashMap<ProgramKernel, ComputeSlot>>,
    provisional_cameras: Mutex<std::collections::HashMap<&'static str, ComputeSlot>>,
    /// Module and override constants per drawn key (the variant backend seam).
    pub(crate) shader: Box<crate::slang_forward::SlangForward>,
    deform_module: OnceLock<wgpu::ShaderModule>,
    depth_layout: wgpu::PipelineLayout,
    /// Decoupled transparent fragments' group 2 (passes/decoupled.rs Fragments) and layout.
    pub(crate) fragments_layout: wgpu::BindGroupLayout,
    pub(crate) fragments_geometry_layout: wgpu::BindGroupLayout,
    pub(crate) field_controls: bool,
    pub(crate) software_raster: bool,
    pub(crate) program_trace: bool,
    fragments_pipeline_layout: wgpu::PipelineLayout,
    fibre_layout: wgpu::PipelineLayout,
    pub(crate) fibre_capture_layout: wgpu::BindGroupLayout,
    control_targets: Vec<Option<wgpu::ColorTargetState>>,

    control_module: OnceLock<wgpu::ShaderModule>,
    resolve_layout: wgpu::PipelineLayout,
    pub(crate) deform_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) camera_cull_pipeline: OnceLock<[wgpu::ComputePipeline; 3]>,
    pub(crate) global_layout: wgpu::BindGroupLayout,
    pub(crate) mat_layout: wgpu::BindGroupLayout,
    pub(crate) shadow_layout: wgpu::BindGroupLayout,
    pub(crate) resolve_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) fused_resolve_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) studio_trace_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) studio_bounds_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) post_source_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) control_resolve_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) gi_demand_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) hit_eval_reset_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) hit_eval_prefix_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) hit_eval_prepare_continue_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) hit_eval_scatter_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) hit_eval_gi_resolve_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) hit_eval_refl_resolve_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) ao_blur_horizontal_pipeline: OnceLock<wgpu::ComputePipeline>,
    pub(crate) ao_blur_vertical_pipeline: OnceLock<wgpu::ComputePipeline>,
}
impl CachedPipelines {
    /// Identity of the compilation requests, layouts and state this install builds.
    /// Source planning happens before registry lookup so lazy kernels cannot inherit
    /// a previous scene's unconsumed policy or omit a newly consumed policy.
    pub(crate) fn prepare_identity(&self, registry: &Registry, geometry: &std::collections::HashSet<GeometryKey>,
        kernels: &[ProgramKernel], defer_cold_lookups: bool) -> Result<(blake3::Hash, KernelInputs)> {
        #[derive(Clone, Copy)]
        enum Input { Geometry(GeometryKey), Compute(ProgramKernel) }
        let inputs: Vec<_> = geometry.iter().copied().map(Input::Geometry)
            .chain(kernels.iter().copied().map(Input::Compute)).collect();
        // Capture independent inputs before taking registry locks.
        let entries = crate::programs::parallel_map(&inputs, |input| {
            let (program, key, native_input) = match *input {
                Input::Geometry(key) => {
                    let program = match key.1 {
                        Role::ProgramControls { program, .. } | Role::ProgramCoverage { program, .. } => program,
                        _ => 0,
                    };
                    let content_key = if defer_cold_lookups && self.geometry_provisional_fallback(key).is_some() {
                        match self.geometry_content_key(key, true) {
                            Ok(k) => k,
                            Err(_) => self.geometry_provisional_key(key)?,
                        }
                    } else {
                        self.geometry_content_key(key, false)?
                    };
                    (program, content_key, None)
                }
                Input::Compute(kernel) => {
                    let program = match kernel {
                        ProgramKernel::Decoupled { stage: ShadeStage::EvaluateProgram(id) | ShadeStage::PrepareProgram(id), .. } => id,
                        ProgramKernel::HitProgramEval { tag } => tag,
                        _ => 0,
                    };
                    let recipe = self.compute_pipeline(kernel);
                    let deferrable = defer_cold_lookups && matches!(
                        kernel,
                        ProgramKernel::Gi { .. }
                            | ProgramKernel::Reflections { .. }
                            | ProgramKernel::GiWavefront { .. }
                            | ProgramKernel::ReflectionsWavefront { .. }
                            | ProgramKernel::Decoupled { stage: ShadeStage::Occupancy | ShadeStage::PrepareProgram(_), .. }
                    ) || (defer_cold_lookups && self.shader.camera_provisional_fallback(kernel).is_some());
                    if deferrable {
                        match recipe.input_key(true) {
                            Ok(input) => (program, recipe.key_for_input(input), Some((kernel, input))),
                            Err(_) => (program, recipe.provisional_key()?, None),
                        }
                    } else {
                        let input = recipe.input_key(false)?;
                        (program, recipe.key_for_input(input), Some((kernel, input)))
                    }
                }
            };
            Ok((*input, program, key, native_input))
        })?;

        // Reuse device pipelines across scene registries when layouts and inputs match.
        {
            let mut geometry = registry.geometry_by_content.lock().unwrap();
            let mut compute = registry.compute_by_content.lock().unwrap();
            let mut geometry_slots = self.geometry.lock().unwrap();
            let mut compute_slots = self.camera_evaluations.lock().unwrap();
            for &(input, _, content, _) in &entries {
                match input {
                    Input::Geometry(role) => {
                        geometry_slots.insert(role, geometry.entry(content).or_default().clone());
                    }
                    Input::Compute(kernel) => {
                        compute_slots.insert(kernel, compute.entry(content).or_default().clone());
                    }
                }
            }
        }

        let kernel_inputs = entries.iter().filter_map(|&(_, _, _, native_input)| native_input).collect();
        let mut entries: Vec<_> = entries.into_iter().map(|(_, program, key, _)| (program, key)).collect();
        entries.sort_by_key(|(program, key)| (*program, *key.as_bytes()));
        entries.dedup();
        let mut hash=blake3::Hasher::new();
        for (program,entry) in entries {hash.update(&program.to_le_bytes());hash.update(entry.as_bytes());}
        // These layouts/state are constructed for the registry and consumed by
        // fixed passes and host bindings independently of material entries.
        for layout in [self.depth_identity,self.fragments_identity,self.fibre_identity,self.shadow_identity,self.resolve_identity] {hash.update(layout.as_bytes());}
        {
            let mut enc = crate::disk_cache::setup_recipes::DescriptorEncoder::new(&mut hash);
            enc.tag(b"vork-control-targets-v1\0");
            enc.slice(&self.control_targets, |enc, target| {
                enc.option(target.as_ref(), crate::disk_cache::setup_recipes::DescriptorEncoder::color_target_state);
            });
        }
        Ok((hash.finalize(), kernel_inputs))
    }

    /// The pipeline for one drawn role, compiled once per registry. Different keys
    /// compile concurrently; the registry lock is held only to find the slot.
    #[cfg(test)]
    pub(crate) fn geometry(&self, c: &Compiler, key: GeometryKey) -> Result<wgpu::RenderPipeline> {
        self.compile_geometry(c, &self.geometry_recipe(key))
    }

    fn build_geometry(&self, c: &Compiler, recipe: &GeometryRecipe<'_>) -> Result<wgpu::RenderPipeline> {
        let shading = recipe.key.1.shading();
        let label = if shading & crate::materials::FEATURE_SPECIALIZED != 0 {
            format!("{} key={shading:016x}", recipe.label)
        } else {
            recipe.label.to_owned()
        };
        let modules = self.shader.geometry_modules(recipe.stages)?;
        let constants = self.shader.constants(recipe.key);
        let content_key = self.geometry_recipe_key(recipe, &constants, true).ok();
        Ok(with_packed_geometry_state(recipe, &constants, |state| {
            state.build(c, &modules, recipe.layout, &label, content_key, recipe.key.1.driver_stage())
        }))
    }

    fn compile_geometry(&self, c: &Compiler, recipe: &GeometryRecipe<'_>) -> Result<wgpu::RenderPipeline> {
        try_init(&self.slot(recipe.key), || self.build_geometry(c, recipe)).cloned()
    }
    fn slot(&self, key: GeometryKey) -> GeometrySlot {
        std::sync::Arc::clone(self.geometry.lock().unwrap().entry(key).or_default())
    }
    pub(crate) fn camera_slot(&self,key:ProgramKernel)->std::sync::Arc<OnceLock<wgpu::ComputePipeline>> {
        self.camera_evaluations.lock().unwrap().entry(key).or_default().clone()
    }
    #[cfg(test)]
    pub(crate) fn built_kernels(&self) -> Vec<ProgramKernel> {
        self.camera_evaluations.lock().unwrap().iter()
            .filter_map(|(&kernel, slot)| slot.get().map(|_| kernel))
            .collect()
    }
    fn geometry_provisional_fallback(&self, key: GeometryKey) -> Option<GeometryKey> {
        let (layout, role) = key;
        match role {
            Role::ProgramControls { features, transparent, .. }
                if self.shader.has_shipped_controls(transparent, u32::from(layout.custom)) =>
            {
                Some((layout, if transparent { Role::TransparentControls(features) } else { Role::Controls(features) }))
            }
            Role::ProgramCoverage { stage, .. } if !self.software_raster => {
                let fallback = match stage {
                    CoverageStage::Depth => Role::OpaqueDepth,
                    CoverageStage::Visibility => Role::Visibility,
                };
                Some((layout, fallback))
            }
            _ => None,
        }
    }

    fn geometry_provisional_key(&self, key: GeometryKey) -> Result<blake3::Hash> {
        let recipe = self.geometry_recipe(key);
        let constants = self.shader.constants(key);
        let mut hash = blake3::Hasher::new();
        hash.update(b"geometry-state-provisional-v2\0");
        hash.update(self.shader.geometry_provisional_input_key(recipe.stages)?.as_bytes());
        hash.update(recipe.layout_identity.as_bytes());
        Ok(with_packed_geometry_state(&recipe, &constants, |state| {
            state.encode(&mut hash);
            hash.finalize()
        }))
    }

    fn geometry_content_key(&self,key:GeometryKey,lookup_only:bool)->Result<blake3::Hash> {
        let recipe = self.geometry_recipe(key);
        let constants = self.shader.constants(key);
        self.geometry_recipe_key(&recipe, &constants, lookup_only)
    }
    fn geometry_recipe_key(
        &self,
        recipe: &GeometryRecipe<'_>,
        constants: &[(&str, f64)],
        lookup_only: bool,
    ) -> Result<blake3::Hash> {
        let mut hash = blake3::Hasher::new();
        hash.update(b"geometry-state-v2\0");
        hash.update(self.shader.geometry_input_key(recipe.stages, lookup_only)?.as_bytes());
        hash.update(recipe.layout_identity.as_bytes());
        Ok(with_packed_geometry_state(recipe, constants, |state| {
            state.encode(&mut hash);
            hash.finalize()
        }))
    }

    #[cfg(test)]
    pub(crate) fn kernel_content_key(&self,kernel:ProgramKernel)->Option<blake3::Hash> {self.compute_content_key(kernel,true).ok()}
    #[cfg(test)]
    fn compute_content_key(&self,kernel:ProgramKernel,lookup_only:bool)->Result<blake3::Hash> {
        self.compute_pipeline(kernel).key(lookup_only)
    }

    pub(crate) fn compute_pipeline(&self, kernel: ProgramKernel) -> ComputePipeline<'_> {
        self.compute_pipeline_for(kernel, self.compute_groups(kernel))
    }

    pub(crate) fn compute_pipeline_for(&self, kernel: ProgramKernel,
        groups: ComputeGroups) -> ComputePipeline<'_> {
        ComputePipeline { module: self.shader.compute_program(kernel), groups }
    }

    pub(crate) fn compute_groups(&self, kernel: ProgramKernel) -> ComputeGroups {
        let hits=||vec![crate::rt::hit_buffers_entry(0,wgpu::ShaderStages::COMPUTE)];
        let probes=||crate::probes::read_entries(0,wgpu::ShaderStages::COMPUTE).to_vec();
        match kernel {
            ProgramKernel::Gi {..}=>vec![Some(crate::rt::gi_entries()),Some(self.material_entries.clone()),self.probes.then(probes),Some(crate::rt::gi_read_entries())],
            ProgramKernel::Reflections {..}=>vec![Some(crate::rt::reflections_hits_entries()),Some(self.material_entries.clone()),self.probes.then(probes),Some(crate::rt::reflection_read_entries())],
            ProgramKernel::HitProgramEval {..}=>vec![Some(crate::rt::hit_eval_global_entries()),Some(self.material_entries.clone()),None,Some(hits()),Some(crate::rt::hit_eval_wavefront_entries())],
            ProgramKernel::GiWavefront {..}=>vec![Some(crate::rt::gi_entries()),Some(self.material_entries.clone()),self.probes.then(probes),Some(crate::rt::gi_read_entries()),Some(crate::rt::hit_eval_wavefront_entries())],
            ProgramKernel::ReflectionsWavefront {..}=>vec![Some(crate::rt::reflections_hits_entries()),Some(self.material_entries.clone()),self.probes.then(probes),Some(crate::rt::reflection_read_entries()),Some(crate::rt::hit_eval_wavefront_entries())],
            ProgramKernel::Probes {..}=>vec![Some(crate::probes::update_entries()),Some(self.material_entries.clone()),Some(probes()),Some(hits())],
            ProgramKernel::Decoupled {stage,..}=>camera_groups(
                self.material_entries.clone(), self.ray_shadows, self.program_trace,
                stage == ShadeStage::Compose,
            ),
        }
    }

    #[cfg(test)]
    pub(crate) fn compute_layout(&self, device: &wgpu::Device, kernel: ProgramKernel, label: &str) -> wgpu::PipelineLayout {
        self.compute_layout_for(device, kernel, &self.compute_groups(kernel), label)
    }

    pub(crate) fn compute_layout_for(&self, device: &wgpu::Device, kernel: ProgramKernel,
        groups: &[Option<Vec<wgpu::BindGroupLayoutEntry>>], label: &str) -> wgpu::PipelineLayout {
        if matches!(kernel, ProgramKernel::Decoupled { .. }) {
            build_compute_layout(device, label, groups, &[(0, &self.global_layout), (1, &self.mat_layout), (2, &self.shadow_layout)])
        } else {
            build_compute_layout(device, label, groups, &[(1, &self.mat_layout)])
        }
    }

    pub(crate) fn declare_geometry(&self, keys: impl IntoIterator<Item = GeometryKey>) -> Vec<GeometryRecipe<'_>> {
        keys.into_iter().map(|key| self.geometry_recipe(key)).collect()
    }

    /// Compile the declared geometry pipelines in parallel before install returns.
    /// When `provisional_shaders` is enabled, cold authored control/coverage
    /// pipelines render immediately with their shipped generic stand-in and
    /// compile asynchronously on background threads.
    pub(crate) fn install_geometry_with(
        self: &std::sync::Arc<Self>,
        r: &Renderer,
        recipes: &[GeometryRecipe<'_>],
        mode: &VariantCompile,
        provisional_shaders: bool,
    ) -> Result<std::collections::HashMap<GeometryKey, Drawn<wgpu::RenderPipeline>>> {
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        Ok(std::thread::scope(|scope| {
            (0..recipes.len().min(std::thread::available_parallelism().map_or(1, usize::from)))
                .map(|_| scope.spawn(|| {
                    let mut pipelines = Vec::new();
                    loop {
                        let index = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(recipe) = recipes.get(index) else { break };
                        let drawn = if provisional_shaders
                            && !r.check_only()
                            && let Some(fallback_key) = self.geometry_provisional_fallback(recipe.key)
                        {
                            let slot = self.slot(recipe.key);
                            let constants = self.shader.constants(recipe.key);
                            let exact_ready = slot.get().is_some()
                                || self.geometry_recipe_key(recipe, &constants, true)
                                    .ok()
                                    .is_some_and(|key| r.compiler.is_known(&key));
                            if exact_ready {
                                Drawn::inline(self.compile_geometry(&r.compiler, recipe)?)
                            } else {
                                let fallback_recipe = self.geometry_recipe(fallback_key);
                                let fallback = self.compile_geometry(&r.compiler, &fallback_recipe)?;
                                let cached = self.clone();
                                let key = recipe.key;
                                r.compiler.install_provisional(mode, slot, Some(fallback), move |compiler| {
                                    let recipe = cached.geometry_recipe(key);
                                    cached.build_geometry(compiler, &recipe)
                                })?
                            }
                        } else {
                            Drawn::inline(self.compile_geometry(&r.compiler, recipe)?)
                        };
                        pipelines.push((recipe.key, drawn));
                    }
                    Ok(pipelines)
                })).collect::<Vec<_>>().into_iter()
                .map(join).collect::<Result<Vec<_>>>()
        })?.into_iter().flatten().collect())
    }

    fn geometry_recipe(&self, key: GeometryKey) -> GeometryRecipe<'_> {
        const NO_COLOR_TARGETS: &[Option<wgpu::ColorTargetState>] = &[];
        const FIBRE_NEAR: &[Option<wgpu::ColorTargetState>] = &[Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rg32Uint, blend: None, write_mask: wgpu::ColorWrites::ALL,
        })];
        const ADDITIVE: wgpu::BlendComponent = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add,
        };
        const FIBRE_ADDITIVE: &[Option<wgpu::ColorTargetState>] = &[Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba16Float,
            blend: Some(wgpu::BlendState { color: ADDITIVE, alpha: ADDITIVE }),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        const TRANSPARENT_FRAGMENTS: &[Option<wgpu::ColorTargetState>] = &[Some(wgpu::ColorTargetState {
            format: passes::decoupled::KEY_FORMAT, blend: None, write_mask: wgpu::ColorWrites::empty(),
        })];
        const VISIBILITY: &[Option<wgpu::ColorTargetState>] = &[Some(wgpu::ColorTargetState {
            format: passes::decoupled::KEY_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL,
        })];
        let (_, role) = key;
        let depth = if self.software_raster {(&self.fragments_pipeline_layout,self.fragments_identity)} else {(&self.depth_layout,self.depth_identity)};
        let samples = self.raster_samples;
        let (layout, label, samples, write, targets) = match role {
            Role::Fibre(stage) => (
                if stage.additive() { (&self.fibre_layout, self.fibre_identity) } else { (&self.depth_layout, self.depth_identity) },
                "fibre transport capture", 1, !stage.additive(),
                if stage.additive() { FIBRE_ADDITIVE } else if stage == crate::fibre_transport::Stage::Near { FIBRE_NEAR } else { NO_COLOR_TARGETS },
            ),
            Role::OpaqueDepth => (depth, "packed opaque depth", samples, true, NO_COLOR_TARGETS),
            Role::OpaqueSingleDepth => (depth, "packed single-sided opaque depth", samples, true, NO_COLOR_TARGETS),
            Role::MaskedDepth { .. } | Role::ProgramCoverage { stage: CoverageStage::Depth, .. } => (
                depth, "packed depth", samples, true, NO_COLOR_TARGETS,
            ),
            Role::Visibility | Role::VisibilitySingle | Role::VisibilityMasked | Role::ProgramCoverage { stage: CoverageStage::Visibility, .. } => (
                (&self.fragments_pipeline_layout, self.fragments_identity), "decoupled visibility", 1, true, VISIBILITY,
            ),
            Role::TransparentFragments => (
                (&self.fragments_pipeline_layout, self.fragments_identity), "decoupled transparent fragments", 1, false, TRANSPARENT_FRAGMENTS,
            ),
            Role::Controls(_) | Role::ProgramControls { transparent: false, .. } => (
                if self.field_controls || self.software_raster { (&self.fragments_pipeline_layout, self.fragments_identity) } else { depth },
                "packed opaque controls", samples, self.field_controls, self.control_targets.as_slice(),
            ),
            Role::TransparentControls(_) | Role::ProgramControls { transparent: true, .. } => (
                if self.field_controls || self.software_raster { (&self.fragments_pipeline_layout, self.fragments_identity) } else { depth },
                "packed controls", samples, true, self.control_targets.as_slice(),
            ),
        };
        let stages = self.shader.geometry_stages(key);
        let (_, fragment) = stages.entries();
        let depth_compare = match fragment {
            Some("fibre_far_fs") => wgpu::CompareFunction::Greater,
            Some("fibre_accumulate_fs") => wgpu::CompareFunction::Always,
            Some("controls_fs") if write => wgpu::CompareFunction::LessEqual,
            _ if write => wgpu::CompareFunction::Less,
            Some("transparent_fs" | "transparent_receiver_fs" | "transparent_fragments_fs" | "transparent_triangles_fs") => {
                wgpu::CompareFunction::LessEqual
            }
            _ => wgpu::CompareFunction::Equal,
        };
        GeometryRecipe {
            key, layout: layout.0, layout_identity: layout.1, label,
            stages, samples, targets,
            depth: wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(write),
                depth_compare: Some(depth_compare),
                stencil: Default::default(),
                bias: Default::default(),
            },
        }
    }

    pub(crate) fn ensure_assets(&self, r: &Renderer, plan: &crate::plan::ScenePlan) -> Result<()> {
        std::thread::scope(|scope| {
            joined([
                compile(scope, &r.pipelines.cluster_pipeline, plan.cluster, || build_cluster_pipeline(r)),
                compile(scope, &self.deform_pipeline, plan.deform, ||
                    Ok(passes::deform::pipeline(r, &self.deform_module))),
            ])
        })
    }

    #[cfg(test)]
    pub(crate) fn build_kernel(&self, compiler: &Compiler, kernel: ProgramKernel, layout: &wgpu::PipelineLayout,
        label: &str, private_cache: Option<&wgpu::PipelineCache>) -> Result<wgpu::ComputePipeline> {
        self.compute_pipeline(kernel).build(compiler, layout, label, private_cache)
    }

    /// Resolve only the alternatives in the declaration. Exact inputs captured by
    /// registry planning stay usable even when the native-input receipt cannot be written.
    pub(crate) fn select_kernel<T>(&self, r: &Renderer, choices: KernelChoices, groups: &ComputeGroups,
        captured: &KernelInputs, mode: &VariantCompile,
        select: impl FnOnce(ProgramKernel, &dyn Fn(ProgramKernel) -> bool) -> T,
    ) -> T {
        let inputs: Vec<_> = choices.kernels().map(|kernel| (kernel, std::cell::OnceCell::new())).collect();
        let recipe_input = |kernel| {
            let (_, slot) = inputs.iter().find(|(key, _)| *key == kernel).expect("declared executable");
            let (recipe, input) = slot.get_or_init(|| {
                let recipe = self.compute_pipeline_for(kernel, groups.clone());
                // Check only existing records for uncaptured alternatives. A cache
                // lookup must never start a frontend to decide if an option is warm.
                let input = if r.check_only() { None } else {
                    captured.get(&kernel).copied().or_else(|| recipe.input_key(true).ok())
                };
                (recipe, input)
            });
            (recipe, *input)
        };
        let known = |kernel| {
            let (recipe, input) = recipe_input(kernel);
            input.is_some_and(|input| r.compiler.is_known(&recipe.key_for_input(input)))
        };
        let stored = |kernel| {
            let (recipe, input) = recipe_input(kernel);
            input.is_some_and(|input| recipe.stored(input))
        };
        select(choices.select(mode, &known, stored), &known)
    }

    pub(crate) fn provisional_camera_pipeline(
        &self,
        r: &Renderer,
        shader: &'static crate::native::Compiled,
        groups: &ComputeGroups,
        layout: &wgpu::PipelineLayout,
    ) -> Result<wgpu::ComputePipeline> {
        let slot = self.provisional_cameras.lock().unwrap().entry(shader.name).or_default().clone();
        try_init(&slot, || {
            ComputePipeline::shipped_for_stage(
                r,
                shader,
                groups.clone(),
                vork_slang::compile_memory::DriverStage::Camera,
            )
                .build(&r.compiler, layout, shader.name, None)
        }).cloned()
    }

    #[cfg(test)]
    pub(crate) fn install_hit(
        self: &std::sync::Arc<Self>, r: &Renderer, recipe: KernelRecipe, mode: &VariantCompile,
    ) -> Result<Drawn<wgpu::ComputePipeline>> {
        self.install_hit_with(r, recipe, mode, false)
    }

    pub(crate) fn install_hit_with(
        self: &std::sync::Arc<Self>, r: &Renderer, recipe: KernelRecipe, mode: &VariantCompile,
        provisional_shaders: bool,
    ) -> Result<Drawn<wgpu::ComputePipeline>> {
        let layout = recipe.layout(&r.device, self);
        let fallback = (recipe.selected != recipe.requested)
            .then(|| recipe.build_selected(&r.compiler, self, &layout)).transpose()?;
        let KernelRecipe { requested, selected: _selected, groups, label, cold } = recipe;
        #[cfg(test)]
        r.compiler.hit_selections.lock().unwrap().push((requested, _selected));
        let pipelines = self.clone();
        let own = move |compiler: &Compiler| {
            pipelines.compute_pipeline_for(requested, groups).build(compiler, &layout, label, None)
        };
        if provisional_shaders && fallback.is_none() && cold && !r.check_only() {
            return r.compiler.install_provisional(mode, self.camera_slot(requested), None, own);
        }
        r.compiler.install_variant(mode, self.camera_slot(requested), fallback, own)
    }
    fn output_recipe(&self, resolve: OutputResolve) -> (
        &OnceLock<wgpu::ComputePipeline>, &'static crate::native::Compiled,
    ) {
        let slot = match resolve {
            OutputResolve::Color => &self.resolve_pipeline,
            OutputResolve::Fused => &self.fused_resolve_pipeline,
        };
        (slot, passes::resolve::output_shader(self.raster_samples, resolve))
    }

    pub(crate) fn install_output(&self, r: &Renderer, resolve: OutputResolve) -> Result<wgpu::ComputePipeline> {
        let (slot, shader) = self.output_recipe(resolve);
        try_init(slot, || {
            let module = crate::native::shader_module(&r.device, shader);
            Ok(r.compiler.compute_entry(&self.resolve_layout, &module, shader.entry, shader.entry))
        }).cloned()
    }

    pub(crate) fn ensure_effects(&self, r: &Renderer, features: EffectPlan) -> Result<()> {
        let ao_blur_layout = crate::passes::ao::slang_layout(&r.device);
        let gi_demand_layout = crate::passes::ao::demand_layout(&r.device);
        let hit_eval_prefix_layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("secondary hit wavefront prefix layout"),
            bind_group_layouts: &[Some(&crate::rt::hit_eval_prefix_layout(&r.device))],
            immediate_size: 0,
        });
        let hit_eval_scatter_layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("secondary hit wavefront scatter layout"),
            bind_group_layouts: &[Some(&crate::rt::hit_eval_wavefront_layout(&r.device))],
            immediate_size: 0,
        });
        let hit_eval_gi_resolve_layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("secondary hit wavefront GI resolve layout"),
            bind_group_layouts: &[Some(&crate::rt::hit_eval_gi_resolve_layout(&r.device))],
            immediate_size: 0,
        });
        let hit_eval_refl_resolve_layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("secondary hit wavefront reflections resolve layout"),
            bind_group_layouts: &[Some(&crate::rt::hit_eval_refl_resolve_layout(&r.device))],
            immediate_size: 0,
        });
        let (output_slot, output_shader) = self.output_recipe(OutputResolve::for_effects(features));
        let post_source = if self.raster_samples == 1 {
            &crate::native::RESOLVE_POST_SOURCE_SINGLE
        } else {
            &crate::native::RESOLVE_POST_SOURCE
        };
        let jobs = [
            (
                &self.studio_trace_pipeline,
                features.studio_contact && features.outputs.is_none_or(|o|o.beauty),
                if self.raster_samples == 1 {
                    &crate::native::RESOLVE_STUDIO_TRACE_SINGLE
                } else {
                    &crate::native::RESOLVE_STUDIO_TRACE
                },
                &self.resolve_layout,
                "studio key visibility",
            ),
            (
                &self.studio_bounds_pipeline,
                features.studio_contact && features.outputs.is_none_or(|o|o.beauty),
                if self.raster_samples==1 {&crate::native::RESOLVE_STUDIO_BOUNDS_SINGLE} else {&crate::native::RESOLVE_STUDIO_BOUNDS},
                &self.resolve_layout,
                "studio shadow depth bounds",
            ),
            (
                &self.gi_demand_pipeline,
                features.indirect,
                &crate::native::GI_DEMAND_BUILD,
                &gi_demand_layout,
                "GI exact consumer demand",
            ),
            (
                &self.hit_eval_reset_pipeline,
                features.indirect || features.reflections,
                &crate::native::HIT_EVAL_PREFIX_RESET,
                &hit_eval_prefix_layout,
                "secondary hit wavefront reset",
            ),
            (
                &self.hit_eval_prefix_pipeline,
                features.indirect || features.reflections,
                &crate::native::HIT_EVAL_PREFIX_PREFIX,
                &hit_eval_prefix_layout,
                "secondary hit wavefront prefix",
            ),
            (
                &self.hit_eval_prepare_continue_pipeline,
                features.reflections,
                &crate::native::HIT_EVAL_PREFIX_PREPARE_CONTINUE,
                &hit_eval_prefix_layout,
                "secondary hit wavefront continue reset",
            ),
            (
                &self.hit_eval_scatter_pipeline,
                features.indirect || features.reflections,
                &crate::native::HIT_EVAL_SCATTER_SCATTER,
                &hit_eval_scatter_layout,
                "secondary hit wavefront scatter",
            ),
            (
                &self.hit_eval_gi_resolve_pipeline,
                features.indirect,
                &crate::native::HIT_EVAL_GI_RESOLVE_GI_RESOLVE,
                &hit_eval_gi_resolve_layout,
                "secondary hit wavefront GI resolve",
            ),
            (
                &self.hit_eval_refl_resolve_pipeline,
                features.reflections,
                &crate::native::HIT_EVAL_REFL_RESOLVE_REFLECTIONS_RESOLVE,
                &hit_eval_refl_resolve_layout,
                "secondary hit wavefront reflections resolve",
            ),
            (
                output_slot,
                features.outputs.is_none_or(|outputs| outputs.beauty),
                output_shader,
                &self.resolve_layout,
                output_shader.entry,
            ),
            (
                &self.post_source_pipeline,
                (features.compositor || features.denoise) && features.outputs.is_none_or(|o| o.beauty || o.noisy_image),
                post_source,
                &self.resolve_layout,
                post_source.entry,
            ),
            (
                &self.ao_blur_horizontal_pipeline,
                features.indirect,
                &crate::native::AO_BLUR_HORIZONTAL,
                &ao_blur_layout,
                "AO per-sample horizontal reconstruction",
            ),
            (
                &self.ao_blur_vertical_pipeline,
                features.indirect,
                &crate::native::AO_BLUR_VERTICAL,
                &ao_blur_layout,
                "AO per-sample vertical reconstruction",
            ),
        ];
        std::thread::scope(|scope| {
            scope.spawn(|| {
                if features.outputs.is_none_or(|o| o.beauty || o.controls() || o.aovs || o.catcher || o.light_groups || o.noisy_image || o.crypto) {
                    environment::Environment::pipeline(r);
                }
            });
            let fixed = [
                // Implicit path writes controls itself; implicit raster still
                // schedules Controls, just like graph::Graph's output pruning.
                compile(scope, &self.control_resolve_pipeline, features.standalone_controls(features.outputs), || {
                let shader = control_resolve_shader(self.raster_samples, self.denoise);
                let module = self
                    .control_module
                    .get_or_init(|| crate::native::shader_module(&r.device, shader));
                let entries = control_resolve_entries(self.raster_samples, self.denoise);
                let group = r
                    .device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("control resolve"),
                        entries: &entries,
                    });
                let layout = r
                    .device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("control resolve"),
                        bind_group_layouts: &[Some(&group)],
                        immediate_size: 0,
                    });
                Ok(r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("single-sample controls"),
                    layout: Some(&layout),
                    module,
                    entry_point: Some(shader.entry),
                    compilation_options: Default::default(),
                    cache: r.compiler.cache(),
                }))
                }),
            ];
            let descriptors = jobs.map(|(slot, needed, shader, layout, label)| {
                compile(scope, slot, needed, move || {
                    let module = crate::native::shader_module(&r.device, shader);
                    Ok(r.compiler.compute_entry(layout, &module, shader.entry, label))
                })
            });
            joined(fixed.into_iter().chain(descriptors))
        })
    }
    pub(crate) fn with_sources(
        r: &Renderer,
        raster_samples: u32,
        ray_shadows: bool,
        slang: crate::slang_forward::SlangScene,
    ) -> Self {
        let d = &r.device;
        let globals=raster_global_entries();
        let material_entries=material_entries_for(slang.textures,slang.samplers);
        let capture_entries=crate::fibre_transport::capture_entries().to_vec();
        let fragments_entries=crate::passes::decoupled::fragments_entries();
        let fragments_geometry_entries=crate::passes::decoupled::fragments_geometry_entries();
        let global_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame + objects"),
            entries: &globals,
        });
        let mat_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material"),
            entries: &material_entries,
        });
        let shadow_entries = camera_shadow_entries_for(ray_shadows,slang.program_trace);
        let shadow_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow read"),
            entries: &shadow_entries,
        });
        let fibre_capture_layout=d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some("fibre capture inputs"),entries:&capture_entries});
        let fragments_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("transparent fragments"),
            entries: &fragments_entries,
        });
        let fragments_geometry_layout=d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some("transparent opacity geometry"),entries:&fragments_geometry_entries});
        let denoise=slang.denoise;
        // The controls pass writes ambient, IDs, normals, motion (and denoising albedo);
        // colour comes from shading.
        let control_targets: Vec<_> = control_formats(denoise).iter().map(|format|
            format.map(wgpu::ColorTargetState::from)).collect();
        // The shared layout uses the fused entry for the matching sample count.
        let resolve_entries = passes::resolve::layout_entries(
            passes::resolve::output_shader(raster_samples, OutputResolve::Fused).entry,
        );
        let output_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: r.output_format(),
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let output_entries=vec![output_entry];
        let output_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("encoder surface"),
            entries: &output_entries,
        });
        let resolve_bind_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolve and motion resources"),
            entries: &resolve_entries,
        });
        // Pair each live group with the entries used to create it. Select group order
        // once, before deriving either the driver layout or its persistent identity.
        let layout = |label, groups: &[(&wgpu::BindGroupLayout, &Vec<wgpu::BindGroupLayoutEntry>)]| {
            let handles: Vec<_> = groups.iter().map(|(group, _)| Some(*group)).collect();
            let entries: Vec<_> = groups.iter().map(|(_, entries)| Some(entries.as_slice())).collect();
            let handle = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label), bind_group_layouts: &handles, immediate_size: 0,
            });
            (handle, layout_identity(&entries))
        };
        let global = (&global_layout, &globals);
        let material = (&mat_layout, &material_entries);
        let shadow = (&shadow_layout, &shadow_entries);
        let mut depth = vec![global, material];
        let mut fragments = vec![global, material, (&fragments_layout, &fragments_entries),
            (&fragments_geometry_layout, &fragments_geometry_entries)];
        if slang.program_trace {
            depth.push(shadow);
            fragments.push(shadow);
        }
        let (depth_layout, depth_identity) = layout("packed depth layout", &depth);
        let (fragments_pipeline_layout, fragments_identity) = layout("decoupled transparent fragments", &fragments);
        let (fibre_layout, fibre_identity) = layout("fibre transport capture",
            &[global, material, (&fibre_capture_layout, &capture_entries)]);
        let (resolve_layout, resolve_identity) = layout("resolve and motion layout",
            &[(&resolve_bind_layout, &resolve_entries), (&output_layout, &output_entries)]);
        Self {
            material_entries,
            probes: slang.probes,
            raster_samples,
            denoise,
            depth_identity,
            fragments_identity,
            fibre_identity,
            shadow_identity: layout_identity(&[Some(&shadow_entries)]),
            resolve_identity,
            ray_shadows,
            field_controls: slang.field_controls,
            software_raster: slang.software_raster,
            program_trace: slang.program_trace,
            // Every raster role uses native Slang.
            shader: Box::new(crate::slang_forward::SlangForward::new(
                r,
                ray_shadows,
                slang,
            )),
            deform_module: OnceLock::new(),
            depth_layout,
            fragments_layout,
            fragments_geometry_layout,
            fragments_pipeline_layout,
            fibre_layout,
            fibre_capture_layout,
            geometry: Mutex::default(),
            camera_evaluations: Mutex::default(),
            provisional_cameras: Mutex::default(),
            control_targets,
            control_module: OnceLock::new(),
            resolve_layout,
            deform_pipeline: OnceLock::new(),
            camera_cull_pipeline: OnceLock::new(),
            global_layout,
            mat_layout,
            shadow_layout,
            resolve_pipeline: OnceLock::new(),
            fused_resolve_pipeline: OnceLock::new(),
            studio_bounds_pipeline: OnceLock::new(),
            studio_trace_pipeline: OnceLock::new(),
            post_source_pipeline: OnceLock::new(),
            control_resolve_pipeline: OnceLock::new(),
            gi_demand_pipeline: OnceLock::new(),
            hit_eval_reset_pipeline: OnceLock::new(),
            hit_eval_prefix_pipeline: OnceLock::new(),
            hit_eval_prepare_continue_pipeline: OnceLock::new(),
            hit_eval_scatter_pipeline: OnceLock::new(),
            hit_eval_gi_resolve_pipeline: OnceLock::new(),
            hit_eval_refl_resolve_pipeline: OnceLock::new(),
            ao_blur_horizontal_pipeline: OnceLock::new(),
            ao_blur_vertical_pipeline: OnceLock::new(),
        }
    }
}
/// Group 0 of every geometry pass (shaders/frame.slang): frame, objects, lights,
/// environment, LTC tables and clusters.
/// Scene globals (frame.slang), read by raster stages and the compute kernels that shade surfaces.
pub(crate) fn raster_global_entries()->Vec<wgpu::BindGroupLayoutEntry> {
    let mut entries=global_entries();
    entries.push(buffer_entry(11,wgpu::ShaderStages::VERTEX,wgpu::BufferBindingType::Storage {read_only:true}));
    entries
}
pub(crate) fn global_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let mut entries = vec![
                buffer_entry(
                    0,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                buffer_entry(
                    1,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                buffer_entry(
                    2,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                buffer_entry(
                    7,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                buffer_entry(
                    8,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                texture_entry(
                    3,
                    wgpu::TextureSampleType::Float { filterable: true },
                    false,
                ),
                sampler_entry(4, false),
                texture_entry(
                    5,
                    wgpu::TextureSampleType::Float { filterable: true },
                    false,
                ),
                texture_entry(
                    6,
                    wgpu::TextureSampleType::Float { filterable: true },
                    false,
                ),
                scattering_fit_entry(),
            ];
    entries.push(buffer_entry(10, wgpu::ShaderStages::FRAGMENT, wgpu::BufferBindingType::Storage {read_only:true}));
    for e in &mut entries {e.visibility |= wgpu::ShaderStages::COMPUTE;}
    entries
}
/// Group 1: records plus scene-sized material texture and sampler tables. Ray-traced AO also reads it from compute for alpha-tested hits.
pub(crate) fn material_entries(_rays: bool) -> Vec<wgpu::BindGroupLayoutEntry> {material_entries_for(1,1)}
/// Per-stage resource slots a pipeline layout binds, as Metal counts them
/// (binding arrays use one buffer slot for their argument table).
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) struct StageResources {pub buffers:u32,pub textures:u32,pub samplers:u32}
/// The tightest per-stage limits of the backends we ship: Metal.
pub(crate) const METAL_STAGE_LIMITS:StageResources=StageResources {buffers:31,textures:128,samplers:16};
pub(crate) fn stage_resources(groups:&[&[wgpu::BindGroupLayoutEntry]],stage:wgpu::ShaderStages)->StageResources {
    let mut r=StageResources {buffers:0,textures:0,samplers:0};
    let mut sizes = stage == wgpu::ShaderStages::VERTEX;
    for e in groups.iter().flat_map(|g|g.iter()).filter(|e|e.visibility.contains(stage)) {
        sizes |= matches!(e.ty,wgpu::BindingType::Buffer {ty:wgpu::BufferBindingType::Storage {..},..});
        let [buffers,textures,samplers]=e.ty.metal_resource_slots(e.count);
        r.buffers+=u32::from(buffers);
        r.textures+=u32::from(textures);
        r.samplers+=u32::from(samplers);
    }
    r.buffers += u32::from(sizes);
    r
}
/// Fails when a pipeline layout would exceed a shipped backend's per-stage limits, on any host.
pub(crate) fn check_stage_limits(label:&str,groups:&[&[wgpu::BindGroupLayoutEntry]],stage:wgpu::ShaderStages)->anyhow::Result<()> {
    let r=stage_resources(groups,stage);let m=METAL_STAGE_LIMITS;
    anyhow::ensure!(r.buffers<=m.buffers && r.textures<=m.textures && r.samplers<=m.samplers,
        crate::gpu_memory::DeviceLimit(format!("pipeline layout {label} binds {} buffers, {} textures and {} samplers to one stage; Metal allows {}, {} and {}",r.buffers,r.textures,r.samplers,m.buffers,m.textures,m.samplers)));
    Ok(())
}
/// Scene-sized scalar storage layouts must leave room for uniforms and Metal's
/// implicit sizes buffer, in addition to the device's storage-only limit.
pub(crate) fn scalar_storage_limit(limits:&wgpu::Limits,metal:bool,uniforms:u32)->u32 {
    let native=if metal {METAL_STAGE_LIMITS.buffers.saturating_sub(uniforms+1)} else {u32::MAX};
    limits.max_storage_buffers_per_shader_stage.min(native)
}
pub(crate) fn material_entries_for(textures:u32,samplers:u32) -> Vec<wgpu::BindGroupLayoutEntry> {
    let textures=textures.max(vork_slang::registry::MATERIAL_TEXTURE_CAPACITY);
    let samplers=samplers.max(vork_slang::registry::MATERIAL_SAMPLER_CAPACITY);
    use crate::binding_abi::{MATERIAL, Resource};
    let visibility = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
    MATERIAL.iter().enumerate().map(|(binding, description)| {
        let binding=binding as u32;
        let (ty,count)=match description.resource {
            Resource::ReadBuffer(_) | Resource::WriteBuffer(_) => (wgpu::BindingType::Buffer {
                ty:wgpu::BufferBindingType::Storage {read_only:matches!(description.resource,Resource::ReadBuffer(_))},
                has_dynamic_offset:false,min_binding_size:None,
            },None),
            Resource::Textures=>(texture_entry(binding,wgpu::TextureSampleType::Float {filterable:true},false).ty,std::num::NonZeroU32::new(textures)),
            Resource::Samplers=>(sampler_entry(binding,false).ty,std::num::NonZeroU32::new(samplers)),
        };
        wgpu::BindGroupLayoutEntry {binding,visibility: if binding == 3 {visibility | wgpu::ShaderStages::VERTEX} else {visibility},ty,count}
    }).collect()
}
/// Stable camera resource table. Optional consumers bind empty records.
#[cfg(test)]
pub(crate) fn camera_shadow_entries(rays:bool)->Vec<wgpu::BindGroupLayoutEntry> {
    camera_shadow_entries_for(rays,false)
}
fn camera_shadow_entries_for(rays:bool,trace:bool)->Vec<wgpu::BindGroupLayoutEntry> {
    let stages=if trace {wgpu::ShaderStages::COMPUTE|wgpu::ShaderStages::FRAGMENT} else {wgpu::ShaderStages::COMPUTE};
    // Keep the original native descriptor numbers with a vacant first slot.
    let mut entries = vec![buffer_entry(0, stages, wgpu::BufferBindingType::Storage { read_only: true })];

    if rays {
        entries.extend(crate::rt::layout_entries(1,stages));
        entries.push(crate::rt::hit_buffers_entry(3,stages));
    } else {
        entries.extend((1..4).map(|i|buffer_entry(i,stages,wgpu::BufferBindingType::Storage {read_only:true})));
    }
    entries.extend(crate::fibre_transport::read_entries(4));
    entries.extend(crate::probes::read_entries(9,stages));

    for e in &mut entries {e.visibility=stages;}
    entries
}
pub(crate) fn buffer_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
pub(crate) fn scattering_fit_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 9, visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3, multisampled: false,
        }, count: None,
    }
}
pub(crate) fn environment_texture_entry(binding:u32)->wgpu::BindGroupLayoutEntry {
    let mut entry=texture_entry(binding,wgpu::TextureSampleType::Uint,false);
    if let wgpu::BindingType::Texture {view_dimension,..}=&mut entry.ty {*view_dimension=wgpu::TextureViewDimension::D2Array;}
    entry
}

pub(crate) fn texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    multisampled: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        },
        count: None,
    }
}
pub(crate) fn sampler_entry(binding: u32, comparison: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(if comparison {
            wgpu::SamplerBindingType::Comparison
        } else {
            wgpu::SamplerBindingType::Filtering
        }),
        count: None,
    }
}
/// Handle-free geometry state. The driver submission and recipe lookup consume
/// the same value, including vertex formats, depth comparisons and overrides.
#[derive(Debug)]
struct GeometryState<'a> {
    vs: &'a str,
    fs: &'a str,
    buffers: &'a [wgpu::VertexBufferLayout<'a>],
    vertex_options: wgpu::PipelineCompilationOptions<'a>,
    fragment_options: wgpu::PipelineCompilationOptions<'a>,
    targets: &'a [Option<wgpu::ColorTargetState>],
    primitive: wgpu::PrimitiveState,
    depth_stencil: wgpu::DepthStencilState,
    multisample: wgpu::MultisampleState,
    multiview_mask: Option<std::num::NonZeroU32>,
}

impl GeometryState<'_> {
    fn encode(&self, hash: &mut blake3::Hasher) {
        let Self {
            vs,
            fs,
            buffers,
            vertex_options,
            fragment_options,
            targets,
            primitive,
            depth_stencil,
            multisample,
            multiview_mask,
        } = self;
        let mut enc = crate::disk_cache::setup_recipes::DescriptorEncoder::new(hash);
        enc.tag(b"vork-geometry-state-v1\0");
        enc.str(vs);
        enc.str(fs);
        enc.slice(buffers, crate::disk_cache::setup_recipes::DescriptorEncoder::vertex_buffer_layout);
        enc.compilation_options(vertex_options);
        enc.compilation_options(fragment_options);
        enc.slice(targets, |enc, target| {
            enc.option(target.as_ref(), crate::disk_cache::setup_recipes::DescriptorEncoder::color_target_state);
        });
        enc.primitive_state(primitive);
        enc.depth_stencil_state(depth_stencil);
        enc.multisample_state(multisample);
        enc.option(*multiview_mask, |enc, mask| enc.u32(mask.get()));
    }

    fn build(
        self,
        c: &Compiler,
        [vertex, fragment]: &[wgpu::ShaderModule; 2],
        layout: &wgpu::PipelineLayout,
        label: &str,
        recipe: Option<blake3::Hash>,
        stage: vork_slang::compile_memory::DriverStage,
    ) -> wgpu::RenderPipeline {
        c.render_with_recipe_for_stage(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState { module: vertex, entry_point: Some(self.vs),
                compilation_options: self.vertex_options, buffers: self.buffers },
            primitive: self.primitive,
            depth_stencil: Some(self.depth_stencil),
            multisample: self.multisample,
            fragment: (!self.fs.is_empty()).then_some(wgpu::FragmentState {
                module: fragment, entry_point: Some(self.fs),
                compilation_options: self.fragment_options, targets: self.targets,
            }),
            multiview_mask: self.multiview_mask,
            cache: c.cache(),
        }, recipe, stage)
    }
}

fn with_packed_geometry_state<T>(
    recipe: &GeometryRecipe<'_>, constants: &[(&str, f64)],
    consume: impl FnOnce(GeometryState<'_>) -> T,
) -> T {
    let packed = recipe.key.0;
    let (vs, fragment) = recipe.stages.entries();
    // Every vertex stage reads its object through the camera-instance stream.
    let mut attributes = packed.attributes().to_vec();

    // wgpu compacts empty vertex layouts. Put the instance stream before the
    // optional constant stream, keeping every active binding contiguous.
    attributes.insert(3,vec![wgpu::VertexAttribute {shader_location:vork_slang::registry::CAMERA_INSTANCE_LOCATION,offset:0,format:wgpu::VertexFormat::Uint32}]);
    // Decoupled visibility reads its pass's parameter block as a constant stream after it.
    let visibility = matches!(fragment, Some("fs" | "single_fs" | "masked_fs" | "transparent_fragments_fs" | "transparent_triangles_fs"));
    if visibility {attributes.insert(4,vec![wgpu::VertexAttribute {shader_location:vork_slang::registry::VISIBILITY_PASS_LOCATION,offset:0,format:wgpu::VertexFormat::Uint32x4},wgpu::VertexAttribute {shader_location:vork_slang::registry::VISIBILITY_LENS_LOCATION,offset:16,format:wgpu::VertexFormat::Float32x2}]);}
    let buffers: Vec<_> = attributes
        .iter()
        .enumerate()
        .map(|(slot, attributes)| wgpu::VertexBufferLayout {
            array_stride: if packed.points && slot<3 {0} else {match slot {
                0 => packed.vertex_stride(),
                1 => packed.vertex_stride() * if packed.deform {2} else {1},
                2 => {
                    if packed.constant_attributes() {
                        0
                    } else {
                        packed.attribute_stride()
                    }
                }
                3 => 4,
                _ => 0,
            }},
            step_mode: if slot==3 {wgpu::VertexStepMode::Instance} else {wgpu::VertexStepMode::Vertex},
            attributes,
        })
        .collect();
    let buffer_count = attributes.iter().rposition(|a| !a.is_empty()).unwrap() + 1;
    consume(GeometryState {
        vs, fs: fragment.unwrap_or(""), buffers: &buffers[..buffer_count], targets: recipe.targets,
        vertex_options: Default::default(),
        fragment_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: recipe.depth.clone(),
        multisample: wgpu::MultisampleState {
            count: recipe.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
    })
}

#[cfg(test)]
mod control_resolve_tests {
    use super::*;

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn composited_previs_subsurface_installs_control_resolve() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let features = EffectPlan {
            compositor: true, subsurface: true,
            outputs: Some(crate::compositor::Dependencies {
                color: true, beauty: true, ..Default::default()
            }),
            ..Default::default()
        };
        let pipelines = renderer.cached_pipelines(1);
        pipelines.ensure_effects(&renderer, features)?;
        assert!(pipelines.control_resolve_pipeline.get().is_some(),
            "subsurface composition consumes controls even without GI, reflections or denoising");
        Ok(())
    }

    #[test]
    fn single_sample_and_msaa_share_compose_pipeline_key() -> Result<()> {
        let r = pollster::block_on(Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Recipes),
        ))?;
        let single = r.cached_pipelines(1);
        let msaa = r.cached_pipelines(crate::constants::RASTER_MSAA_SAMPLES);
        let kernel = ProgramKernel::Decoupled {
            stage: ShadeStage::Compose,
            features: 0,
            subsurface: false,
            emitter_profiles: false,
            boundaries: 0,
        };
        let single_groups = single.compute_groups(kernel);
        let msaa_groups = msaa.compute_groups(kernel);
        assert_eq!(single_groups, msaa_groups);
        let single_program = single.shader.compute_program(kernel);
        let msaa_program = msaa.shader.compute_program(kernel);
        assert_eq!(
            ComputePipeline { module: single_program, groups: single_groups }.key(true)?,
            ComputePipeline { module: msaa_program, groups: msaa_groups }.key(true)?,
        );
        Ok(())
    }
}

#[cfg(all(test, vork_private_tests))]
include!("pipelines_tests_private.rs");

#[cfg(test)]
#[path = "studio_contact_tests.rs"]
mod studio_contact_tests;

/// Control resolve for the raster coverage sample count (msaa4 or single-sample jitter).

/// Native single-sample/MSAA entries, with optional denoising guide output.
pub(crate) fn control_resolve_shader(samples: u32, denoise: bool) -> &'static crate::native::Compiled {
    match (samples, denoise) {
        (1, false) => &crate::native::CONTROL_RESOLVE_SINGLE_RESOLVE,
        (1, true) => &crate::native::CONTROL_RESOLVE_SINGLE_RESOLVE_DENOISE,
        (crate::constants::RASTER_MSAA_SAMPLES, false) => &crate::native::CONTROL_RESOLVE_MSAA_RESOLVE,
        (crate::constants::RASTER_MSAA_SAMPLES, true) => &crate::native::CONTROL_RESOLVE_MSAA_RESOLVE_DENOISE,
        _ => panic!("unsupported control resolve sample count: {samples}"),
    }
}

/// Resolved ambient holds the diffuse baseline subtracted from FP32 HDR colour.
pub(crate) fn resolved_ambient_format(_samples: u32) -> wgpu::TextureFormat {
    wgpu::TextureFormat::Rgba32Float
}

pub(crate) fn control_resolve_entries(samples: u32, denoise: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
    use wgpu::{BindingType, TextureFormat as Format, TextureSampleType as Sample};
    let mut entries = Vec::new();
    for (binding, sample_type) in [
        Sample::Depth,
        Sample::Uint,
        Sample::Float { filterable: false },
        Sample::Float { filterable: false },
        Sample::Float { filterable: false },
    ]
    .into_iter()
    .enumerate()
    {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            count: None,
            ty: BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: samples > 1,
            },
        });
    }
    for (index, format) in [
        Format::Rg32Float,
        Format::R32Uint,
        Format::Rgba16Float,
        resolved_ambient_format(samples),
        Format::Rgba16Float,
    ]
    .into_iter()
    .enumerate()
    {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 5 + index as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            count: None,
            ty: BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
        });
    }
    entries.push(buffer_entry(10, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Uniform));
    for binding in [11, 12] {
        entries.push(buffer_entry(binding, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }));
    }
    if denoise {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 13, visibility: wgpu::ShaderStages::COMPUTE, count: None,
            ty: BindingType::Texture { sample_type: Sample::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: samples > 1 },
        });
        entries.push(buffer_entry(14, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }));
    }
    entries
}

#[cfg(test)]
mod raster_control_tests {
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn raster_coverage_counts_have_distinct_shared_registry_entries() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        let single = r.cached_pipelines(1);
        let msaa = r.cached_pipelines(crate::constants::RASTER_MSAA_SAMPLES);
        assert!(!std::sync::Arc::ptr_eq(&single, &msaa));
        assert!(std::sync::Arc::ptr_eq(&single, &r.cached_pipelines(1)));
        assert!(std::sync::Arc::ptr_eq(&msaa, &r.cached_pipelines(crate::constants::RASTER_MSAA_SAMPLES)));
        Ok(())
    }
}

pub(crate) fn cluster_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    [
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: false },
        ]
        .into_iter()
        .enumerate()
        .map(|(binding, ty)| buffer_entry(binding as u32, wgpu::ShaderStages::COMPUTE, ty))
    .collect()
}

/// The same scene globals for ray kernels, independent of their image bindings.
pub(crate) fn ray_globals<'a>(s: &'a InstalledScene, uniform: &'a wgpu::Buffer, objects: &'a wgpu::Buffer, lights: &'a wgpu::Buffer, clusters: &'a wgpu::Buffer, cluster_lights: &'a wgpu::Buffer, light_tree: &'a wgpu::Buffer) -> Vec<wgpu::BindGroupEntry<'a>> {
    vec![entry(10,light_tree.as_entire_binding()),entry(0,uniform.as_entire_binding()),entry(1,objects.as_entire_binding()),entry(2,lights.as_entire_binding()),
        entry(3,wgpu::BindingResource::TextureView(&s.environment.specular)),entry(4,wgpu::BindingResource::Sampler(&s.environment.sampler)),
        entry(5,wgpu::BindingResource::TextureView(&s.environment.diffuse)),entry(6,wgpu::BindingResource::TextureView(&s.environment.brdf)),
        entry(7,clusters.as_entire_binding()),entry(8,cluster_lights.as_entire_binding()),entry(9,wgpu::BindingResource::TextureView(&s.scattering_fits))]
}

#[cfg(test)]
mod variant_worker_tests {
    use super::*;

    struct OpenGateOnDrop(std::sync::Arc<(Mutex<bool>, std::sync::Condvar)>);
    impl Drop for OpenGateOnDrop {
        fn drop(&mut self) {
            *self.0.0.lock().unwrap() = true;
            self.0.1.notify_all();
        }
    }

    #[test]
    fn provisional_and_variant_failures_clear_pending_and_surface_cause_without_waiting_on_unrelated_workers() -> Result<()> {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let compiler = Compiler::new(&device, None, Known::default(), Blob::LedgerOnly);

        let unrelated_gate: std::sync::Arc<(Mutex<bool>, std::sync::Condvar)> = Default::default();
        let _unrelated_release = OpenGateOnDrop(unrelated_gate.clone());
        compiler.spawn_variant(VariantCompile::Gated(unrelated_gate.clone()), || Ok(()));

        let provisional_gate: std::sync::Arc<(Mutex<bool>, std::sync::Condvar)> = Default::default();
        let _provisional_release = OpenGateOnDrop(provisional_gate.clone());
        let provisional = compiler.install_provisional(
            &VariantCompile::Gated(provisional_gate.clone()),
            std::sync::Arc::new(OnceLock::new()),
            Some(1u32),
            |_| anyhow::bail!("injected provisional compile error"),
        )?;

        let variant_gate: std::sync::Arc<(Mutex<bool>, std::sync::Condvar)> = Default::default();
        let _variant_release = OpenGateOnDrop(variant_gate.clone());
        let variant = compiler.install_variant(
            &VariantCompile::Gated(variant_gate.clone()),
            std::sync::Arc::new(OnceLock::new()),
            Some(2u32),
            |_| panic!("injected deferred variant panic"),
        )?;

        assert!(provisional.pending());
        assert!(!provisional.ready());
        assert!(provisional.check().is_ok());
        assert_eq!(provisional.try_current(true), Some(&1u32));
        assert!(variant.pending());
        assert!(!variant.ready());
        assert!(variant.check().is_ok());

        // Release only the two failing jobs while the unrelated worker stays blocked.
        *provisional_gate.0.lock().unwrap() = true;
        provisional_gate.1.notify_all();
        *variant_gate.0.lock().unwrap() = true;
        variant_gate.1.notify_all();

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let waiter = compiler.clone();
        let wait_provisional = provisional.clone();
        let wait_variant = variant.clone();
        std::thread::spawn(move || {
            let result = waiter.wait_while_pending(|| wait_provisional.pending() || wait_variant.pending());
            let _ = done_tx.send(result);
        });
        done_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("wait_while_pending blocked on unrelated worker")?;

        assert!(!provisional.pending(), "failed provisional shader must not remain pending");
        assert!(!provisional.ready());
        let provisional_err = provisional.check().expect_err("failed provisional shader must surface error");
        assert!(format!("{provisional_err:#}").contains("injected provisional compile error"), "{provisional_err:#}");
        assert!(provisional_err.chain().any(|cause| cause.is::<DeferredShaderError>()));

        assert!(!variant.pending(), "panicked deferred variant must not remain pending");
        assert!(!variant.ready());
        let variant_err = variant.check().expect_err("panicked deferred variant must surface error");
        assert!(format!("{variant_err:#}").contains("worker panicked"), "{variant_err:#}");
        assert!(variant_err.chain().any(|cause| cause.is::<DeferredShaderError>()));

        assert!(!compiler.is_idle(), "unrelated worker should still be blocked on its gate");
        Ok(())
    }

    #[test]
    fn install_variant_reuses_populated_slot_without_spawning_deferred_worker() -> Result<()> {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let compiler = Compiler::new(&device, None, Known::default(), Blob::LedgerOnly);
        let slot = std::sync::Arc::new(OnceLock::new());
        slot.set(42u32).unwrap();
        let gate: std::sync::Arc<(Mutex<bool>, std::sync::Condvar)> = Default::default();
        let _release = OpenGateOnDrop(gate.clone());
        let drawn = compiler.install_variant(
            &VariantCompile::Gated(gate),
            slot,
            Some(7u32),
            |_| panic!("populated slot must not rebuild"),
        )?;
        assert!(drawn.ready());
        assert!(!drawn.deferred());
        assert!(!drawn.pending());
        assert_eq!(*drawn.current(true), 42u32);
        assert!(compiler.is_idle(), "populated slot must not spawn a background worker");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn panicked_variant_worker_fails_settle_instead_of_hanging() -> Result<()> {
        let r = crate::test_renderer()?;
        // A standalone compiler: the renderer's own drop also settles its workers.
        let compiler = Compiler::new(&r.device, None, Known::default(), Blob::LedgerOnly);
        compiler.spawn_variant(VariantCompile::Background, || panic!("injected variant failure"));
        compiler.spawn_variant(VariantCompile::Background, || Err(anyhow::anyhow!("injected compile failure")));
        let (settled_tx, settled) = std::sync::mpsc::channel();
        let settling = compiler.clone();
        std::thread::spawn(move || settled_tx.send(settling.settle()).unwrap());
        let result = settled.recv_timeout(std::time::Duration::from_secs(10)).expect("settle hung after a variant worker panic");
        assert!(result.is_err());
        Ok(())
    }
}

fn build_cluster_pipeline(r: &Renderer) -> Result<wgpu::ComputePipeline> {
    let label = "cluster light culling";
    let recipe = ComputePipeline::shipped(r, &native::CLUSTERS_CULL, vec![Some(cluster_entries())]);
    let layout = recipe.layout(&r.device, label, &[]);
    recipe.build(&r.compiler, &layout, label, None)
}

/// Populate shipped pipeline descriptors through the same constructors used at
/// install and frame-slot creation. No scene-keyed material variants are needed.
pub(crate) fn warm_common_stages(r: &Renderer) -> Result<()> {
    passes::decoupled::merge_pipeline(r)?;
    // The cluster grid and sample count are frame data. Every scene uses
    // the same device recipe, including on Metal.
    try_init(&r.pipelines.cluster_pipeline, || build_cluster_pipeline(r))?;
    materials::mip_resources(r);
    materials::warm_high_precision_mips(r);
    crate::instance_poses::pipeline(r);
    if crate::gpu_bc7::supported(r, 4, 4, 64) {
        crate::gpu_bc7::Context::new(r)?;
    }
    environment::Environment::pipeline(r);
    environment::warm_evaluation(r);
    crate::display_stats::prepare(r);
    if r.noop() || crate::denoise::open_fast(r).is_ok() {
        crate::denoise::gpu::Stage::shared(r)?;
    }
    crate::denoise::spatial::Stage::warm(r);
    if r.setup_backend.path().is_some() {
        #[cfg(target_os = "macos")]
        if !r.noop() || r.recipe_capture.is_some() || crate::metal_libraries::source_dir().is_some() {
            passes::path::metal::Indirect::new(r);
        }
        #[cfg(target_os = "macos")]
        if crate::metal_libraries::source_dir().is_some() {
            r.timestamp_marker.get_or_init(|| crate::timing::Marker::new(r));
        }
        crate::shadow_containment::refit_pipeline(r);
        crate::photon_bounds::Pipelines::get(r);
        passes::path::variance_pipeline(r);
        let tree = crate::emitters::AreaLayout::new(&r.device.limits(), 1, Vec::new())?;
        crate::emitter_weights::Plan::new(r, 0, tree)?;
    }
    r.errors.check()
}

#[cfg(test)]
#[test]
fn common_setup_shares_cluster_culling_across_scene_registries() -> Result<()> {
    let renderer = pollster::block_on(Renderer::create(
        crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile),
    ))?;
    warm_common_stages(&renderer)?;
    let warmed = renderer.pipelines.cluster_pipeline.get().context("setup cluster culling")?;
    let base = std::path::Path::new(".");
    let scene = crate::test_scene(serde_json::json!({
        "version": 2,
        "nodes": [
            {"type":"camera","name":"camera","translation":[0,0,3]},
            {"type":"mesh","name":"sphere","geometry":crate::test_geometry::latitude_longitude(1.,16,8)},
            {"type":"light","name":"key","shape":"rectangle","translation":[0,2,2],"energy":20}
        ]
    }), base)?;
    let installed = renderer.install(scene, base)?;
    assert!(installed.plan.cluster);
    let created = renderer.compiler.created();
    for samples in [1, crate::constants::RASTER_MSAA_SAMPLES] {
        renderer.cached_pipelines(samples).ensure_assets(&renderer, &installed.plan)?;
    }
    assert_eq!(renderer.pipelines.cluster_pipeline.get(), Some(warmed));
    assert_eq!(renderer.compiler.created(), created);
    renderer.errors.check()
}

pub(crate) fn builtin_geometry_batches() -> impl Iterator<Item = (u32, u32)> {
    [1, crate::constants::RASTER_MSAA_SAMPLES].into_iter().flat_map(|samples| {
        (0..=crate::constants::PRECOMPILED_ATTRIBUTE_SLOTS as u32).map(move |attributes| (samples, attributes))
    })
}

pub(crate) fn warm_builtin_batch(r: &Renderer, samples: u32, attributes: u32) -> Result<()> {
    if attributes == 0 {
        if samples == 1 { render_images::publication_pipeline(r); }
        passes::subsurface::pipelines(r, samples);
    }
    for denoise in [false, true] {
        let p = if denoise || attributes>0 {
            std::sync::Arc::new(CachedPipelines::with_sources(r,
                samples, false, crate::slang_forward::SlangScene { denoise, attributes, ..Default::default() }))
        } else { r.cached_pipelines(samples) };
        if attributes == 0 {
            p.ensure_effects(r, EffectPlan::default())?;
            let effects = EffectPlan { indirect:true, reflections:true,
                compositor:true, ..Default::default() };
            p.ensure_effects(r, effects)?;
            passes::camera_cull::pipelines(r, &p);
            p.deform_pipeline.get_or_init(|| passes::deform::pipeline(r, &p.deform_module));
            if r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) && !denoise && samples == 1 {
                let recipes = crate::probes::declare_pipelines(r, &p, crate::probes::kernels(0),
                    &Default::default(), &VariantCompile::Inline);
                crate::probes::pipelines(r, &p, recipes)?;
            }
        }
        let all = crate::forward_variant::ForwardKey::generic(crate::forward_variant::Stage::Controls).features;
        let mut roles = std::collections::HashSet::new();
        for transparent in [false,true] { for alpha_mask in [false,true] {
            for double_sided in [false,true] { for dithered in [false,true] {
                let flags = crate::plan::DrawFlags { transparent, alpha_mask,
                    casts_shadows:true, hair:false, moving:false };
                for &kind in Role::kinds(&flags, true) {
                    roles.insert(Role::of_capabilities(kind, &flags, double_sided, dithered, all));
                }
            }}
        }}
        let mut keys = Vec::new();
        for layout in crate::geometry::VertexLayout::builtin_layouts(attributes as u8) {
            for &role in &roles {
                if denoise && !matches!(role, Role::Controls(_) | Role::TransparentControls(_) | Role::ProgramControls {..}) { continue; }
                if samples > 1 && matches!(role,
                    Role::Visibility | Role::VisibilitySingle | Role::VisibilityMasked | Role::TransparentFragments) { continue; }
                keys.push((layout,role));
            }
        }
        warm_geometry(r,&p,keys)?;
    }
    r.errors.check()
}

/// Setup bounds driver concurrency independently of the finite descriptor count.
fn warm_geometry(r:&Renderer, p:&CachedPipelines, keys:Vec<GeometryKey>) -> Result<()> {
    // Exhaustive vertex-fetch/role descriptors only help when another process
    // can reuse them. Without a pipeline cache, Vulkan drivers such as lavapipe
    // repeat this entire matrix at startup; library programs are still compiled
    // by their frame-slot constructors. Metal retains pipelines in its system cache.
    if !r.noop() && !r.pipeline_cache_supported() && r.adapter_info.backend != wgpu::Backend::Metal {
        return Ok(());
    }
    let recipes = p.declare_geometry(keys);
    let next=std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        (0..crate::programs::preparation_workers().min(recipes.len())).map(|_| {
            let (recipes,next)=(&recipes,&next);
            scope.spawn(move || {
                while let Some(recipe) = recipes.get(next.fetch_add(1,std::sync::atomic::Ordering::Relaxed)) {
                    p.compile_geometry(&r.compiler, recipe)?;
                }
                Ok(())
            })
        }).collect::<Vec<_>>().into_iter()
            .try_for_each(join)
    })
}

#[cfg(test)]
mod registry_identity_tests {
    use super::*;

    #[test]
    fn secondary_setup_keys_are_shared_across_source_bounds() {
        use crate::forward_variant::*;
        for emitter_profiles in [false, true] {
            for kernel in [
                ProgramKernel::Gi { features: FEATURE_SPECIALIZED, emitter_profiles },
                ProgramKernel::Reflections { features: FEATURE_SPECIALIZED, emitter_profiles },
            ] {
                for bounds in [
                    FEATURE_SECONDARY_EXACT_LIGHTS,
                    FEATURE_SECONDARY_EXACT_LIGHTS | FEATURE_SECONDARY_SINGLE_LIGHT,
                    FEATURE_SECONDARY_NO_MESH_EMITTERS,
                    FEATURE_SECONDARY_SOURCE_BOUNDS,
                ] {
                    let features = FEATURE_SPECIALIZED | bounds;
                    let pruned = match kernel {
                        ProgramKernel::Gi { .. } => ProgramKernel::Gi { features, emitter_profiles },
                        _ => ProgramKernel::Reflections { features, emitter_profiles },
                    };
                    assert_ne!(pruned, kernel);
                    assert_eq!(pruned.plain_hit(), kernel.plain_hit());
                    assert_eq!(pruned.superset(), kernel.superset());
                }
            }
        }
    }

    #[test]
    fn plain_hit_preserves_capabilities_and_rejects_complex_materials() {
        use crate::forward_variant::*;
        for features in [FEATURE_SPECIALIZED, FEATURE_SPECIALIZED | FeatureMask::from(SHADING_METAL)
            | FEATURE_LIGHT_TYPES | FEATURE_FINITE | FEATURE_RECTANGLE] {
            let ProgramKernel::Gi { features: plain, emitter_profiles:false } = (ProgramKernel::Gi { features, emitter_profiles:false }).plain_hit().unwrap() else { unreachable!() };
            assert_eq!(features & !plain, 0, "a plain hit key may only add capabilities");
            assert_eq!(plain & ((1 << (TEXTURE_FEATURES + 2)) - 4), 0, "no texture lookups");
            assert_eq!(plain & FeatureMask::from(SHADING_LAYERS), 0, "no layered material evaluation");
            assert_eq!((ProgramKernel::Reflections { features, emitter_profiles:false }).plain_hit(), Some(ProgramKernel::Reflections { features: plain, emitter_profiles:false }));
        }
        for features in [0, FEATURE_SPECIALIZED | FEATURE_COAT, FEATURE_SPECIALIZED | FEATURE_TRANSMISSION,
            FEATURE_SPECIALIZED | FEATURE_LOBES, FEATURE_SPECIALIZED | (1 << 2)] {
            assert!((ProgramKernel::Gi { features, emitter_profiles:false }).plain_hit().is_none());
        }
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn first_opaque_gltf_insertion_reuses_scene_shaders() -> Result<()> {
        let r = crate::test_renderer()?;
        let root=std::env::temp_dir().join(format!("vork-gltf-insertion-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        let positions=[[-1f32,-1.,0.],[1.,-1.,0.],[0.,1.,0.]];
        let normals=[[0f32,0.,1.];3];
        let bytes:Vec<u8>=positions.iter().chain(&normals).flatten().flat_map(|v|v.to_le_bytes()).collect();
        std::fs::write(root.join("triangle.bin"),bytes)?;
        std::fs::write(root.join("triangle.gltf"),serde_json::to_vec(&serde_json::json!({
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1}}]}],
            "buffers":[{"uri":"triangle.bin","byteLength":72}],
            "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]},
                {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}]
        }))?)?;
        let geometry=serde_json::json!({"attributes":{
            "POSITION":{"type":"vec3","data":positions},"NORMAL":{"type":"vec3","data":normals}},
            "indices":{"type":"u32","data":[0,1,2]}});
        // Match the imported default's response and vertex layout: insertion adds
        // geometry, not a new material capability. Also retain an authored program
        // to catch invalidation of unrelated program shaders.
        for programmed in [false,true] {
            let mut document=serde_json::json!({"version":2,"nodes":[
                {"type":"mesh","geometry":geometry,"materials":[{"double_sided":false,
                    "inputs":{"base_color":[1,1,1],"base_metalness":1,"specular_roughness":1}}]},
                {"type":"camera","translation":[0,0,4],"target":[0,0,0]},
                {"type":"light","shape":"environment","color":[0.2,0.2,0.2]}]});
            if programmed {
                document["programs"]=serde_json::json!({"paint":{"source":"import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { Closure c={}; c.base_color=float3(.4,.2,.1); return c; }"}});
                document["materials"]=serde_json::json!({"paint":{"program":"paint"}});
                document["nodes"].as_array_mut().unwrap().push(serde_json::json!({
                    "type":"mesh","geometry":geometry,"materials":["paint"],"translation":[-2,0,0]}));
            }
            let mut scene=crate::test_scene(document,&root)?;
            scene.render.resolution=[64,36];
            let intent=serde_json::from_value(serde_json::json!({"samples":1,"denoise":false}))?;
            scene.render.settings=vork_scene::Profile::load("std/draft")?.resolve(&intent)?;
            let options=||InstallOptions {variants:VariantCompile::Inline,..Default::default()};
            let first=r.install_with_options(scene.clone(),&root,options())?;
            r.compiler.settle()?;
            let known=r.compiler.cache.get().known.lock().unwrap().keys.clone();
            let creation_start=crate::timing::creations(&r.device).len();
            scene.nodes.push(serde_json::from_value(serde_json::json!({
                "type":"asset","file":"triangle.gltf","translation":[2,0,0]}))?);
            let edited=r.install_with_options(scene,&root,options())?;
            r.compiler.settle()?;
            assert!(std::sync::Arc::ptr_eq(&first.pipelines,&edited.pipelines),
                "first opaque glTF invalidated scene shaders (programmed={programmed})");
            assert_eq!(r.compiler.cache.get().known.lock().unwrap().keys,known,
                "first opaque glTF admitted new shader keys (programmed={programmed})");
            let creations=crate::timing::creations(&r.device);
            assert!(creations[creation_start..].iter().all(|c|c.kind!="Slang"),
                "first opaque glTF recompiled shaders: {:?}",creations[creation_start..].iter().map(|c|(&c.kind,&c.label)).collect::<Vec<_>>());
        }
        std::fs::remove_dir_all(root)?;
        r.errors.check()?;
        Ok(())
    }

    fn identity_store_entries(root:&std::path::Path)->std::collections::BTreeSet<std::ffi::OsString> {
        std::fs::read_dir(root).unwrap().map(|entry|entry.unwrap().file_name()).filter(|name| {
            let name=name.to_string_lossy();name.contains(".slang-variant-") || name.contains(".slang-input-")
        }).collect()
    }
    fn identity_geometry(attributes:u32)->GeometryKey {
        (crate::geometry::VertexLayout {points:false,deform:false,tangent:false,uv:[crate::constants::VERTEX_DEFAULT_UV;2],color:false,custom:attributes as u8,stored_custom:attributes as u8},Role::Controls(0))
    }
    #[test]
    fn remembered_exact_hit_recipe_wins_over_a_stored_superset() {
        use crate::forward_variant::FEATURE_SPECIALIZED;
        for exact in [
            ProgramKernel::Probes { features: FEATURE_SPECIALIZED, directional: false },
            ProgramKernel::Gi { features: FEATURE_SPECIALIZED, emitter_profiles: false },
        ] {
            let choices = exact.choices();
            let superset = exact.superset().unwrap();
            for mode in [VariantCompile::Fallback, VariantCompile::Pinned] {
                let stored = |kernel| kernel == superset;
                assert_eq!(choices.select(&mode, |kernel| kernel == exact, stored), exact);
                assert_eq!(choices.select(&mode, |_| false, stored), superset);
            }
        }
    }

    #[test]
    fn hit_recipe_prefers_the_archived_exact_input_without_a_receipt() -> Result<()> {
        let mut r = pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let root = tempfile::tempdir()?;
        let blocked = root.path().join("blocked");
        std::fs::write(&blocked, b"no native input receipt can be created here")?;
        r.disk_cache = crate::disk_cache::Store::for_test(blocked);
        r.compiler = r.compiler.with_known(Known::load(root.path().join("keys"), false));
        let exact = ProgramKernel::Probes {
            features: crate::forward_variant::FEATURE_SPECIALIZED, directional: false,
        };
        let fallback = exact.superset().unwrap();
        let (registry, captured) = r.program_pipelines(1, true, crate::slang_forward::SlangScene {
            probes: true, ..Default::default()
        }, &Default::default(), &[exact, fallback])?;
        let declare = || KernelRecipe::declare(
            &r, &registry, exact, &captured, &VariantCompile::Fallback, "probe volume trace",
        );
        let remember = |kernel| {
            let key = registry.compute_pipeline(kernel).key_for_input(captured[&kernel]);
            r.compiler.cache.get().known.lock().unwrap().remember(key);
        };
        assert!(registry.compute_pipeline(exact).key(true).is_err());
        remember(fallback);
        assert_eq!(declare().selected, fallback);
        remember(exact);
        assert_eq!(declare().selected, exact);
        r.errors.check()
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn adding_a_vertex_layout_keeps_the_existing_device_pipeline() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let first = (identity_geometry(0).0, Role::OpaqueDepth);
        let mut second = first;
        second.0.color = !first.0.color;
        let lighting = ProgramKernel::Gi { features: 0, emitter_profiles: false };
        let prepare = |keys| renderer.program_pipelines(1, false,
            Default::default(), &keys, &[lighting]);
        let (before, inputs) = prepare(std::collections::HashSet::from([first]))?;
        let existing = before.geometry(&renderer.compiler, first)?;
        let recipe = KernelRecipe::declare(&renderer, &before, lighting, &inputs,
            &VariantCompile::Inline, "test indirect lighting");
        let layout = recipe.layout(&renderer.device, &before);
        let lighting_pipeline = recipe.build_selected(&renderer.compiler, &before, &layout)?;
        let (after, _) = prepare(std::collections::HashSet::from([first, second]))?;
        assert!(!std::sync::Arc::ptr_eq(&before, &after));
        assert_eq!(after.slot(first).get(), Some(&existing));
        assert_eq!(after.camera_slot(lighting).get(), Some(&lighting_pipeline));
        assert!(after.slot(second).get().is_none());
        after.geometry(&renderer.compiler, second)?;
        renderer.errors.check()
    }

    #[test]
    fn check_only_does_not_capture_native_pipeline_inputs() -> Result<()> {
        use crate::slang_forward::SlangScene;
        let mut r=pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false })))?;
        let root=std::env::temp_dir().join(format!("vork-check-identity-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()));
        std::fs::create_dir(&root)?;
        r.disk_cache=crate::disk_cache::Store::for_test(root.clone());
        let attributes=crate::constants::PRECOMPILED_ATTRIBUTE_SLOTS as u32+1;
        let key=identity_geometry(attributes);
        let keys=std::collections::HashSet::from([key]);
        let kernels=[ProgramKernel::Gi {features:0,emitter_profiles:false}];
        let (registry, kernel_inputs) = r.program_pipelines(1,false,SlangScene {attributes,field_controls:true,..Default::default()},&keys,&kernels)?;
        assert!(kernel_inputs.is_empty());
        registry.geometry(&r.compiler,key)?;
        let recipe = KernelRecipe::declare(&r, &registry, kernels[0], &kernel_inputs, &VariantCompile::Setup,
            "ray-traced diffuse indirect");
        registry.install_hit(&r, recipe, &VariantCompile::Setup)?;
        r.compiler.settle()?;
        assert!(r.program_pipelines.lock().unwrap().is_empty(),"checks do not retain executable registries");
        assert!(identity_store_entries(&root).is_empty(),"check captured native inputs or compiled an artifact");
        r.errors.check()?;
        drop(r);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}

#[cfg(test)]
mod stage_limit_tests {
    use super::*;
    #[test]
    fn metal_reserves_sizes_once_per_stage_and_for_vertex_pulling() {
        let storage=buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:true});
        let uniform=buffer_entry(1,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Uniform);
        assert_eq!(stage_resources(&[&[uniform]],wgpu::ShaderStages::COMPUTE).buffers,1);
        assert_eq!(stage_resources(&[&[storage],&[storage,uniform]],wgpu::ShaderStages::COMPUTE).buffers,4);
        assert_eq!(stage_resources(&[&[storage]],wgpu::ShaderStages::FRAGMENT).buffers,0);
        assert_eq!(stage_resources(&[],wgpu::ShaderStages::VERTEX).buffers,1);
    }

    #[test]
    fn scalar_admission_includes_uniforms_and_native_sizes() {
        let limits=wgpu::Limits {max_storage_buffers_per_shader_stage:31,..Default::default()};
        for uniforms in [0,1,2] {
            let allowed=scalar_storage_limit(&limits,true,uniforms);
            let mut entries=(0..uniforms).map(|i|buffer_entry(i,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Uniform)).collect::<Vec<_>>();
            entries.extend((0..allowed).map(|i|buffer_entry(i+uniforms,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:true})));
            check_stage_limits("dynamic scalar layout",&[&entries],wgpu::ShaderStages::COMPUTE).unwrap();
            entries.push(buffer_entry(allowed+uniforms,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false}));
            assert!(check_stage_limits("dynamic scalar overflow",&[&entries],wgpu::ShaderStages::COMPUTE).is_err());
            assert_eq!(scalar_storage_limit(&limits,false,uniforms),31);
        }
    }

    #[test]
    fn scene_sized_camera_layouts_fit_metal() {
        // Array capacities vary with allowed scene content. Each table takes
        // one Metal argument-buffer slot, including arrays of textures/samplers.
        for (textures,samplers) in [(1,1),(4096,128)] {
            for rays in [false,true] {for trace in [false,true] {for composition in [false, true] {
                let owned=[raster_global_entries(),material_entries_for(textures,samplers),
                    camera_shadow_entries_for(rays,trace),passes::decoupled::camera_geometry_entries(),
                    passes::decoupled::camera_entries(composition)];
                let groups=owned.iter().map(Vec::as_slice).collect::<Vec<_>>();
                for stage in [wgpu::ShaderStages::VERTEX,wgpu::ShaderStages::FRAGMENT,wgpu::ShaderStages::COMPUTE] {
                    check_stage_limits("decoupled shade",&groups,stage).unwrap();
                }
            }}}
        }
    }

    #[test]
    fn stage_limits_use_executor_slots_for_mixed_resource_arrays() {
        let stage=wgpu::ShaderStages::COMPUTE;
        let scalar=buffer_entry(0,stage,wgpu::BufferBindingType::Storage {read_only:true});
        let texture=wgpu::BindGroupLayoutEntry {visibility:stage,..texture_entry(1,wgpu::TextureSampleType::Float {filterable:true},false)};
        let sampler=wgpu::BindGroupLayoutEntry {visibility:stage,..sampler_entry(2,false)};
        let array=|entry:wgpu::BindGroupLayoutEntry|wgpu::BindGroupLayoutEntry {count:std::num::NonZeroU32::new(64),..entry};
        let scalars=(0..30).map(|binding|wgpu::BindGroupLayoutEntry {binding,..scalar}).collect::<Vec<_>>();
        let texture_array=[array(texture)];
        assert!(check_stage_limits("scalar buffers plus texture array",&[&scalars,&texture_array],stage)
            .unwrap_err().to_string().contains("32 buffers"));

        // Arrays of every resource class occupy argument-buffer slots, even
        // when their capacities exceed the scalar texture/sampler limits.
        let storage=wgpu::BindGroupLayoutEntry {binding:4,visibility:stage,ty:wgpu::BindingType::StorageTexture {access:wgpu::StorageTextureAccess::WriteOnly,format:wgpu::TextureFormat::Rgba8Unorm,view_dimension:wgpu::TextureViewDimension::D2},count:None};
        let mixed=[array(scalar),array(texture),array(sampler),array(storage),texture,sampler,storage,
            wgpu::BindGroupLayoutEntry {binding:3,visibility:stage,ty:wgpu::BindingType::AccelerationStructure {vertex_return:false},count:None},
            wgpu::BindGroupLayoutEntry {visibility:wgpu::ShaderStages::FRAGMENT,..array(texture)}];
        assert_eq!(stage_resources(&[&scalars[..25],&mixed],stage),
            StageResources {buffers:31,textures:2,samplers:1});
        check_stage_limits("mixed arrays at limit",&[&scalars[..25],&mixed],stage).unwrap();
        assert!(check_stage_limits("mixed arrays overflow",&[&scalars[..26],&mixed],stage).is_err());

        // Composite resource kinds must also retain every executor slot.
        let external=[wgpu::BindGroupLayoutEntry {binding:0,visibility:stage,ty:wgpu::BindingType::ExternalTexture,count:None}];
        assert_eq!(stage_resources(&[&external],stage),StageResources {buffers:1,textures:3,samplers:0});
    }

    #[test]
    fn stage_limits_count_slots_filter_visibility_and_reject_overflow() {
        let buffer = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding, visibility,
            ty: wgpu::BindingType::Buffer {ty: wgpu::BufferBindingType::Storage {read_only:true}, has_dynamic_offset:false, min_binding_size:None},
            count: std::num::NonZeroU32::new(8),
        };
        let mut entries = (0..30).map(|i| buffer(i, wgpu::ShaderStages::COMPUTE)).collect::<Vec<_>>();
        entries.push(buffer(30, wgpu::ShaderStages::FRAGMENT));
        assert_eq!(stage_resources(&[&entries], wgpu::ShaderStages::COMPUTE).buffers, 31);
        check_stage_limits("at limit", &[&entries], wgpu::ShaderStages::COMPUTE).unwrap();
        entries[30].visibility = wgpu::ShaderStages::COMPUTE;
        assert!(check_stage_limits("overflow", &[&entries], wgpu::ShaderStages::COMPUTE).unwrap_err().to_string().contains("32 buffers"));
        for (ty, limit) in [(wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), 16),
            (wgpu::BindingType::Texture {sample_type:wgpu::TextureSampleType::Float {filterable:true}, view_dimension:wgpu::TextureViewDimension::D2, multisampled:false},128)] {
            let entries = (0..=limit).map(|binding| wgpu::BindGroupLayoutEntry {binding, visibility:wgpu::ShaderStages::COMPUTE, ty, count:None}).collect::<Vec<_>>();
            check_stage_limits("at limit", &[&entries[..limit as usize]], wgpu::ShaderStages::COMPUTE).unwrap();
            check_stage_limits("overflow", &[&entries], wgpu::ShaderStages::COMPUTE).unwrap_err();
        }
    }

    static PATH_ADMISSION_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn after_first_submit_tracks_fallback_across_success_failure_and_cancel() -> Result<()> {
        let _serial = PATH_ADMISSION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (device, _) = wgpu::Device::noop(&Default::default());
        let dir = tempfile::tempdir()?;
        let compiler = Compiler::new(
            &device,
            None,
            Known::load(dir.path().join("keys.entry"), false),
            Blob::LedgerOnly,
        );

        let inline = Drawn::inline(10u32);
        assert!(inline.ready());
        assert!(!inline.pending_after_submit());

        let ok = Drawn::after_first_submit(1u32, &compiler, 58, 1024, |_, _, _| Ok(2u32));
        assert!(!ok.ready());
        assert!(ok.pending_after_submit());
        assert_eq!(*ok.current(true), 1u32);
        ok.submitted();
        assert!(!ok.pending_after_submit());
        compiler.settle()?;
        assert!(ok.ready());
        assert!(!ok.pending_after_submit());
        assert_eq!(*ok.current(false), 1u32);
        assert_eq!(*ok.current(true), 2u32);

        // Admission refusal (KeepGeneric) keeps the generic pipeline without recording an error.
        let refused = Drawn::after_first_submit(4u32, &compiler, 58, u64::MAX, |_, _, _| Ok(99u32));
        refused.submitted();
        compiler.settle()?;
        refused.check()?;
        assert!(refused.ready());
        assert_eq!(*refused.current(true), 4u32);

        // Dropping the Drawn cancels an in-flight background specialization cooperatively.
        // Returning VariantCancelled via cancel.check()? is an expected skip, not a failure.
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (gate_tx, gate_rx) = std::sync::mpsc::channel();
        let observed_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed_cancel_bg = observed_cancel.clone();
        let dropped = Drawn::after_first_submit(5u32, &compiler, 58, 1024, move |_, _, cancel| {
            let _ = started_tx.send(());
            let _ = gate_rx.recv();
            observed_cancel_bg.store(cancel.is_cancelled(), std::sync::atomic::Ordering::Release);
            cancel.check()?;
            Ok(6u32)
        });
        dropped.submitted();
        started_rx.recv().unwrap();
        drop(dropped);
        let _ = gate_tx.send(());
        compiler.settle()?;
        assert!(observed_cancel.load(std::sync::atomic::Ordering::Acquire));

        // Multiple stages submitted after one frame must queue behind saturated
        // background PathWorker slots, chain cleanly on retirement without a
        // second submit, and skip dropped queued stages.
        let slots = vork_limits::compiler::MAX_BACKGROUND_PATH_WORKERS;
        let blockers_started = std::sync::Arc::new(std::sync::Barrier::new(slots + 1));
        let blockers_release = std::sync::Arc::new(std::sync::Barrier::new(slots + 1));
        let mut blockers = Vec::with_capacity(slots);
        for i in 0..slots {
            let blockers_started = blockers_started.clone();
            let blockers_release = blockers_release.clone();
            let blocker = Drawn::after_first_submit(10u32 + i as u32, &compiler, 58, 1024, move |_, _permit, _| {
                blockers_started.wait();
                blockers_release.wait();
                Ok(11u32 + i as u32)
            });
            blocker.submitted();
            blockers.push(blocker);
        }
        blockers_started.wait();

        let cancelled_ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancelled_ran_bg = cancelled_ran.clone();
        let skipped = Drawn::after_first_submit(20u32, &compiler, 2, 1024, move |_, _, _| {
            cancelled_ran_bg.store(true, std::sync::atomic::Ordering::Release);
            Ok(21u32)
        });
        let third = Drawn::after_first_submit(30u32, &compiler, 12, 1024, |_, _, _| Ok(31u32));
        skipped.submitted();
        third.submitted();
        assert!(skipped.is_deferred_queued(), "skipped stage must wait when all PathWorker slots are busy");
        assert!(third.is_deferred_queued(), "third stage must wait when all PathWorker slots are busy");
        // Dropping `skipped` while queued prevents it from ever running.
        drop(skipped);
        blockers_release.wait();
        compiler.settle()?;
        assert!(blockers.iter().enumerate().all(|(i, b)| b.ready() && *b.current(true) == 11u32 + i as u32));
        assert!(!cancelled_ran.load(std::sync::atomic::Ordering::Acquire), "dropped queued stage must not run");
        assert!(third.ready() && *third.current(true) == 31u32, "queued stage must chain after blockers finish");

        // A build failure must surface through both Drawn::check() and Compiler::settle().
        let failing_compiler = Compiler::new(
            &device,
            None,
            Known::load(dir.path().join("keys-fail.entry"), false),
            Blob::LedgerOnly,
        );
        let failed = Drawn::after_first_submit(3u32, &failing_compiler, 58, 1024, |_, _, _| {
            anyhow::bail!("synthetic specialization failure")
        });
        failed.submitted();
        let settle_err = failing_compiler
            .settle()
            .expect_err("non-cancellation background specialization error must fail settle");
        assert!(
            format!("{settle_err:#}").contains("synthetic specialization failure"),
            "unexpected settle error: {settle_err:#}"
        );
        let check_err = failed
            .check()
            .expect_err("non-cancellation background specialization error must surface in check()");
        assert!(check_err.chain().any(|cause| cause.is::<DeferredShaderError>()));
        assert!(
            format!("{check_err:#}").contains("synthetic specialization failure"),
            "unexpected check error: {check_err:#}"
        );
        assert!(failed.ready());
        assert_eq!(*failed.current(true), 3u32);

        // A real (non-cancellation) build failure after the Drawn is dropped must still
        // surface on Compiler::settle() rather than being silently swallowed.
        let dropped_fail_compiler = Compiler::new(
            &device,
            None,
            Known::load(dir.path().join("keys-drop-fail.entry"), false),
            Blob::LedgerOnly,
        );
        let (fail_started_tx, fail_started_rx) = std::sync::mpsc::channel();
        let (fail_gate_tx, fail_gate_rx) = std::sync::mpsc::channel();
        let dropped_failed = Drawn::after_first_submit(6u32, &dropped_fail_compiler, 58, 1024, move |_, _, _| {
            let _ = fail_started_tx.send(());
            let _ = fail_gate_rx.recv();
            anyhow::bail!("synthetic driver error after drop")
        });
        dropped_failed.submitted();
        fail_started_rx.recv().unwrap();
        drop(dropped_failed);
        let _ = fail_gate_tx.send(());
        let drop_settle_err = dropped_fail_compiler
            .settle()
            .expect_err("real background error after Drawn drop must still fail settle");
        assert!(
            format!("{drop_settle_err:#}").contains("synthetic driver error after drop"),
            "unexpected settle error: {drop_settle_err:#}"
        );
        Ok(())
    }

    #[test]
    fn after_first_submit_wakes_independent_compiler_without_second_submit() -> Result<()> {
        let _serial = PATH_ADMISSION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (device, _) = wgpu::Device::noop(&Default::default());
        let dir = tempfile::tempdir()?;
        let compiler_a = Compiler::new(
            &device,
            None,
            Known::load(dir.path().join("a.entry"), false),
            Blob::LedgerOnly,
        );
        let compiler_b = Compiler::new(
            &device,
            None,
            Known::load(dir.path().join("b.entry"), false),
            Blob::LedgerOnly,
        );
        let slots = vork_limits::compiler::MAX_BACKGROUND_PATH_WORKERS;
        let started = std::sync::Arc::new(std::sync::Barrier::new(slots + 1));
        let release = std::sync::Arc::new(std::sync::Barrier::new(slots + 1));
        let mut blockers = Vec::with_capacity(slots);
        for i in 0..slots {
            let started = started.clone();
            let release = release.clone();
            let blocker = Drawn::after_first_submit(i as u32, &compiler_a, 58, 1024, move |_, _permit, _| {
                started.wait();
                release.wait();
                Ok((i + 100) as u32)
            });
            blocker.submitted();
            blockers.push(blocker);
        }
        started.wait();

        let cancelled_ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancelled_ran_bg = cancelled_ran.clone();
        let skipped_b = Drawn::after_first_submit(20u32, &compiler_b, 2, 1024, move |_, _, _| {
            cancelled_ran_bg.store(true, std::sync::atomic::Ordering::Release);
            Ok(21u32)
        });
        let from_b = Drawn::after_first_submit(30u32, &compiler_b, 12, 1024, |_, _, _| Ok(31u32));
        let too_large_b = Drawn::after_first_submit(40u32, &compiler_b, 58, u64::MAX, |_, _, _| Ok(41u32));

        skipped_b.submitted();
        from_b.submitted();
        too_large_b.submitted();
        assert!(skipped_b.is_deferred_queued());
        assert!(from_b.is_deferred_queued());
        assert!(too_large_b.is_deferred_queued());
        {
            let pending = compiler_b.pending.0.lock().unwrap();
            assert_eq!(pending.workers, 0);
            assert_eq!(pending.deferred, 3);
        }

        // Dropping a queued job on compiler B cancels it immediately.
        drop(skipped_b);
        assert_eq!(compiler_b.pending.0.lock().unwrap().deferred, 2);

        // Start settling compiler B BEFORE compiler A releases its workers;
        // compiler B must wait for its queued work rather than returning early.
        let settle_b_compiler = compiler_b.clone();
        let (settle_b_tx, settle_b_rx) = std::sync::mpsc::channel();
        let settle_b_thread = std::thread::spawn(move || {
            let result = settle_b_compiler.settle();
            let _ = settle_b_tx.send(result);
        });
        assert!(
            settle_b_rx.recv_timeout(std::time::Duration::from_millis(25)).is_err(),
            "compiler B settle must wait while deferred work is queued behind compiler A"
        );

        release.wait();
        settle_b_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("compiler B settle timed out after compiler A retired")?;
        settle_b_thread.join().unwrap();
        compiler_a.settle()?;

        assert!(!cancelled_ran.load(std::sync::atomic::Ordering::Acquire));
        assert!(from_b.ready() && *from_b.current(true) == 31u32);
        assert!(too_large_b.ready() && *too_large_b.current(true) == 40u32);
        Ok(())
    }

    #[test]
    fn after_first_submit_barrier_retire_during_submit_never_loses_wakeup() -> Result<()> {
        let _serial = PATH_ADMISSION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (device, _) = wgpu::Device::noop(&Default::default());
        let dir = tempfile::tempdir()?;
        let compiler_a = Compiler::new(
            &device,
            None,
            Known::load(dir.path().join("race-a.entry"), false),
            Blob::LedgerOnly,
        );
        let compiler_b = Compiler::new(
            &device,
            None,
            Known::load(dir.path().join("race-b.entry"), false),
            Blob::LedgerOnly,
        );
        let slots = vork_limits::compiler::MAX_BACKGROUND_PATH_WORKERS;
        let submitters = 6usize;

        for round in 0..24u32 {
            let started = std::sync::Arc::new(std::sync::Barrier::new(slots + 1));
            let race = std::sync::Arc::new(std::sync::Barrier::new(slots + submitters));
            let mut blockers = Vec::with_capacity(slots);
            for i in 0..slots {
                let started = started.clone();
                let race = race.clone();
                let blocker = Drawn::after_first_submit(i as u32, &compiler_a, 58, 1024, move |_, _permit, _| {
                    started.wait();
                    race.wait();
                    Ok(100 + i as u32)
                });
                blocker.submitted();
                blockers.push(blocker);
            }
            started.wait();

            let mut deferred = Vec::with_capacity(submitters);
            let mut threads = Vec::with_capacity(submitters);
            for i in 0..submitters {
                let compiler = if i % 2 == 0 { &compiler_a } else { &compiler_b };
                let expected = 1000 + round * 10 + i as u32;
                let drawn = Drawn::after_first_submit(i as u32, compiler, 12, 1024, move |_, _, _| Ok(expected));
                let submit_drawn = drawn.clone();
                let race = race.clone();
                threads.push(std::thread::spawn(move || {
                    race.wait();
                    submit_drawn.submitted();
                }));
                deferred.push((drawn, expected));
            }
            for thread in threads {
                thread.join().unwrap();
            }
            compiler_a.settle()?;
            compiler_b.settle()?;
            for (drawn, expected) in deferred {
                assert!(
                    drawn.ready() && *drawn.current(true) == expected,
                    "round {round}: deferred specialization lost wakeup during concurrent retirement"
                );
            }
        }
        Ok(())
    }
}

#[test]
fn geometry_publication_between_views() {
    let layout = crate::geometry::VertexLayout {
        points: false, deform: false, tangent: false, uv: [0; 2],
        color: false, custom: 0, stored_custom: 0,
    };
    for role in [
        Role::ProgramCoverage { program: 0, stage: CoverageStage::Depth },
        Role::ProgramCoverage { program: 0, stage: CoverageStage::Visibility },
        Role::ProgramControls { program: 0, features: 0, transparent: false },
        Role::ProgramControls { program: 0, features: 0, transparent: true },
    ] {
        let key = (layout, role);
        let variant = std::sync::Arc::new(std::sync::OnceLock::new());
        let pipeline = Drawn {
            variant: variant.clone(), fallback: Some(1u32), deferred: true,
            provisional: true, outcome: None, after_submit: None,
        };
        let pipelines = std::collections::HashMap::from([(key, pipeline)]);
        let frame = GeometrySnapshot::capture(&pipelines);
        assert!(!frame.stale(&pipelines));
        assert_eq!(*frame.current(&pipelines, key), 1);
        variant.set(2).unwrap();
        assert_eq!(*frame.current(&pipelines, key), 1);
        assert!(frame.stale(&pipelines));
        let next = GeometrySnapshot::capture(&pipelines);
        assert_eq!(*next.current(&pipelines, key), 2);
        assert!(!next.stale(&pipelines));
    }
}

#[cfg(all(test, vork_private_tests))]
#[test]
#[ignore = "requires supported GPU and pinned Slang"]
fn geometry_promotion_replays_retained_captures() -> Result<()> {
    let renderer = crate::test_renderer()?;
    let mut input: serde_json::Value = vork_scene::v2::from_test_str(include_str!(
        "../../../scenes/render-image-monitor.json"
    ))?;
    input["animation"] = serde_json::json!([]);
    input["render"]["resolution"] = serde_json::json!([64,64]);
    input["render"]["settings"]["samples"] = 1.into();
    // The subject emits its own light. Exclude the shadow producer so the
    // only publication between submissions is the coverage pipeline.
    for node in input["nodes"].as_array_mut().unwrap() {
        if let Some(children) = node.get_mut("children").and_then(serde_json::Value::as_array_mut) {
            children.retain(|child| child["type"] != "light");
        }
    }
    for image in input["images"].as_object_mut().unwrap().values_mut() {
        image["render"]["resolution"] = serde_json::json!([48,32]);
    }
    let base = std::path::Path::new(".");
    input["materials"]["subject"] = serde_json::json!({"program":{"source":
        "struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) {
            Closure c = {}; c.geometry_opacity = step(0., ctx.POSITION.y);
            c.emission_color = float3(0.,1.,0.); c.emission_luminance = 2.; return c;
        }"}});
    let installed = &mut renderer.install(crate::test_scene(input, base)?, base)?;
    // Delay publication of the subject's actual coverage programs until
    // both slots have submitted with the same opaque stand-ins.
    let mut publications = Vec::new();
    for (&key, pipeline) in &mut installed.geometry_pipelines {
        if !matches!(key.1, Role::ProgramCoverage { .. }) { continue; }
        let fallback = installed.pipelines.geometry_provisional_fallback(key).unwrap();
        let recipe = installed.pipelines.geometry_recipe(fallback);
        let opaque = installed.pipelines.compile_geometry(&renderer.compiler, &recipe)?;
        let variant = std::sync::Arc::new(OnceLock::new());
        publications.push((variant.clone(), pipeline.current(true).clone()));
        *pipeline = Drawn {
            variant, fallback: Some(opaque), deferred: true,
            provisional: true, outcome: None, after_submit: None,
        };
    }
    assert!(!publications.is_empty());
    let mut slot = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
    let mut other = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
    let submit = |slot: &mut crate::FrameSlot| -> Result<_> {
        slot.submit(installed, &renderer, 0.)?;
        let output = slot.collect(&renderer)?;
        let revision = installed.transients.submit.lock().unwrap().image_revision;
        Ok((revision, output.rgba))
    };
    assert!(!installed.plan.effects.image_feedback);
    let initial = submit(&mut slot)?;
    assert_eq!(submit(&mut other)?.0, initial.0);
    for (variant, pipeline) in publications {
        variant.set(pipeline).unwrap();
    }
    let refreshed = submit(&mut slot)?;
    assert!(refreshed.0 > initial.0, "promoted geometry must republish static captures");
    assert_ne!(refreshed.1, initial.1);
    assert_eq!(submit(&mut other)?.0, refreshed.0);
    Ok(())
}
