//! A kept-alive worker: one device, one open document, and an installation that
//! survives edits proven not to change installed facts.
//!
//! The worker owns what a fresh process would redo: the `Renderer` (device,
//! pipeline caches, compiler) and the current document's `InstalledScene`. Each
//! request renders through the ordinary shot pipeline, which checks the delivery
//! shape and resolved settings itself (`Shot::render_session`). Editing is
//! resend-and-compare: `open` again with the whole document, and the worker
//! compares it with the open one. A changed light energy/colour or static leaf
//! camera placement updates its installed records. Static surface inputs can also
//! update when the resource bindings and derived transport decisions still match.
//!
//! A 2D canvas's installation is its document and GPU side (`canvas::Kept`): the
//! same document renders again without setup, and compatible edits update its rows.
use std::io::Write as _;
mod published_files;
mod topology;
mod rebind;
use crate::asset_revision::FileVersion;
#[cfg(test)]
use crate::asset_revision::file_versions;
use published_files::PublishedFiles;
use moda_text::degraded::FontInputs;
use super::{SessionRenderer, Installation, RetainedState, Shot};
use crate::{InstalledScene, Renderer};
use anyhow::{Context, Result};
use std::{path::{Path, PathBuf}, sync::Arc, time::Instant};
use vork_scene::{Node, NodeKind, Scene};

/// What an `open` kept, or how a render obtained its installation. The receipt
/// key is `REUSE_KEY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reuse {
    /// The retained installation is kept as it is, or the output needs no installation.
    Reused,
    /// The retained installation, with changed values written into it.
    Updated,
    /// The installation was dropped (or none was retained); the next render installs on the retained device.
    Reinstalled,
    /// An edited revision needed a new installation.
    Reloaded,
    /// Open switched to a different scene source.
    Replaced,
    /// A program change required a new installation and ran Slang code generation during open.
    Recompiled,
}
impl Reuse {
    pub fn name(self) -> &'static str {
        match self {
            Self::Reused => "reused",
            Self::Updated => "updated",
            Self::Reinstalled => "reinstalled",
            Self::Reloaded => "reloaded",
            Self::Replaced => "replaced",
            Self::Recompiled => "recompiled",
        }
    }
}
/// The receipt field carrying a `Reuse` name, in `open` and `render` replies.
/// Named here once (Choice 9: `reuse`).
pub const REUSE_KEY: &str = "reuse";

/// The whole document an `open` installs: a file, or an in-memory document with
/// the directory its relative files resolve against.
pub enum Source<'a> {
    File(&'a Path),
    Document { document: serde_json::Value, base: &'a Path },
}

/// What an `open` did.
#[derive(Clone, Debug, PartialEq)]
pub struct Opened {
    pub revision: u64,
    pub reuse: Reuse,
    /// Authored paths that differ from the previous document, in the
    /// animation-track grammar (`["nodes","key","energy"]`), with a number for an
    /// unnamed list position and `["file", relative]` for a changed external file.
    pub changed: Vec<serde_json::Value>,
    pub preparation: serde_json::Value,
}

pub struct Worker {
    exposure_generation: u64,
    has_prefix: bool,
    progressive_slot: Option<Box<crate::FrameSlot>>,
    loss: crate::failure::SessionLoss,
    renderer: Option<Arc<SessionRenderer>>,
    open: Option<Open>,
    /// Installations renders have drawn from.
    installs: u64,
    /// The last render's options: a candidate is prepared under their delivery
    /// identity so the next render draws from it without installing again, and
    /// source admission at open reports in the one-shot loader's words, which
    /// name that render's profile.
    template: Option<Shot>,
    realtime: crate::realtime::Controller,
}
struct Open {
    reader: std::cell::OnceCell<crate::ask::Reader>,
    /// The last successful input publication, independent of device lifetime.
    sources: RevisionSources,
    path: PathBuf,
    base: PathBuf,
    /// The authored document as last opened.
    document: Arc<serde_json::Value>,
    /// The document decoded (std-expanded) for comparison and dependency tracking.
    decoded: Decoded,
    revision: u64,
    rejected_inputs: Option<blake3::Hash>,
    installed: Option<Installed>,
    // One inactive world from this exact publication. Its profile selects a
    // candidate only; shot still checks the complete delivery identity.
    inactive: Option<(vork_scene::Settings, Installed)>,
}
#[derive(Clone, Default)]
struct RevisionSources {
    host: vork_inputs::Receipt,
    assets: vork_inputs::Receipt,
    painted_sequences: vork_inputs::Receipt,
    fonts: FontInputs,
    compiler: Option<crate::programs::session_inputs::Capture>,
    /// Installation identity, available only when admission can prove it complete.
    reusable: Option<Arc<[(PathBuf, FileVersion)]>>,
    /// A successful installation may substitute for a missing input. The
    /// asset receipt rechecks the absence before repeating that substitution.
    absent: std::collections::BTreeMap<PathBuf, vork_inputs::ReadError>,
    published: Arc<PublishedFiles>,
}
/// Keep dependency witnesses, never the published media or GPU installation.
pub(crate) struct PreviewInputs {
    digest: blake3::Hash,
    omissions: vork_scene::v2::DeliveryOmissions,
    base: PathBuf,
    assets: vork_inputs::Receipt,
    host: vork_inputs::Receipt,
    fonts: FontInputs,
    compiler: Option<crate::programs::session_inputs::Capture>,
    settings: vork_scene::Settings,
}

impl PreviewInputs {
    pub(crate) fn matches(&self, next: &Self, same_revision: bool) -> bool {
        self.digest == next.digest && self.omissions == next.omissions && self.base == next.base && self.settings == next.settings
            && self.assets.same(&next.assets) && self.fonts.same(&next.fonts)
            && (same_revision && self.host.same_owner(&next.host) || self.host.valid())
            && self.compiler.as_ref().is_none_or(|prior|
                next.compiler.as_ref().is_some_and(|active| Arc::ptr_eq(active, prior))
                    || prior.lock().unwrap().valid())
    }
}

/// The typed value and the observations that produced it have one lifetime.
#[derive(Clone)]
pub(super) struct Decoded {
    scene: Arc<Scene>,
    // A picture without an override needs the same selection on every look.
    default_camera_check: Arc<std::sync::OnceLock<Result<(), String>>>,
    // Share the last successful preflight across requests for this typed revision.
    validated_overrides: Arc<std::sync::Mutex<Option<(crate::canvas::LookOverrides, bool)>>>,
    digest: blake3::Hash,
    // A file's source locations belong to its original bytes, even after a
    // later expansion refresh. In-memory documents have canonical locations.
    file_bytes: Option<Arc<Vec<u8>>>,
    // Expansion also derives media reads from Slang. A typed document is
    // current only while both the expansion files and that reflection agree.
    expansion: crate::programs::session_inputs::Capture,
}

impl Decoded {
    #[cfg(test)]
    fn new(document: &serde_json::Value, path: &Path, file_bytes: Option<Arc<Vec<u8>>>) -> Result<Self> {
        Self::with_erosion(document, path, file_bytes, None)
    }

    fn with_erosion(document: &serde_json::Value, path: &Path, file_bytes: Option<Arc<Vec<u8>>>,
        erosion: Option<&crate::terrain_erosion::ErosionDevice<'_>>) -> Result<Self> {
        let host = vork_inputs::Receipt::default();
        let _host = host.enter();
        let expansion = crate::programs::session_inputs::Capture::default();
        let _compiler = crate::programs::session_inputs::enter(Some(expansion.clone()));
        profile_span!(_profile, "request_decode_validate");
        let canonical;
        let authored = match &file_bytes {
            Some(bytes) => bytes.as_slice(),
            None => { canonical = serde_json::value_to_vec(document)?; &canonical }
        };
        let scene = crate::decode_scene_value(authored, path, || Ok(document.clone()), erosion)
            .with_context(|| format!("load scene {}", path.display())).map_err(crate::failure::scene)?;
        // Identity hashes the stored form: generated columns by their content names.
        let digest = crate::identity::digest::<vork_scene::v2::SceneFields>(&scene)?;
        Ok(Self { digest, scene: Arc::new(scene),
            default_camera_check: Default::default(), validated_overrides: Default::default(), file_bytes, expansion })
    }
    fn current(&self) -> bool { self.expansion.lock().unwrap().valid() }
    fn host_inputs(&self) -> vork_inputs::Receipt { self.expansion.lock().unwrap().host.fork() }

    fn default_camera(&self) -> std::result::Result<(), &str> {
        self.default_camera_check.get_or_init(|| {
            #[cfg(test)]
            DEFAULT_CAMERA_CHECKS.with(|checks| checks.set(checks.get() + 1));
            self.scene.validate_default_camera().map_err(|error| error.to_string())
        }).as_ref().map(|_| ()).map_err(String::as_str)
    }

    pub(super) fn validate_overrides(&self, call: &vork_scene::CallOverrides,
        defaults: vork_scene::v2::DeliveryDefaults, delivery: Option<[u32; 2]>, audio_only: bool, view: bool) -> Result<()> {
        if !audio_only && call.camera.is_none() && !view {
            self.default_camera().map_err(|error| crate::failure::scene(anyhow::anyhow!("{error}")))?;
        }
        let key = (crate::canvas::LookOverrides::new(call, defaults, delivery), audio_only);
        let mut validated = self.validated_overrides.lock().unwrap();
        if *validated != Some(key) {
            super::effective_scene(self.scene.clone(), call, defaults, delivery, audio_only, false, true)?;
            *validated = Some(key);
        }
        Ok(())
    }
}

#[cfg(test)]
thread_local! {
    static DEFAULT_CAMERA_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A shot materializes a private scene only when its call needs to rewrite or install it.
pub(super) struct SessionInput<'a> {
    pub(super) base: &'a Path,
    scene: &'a Arc<Scene>,
    sources: &'a RevisionSources,
    pub(super) published_canvas: bool,
    pub(super) camera_validated: bool,
    pub(super) world_look: Option<&'a mut Option<super::AdmittedLook>>,
}
impl SessionInput<'_> {
    pub(super) fn scene(&self) -> Result<Arc<Scene>> {
        self.sources.published.install_scene(self.scene, self.base, self.sources.reusable.as_deref())
    }

    pub(super) fn authored_camera(&self) -> Option<&str> {
        self.scene.render.camera.as_deref()
    }

    pub(super) fn admitted_files(&self) -> Option<Arc<[(PathBuf, FileVersion)]>> {
        self.sources.reusable.clone()
    }
}
/// What an installation holds on the device.
enum Kept {
    /// A 3D scene, with the delivery identity it was installed under.
    World(Box<InstalledScene>, String),
    /// A 2D canvas's document and GPU side; it carries its own identity.
    Canvas(Box<crate::canvas::Kept>),
}
#[derive(Default)]
struct Prepared {
    installed: Option<Installed>,
    install_ms: Option<f64>,
    updated: bool,
}

struct Installed {
    kept: Kept,
    world_look: Option<super::AdmittedLook>,
    /// Whether `installs` has counted it (a render drew from it).
    counted: bool,
}

/// Own the inactive world through the incoming render's peak allocations.
struct InactiveInstallation<T> {
    slot: Arc<std::sync::Mutex<Option<T>>>,
    _registration: crate::residency::Registration,
}
impl<T: Send + 'static> InactiveInstallation<T> {
    fn new(value:T, ledger:&Arc<crate::residency::Ledger>) -> Self {
        let slot=Arc::new(std::sync::Mutex::new(Some(value)));
        let owner=slot.clone();
        let registration=ledger.register(move || owner.lock().unwrap().take().is_some());
        Self {slot,_registration:registration}
    }
    fn take(self) -> Option<T> { self.slot.lock().unwrap().take() }
}

#[test]
fn inactive_profile_yields_only_when_incoming_allocation_needs_capacity() {
    let ledger=Arc::new(crate::residency::Ledger::default());
    for incoming in [10,11] {
        let held=Arc::new(());
        let inactive=InactiveInstallation::new(held.clone(),&ledger);
        let allocate=|| {
            let used=if Arc::strong_count(&held)>1 {6} else {0};
            (used+incoming<=16).then_some(()).ok_or(())
        };
        ledger.retry(allocate,|_|true,||Ok(())).unwrap();
        assert_eq!(inactive.take().is_some(),incoming==10);
    }
}

impl Default for Worker {
    fn default() -> Self { Self::new() }
}
impl Worker {
    pub fn new() -> Self { Self { exposure_generation: 0, has_prefix: false, progressive_slot: None, loss: Default::default(), renderer: None, open: None, installs: 0, template: None, realtime: Default::default() } }
    #[doc(hidden)]
    pub fn native_catalogue_cache(&self) -> Option<&Path> {
        self.renderer.as_ref()?.native_catalogue_cache()
    }

    pub fn delivery_scene(&self) -> Option<super::DeliveryScene> {
        self.open.as_ref().map(|open| super::DeliveryScene::for_read_ahead(
            &open.decoded.scene, open.decoded.default_camera().is_err()))
    }

    /// Changes when a new output or revision is published, or a continuation takes the retained frame.
    pub fn exposure_generation(&self) -> u64 { self.exposure_generation }
    pub fn gpu_loss(&self) -> &crate::failure::SessionLoss { &self.loss }
    /// Installations renders have drawn from.
    pub fn installs(&self) -> u64 { self.installs }
    pub fn revision(&self) -> Option<u64> { self.open.as_ref().map(|open| open.revision) }

    /// Read values from the last successful open without rendering or changing its revision.
    /// A simulated buffer reads back on this session's device when it has one.
    pub fn ask(&self, questions: &serde_json::Value) -> Result<serde_json::Value> {
        let open = self.open.as_ref().context("ask requires an open scene; open a scene first").context(crate::failure::FailureKind::NoOpenScene)?;
        let _fonts = open.sources.fonts.enter();
        let _host = open.sources.host.enter();
        let programs = open.sources.compiler.as_ref().filter(|_| !open.decoded.scene.programs.is_empty())
            .map(|inputs| inputs.lock().unwrap().revision());
        let _programs = programs.as_ref().map(vork_slang::RevisionFiles::enter);
        if open.reader.get().is_none() {
            let resources = open.sources.published.query_scene(&open.decoded.scene, &open.base, open.sources.reusable.is_some()).map_err(crate::failure::scene)?;
            let reader = crate::ask::Reader::new(open.decoded.scene.clone(), &open.base, open.sources.published.media.pins(), Some(resources));
            let _ = open.reader.set(reader);
        }
        open.reader.get().unwrap().ask(questions, self.renderer.as_deref().map(|r| &**r))
            .map_err(crate::failure::scene)
    }

    /// Validate and publish a whole document. After a successful render, prepare
    /// changed installed facts under its delivery settings before publishing.
    pub fn open(&mut self, source: Source) -> Result<Opened> {
        self.loss.check()?;
        let result = self.open_candidate(source);
        let result = crate::failure::after_gpu(&self.loss, result);
        if result.is_err() && let Some(open) = &mut self.open {
            if open.rejected_inputs.is_none_or(|stamp| open.sources.live_stamp() != stamp) {
                open.rejected_inputs = open.sources.rejected_stamp();
            }
        }
        result
    }

    fn open_candidate(&mut self, source: Source) -> Result<Opened> {
        let start = Instant::now();
        let mut phase = crate::timing::open_phases();
        let host = vork_inputs::Receipt::default();
        let _host = host.enter();
        let host_current = self.open.as_ref().is_none_or(|open| open.sources.host_current());
        let (path, base, document, file_bytes) = match source {
            Source::File(path) => {
                let bytes = std::fs::read(path).with_context(|| format!("load scene {}", path.display()))?;
                let document = match &self.open {
                    Some(open) if open.path.as_os_str() == path.as_os_str()
                        && open.decoded.file_bytes.as_deref() == Some(&bytes) => open.document.clone(),
                    _ => Arc::new(vork_scene::v2::diagnostics::read_document(&bytes).map_err(crate::failure::scene)
                        .with_context(|| format!("load scene {}", path.display()))?),
                };
                let base = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).to_path_buf();
                (path.to_path_buf(), base, document, Some(Arc::new(bytes)))
            }
            Source::Document { document, base } => (base.join("(document)"), base.to_path_buf(), Arc::new(document), None),
        };
        let fonts = self.open.as_ref().map(|open| open.sources.fonts.refreshed()).unwrap_or_default();
        let _fonts = fonts.enter();
        // Expansion consumes authored inputs to produce scene data.
        let decoded_current = self.open.as_ref().is_none_or(|open| open.decoded.current());
        let erosion = crate::terrain_erosion::ErosionDevice::new(self.renderer.as_deref().map(|r| &**r), crate::DeviceNeeds::ALL, self.loss.clone());
        let decoded = match &self.open {
            Some(open) if open.path.as_os_str() == path.as_os_str()
                && match (&open.decoded.file_bytes, &file_bytes) {
                    (Some(_), Some(_)) => Arc::ptr_eq(&open.document, &document),
                    (None, None) => open.document == document,
                    _ => false,
                }
                && open.sources.fonts.same(&fonts) && decoded_current => open.decoded.clone(),
            _ => Decoded::with_erosion(&document, &path, file_bytes, Some(&erosion))?,
        };
        let expansion_renderer = erosion.into_opened();
        phase("decode document and check previous receipt");
        let scene = decoded.scene.as_ref();
        let _compiler_scope = compiler_scope(scene);
        // The one-shot loader's source admission, before any file is read for
        // hashing or any device work: the same errors, in the same words.
        let media = self.open.as_ref().map(|open| open.sources.published.media.next()).unwrap_or_default();
        let checked = if self.open.as_ref().is_some_and(|open| Arc::ptr_eq(&open.decoded.scene, &decoded.scene)) {
            Ok(())
        } else { crate::validate_revision(scene) };
        // Published aliases and installation notices carry the author's directory spelling.
        let previous = self.open.as_ref().filter(|open| host_current && open.base.as_os_str() == base.as_os_str())
            .map(|open| &open.sources);
        let mut capture = published_files::Capture::new(decoded.host_inputs(), previous);
        let inputs = crate::validate_inspected_sources(scene, &base, checked, || capture.inspect(scene, &base, &media))
            .with_context(|| format!("load scene {}", path.display()))?;
        phase("validate and inspect dependencies");
        let sources = RevisionSources::capture(scene, &base, inputs, &media, capture)?;
        phase("capture source versions");
        let files = &sources.reusable;
        let mut changed = Vec::new();
        let mut planned = Vec::new();
        let mut reuse = Reuse::Reinstalled;
        let mut updates = None;
        let mut same_canvas_sources = false;
        if let Some(open) = &self.open {
            if !Arc::ptr_eq(&decoded.scene, &open.decoded.scene) {
                diff(&open.document, &document, &mut Vec::new(), &mut changed);
            }
            // Dependencies that cannot be enumerated are never known to be the same.
            let same_files = decoded_current && host_current && open.sources.fonts.same(&fonts) && sources.same_files(&open.sources);
            if !same_files && let (Some(before), Some(after)) = (&open.sources.reusable, files) {
                for file in changed_file_versions(before, after) {
                    let relative = file.strip_prefix(&base).unwrap_or(file);
                    changed.push(serde_json::json!(["file", relative.to_string_lossy()]));
                }
            }
            let identical = same_files && open.decoded.digest == decoded.digest
                && open.decoded.scene.omitted_delivery() == decoded.scene.omitted_delivery();
            // Normalized equality includes omissions that affect profile delivery.
            // Terrain nothing draws and node extras are outside the digest: the
            // installation is still reusable, but a change to them is an authored
            // change to report.
            if identical && open.decoded.scene.deferred_geometry == decoded.scene.deferred_geometry { changed.retain(node_extras); }
            // Extras install nothing: plan only the other changes.
            planned = changed.iter().filter(|path| !node_extras(path)).cloned().collect();
            let recompile = planned.iter().any(|path| touches_program(path));
            // Only a retained installation can prove a value edit. In particular,
            // camera checks use the views installed for that delivery.
            let same_installed_files = same_files && open.base == base && previous.is_some() && open.sources.compiler_current(&open.decoded.scene);
            // A replacement module or mesh column may change files. Every
            // other installed input must still have its original version.
            let module = if let [change] = planned.as_slice()
                && let Some([table, name, field]) = change.as_array().map(Vec::as_slice)
                && table == "programs" && field == "file" && let Some(name) = name.as_str()
                && let Some(old) = open.decoded.scene.programs.get(name).and_then(|p| p.file.as_ref())
                && let Some(new) = scene.programs.get(name).and_then(|p| p.file.as_ref()) {
                Some((old, new))
            } else { None };
            let column = topology::replacement(&open.decoded.scene, scene, &planned)
                .and_then(|(_,_,old,new)| open.decoded.scene.buffers[old].file.as_ref().zip(scene.buffers[new].file.as_ref()));
            let replaced_file = if let Some((old, new)) = module.or(column)
                && let Some((a, b)) = open.sources.reusable.as_ref().zip(files.as_ref()) {
                let old = base.join(old);
                let new = base.join(new);
                decoded_current && previous.is_some() && open.sources.fonts.same(&fonts)
                    && open.sources.compiler_current(&open.decoded.scene)
                    && sources.absent == open.sources.absent
                    && sources.painted_sequences.same(&open.sources.painted_sequences)
                    && a.iter().filter(|(p, _)| p != &old && p != &new)
                        .eq(b.iter().filter(|(p, _)| p != &old && p != &new))
                    // Either file may also be an image, buffer or compiler
                    // import. Any version seen in both revisions must agree.
                    && [old, new].iter().all(|p| match (a.iter().find(|(path, _)| path == p), b.iter().find(|(path, _)| path == p)) {
                        (Some(left), Some(right)) => left == right,
                        _ => true,
                    })
            } else { false };
            same_canvas_sources = scene.is_canvas() && same_installed_files;
            reuse = match &open.installed {
                Some(_) if same_installed_files && identical => Reuse::Reused,
                #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
                Some(installed) if (same_installed_files || (module.is_some() && replaced_file)) && recompile && !scene.is_canvas() => {
                    match installed.plan_source(&open.decoded.scene, scene, &planned, &base,
                        self.renderer.as_ref().expect("installed device"))? {
                        Some(update) => { updates = Some(update); Reuse::Updated }
                        None => Reuse::Recompiled,
                    }
                }
                Some(installed) if (same_installed_files || (column.is_some() && replaced_file)) && !recompile && !scene.is_canvas() =>
                    match installed.plan(&open.decoded.scene, scene, &planned, &base, &sources.published,
                        self.renderer.as_ref().expect("installed device"))? {
                    ValueEdit::Write(plan) => { updates = Some(plan); Reuse::Updated }
                    ValueEdit::Reinstall(reason) => {
                        if std::env::var_os("VORK_TRACE_OPEN").is_some() {
                            let _ = writeln!(std::io::stderr(), "session reinstall: {reason}");
                        }
                        Reuse::Reinstalled
                    },
                },
                _ if recompile => Reuse::Recompiled,
                _ => Reuse::Reinstalled,
            };
        }
        // Once a render has succeeded, a candidate that changes installed facts is prepared first,
        // under the last render's delivery identity, so a failure here (a program
        // that does not compile, a missing asset, a geometry stage that fails) keeps
        // the previous revision and installation, and a success is the installation
        // the next render draws from. Two installations are alive until publication.
        if host_current && let Some(prior) = &self.open {
            // Both full reuse and row edits may retain readers from the previous install.
            if matches!(reuse, Reuse::Reused | Reuse::Updated) || scene.is_canvas() {
                host.include(&prior.sources.host)?;
            }
        }
        phase("compare revisions and plan updates");
        if !matches!(reuse, Reuse::Reused | Reuse::Updated) && let Some(open) = &mut self.open {
            open.inactive = None;
        }
        let prepared = if matches!(reuse, Reuse::Reused | Reuse::Updated) { Prepared::default() }
            else { self.prepare(self.template.clone().as_ref(), &decoded, &base, &path, files.as_deref(),
                    &sources.published, &sources.published.media, host_current && decoded_current, if same_canvas_sources { &planned } else { &[] })? };
        let Prepared { installed: prepared, install_ms, updated } = prepared;
        if updated { reuse = Reuse::Updated; }
        phase("prepare candidate");
        // Publish. The previous installation is dropped here, after the candidate's.
        let mut sources = sources;
        if reuse == Reuse::Reused && scene.is_canvas() {
            // No compiler ran for an equivalent open. Retain the observations
            // of the graph that actually drew this picture.
            sources.compiler = self.open.as_ref().and_then(|open| open.sources.compiler.clone());
        }
        // Native pipeline workers and the retained world share this receipt. Merge into
        // that owner only after the candidate succeeds. This keeps one file witness per
        // unchanged compiler input across edits, including workers still holding the Arc.
        if let Some(surface) = updates.as_ref().and_then(|updates| updates.source.as_ref()) {
            let observed = surface.compiler.lock().unwrap();
            surface.installed_compiler.lock().unwrap().include(&observed)?;
        }
        let inactive = self.open.as_mut().filter(|prior| reuse == Reuse::Reused
            && Arc::ptr_eq(&decoded.scene, &prior.decoded.scene)
            && sources.published.same_paths(&prior.sources.published))
            .and_then(|prior| prior.inactive.take());
        let replaced = self.open.as_ref().is_some_and(|previous|
            previous.path != path && previous.decoded.file_bytes.is_some() && decoded.file_bytes.is_some());
        let (revision, installed) = match self.open.take() {
            Some(previous) => (previous.revision + 1, match (reuse, previous.installed) {
                (Reuse::Reused, mut installed) => {
                    // A different authored location or set of private paths needs a new look.
                    if let Some(install) = &mut installed
                        && (!Arc::ptr_eq(&decoded.scene, &previous.decoded.scene)
                            || !sources.published.same_paths(&previous.sources.published)) {
                        install.world_look = None;
                    }
                    installed
                },
                (Reuse::Updated, Some(mut installed)) if updates.is_some() => {
                    installed.write(updates.take().expect("planned update"), scene, &self.renderer.as_ref().expect("installed device").uploads);
                    installed.world_look = None;
                    Some(installed)
                }
                _ => prepared,
            }),
            None => (1, prepared),
        };
        sources.host = host;
        if let Some(compiler) = installed.as_ref().and_then(Installed::compiler_inputs) {
            sources.compiler = Some(compiler.clone());
        }
        self.exposure_generation += 1;
        self.has_prefix = false;
        self.progressive_slot = None;
        if self.renderer.is_none() {
            self.renderer = expansion_renderer.map(SessionRenderer::new);
        }
        self.open = Some(Open { path, base, document, decoded, sources, revision, rejected_inputs: None, installed, inactive, reader: Default::default() });
        phase("publish and drop previous install");
        let end = Instant::now();
        let compiler = crate::timing::session_compiler(start, end);
        if reuse == Reuse::Recompiled && compiler["slang_code_generation"]["count"] == 0 {
            reuse = Reuse::Reinstalled;
        }
        if replaced {
            reuse = Reuse::Replaced;
        } else if revision > 1 && reuse == Reuse::Reinstalled {
            reuse = Reuse::Reloaded;
        }
        let preparation = serde_json::json!({
            "revision": revision, "wall_ms": (end - start).as_secs_f64() * 1000.,
            "install_count": usize::from(install_ms.is_some()), "install_ms": install_ms.unwrap_or(0.),
            "compiler": compiler,
        });
        Ok(Opened { revision, reuse, changed, preparation })
    }

    /// A known delivery can be prepared transactionally. Without a usable delivery,
    /// publish the structurally validated sources and let the next shot prepare them.
    fn prepare(&mut self, delivery: Option<&Shot>, decoded: &Decoded, base: &Path, path: &Path,
        files: Option<&[(PathBuf, FileVersion)]>, published: &PublishedFiles, media: &crate::footage::Opened, host_current: bool, canvas_changes: &[serde_json::Value]) -> Result<Prepared> {
        let Some(template) = delivery else { return Ok(Prepared::default()); };
        if !super::view::fits_scene(template.view.as_ref(), decoded.scene.is_canvas()) {
            return Ok(Prepared::default());
        }
        // When the last delivery cannot select a view for the candidate revision,
        // publish its validated sources and let the next render select the camera.
        if decoded.default_camera().is_err()
            && ((template.edit.is_none() && !template.settings.contains_key("camera") && template.view.is_none())
                || (!template.out.is_empty()
                    && template.out.iter().all(|out| super::Destination::of(&out.file) == super::Destination::Audio)))
        {
            return Ok(Prepared::default());
        }
        // A candidate reads its canvases' image files again, as a fresh process would: Moda's image store is
        // the process's and is keyed by path, and a file may have changed since it was read. Any installation
        // can hold a canvas (the document itself, or a canvas picture in a 3D world), so every candidate
        // starts from an empty store. The previous installation stays, and when the candidate fails the
        // store it drew from is put back, so the previous revision renders on from what it had.
        let canvas_update = decoded.scene.is_canvas() && template.edit.is_none()
            && host_current && self.open.as_ref().is_some_and(|open| open.sources.compiler_current(&open.decoded.scene) && open.base.as_os_str() == base.as_os_str() && open.installed.as_ref().is_some_and(|i|
                matches!(i.kept, Kept::Canvas(_)) && open.sources.reusable.as_deref().zip(files).is_some_and(|(previous, files)| {
                    // Snapshots give unchanged static assets the same private paths. Movie revisions are
                    // bound by their own handles and can be replaced independently of the canvas.
                    let static_file = |entry: &&(PathBuf, FileVersion)| !crate::footage::is_media(&entry.0);
                    previous.iter().filter(static_file).eq(files.iter().filter(static_file))
                })));
        let images = if canvas_update { moda_assets::engine_seam::installed() } else { crate::canvas_draw::forget_images() };
        let prepared = self.prepare_candidate(template, decoded, base, path, files, published, media, canvas_update, host_current, canvas_changes);
        if prepared.is_err() { crate::canvas_draw::restore_images(images); }
        prepared
    }

    fn prepare_candidate(&mut self, template: &Shot, decoded: &Decoded, base: &Path, path: &Path,
        files: Option<&[(PathBuf, FileVersion)]>, published: &PublishedFiles, media: &crate::footage::Opened, canvas_update: bool, host_current: bool, canvas_changes: &[serde_json::Value]) -> Result<Prepared> {
        let captured_scene = published.install_scene(&decoded.scene, base, files)?;
        let super::ResolvedCall { profile, mut overrides, settings } =
            template.resolve_call()?;
        // Prefer the candidate's default view. Only borrow the last selector if
        // the candidate needs one, and defer preparation if it no longer resolves.
        if template.edit.is_none() {
            if decoded.default_camera().is_ok() {
                overrides.camera = None;
            } else if let Some(camera) = overrides.camera.as_deref()
                && let Err(error) = crate::camera_program::validate_selection_in(&captured_scene, base, camera, &media.files)
            {
                if error.is::<crate::camera_program::UnknownCamera>() {
                    return Ok(Prepared::default());
                }
                return Err(crate::failure::scene(error));
            }
        }
        let warnings = crate::warnings::Collector::quiet().with_sources(&published.media.files);
        let _warning_scope = warnings.enter();
        let ((scene, _), admission_warnings) = crate::warnings::Notices::capture(||
            super::admit_picture(captured_scene, path, &profile, settings, &overrides, template.resolution,
                template.edit, true, template.edit.is_none(), template.view.is_none(), crate::InputIdentity::Reuse, media)).map_err(crate::failure::scene)?;
        let defaults = profile.delivery_defaults();
        let target = crate::output_device::target(&template.out)?;
        crate::output_device::admit(&scene, &template.out, target).map_err(crate::failure::scene)?;
        let outputs = crate::png_output::Outputs::new(super::resolve_outputs(template.outputs.clone(), &scene.render.aovs)?);
        let paths = template.out.iter().map(|destination| destination.file.clone()).collect::<Vec<_>>();
        // Preparation uses the revised clip's first frame. Only a render
        // request selects a range or a still time for delivery.
        let delivery = super::plan_delivery(&super::DeliveryScene::from_scene(&scene), &paths, &template.outputs,
            None, Some(0), Some(0), template.replies(), template.png_depth, template.exr_codec)?;
        let picture = delivery.picture(&paths, &outputs, template.replies(), template.gpu_only,
            target.png_depth(template.png_depth));
        let video = !picture.video_paths.is_empty();
        let initial_time = delivery.frame_request(0, video);
        let promoted = self.candidate_device(&scene, host_current)?.map(SessionRenderer::new);
        let renderer = promoted.as_ref().or(self.renderer.as_ref()).expect("a candidate has a device");
        let result = (|| -> Result<Prepared> {
            // A canvas: the document and GPU side a render builds before its first frame.
            if scene.is_canvas() {
                let call = crate::canvas::LookOverrides::new(&overrides, defaults, template.resolution);
                if canvas_update && promoted.is_none() {
                    let open = self.open.as_mut().expect("retained canvas");
                    let previous_files = open.sources.reusable.as_ref().expect("retained sources");
                    let previous = &mut open.installed;
                    let installed = previous.as_mut().expect("retained canvas");
                    let Kept::Canvas(canvas) = &mut installed.kept else { unreachable!() };
                    let files = files.expect("proved canvas files");
                    let unchanged = files.iter().filter(|(p, version)| previous_files.binary_search_by(|(f, _)| f.cmp(p))
                        .is_ok_and(|index| previous_files[index].1 == *version)).map(|(p, _)| p.as_path()).collect();
                    if canvas.revise(renderer, scene.clone(), base, call, media, &unchanged, canvas_changes, open.sources.compiler.as_ref())
                        .map_err(crate::failure::scene).with_context(|| format!("update scene {}", path.display()))? {
                        canvas.admission_warnings = admission_warnings;
                        return Ok(Prepared { installed: previous.take(), updated: true, ..Default::default() });
                    }
                }
                if canvas_update { crate::canvas_draw::forget_images(); }
                let previous = self.open.as_ref().filter(|_| canvas_update && promoted.is_none() && !canvas_changes.is_empty());
                let retained = previous.and_then(|open| {
                    let Kept::Canvas(kept) = &open.installed.as_ref()?.kept else { return None };
                    Some(kept.as_ref())
                });
                if retained.is_some() && let Some(prior) = previous.and_then(|open| open.sources.compiler.as_ref())
                    && let Some(current) = crate::programs::session_inputs::current() {
                    current.lock().unwrap().include(&prior.lock().unwrap())?;
                }
                let start = Instant::now();
                let mut kept = crate::canvas::Kept::prepare_revision(renderer, scene, base, call, target, media, retained)
                    .with_context(|| format!("install scene {}", path.display()))?;
                let install_ms = Some(start.elapsed().as_secs_f64() * 1000.);
                let updated = retained.is_some_and(|old| kept.retains_worlds_of(old));
                kept.admission_warnings = admission_warnings;
                if files.is_none() || template.edit.is_some() {
                    drop(kept);
                    renderer.wait(None)?;
                    return Ok(Prepared { install_ms, ..Default::default() });
                };
                let counted = updated && previous.and_then(|open| open.installed.as_ref()).is_some_and(|installed| installed.counted);
                let installed = Some(Installed { kept: Kept::Canvas(Box::new(kept)), world_look: None, counted });
                return Ok(Prepared { installed, install_ms, updated });
            }
            let suppress_camera_cuts = (overrides.camera.is_some() || template.view.is_some()) && super::has_camera_cuts(&scene);
            let pages = self.open.as_ref().and_then(|open| open.installed.as_ref()).and_then(Installed::static_resources).unwrap_or_default();
            let mut plan = super::install_plan(renderer, &scene, picture.install_readback, outputs.light_groups(), outputs.cryptomatte(),
                picture.frames, video || template.gpu_only, initial_time, target, Some(pages), media, suppress_camera_cuts)?;
            #[cfg(test)]
            {
                plan.options.test_blas_triangle_limit = template.test_blas_triangle_limit;
            }
            if template.frame_budget.is_some() {
                plan.options.provisional_shaders = true;
                plan.options.variants = crate::pipelines::VariantCompile::Background;
                plan.requires_pinned = false;
            }
            if files.is_some() && template.edit.is_none() && !plan.options.provisional_shaders {
                plan.options.renderer_arc = Some(renderer.0.clone());
            }
            let world_look = (files.is_some() && template.edit.is_none()
                && template.resolution.is_none_or(|size| size.iter().all(|&n| n > 0)))
                .then(|| super::AdmittedLook::new(scene.clone(), files.map(|files| files.iter().map(|(path, _)| path.clone()).collect()),
                    crate::canvas::LookOverrides::new(&overrides, defaults, template.resolution), admission_warnings));
            let start = Instant::now();
            let mut installed = super::install_requested_world(renderer, scene, base, plan.options, template.view.as_ref())
                .with_context(|| format!("install scene {}", path.display()))?;
            let install_ms = Some(start.elapsed().as_secs_f64() * 1000.);
            super::check_timeline(&installed)?;
            // Dependencies that cannot be enumerated
            // are read again by every render, as a one-shot would: the candidate
            // proved the document installs and is dropped, kept by nothing.
            if files.is_none() || template.edit.is_some() {
                drop(installed);
                renderer.wait(None)?;
                return Ok(Prepared { install_ms, ..Default::default() });
            };
            retain_authored_bindings(&mut installed, &decoded.scene)?;
            let installed = Some(Installed { kept: Kept::World(installed, plan.delivery), world_look, counted: false });
            Ok(Prepared { installed, install_ms, updated: false })
        })();
        // A device failure (lost device, out of memory), in the install or the
        // wait that drops a candidate, leaves no renderer to trust, as after a
        // failed render; ordinary install errors do. On the device opened beside
        // the retained one, it takes only that device.
        if promoted.is_none() && result.as_ref().is_err_and(|error| crate::failure::exit_code(error) == 4) { self.discard_device(); }
        let installed = result?;
        self.promote(promoted);
        Ok(installed)
    }

    /// Make sure a candidate `scene` has a device to be prepared on, by the rule every device is opened by
    /// (`rt::device_needs`, `Renderer::providing`). With no device retained, one is opened and retained. When
    /// the retained device lacks what the scene needs, the device that would replace it is opened beside it and
    /// returned: the retained device and its installation stay until the candidate is proven (`promote`), so
    /// a refused candidate costs the open revision nothing.
    fn candidate_device(&mut self, scene: &Scene, host_current: bool) -> Result<Option<Renderer>> {
        let needs = crate::rt::device_needs(scene).map_err(crate::failure::scene)?;
        if let Some(renderer) = &self.renderer {
            return if renderer.provides(needs) && host_current { Ok(None) } else { renderer.beside(needs).map(Some).map_err(crate::failure::setup) };
        }
        // An installation only exists together with the renderer that made it.
        if let Some(open) = &mut self.open { open.inactive = None; open.installed = None; }
        self.renderer = Some(SessionRenderer::new(Renderer::providing_in(None, needs, self.loss.clone()).map_err(crate::failure::setup)?));
        Ok(None)
    }

    /// A candidate was proven on `promoted`, the device opened beside the retained one: it becomes the
    /// retained device. The installation on the old device goes first, then the old device.
    fn promote(&mut self, promoted: Option<Arc<SessionRenderer>>) {
        let Some(promoted) = promoted else { return };
        if let Some(open) = &mut self.open { open.inactive = None; open.installed = None; }
        self.renderer = Some(promoted);
    }

    /// Drop the device and, with it, the installation; the document and revision stay.
    fn discard_device(&mut self) {
        if let Some(open) = &mut self.open { open.inactive = None; open.installed = None; }
        self.renderer = None;
    }

    /// Render the open document with the shot's options. The shot's `scene` and
    /// `document` are set here. Returns the shot report and how the installation was obtained.
    /// The CLI worker processes one request at a time, so it can own the same
    /// process-wide input snapshot as an identified one-shot command.
    pub fn render_cli(&mut self, shot: Shot) -> Result<(serde_json::Value, Reuse)> {
        if !shot.requests_export() || !shot.out.iter().any(|out| super::mp4_destination(&out.file)) {
            return self.render(shot);
        }
        self.render_measured(|worker| worker.render_export(shot))
    }

    pub fn render(&mut self, shot: Shot) -> Result<(serde_json::Value, Reuse)> {
        self.render_measured(|worker| worker.render_inner(shot))
    }

    fn render_measured(&mut self, render: impl FnOnce(&mut Self) -> Result<(serde_json::Value, Reuse, bool)>)
        -> Result<(serde_json::Value, Reuse)> {
        self.loss.check()?;
        let start = Instant::now();
        let result = render(self);
        let (mut report, reuse, new_install) = crate::failure::after_gpu(&self.loss, result)?;
        let end = Instant::now();
        report["_internal"] = serde_json::json!({
            "revision": self.revision(), "reuse": reuse.name(),
            "install_count": usize::from(new_install),
            "install_ms": if new_install { report["install_ms"].clone() } else { 0.into() },
            "compiler": crate::timing::session_compiler(start, end),
        });
        Ok((report, reuse))
    }

    fn render_export(&mut self, mut shot: Shot) -> Result<(serde_json::Value, Reuse, bool)> {
        let open = self.open.as_ref().context("no scene is open; send open first")
            .context(crate::failure::FailureKind::NoOpenScene)?;
        if open.rejected_inputs.is_some_and(|stamp| open.sources.live_stamp() == stamp) {
            return Err(crate::failure::scene(anyhow::anyhow!(
                "cannot export the held revision after a refused input edit; fix or restore the inputs and open the scene again")));
        }
        shot.scene = open.path.clone();
        // Keep the authored document from open, while reading all of its
        // dependencies through the same export snapshot as a one-shot render.
        shot.document = Some(match &open.decoded.file_bytes {
            Some(bytes) => (**bytes).clone(),
            None => serde_json::value_to_vec(&*open.document)?,
        });
        let renderer = self.renderer.clone().filter(|_| open.sources.host_current());
        let _command = vork_inputs::ExportCommand::enter()?;
        let rendered = shot.render_independent(renderer, self.loss.clone(), crate::warnings::Collector::for_receipt())?;
        let report = rendered.report.clone();
        let new_install = rendered.installation == Installation::New;
        if report["interrupted"] != true {
            self.exposure_generation += 1;
            self.has_prefix = false;
            self.progressive_slot = None;
            self.installs += u64::from(new_install);
        }
        // Preserve an existing preview installation and its device. A first
        // export still warms a device for the next request.
        if self.renderer.is_none() {
            self.renderer = rendered._renderer.clone();
        }
        Ok((report, if new_install { Reuse::Reinstalled } else { Reuse::Reused }, new_install))
    }

    fn render_inner(&mut self, mut shot: Shot) -> Result<(serde_json::Value, Reuse, bool)> {
        #[cfg(feature = "frame-profile")]
        let _profile_event = crate::frame_profile::event("request", shot.frame_start.unwrap_or(0) as u32, shot.at.as_ref().map_or(0., |t| t.as_f32()));
        let open = self.open.as_mut().context("no scene is open; send open first").context(crate::failure::FailureKind::NoOpenScene)?;
        shot.scene = open.path.clone();
        shot.document = None;
        // Ordinary source admission can refuse before touching the device. Cache
        // identity cannot: untracked or unreadable hashes just force installation.
        // An unsupported destination refuses before this request takes or creates the device, and so does
        // a display the open scene cannot encode for: a refusal leaves the device and the installation kept.
        // A caller's rewrite runs later and may change the scene, as it may change its sources below: the
        // shot then admits the rewritten scene itself, where its errors are every rewritten scene's.
        let requested_budget = shot.frame_budget;
        let original_shot_for_template = requested_budget.map(|_| shot.clone());
        let mut call = shot.resolve_call()?;
        let target = crate::output_device::target(&shot.out)?;
        // Replay the publication while the live inputs still match the
        // refused edit. A subsequent edit can be admitted by the next render.
        let rollback = open.rejected_inputs.is_some_and(|stamp| open.sources.live_stamp() == stamp);
        let host_current = rollback || open.sources.host_current();
        let host = if host_current { open.sources.host.fork() } else { Default::default() };
        let _host = host.enter();
        let fonts = if rollback { open.sources.fonts.clone() } else { open.sources.fonts.refreshed() };
        let _fonts = fonts.enter();
        let edited = shot.edit.is_some();
        let replay = open.sources.compiler.as_ref().filter(|_| rollback)
            .map(|inputs| inputs.lock().unwrap().revision());
        let _revision = replay.as_ref().map(vork_slang::RevisionFiles::enter);
        let same_fonts = open.sources.fonts.same(&fonts);
        let decoded_current = rollback || (same_fonts && open.decoded.current());
        let can_reuse = host_current && !edited && decoded_current && open.sources.reusable.is_some();
        let current_sources = can_reuse
            && (rollback || (open.sources.assets.valid()
                && open.sources.published.media.handles_current()
                && open.sources.compiler_current(&open.decoded.scene)));
        let erosion = crate::terrain_erosion::ErosionDevice::new(
            self.renderer.as_deref().map(|r| &**r).filter(|_| host_current), crate::DeviceNeeds::ALL, self.loss.clone());
        let decoded = if decoded_current {
            open.decoded.clone()
        } else {
            let decoded = Decoded::with_erosion(&open.document, &open.path, open.decoded.file_bytes.clone(), Some(&erosion))?;
            // Expansion changed between looks. The shot can skip structural validation
            // only after this new typed document has passed it.
            if let Err(error) = crate::validate_revision(&decoded.scene) {
                crate::validate_inspected_sources(&decoded.scene, &open.base, Err(error), || {
                    crate::inspect_sources(&decoded.scene, &open.base, crate::InputIdentity::Reuse, &open.sources.published.media.next())
                }).with_context(|| format!("load scene {}", open.path.display()))?;
            }
            decoded
        };
        let expansion_renderer = erosion.into_opened();
        let scene = decoded.scene.as_ref();
        let _compiler_scope = compiler_scope(scene);
        if !edited { crate::output_device::admit(scene, &shot.out, target).map_err(crate::failure::scene)?; }
        let delivery = (!edited).then(|| shot.validate_scene_options(super::DeliveryScene::from_scene(scene), Some(&decoded), &call)).transpose()?;
        // Discover the live closure, then bind its versions (including the media
        // handles just opened). Only the shot admits or replays this snapshot.
        let mut discovery_failed = false;
        let sources = if rollback || current_sources {
            open.sources.clone()
        } else {
            let media = open.sources.published.media.next();
            let mut capture = published_files::Capture::new(decoded.host_inputs(), host_current.then_some(&open.sources));
            let inputs = {
                let _scope = crate::warnings::Collector::quiet().enter();
                capture.inspect(scene, &open.base, &media)
            };
            match inputs {
                Ok(_) if edited => RevisionSources::live(&media),
                Ok(inputs) => RevisionSources::capture(scene, &open.base, inputs, &media, capture)?,
                Err(_) => {
                    // Discovery cannot decide what an output (e.g. audio only)
                    // requires. Let ordinary shot admission report the result.
                    discovery_failed = true;
                    RevisionSources::live(&media)
                }
            }
        };
        // A delivery that admitted only part of the scene (e.g. WAV with a
        // missing mesh) cannot replace the last complete query publication.
        let publish = !edited && !rollback && !discovery_failed;
        let files = sources.reusable.as_ref().filter(|_| !edited);
        let same_files = can_reuse && (current_sources || sources.same_files(&open.sources));
        let comparable = same_files && (current_sources || open.sources.compiler_current(&open.decoded.scene));
        // When fast-path handle signals are not yet witnessed (e.g. freshly
        // written media within the timestamp tick or platforms without Unix
        // file signals), capture still proves unchanged assets and reused paths.
        let current = current_sources
            || (comparable
                && (!scene.is_canvas() || sources.same_assets(&open.sources))
                && sources.published.same_paths(&open.sources.published));
        let same_content = decoded_current && open.decoded.digest == decoded.digest
            && open.decoded.scene.omitted_delivery() == decoded.scene.omitted_delivery();
        let same_install = open.installed.is_some() && comparable && same_content;
        if shot.sample_window.is_some_and(|window| window.first > 0) && !(same_install && current) {
            return Err(anyhow::anyhow!("continuation inputs changed; start a new exposure").context(crate::failure::FailureKind::Usage));
        }
        // Apply per-request realtime frame budget after validation (leaving template untouched).
        let mut preview_inputs = None;
        let budgeted_plan = if let Some(budget) = requested_budget {
            let defaults = call.profile.delivery_defaults();
            let effective = defaults.resolve(&call.overrides, scene.omitted_delivery());
            let target_resolution = shot.resolution.or(effective.resolution).unwrap_or(scene.render.resolution);
            let target_samples = call.settings.samples.max(1);
            let raster = call.settings.integrator.raster();
            let path = call.settings.integrator.path();
            let has_secondary = raster.is_some_and(|r| {
                r.fast_gi.is_some()
                    || matches!(r.reflections, vork_scene::Reflections::Auto | vork_scene::Reflections::Ray)
                    || r.probes.is_some()
            }) || (path.is_some() && target_samples > 1);
            let has_denoise = raster.is_some_and(|r| r.denoiser.is_some())
                || path.is_some_and(|p| p.denoiser.is_some());
            let preview_key = crate::realtime::PreviewKey {
                revision: open.revision,
                profile: call.profile.name.clone(),
                target_resolution,
            };
            let pending_before = match &open.installed {
                Some(Installed { kept: Kept::World(world, _), .. }) => world.pending_shaders(),
                _ => 0,
            };
            // Render images preclude retaining the installation, but their
            // scene and asset reads still identify the work of a preview.
            preview_inputs = (!edited && !discovery_failed).then(|| PreviewInputs {
                digest: decoded.digest, omissions: scene.omitted_delivery(), base: open.base.clone(),
                assets: sources.assets.clone(), host: sources.host.clone(),
                fonts: fonts.clone(), compiler: sources.compiler.clone(), settings: call.settings.clone(),
            });
            self.realtime.select(&preview_key, preview_inputs.as_ref());
            let plan = self.realtime.plan(&preview_key, budget, target_samples, has_secondary, has_denoise);
            shot.realtime_overrides = plan.overrides;
            shot.preview_scale = Some(plan.scale);
            let override_samples = plan.samples != target_samples
                || plan.tier != crate::realtime::RealtimeTier::Final;
            if override_samples {
                shot.settings.insert("samples".into(), plan.samples.into());
                call = shot.resolve_call()?;
            }
            Some((budget, preview_key, plan, target_samples, override_samples, pending_before))
        } else {
            None
        };
        let media = sources.published.media.pins();
        fn profile_key(shot: &Shot) -> Result<vork_scene::Settings> {
            let fallback;
            let profile = match &shot.profile {
                Some(profile) => profile,
                None => { fallback = vork_scene::Profile::load(vork_scene::DEFAULT_PROFILE)?; &fallback }
            };
            profile.resolve(&Default::default())
        }
        let requested = call.profile.resolve(&Default::default())?;
        // A seek outside the current certificate can refuse while the worker still
        // owns the installation, provided the new path look uses the same clock.
        if same_install && current
            && let Some(delivery) = &delivery
            && let Some(Installed { kept: Kept::World(world, _), .. }) = &open.installed
            && world.medium_certified_times.is_some()
        {
            shot.validate_retained_exposures(world, scene, delivery, &call, target)?;
        }
        let camera = &call.overrides.camera;
        let camera_validated = !edited && camera.is_some();
        if let Some(camera) = camera.as_deref().filter(|_| camera_validated) {
            crate::camera_program::validate_selection_in(scene, &open.base, camera, &media.files)?;
        }
        let window = shot.sample_window;
        let continuing = window.is_some_and(|w| w.first > 0);
        // A new output can fail after drawing (e.g. MP4 alpha validation).
        // Give it independent GPU state while a delivered prefix can still
        // be continued. Canvas prefixes live inside their installation.
        let staging = self.has_prefix && !continuing;
        let compiler = if scene.is_canvas() && (same_install || rollback) {
            open.sources.begin_canvas_render(crate::programs::session_inputs::current(), staging)?
        } else { crate::programs::session_inputs::current() };
        let _inputs = crate::programs::session_inputs::enter(compiler.clone());
        let previous_key = self.template.as_ref().map(profile_key).transpose()?;
        let renderer = if staging {
            self.renderer.clone()
        } else {
            self.renderer.take_if(|_| !discovery_failed)
        }.filter(|_| host_current);
        let pages = open.installed.as_ref().filter(|_| renderer.is_some() && !staging)
            .and_then(Installed::static_resources).unwrap_or_default();
        // Charge all device usage, including shared pages and driver allocations.
        // Reserve at least half the usable heap for future work and cap the
        // combined working set at 12 GiB whenever an inactive world is held.
        fn within_retention_budget(device: &wgpu::Device) -> bool {
            crate::residency::gpu_usage_headroom(device)
                .is_some_and(|(used, free)| used <= 12 << 30 && used <= free)
        }
        let mut inactive = if staging { None } else { open.inactive.take() };
        let device = renderer.as_ref().map(|r| r.device.clone());
        if !same_install || !current || rollback || scene.is_canvas()
            || !device.as_ref().is_some_and(within_retention_budget) {
            inactive = None;
        } else if !staging && let Some(last) = previous_key && last != requested {
            let resumed = inactive.take().filter(|(name, install)| name == &requested
                && install.compiler_inputs().is_none_or(|inputs| inputs.lock().unwrap().valid()));
            inactive = open.installed.take().map(|install| (last, install));
            open.installed = resumed.map(|(_, install)| install);
        }
        let installed = open.installed.take_if(|_| !staging && !discovery_failed).filter(|_| renderer.is_some());
        let mut previous = installed.filter(|_| same_install);
        let mut world_look = previous.as_mut().and_then(|installed| installed.world_look.take()).filter(|_| current);
        let render_scene = SessionInput { base: &open.base, scene: &decoded.scene, sources: &sources,
            published_canvas: current && scene.is_canvas(),
            camera_validated,
            world_look: (!scene.is_canvas() && files.is_some()).then_some(&mut world_look) };
        let counted = previous.as_ref().is_none_or(|installed| installed.counted);
        // Like an open candidate, a new installation reads canvas images again.
        let images = previous.is_none().then(crate::canvas_draw::forget_images);
        let (installed, canvas) = match previous.map(|installed| installed.kept) {
            Some(Kept::World(scene, delivery)) => (Some((scene, delivery)), None),
            Some(Kept::Canvas(kept)) => (None, Some(kept)),
            None => (None, None),
        };
        let previous_camera = installed.as_ref().map(|(scene, _)| scene.scene().render.camera.clone());
        let previous_view = installed.as_ref().map(|(scene, _)| scene.view_state());
        let previous_samples = installed.as_ref().map(|(scene, _)| scene.render().settings.samples);
        let progressive_slot = if continuing {
            self.exposure_generation += 1;
            self.has_prefix = false;
            self.progressive_slot.take()
        } else {
            None
        };
        let keep_renderer = (!staging
            && (installed.is_some()
                || renderer.as_ref().is_some_and(|r| r.provides(crate::DeviceNeeds::ALL))))
            .then(|| renderer.clone())
            .flatten();
        let retained = renderer.or_else(|| expansion_renderer.map(SessionRenderer::new))
            .map(|renderer| RetainedState { renderer, installed, canvas, progressive_slot });
        // Only options that rendered become the identity the next open prepares
        // under: refused options would make every later open fail on them.
        let mut template = original_shot_for_template.unwrap_or_else(|| shot.clone());
        template.sample_window = None;
        template.stop = None;
        template.frame_budget = None;
        #[cfg(test)]
        {
            template.test_provisional_variants = None;
        }
        template.realtime_overrides = Default::default();
        template.preview_scale = None;
        template.reply_pixels = shot.reply_pixels.as_ref().map(|_| Default::default());
        template.reply_ids = shot.reply_ids.as_ref().map(|_| Default::default());
        // An outgoing installation competes as an ordinary evictable owner during
        // allocation. Only a cache miss under pressure sacrifices profile reuse.
        let inactive = inactive.zip(device.as_ref()).and_then(|((name, installation), device)| {
            let Kept::World(mut world, delivery) = installation.kept else { return None };
            world.release_reusable_slot();
            let held = InactiveInstallation::new(world, &crate::gpu_memory::ledger(device));
            Some(move || Some((name, Installed { kept: Kept::World(held.take()?, delivery), ..installation })))
        });
        let result = {
            profile_span!(_profile, "request_render_inclusive");
            shot.render_session(call, super::SessionCall { decoded: render_scene, pages, opened: media }, retained,
                self.loss.clone())
        };
        if staging && !result.as_ref().is_ok_and(|rendered| rendered.report["interrupted"] != true)
            && let Some(images) = images {
            crate::canvas_draw::restore_images(images);
        }
        let mut rendered = match result {
            Ok(rendered) => rendered,
            Err(error) => {
                if let Some(renderer) = keep_renderer
                    && error.chain().any(|cause| cause.is::<crate::pipelines::DeferredShaderError>())
                    && renderer.errors.check().is_ok()
                {
                    self.renderer = Some(renderer);
                }
                return Err(error);
            }
        };
        let mut report = rendered.report.clone();
        if staging && report["interrupted"] == true {
            return Ok((report, Reuse::Reinstalled, rendered.installation == Installation::New));
        }
        let shaders_pending_after = rendered._scene.as_ref().map_or(0, |scene| scene.pending_shaders());
        if report["interrupted"] != true
            && let Some((budget, preview_key, plan, target_samples, override_samples, pending_before)) = budgeted_plan
        {
            let frame_ms = report["loop_wall_ms"]
                .as_f64()
                .or_else(|| report["first_frame_ms"].as_f64())
                .or_else(|| report["wall_ms"].as_f64())
                .unwrap_or(0.0);
            let executed_samples = report["render_settings"]["samples"]
                .as_u64()
                .and_then(|s| u32::try_from(s).ok())
                .unwrap_or(plan.samples);
            let actual_target_samples = if !override_samples && plan.tier == crate::realtime::RealtimeTier::Final {
                executed_samples
            } else {
                target_samples
            };
            let mut effective_plan = plan;
            effective_plan.samples = executed_samples;
            if let Some(inputs) = &mut preview_inputs {
                inputs.compiler = rendered._scene.as_ref().and_then(|world| world.compiler_inputs.clone())
                    .or_else(|| compiler.clone());
            }
            let calibrate = report["install_reused"] == true;
            let budget_report = self.realtime.observe(
                preview_key,
                budget,
                &effective_plan,
                rendered._scene.as_ref().map(|world| world.render()),
                frame_ms,
                shaders_pending_after,
                pending_before,
                actual_target_samples,
                calibrate,
            );
            report["frame_budget"] = serde_json::to_value(budget_report)?;
        }
        if !continuing { self.exposure_generation += 1; }
        self.has_prefix = report["interrupted"] != true && window.is_some_and(|w| w.end < w.budget);
        self.progressive_slot = if self.has_prefix { rendered._slots.pop().map(Box::new) } else { None };
        if staging {
            open.installed = None;
            open.inactive = None;
        }
        if discovery_failed {
            open.installed = None;
        }
        self.template = Some(template);
        let new_install = rendered.installation == Installation::New;
        self.installs += u64::from(new_install || (rendered.installation == Installation::Reused && !counted));
        let reuse = match rendered.installation {
            Installation::New => Reuse::Reinstalled,
            Installation::Reused if rendered._scene.as_ref().is_some_and(|scene|
                previous_samples.is_some_and(|samples| samples != scene.render().settings.samples)
                    || previous_camera.is_some_and(|camera| camera != scene.scene().render.camera)
                    || previous_view.as_ref().is_some_and(|view| *view != scene.view_state())) => {
                Reuse::Updated
            }
            Installation::None | Installation::Reused => Reuse::Reused,
        };
        let retained = rendered.into_retained_state();
        if let Some(retained) = retained {
            if device.as_ref() == Some(&retained.renderer.device) && inactive.is_some()
                && within_retention_budget(&retained.renderer.device) {
                open.inactive = inactive.and_then(|resume| resume());
            }
            self.renderer = Some(retained.renderer);
            let kept = match (retained.installed, retained.canvas) {
                (Some((mut scene, delivery)), _) => {
                    if new_install { retain_authored_bindings(&mut scene, &decoded.scene)?; }
                    Some(Kept::World(scene, delivery))
                }
                (None, Some(canvas)) => Some(Kept::Canvas(canvas)),
                (None, None) => None,
            };
            if let Some(kept) = kept.filter(|_| files.is_some()) {
                let installed = Installed { kept, world_look, counted: true };
                let covered = !rollback || match &installed.kept {
                    Kept::Canvas(_) => compiler.as_ref().is_none_or(|capture| {
                        let observed = capture.lock().unwrap();
                        open.sources.compiler.as_ref().map_or_else(|| observed.is_empty(),
                            |prior| observed.shares_observations(&prior.lock().unwrap()))
                    }),
                    Kept::World(_, _) => installed.compiler_inputs().is_none_or(|capture|
                        open.sources.compiler.as_ref().is_some_and(|prior| Arc::ptr_eq(prior, capture))),
                };
                if covered {
                    if rollback && scene.is_canvas() { open.sources.compiler = compiler.clone(); }
                    open.installed = Some(installed);
                }
            }
        }
        if !rollback { open.rejected_inputs = None; }
        if publish {
            let mut sources = sources;
            sources.host = host;
            if scene.is_canvas() { sources.compiler = compiler; }
            if let Some(compiler) = open.installed.as_ref().and_then(Installed::compiler_inputs) {
                sources.compiler = Some(compiler.clone());
            }
            if open.reader.get().is_some() && !(same_content && sources.same_query_inputs(&open.sources)) {
                open.reader.take();
            }
            if let Some(mut inputs) = preview_inputs && report["interrupted"] != true {
                inputs.host = sources.host.clone();
                self.realtime.published(inputs);
            }
            open.decoded = decoded;
            open.sources = sources;
        }
        Ok((report, reuse, new_install))
    }

    /// Release the document and its installation; the device stays for a later open.
    pub fn close(&mut self) { self.exposure_generation += 1; self.has_prefix = false; self.progressive_slot = None; self.open = None; self.realtime.reset(); }

    /// Leave on disk whatever pipelines the worker's renderer has finished, before a process that skips
    /// teardown exits (`Renderer::finish_pipeline_save`).
    pub fn finish_pipeline_save(&self) {
        if let Some(renderer) = &self.renderer { renderer.finish_pipeline_save(); }
    }
}

/// Decode the authored document as the renderer will (std expansion, authored locations).
#[cfg(test)]
fn decode(authored: &[u8], path: &Path) -> Result<Scene> {
    crate::decode_scene_document(authored, path)
        .with_context(|| format!("load scene {}", path.display())).map_err(crate::failure::scene)
}

/// A changed path that makes the next install compile: a `programs` entry, or
/// an inline `program` body (`materials.x.program.source`, a compositor entry's).
fn touches_program(path: &serde_json::Value) -> bool {
    let Some(segments) = path.as_array() else { return false };
    if segments.first().and_then(|s| s.as_str()) == Some("programs") { return true; }
    segments.iter().enumerate().any(|(index, segment)| segment == "program"
        && segments.get(index + 1).is_none_or(|next| next == "source"))
}

/// The authored paths at which two documents differ. Objects compare by key;
/// list items pair by non-empty `name` where both sides have one, the remaining
/// items by position in order, and an item left over is reported at the list
/// with its name or new index; a list whose named items changed order, and a
/// list of scalars that differs, is reported as the list itself. Numbers compare
/// numerically (1 == 1.0).
/// A changed path inside a node's extras: `["nodes", key, ("children", key)*, "extras", ...]`.
fn node_extras(path: &serde_json::Value) -> bool {
    let Some(path) = path.as_array().filter(|path| path.first().is_some_and(|root| root == "nodes")) else { return false };
    let mut field = 2;
    while path.get(field).is_some_and(|segment| segment == "children") { field += 2; }
    path.get(field).is_some_and(|segment| segment == "extras")
}

fn diff(before: &serde_json::Value, after: &serde_json::Value, path: &mut Vec<serde_json::Value>, out: &mut Vec<serde_json::Value>) {
    use serde_json::Value;
    match (before, after) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for key in keys {
                path.push(key.as_str().into());
                match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) => diff(x, y, path, out),
                    _ => out.push(path.clone().into()),
                }
                path.pop();
            }
        }
        // A list of scalars (a colour, a transform, a name list) is one value.
        (Value::Array(a), Value::Array(b)) if !a.iter().chain(b).any(Value::is_object) => {
            if !crate::json_eq::same_value(before, after) {
                out.push(path.clone().into());
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            let name = |item: &Value| item.get("name").and_then(|n| n.as_str()).filter(|n| !n.is_empty()).map(str::to_owned);
            // Pop from the end to match duplicate names in their original order.
            let mut positions = std::collections::HashMap::<&str, Vec<usize>>::new();
            for (j, item) in b.iter().enumerate().rev() {
                if let Some(key) = item.get("name").and_then(Value::as_str).filter(|key| !key.is_empty()) {
                    positions.entry(key).or_default().push(j);
                }
            }
            let mut taken = vec![false; b.len()];
            let mut pairs = Vec::new();
            let mut unnamed = Vec::new();
            for (i, item) in a.iter().enumerate() {
                match name(item) {
                    Some(n) => match positions.get_mut(n.as_str()).and_then(Vec::pop) {
                        Some(j) => { taken[j] = true; pairs.push((i, j)); }
                        None => { path.push(n.into()); out.push(path.clone().into()); path.pop(); }
                    },
                    None => unnamed.push(i),
                }
            }
            let mut rest = (0..b.len()).filter(|j| !taken[*j] && name(&b[*j]).is_none()).collect::<Vec<_>>().into_iter();
            for i in unnamed {
                match rest.next() {
                    Some(j) => { taken[j] = true; pairs.push((i, j)); }
                    None => { path.push(i.into()); out.push(path.clone().into()); path.pop(); }
                }
            }
            for (j, item) in b.iter().enumerate().filter(|(j, _)| !taken[*j]) {
                path.push(name(item).map_or(j.into(), Value::from));
                out.push(path.clone().into());
                path.pop();
            }
            pairs.sort();
            if pairs.windows(2).any(|w| w[0].1 > w[1].1) { out.push(path.clone().into()); }
            for (i, j) in pairs {
                path.push(name(&b[j]).map_or(j.into(), Value::from));
                diff(&a[i], &b[j], path, out);
                path.pop();
            }
        }
        (Value::Number(x), Value::Number(y)) if crate::json_eq::same_number(x, y) => {}
        _ if before == after => {}
        _ => out.push(path.clone().into()),
    }
}

fn changed_file_versions<'a, K: Ord, V: PartialEq>(
    before: &'a [(K, V)], after: &'a [(K, V)],
) -> impl Iterator<Item = &'a K> {
    // Capture walks a BTreeSet of paths, so both lists have unique keys in order.
    let mut previous = before.iter().peekable();
    after.iter().filter_map(move |(file, version)| {
        while let Some((old_file, old_version)) = previous.peek().copied() {
            match old_file.cmp(file) {
                std::cmp::Ordering::Less => { previous.next(); }
                std::cmp::Ordering::Greater => break,
                std::cmp::Ordering::Equal => {
                    previous.next();
                    return (old_version != version).then_some(file);
                }
            }
        }
        None
    })
}

/// Hash only the sources enumerated by ordinary admission. Failure to identify
/// an installation disables retention; only the ordinary loader may refuse it.
#[cfg(test)]
fn tracked_files(paths: Option<std::collections::BTreeSet<PathBuf>>) -> Option<Vec<(PathBuf, FileVersion)>> {
    file_versions(paths?, &Default::default())
}

fn compiler_scope(scene: &Scene) -> crate::programs::session_inputs::Scope {
    let capture = (scene.is_canvas() || !scene.programs.is_empty()).then(Default::default);
    crate::programs::session_inputs::enter(capture)
}

pub(crate) enum ValueEdit {
    Write(Updates),
    Reinstall(&'static str),
}

struct ProgramEdit {
    program_name: String,
    change: ProgramChange,
    compiler: crate::programs::session_inputs::Capture,
    installed_compiler: crate::programs::session_inputs::Capture,
}

enum ProgramChange {
    Surface {
        program: Arc<vork_slang::Program>,
        trace: crate::passes::path::SourceUpdate,
        bindings: Vec<(String, Option<CachedSurfaceWrite>)>,
    },
    Medium {
        trace: Box<crate::passes::path::Trace>,
        writes: Vec<(usize, u32)>,
        vacuum: Vec<crate::medium::VacuumCertificate>,
    },
}

struct BindingWrite {
    packed: Option<vork_scene::v2::Table<vork_scene::v2::Input>>,
    name: String,
    offset: usize,
    edit: crate::materials::BindingEdit,
    surface: Option<CachedSurfaceWrite>,
}

struct CachedSurfaceWrite {
    offset: usize,
    words: Vec<u32>,
    cached: bool,
}

fn cached_surface_write(world: &crate::install::InstalledScene, record: usize, inputs: usize, answer: Option<Vec<u32>>) -> CachedSurfaceWrite {
    let flag_word = record * (std::mem::size_of::<crate::materials::MaterialRecord>() / 4) + 2;
    let flags = world.material_table.words(flag_word, 1)[0];
    if let Some(words) = answer {
        // The packed answer precedes any optical boundary words and two callable slots.
        let optical = if flags & vork_slang::registry::FLAG_CONSTANT_BOUNDARY != 0 { vork_slang::registry::OPTICAL_WORDS } else { 0 };
        CachedSurfaceWrite { offset: inputs - 2 - optical - words.len(), words, cached: true }
    } else {
        CachedSurfaceWrite { offset: flag_word, words: vec![flags & !vork_slang::registry::FLAG_CONSTANT_SURFACE], cached: false }
    }
}

impl CachedSurfaceWrite {
    fn publish(self, world: &mut crate::install::InstalledScene, uploads: &crate::upload::Uploads, name: &str) {
        world.material_table.write_words(uploads, self.offset, &self.words);
        world.editable_bindings.get_mut(name).unwrap().2 = self.cached;
    }
}

struct MotionEdit {
    animation: Arc<crate::animation::Plan>,
    tracks: Vec<(usize, usize, vork_scene::v2::Track)>,
    translations: std::collections::BTreeMap<String, [f32; 3]>,
    nodes: Vec<crate::install::EvalNode>,
    camera_only: bool,
}

impl MotionEdit {
    fn set_translations(nodes: &mut [Node], values: &std::collections::BTreeMap<String, [f32; 3]>) {
        for node in nodes {
            if let Some(value) = values.get(&node.name) { node.transform.translation = *value; }
            Self::set_translations(&mut node.children, values);
        }
    }

    /// A translation on an already moving node uses the installed pose evaluator and
    /// acceleration update. Check projected geometry with the proposed motion before publishing.
    fn plan(world: &InstalledScene, before: &Scene, next: &Scene) -> Result<Option<Self>> {
        if world.path.is_none() || world.probes.is_some() || world.displacement.is_some()
            || world.fibre.is_some() || !world.image_order.is_empty()
            || world.nodes.iter().any(|n| matches!(n.node.kind, NodeKind::Camera {focus_object: Some(_), ..}))
            || before.animation.len() != next.animation.len() {
            return Ok(None);
        }
        let mut tracks = Vec::new();
        let mut translations = std::collections::BTreeMap::new();
        let mut animation = None;
        let mut camera_only = true;
        fn translation(nodes: &[Node], name: &str) -> Option<[f32; 3]> {
            nodes.iter().find_map(|n| if n.name == name { Some(n.transform.translation) }
                else { translation(&n.children, name) })
        }
        let mut normalized = before.clone();
        for (layer, (a, b)) in normalized.animation.iter_mut().zip(&next.animation).enumerate() {
            let (Some(previous), Some(proposed)) = (&mut a.tracks, &b.tracks) else { continue };
            for (old, new) in previous.iter_mut().zip(proposed) {
                let [root, name, field] = &old.path[..] else { continue };
                if root != "nodes" || field != "translation" || old.path != new.path
                    || serde_json::to_value(&old.keys)? == serde_json::to_value(&new.keys)? { continue; }
                let Some(index) = world.nodes.iter().position(|n| n.node.name == *name && n.dynamic) else { return Ok(None) };
                camera_only &= matches!(world.nodes[index].node.kind, NodeKind::Camera { .. })
                    && !world.nodes.iter().any(|node| node.parent == Some(index))
                    && !world.targets.aims.iter().flatten().any(|aim| aim.node() == Some(index));
                let Some(base) = translation(&next.nodes, name) else { return Ok(None) };
                let Some(installed_tracks) = world.scene.animation.get(layer).and_then(|l| l.tracks.as_ref()) else { return Ok(None) };
                let Some(installed_id) = installed_tracks.iter().position(|t| t.path == old.path) else { return Ok(None) };
                if serde_json::to_value(&installed_tracks[installed_id])? != serde_json::to_value(&*old)? { return Ok(None); }
                let plan = animation.get_or_insert_with(|| (*world.animation).clone());
                if !plan.edit_translation(layer, old, new, index, base)? { return Ok(None); }
                translations.insert(name.clone(), base);
                tracks.push((layer, installed_id, new.clone()));
                *old = new.clone();
            }
        }
        let Some(animation) = animation else { return Ok(None) };
        Self::set_translations(&mut normalized.nodes, &translations);
        if serde_json::to_value(&normalized)? != serde_json::to_value(next)? { return Ok(None); }

        let mut nodes = world.nodes.clone();
        for node in &mut nodes {
            if let Some(value) = translations.get(&node.node.name) { node.node.transform.translation = *value; }
        }
        if !world.curve_sides.is_empty() && crate::curves::installed_sides(&world.scene, &nodes, &world.curve_projection,
            &animation, &world.camera_views)? != world.curve_sides { return Ok(None); }
        let mut worlds: Vec<_> = nodes.iter().map(|n| n.world).collect();
        crate::values::sample_pose_inputs(&nodes, &world.assets, &animation, &world.targets, &world.initial_pose_time,
            &mut animation.samples(), &mut crate::values::sample_storage(&nodes), &mut worlds)?;
        for (node, pose) in nodes.iter_mut().zip(worlds) { node.world = pose; }
        Ok(Some(Self { animation: Arc::new(animation), tracks, translations, nodes, camera_only }))
    }
}

#[derive(Default)]
pub(crate) struct Updates {
    rebind: Option<rebind::Rebind>,
    topology: Option<Box<topology::Edit>>,
    motion: Option<MotionEdit>,
    source: Option<ProgramEdit>,
    camera_exterior: Option<bool>,
    object_poses: Vec<(usize, glam::Mat4)>,
    poses: Vec<(usize,vork_scene::v2::Transform,glam::Mat4)>,
    optics: Vec<(usize,Vec<u32>)>,
    nodes: Vec<(usize, serde_json::Value)>,
    bindings: Vec<BindingWrite>,
    /// The values can change a published sealed-light or sealed-glass proof.
    enclosure: bool,
}

struct FileRead { path: PathBuf, held: Option<std::sync::Arc<vork_media::MediaRevision>> }

impl FileRead {
    fn in_view(&self, opened: &crate::footage::Opened) -> Result<FileVersion, vork_inputs::ReadError> {
        if self.held.is_some() { opened.revision(&self.path).map_err(read_error)?; }
        opened.file_version(&self.path).map_err(read_error)
    }
}

impl vork_inputs::Query for FileRead {
    fn unchanged(&self, signal: &vork_inputs::FileWitness, value: &FileVersion) -> bool {
        self.held.as_ref().map(|pin| pin.binding()) == value.binding && signal.current(&self.path)
    }
    fn read_bound(&self, signal: Option<&vork_inputs::FileSignal>) -> std::io::Result<FileVersion> {
        if self.held.is_some() { self.read() } else { FileVersion::read_bound(&self.path, signal) }
    }
    fn signal(&self) -> Option<vork_inputs::FileSignal> {
        match &self.held {
            Some(revision) => revision.signal().and_then(|signal| signal.refreshed(&self.path)),
            None => vork_inputs::FileSignal::open(&self.path),
        }
    }
    type Value = FileVersion;
    fn key(&self) -> &Path { &self.path }
    fn read(&self) -> std::io::Result<FileVersion> {
        self.in_view(&Default::default()).map_err(|error| error.error())
    }
}

struct SequenceRead(PathBuf);
impl SequenceRead {
    fn directory(&self) -> &Path {
        self.0.parent().filter(|dir| !dir.as_os_str().is_empty()).unwrap_or(Path::new("."))
    }
    fn in_view(&self, opened: &crate::footage::Opened) -> Result<(Vec<PathBuf>, Option<vork_time::Time>), (String, bool)> {
        match opened.source(&self.0).map_err(|error| {
            let missing = error.downcast_ref::<std::io::Error>().is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound);
            (format!("{error:#}"), missing)
        })? {
            crate::footage::Source::Sequence { files, fps, .. } => Ok((files, fps)),
            crate::footage::Source::Video(_) => unreachable!("sequence path"),
        }
    }
}
impl vork_inputs::Query for SequenceRead {
    fn signal(&self) -> Option<vork_inputs::FileSignal> { vork_inputs::FileSignal::open(self.directory()) }
    fn unchanged(&self, signal: &vork_inputs::FileWitness, result: &Self::Value) -> bool {
        // A successful sequence also records every member; a failed read can
        // depend on an unreadable child whose parent directory never changes.
        result.is_ok() && signal.current(self.directory())
    }
    type Value = Result<(Vec<PathBuf>, Option<vork_time::Time>), (String, bool)>;
    fn key(&self) -> &Path { &self.0 }
    fn read(&self) -> std::io::Result<Self::Value> {
        Ok(self.in_view(&Default::default()))
    }
}

fn read_error(error: anyhow::Error) -> vork_inputs::ReadError {
    error.downcast::<std::io::Error>().unwrap_or_else(std::io::Error::other).into()
}

impl RevisionSources {
    /// Leave an immutable rollback receipt in the CPU publication. The running
    /// look and the native workers on its retained target now share the original
    /// capture, so each compiler read checks for conflicts where it is consumed.
    fn begin_canvas_render(&mut self, staged: Option<crate::programs::session_inputs::Capture>, isolated: bool)
        -> Result<Option<crate::programs::session_inputs::Capture>> {
        let Some(owner) = self.compiler.as_mut() else { return Ok(staged) };
        let frozen = Arc::new(std::sync::Mutex::new(owner.lock().unwrap().clone()));
        let active = if isolated { &frozen } else { &*owner };
        if let Some(observed) = staged.filter(|other| !Arc::ptr_eq(active, other)) {
            let admission = observed.lock().unwrap().clone();
            active.lock().unwrap().include(&admission)?;
        }
        Ok(Some(if isolated { frozen } else { std::mem::replace(owner, frozen) }))
    }

    fn compiler_current(&self, scene: &Scene) -> bool {
        self.compiler.as_ref().map_or(scene.programs.is_empty(), |inputs| inputs.lock().unwrap().valid())
    }

    fn live(media: &crate::footage::Opened) -> Self {
        Self {
            published: Arc::new(PublishedFiles::live(media)),
            fonts: FontInputs::current().unwrap_or_default(),
            ..Default::default()
        }
    }

    fn capture(
        scene: &Scene, base: &Path, mut inputs: crate::InputSources,
        media: &crate::footage::Opened, capture: published_files::Capture,
    ) -> Result<Self> {
        use std::collections::BTreeMap;

        let published_files::Capture { assets, previous, containers } = capture;
        let mut paths = inputs.paths.clone();
        let mut sequences = BTreeMap::new();
        let painted_sequences = vork_inputs::Receipt::default();
        // A query may name a resource that no paint or graph reads.
        let base = if base.as_os_str().is_empty() { Path::new(".") } else { base };
        for (name, file) in scene.images.iter().filter_map(|(name, image)| Some((name, image.file.as_deref()?))) {
            let path = base.join(file);
            if crate::footage::is_sequence(&path) {
                if sequences.contains_key(&path) { continue; }
                let painted = inputs.painted_sequences.contains(&path);
                let _scope = if painted { painted_sequences.enter() } else { assets.enter() };
                let source = vork_inputs::read_with(SequenceRead(path.clone()), |query, _| Ok(query.in_view(media)))?;
                if let Ok((files, _)) = &source {
                    paths.extend(files.iter().cloned());
                    if painted {
                        inputs.paths.extend(files.iter().cloned());
                        for file in files { inputs.optional_stills.remove(file); }
                    }
                } else if painted {
                    inputs.complete = false;
                }
                let source = source.map_err(|(message, missing)| {
                    if missing {
                        use vork_scene::v2::diagnostics::{file_reference, member};
                        let reference = file_reference(&format!("{}.file", member("images", name)), file, &path);
                        format!("{reference}: {message}")
                    } else { message }
                });
                sequences.insert(path, source);
            } else {
                if crate::footage::is_media(&path) { let _ = media.movie_info(&path); }
                paths.insert(path);
            }
        }

        assets.include(&painted_sequences)?;

        let mut files = Vec::new();
        let mut failures = BTreeMap::new();
        for path in paths {
            let query = FileRead { path: path.clone(), held: media.held(&path)? };
            if let Some(previous) = previous { assets.adopt_file(&previous.assets, &query); }
            let result = {
                let _scope = assets.enter();
                vork_inputs::read_with(query, |query, signal| {
                    if query.held.is_some() { query.in_view(media).map_err(|error| error.error()) }
                    else { FileVersion::read_bound(&path, signal) }
                })
                    .map_err(vork_inputs::ReadError::from)
            };
            match result {
                Ok(version) => {
                    if let Some(source) = scene.expansion_files.get(&path) {
                        crate::check_expansion_digest(source, version.content)?;
                    }
                    files.push((path, version));
                }
                Err(error) => { failures.insert(path, error); }
            }
        }
        let absent: BTreeMap<_, _> = failures.iter()
            .filter(|(path, error)| inputs.optional_stills.contains(*path) && error.error().kind() == std::io::ErrorKind::NotFound)
            .map(|(path, error)| (path.clone(), error.clone())).collect();
        let reusable = (inputs.complete && !failures.keys().any(|path| inputs.paths.contains(path) && !absent.contains_key(path))).then(|| {
            files.iter().filter(|(path, _)| inputs.paths.contains(path)).cloned().collect()
        });
        // Queries can read the admitted buffers and imports even if other
        // dependencies prevent retention of a device installation.
        let mut sources = Self {
            host: vork_inputs::Receipt::active(), assets, painted_sequences,
            fonts: FontInputs::current().unwrap_or_default(),
            compiler: crate::programs::session_inputs::current(),
            reusable,
            absent,
            published: Default::default(),
        };
        if let Some(previous) = previous.filter(|previous| sources.same_assets(previous)
            && previous.published.media.files.current() && previous.published.media.handles_current() && !sources.assets.is_empty()) {
            sources.published = previous.published.clone();
            return Ok(sources);
        }
        let prior = previous.map(|previous| &previous.published).cloned().unwrap_or_default();
        let mut published = PublishedFiles::capture(&files, &prior, media, containers)?;
        // Rewritten containers refer to private sidecars. When the draw proof
        // matches, those sidecars and the container paths can both be reused.
        if scene.is_canvas() && sources.reusable.is_some()
            && previous.is_some_and(|previous| sources.same_files(previous))
        {
            published.retain_install_containers(&prior);
        }
        for (path, error) in &failures {
            published.media.files.bind(path, Err(error.clone()))?;
        }
        for (path, sequence) in sequences {
            let sequence = sequence.map(|(files, fps)| crate::footage::Source::Sequence {
                files, fps, inputs: published.media.files.clone(),
            });
            published.media.pin_sequence(&path, sequence)?;
        }
        sources.published = Arc::new(published);
        Ok(sources)
    }

    fn same_files(&self, previous: &Self) -> bool {
        self.reusable.is_some() && self.reusable == previous.reusable && self.absent == previous.absent
            && self.painted_sequences.same(&previous.painted_sequences)
    }

    fn same_assets(&self, previous: &Self) -> bool {
        self.fonts.same(&previous.fonts) && self.assets.same(&previous.assets)
    }

    /// A cached answer may depend on any published binding, including a movie
    /// unused by the draw, or on a default reflected through a compiler import.
    /// Compare the publications actually selected by the completed render.
    fn same_query_inputs(&self, previous: &Self) -> bool {
        Arc::ptr_eq(&self.published, &previous.published)
            && self.fonts.same(&previous.fonts)
            && self.host.same(&previous.host)
            && match (&self.compiler, &previous.compiler) {
                (Some(active), Some(prior)) => Arc::ptr_eq(active, prior)
                    || active.lock().unwrap().shares_observations(&prior.lock().unwrap()),
                (None, None) => true,
                _ => false,
            }
    }

    fn live_stamp(&self) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        hash.update(self.host.live_stamp().as_bytes());
        self.published.media.files.stamp(&mut hash);
        hash.update(self.assets.live_stamp().as_bytes());
        hash.update(self.fonts.live_stamp().as_bytes());
        if let Some(inputs) = self.compiler.as_ref() { hash.update(inputs.lock().unwrap().live_stamp().as_bytes()); }
        hash.finalize()
    }

    fn host_current(&self) -> bool {
        self.published.media.files.current() && self.host.valid() && self.compiler.as_ref().is_none_or(|inputs| {
            let compiler = inputs.lock().unwrap();
            self.host.same_owner(&compiler.host) || compiler.host.valid()
        })
    }

    fn current(&self) -> bool {
        self.published.media.files.current() && self.host.valid() && self.assets.valid()
            && self.compiler.as_ref().is_none_or(|inputs| inputs.lock().unwrap().valid())
    }

    fn rejected_stamp(&self) -> Option<blake3::Hash> {
        (!self.fonts.same(&self.fonts.refreshed()) || !self.current()).then(|| self.live_stamp())
    }
}

impl Installed {
    fn static_resources(&self) -> Option<crate::install::StaticResources> {
        match &self.kept {
            Kept::World(scene, _) => Some(scene.static_resources.clone()),
            Kept::Canvas(_) => None,
        }
    }
    fn compiler_inputs(&self) -> Option<&crate::programs::session_inputs::Capture> {
        match &self.kept {
            Kept::World(world, _) => world.compiler_inputs.as_ref(),
            Kept::Canvas(_) => None,
        }
    }


    #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
    fn plan_source(&self, before: &Scene, next: &Scene, changed: &[serde_json::Value],
        base: &Path, renderer: &Renderer) -> Result<Option<Updates>> {
        let mut phase = crate::timing::open_phases();
        let fallback = |reason: &str| {
            if std::env::var_os("VORK_TRACE_OPEN").is_some() { let _ = writeln!(std::io::stderr(), "source edit reinstall: {reason}"); }
            Ok(None)
        };
        let Kept::World(world, _) = &self.kept else { return fallback("canvas") };
        let Some(path) = world.path.as_ref().filter(|p| p.has_callable_bank()) else { return fallback("no retained callable bank") };
        let [change] = changed else { return fallback("mixed changes") };
        let Some(parts) = change.as_array() else { return fallback("unknown change path") };
        if parts.len() != 3 || parts[0] != "programs" || !(parts[2] == "source" || parts[2] == "file") { return fallback("not a module source edit"); }
        let Some(name) = parts[1].as_str() else { return fallback("unknown program") };
        if before.simulation.is_some() || before.has_composition_parts() || world.compute.as_ref().is_some_and(|c| c.has_trace_snapshot()) || !world.image_order.is_empty()
            || world.scene.programs.get(name).is_none()
            || next.programs.get(name).is_none_or(|p| p.is_compute()) {
            return fallback("another consumer may evaluate the program");
        }
        let users: Vec<_> = world.scene.materials.iter().filter(|(_, m)| m.program == name).collect();
        if users.iter().any(|(_, m)| m.buffer_inputs().next().is_some()) { return fallback("surface buffer descriptors require installation"); }
        let Some((first, _)) = users.first() else { return fallback("no installed surface instances") };
        let abi = crate::programs::abi();
        let compiler = vork_slang::Compiler::discover();
        let (source, origin) = crate::programs::material_source(next, base, name)?;
        let unit = crate::programs::MaterialProgram::resolve(&renderer.disk_cache, &compiler, &abi, &source, &origin)?;
        let (stages, reflection) = unit.mesh_declarations(&renderer.disk_cache, &compiler, Some((&renderer.device, name)))?;
        anyhow::ensure!(stages.surface || stages.medium, "program {name}: mesh program must export surface or medium; lit() and displace() supplement surface(), they do not replace it; see vork help programs --all");
        if let Some(layout) = &world.medium_edit
            && users.iter().all(|(material, _)| layout.contains(material)) {
            if !stages.medium || stages.surface { return fallback("medium stages changed"); }
            let mut scene = world.scene.clone();
            scene.programs.insert(name.to_owned(), next.programs[name].clone());
            let Some((native, writes, vacuum)) = layout.replacement(renderer, &scene, base, &world.animation, world.medium_base)?
                else { return fallback("medium instance layout changed") };
            let Some(trace) = path.replace_medium(renderer, native)? else { return fallback("medium transport capabilities changed") };
            let Some(installed_compiler) = world.compiler_inputs.clone() else { return fallback("missing installed compiler receipt") };
            return Ok(Some(Updates { rebind: None, topology: None, motion: None, nodes: Vec::new(), bindings: Vec::new(), object_poses: Vec::new(), poses: Vec::new(), optics: Vec::new(),
                camera_exterior: None, enclosure: true, source: Some(ProgramEdit { program_name: name.to_owned(),
                    change: ProgramChange::Medium { trace: Box::new(trace), writes, vacuum },
                    compiler: crate::programs::session_inputs::current().expect("program edit capture"), installed_compiler }) }));
        }
        let Some((_, crate::materials::BindingSignature::Program(old, ..), _, first_record)) = world.editable_bindings.get(*first) else { return fallback("no private surface binding") };
        // A shared compiler identity can serve other authored names. Updating that slot
        // would also change those materials. A fresh installation splits the alias.
        if world.editable_bindings.iter().any(|(m, (_, p, _, _))| matches!(p,crate::materials::BindingSignature::Program(p, ..) if Arc::ptr_eq(p,old)) && world.scene.materials[m].program != name) { return fallback("shared program identity"); }
        if old.capabilities.displacement { return fallback("edited program supplies installed displacement"); }
        if !stages.surface || stages.medium || stages.displacement {
            return fallback("mesh stages changed");
        }
        phase("resolve changed module and find its stages");
        let program = Arc::new(unit.compile_with_reflection(renderer, &compiler, reflection?)?);
        phase("compile changed surface and its effect proof");
        if old.constant_boundary(&abi) != program.constant_boundary(&abi)
            || serde_json::to_value(&old.inputs)? != serde_json::to_value(&program.inputs)?
            || serde_json::to_value(old.capabilities)? != serde_json::to_value(program.capabilities)?
            || old.dropped_stages != program.dropped_stages || old.aov.is_some() != program.aov.is_some() {
            return fallback("reflected layout or unbound closure facts changed");
        }
        let id = world.materials[*first_record].program;
        if world.materials.iter().filter(|m| m.program == id).count() != users.len() { return fallback("another material shares this slot"); }
        let mut bindings = Vec::new();
        let mut enclosure = false;
        for (material, installed_material) in users {
            if before.materials.get(material).is_none_or(|m| m.inputs != installed_material.inputs) {
                return fallback("material inputs or uses were replaced at installation");
            }
            let Some((offset, crate::materials::BindingSignature::Program(previous, installed_facts, unit_alpha_words), cached, record)) = world.editable_bindings.get(material) else { return fallback("instance is not privately editable") };
            if !Arc::ptr_eq(previous, old) { return fallback("multiple installed identities"); }
            let Some(instance) = crate::programs::instance(next, material)? else { return fallback("missing instance") };
            let words = program.inputs.effect_words(&instance.inputs, &Default::default())?;
            if program.capabilities.transmission {
                let installed_words = world.material_table.words(*offset, old.inputs.words);
                if old.constant_boundary_for(&abi, &installed_words) != program.constant_boundary_for(&abi, &installed_words) {
                    return fallback("bound boundary optical proof changed");
                }
            }
            let probe = program.effect_probe()?;
            if probe.spectral_requirement(&words) != old.effect_probe()?.spectral_requirement(&words) {
                return fallback("camera spectral requirements changed");
            }
            let facts = crate::programs::ProgramFacts::from_probe(&probe, &words, unit_alpha_words);
            if facts != *installed_facts { return fallback("bound closure facts changed"); }
            enclosure |= world.sealed_materials.contains(record);
            let write = cached.then(|| {
                let words = world.material_table.words(*offset, old.inputs.words);
                cached_surface_write(world, *record, *offset, program.constant_surface(&abi, &words))
            });
            bindings.push((material.clone(), write));
        }
        let capture = crate::programs::session_inputs::current().expect("program edit capture");
        let Some(installed_compiler) = world.compiler_inputs.clone() else { return fallback("missing installed compiler receipt") };
        phase("check installed layout and per-instance transport facts");
        let Some(trace) = path.replace_surface(renderer, old, program.clone())? else { return fallback("no matching callable slot") };
        phase("build changed callable groups and link");
        Ok(Some(Updates { rebind: None, topology: None, motion: None, nodes: Vec::new(), bindings: Vec::new(), object_poses: Vec::new(), poses:Vec::new(), optics:Vec::new(), camera_exterior: None, enclosure, source: Some(ProgramEdit {
            program_name: name.to_owned(), change: ProgramChange::Surface { program, trace, bindings }, compiler: capture, installed_compiler,
        }) }))
    }

    /// Compare the proposed writes with the decisions made while installing the world.
    fn plan(&self, before: &Scene, next: &Scene, changed_paths: &[serde_json::Value], base: &Path, published: &PublishedFiles, renderer: &Renderer) -> Result<ValueEdit> {
        let Kept::World(installed, _) = &self.kept else {
            return Ok(ValueEdit::Reinstall("canvas rows require delivery resolution"));
        };
        if changed_paths.iter().any(|path| path.get(0).is_some_and(|root| root == "buffers"))
            && let Some(edit) = topology::Edit::plan(installed, before, next, changed_paths, base, renderer, published)? {
            return Ok(ValueEdit::Write(Updates { topology: Some(Box::new(edit)), ..Default::default() }));
        }
        if let Some(update) = rebind::Rebind::plan(installed, before, next, changed_paths)? {
            return Ok(ValueEdit::Write(update));
        }
        installed.plan_values(before, next, changed_paths.iter().any(|path| path.get(0).is_some_and(|root| root == "animation")))
    }

    fn write(&mut self, updates: Updates, next: &Scene, uploads: &crate::upload::Uploads) {
        let Kept::World(installed, _) = &mut self.kept else { unreachable!("planned world edit") };
        installed.write_values(updates, next, uploads);
    }
}

impl InstalledScene {
    pub(crate) fn plan_values(&self, before: &Scene, next: &Scene, animation_changed: bool) -> Result<ValueEdit> {
        let installed = self;
        if !installed.footage.is_empty() || (installed.compute.is_some() && before.simulation.is_none()) {
            return Ok(ValueEdit::Reinstall("installation owns evaluated media or compute state"));
        }
        if before.has_composition_parts() {
            return Ok(ValueEdit::Reinstall("the installed world omits nested compositions"));
        }
        let camera_updates = installed.displacement.is_none()
            && installed.probes.is_none()
            && installed.fibre.is_none();
        let mut bindings = Vec::new();
        let changed: Vec<_> = next.materials.iter().filter_map(|(name, material)|
            before.materials.get(name).filter(|old| old.inputs != material.inputs || old.graph != material.graph).map(|_| name.as_str())).collect();
        // Compute reads buffers, bound program inputs, clock, and sampled or queried
        // geometry. Only static light color and energy are outside all of these.
        let simulation = before.simulation.is_some();
        let (cameras, materials): (&[bool], &[&str]) = if simulation { (&[], &[]) }
            else { (&installed.editable_poses, &changed) };
        let Some(nodes) = changes_with_bindings(before, next, cameras, &installed.animation, materials)? else {
            if simulation { return Ok(ValueEdit::Reinstall("edit may change a simulation input")); }
            if animation_changed
                && let Some(motion) = MotionEdit::plan(installed, before, next)? {
                return Ok(ValueEdit::Write(Updates { rebind: None, topology: None, motion: Some(motion), nodes: Vec::new(),
                    bindings: Vec::new(), optics: Vec::new(), object_poses: Vec::new(), poses: Vec::new(), camera_exterior: None, source: None, enclosure: false }));
            }
            return Ok(ValueEdit::Reinstall("edit changes the scene beyond material and static node values"));
        };
        if !nodes.is_empty() && !installed.pane_suns.is_empty() {
            let mut before = false;
            let mut after = false;
            for &id in &installed.pane_suns {
                if installed.nodes[id].dynamic {
                    before = true;
                    after = true;
                    break;
                }
                let NodeKind::Light { energy, color, .. } = &installed.nodes[id].node.kind else { unreachable!() };
                let powered = crate::lights::sun_powered(*energy, *color);
                before |= powered;
                // changes_with_bindings emits updates in scene traversal order.
                after |= if let Ok(index) = nodes.binary_search_by_key(&id, |(node, _)| *node) {
                    let fields = &nodes[index].1;
                    crate::lights::sun_powered(serde_json::from_value(fields["energy"].clone())?,
                        serde_json::from_value(fields["color"].clone())?)
                } else { powered };
                if before && after { break; }
            }
            if before != after {
                return Ok(ValueEdit::Reinstall("edited suns change pane connection availability"));
            }
        }
        if !nodes.is_empty() && installed.warnings.contains_code("environment_render_image")
            && environment_subtree_changed(&before.nodes, &next.nodes)
        {
            return Ok(ValueEdit::Reinstall("an environment fallback depends on the edited subtree"));
        }
        // A light that starts or stops emitting, a material record a published
        // proof read, or mesh emission inside a glass shell can change a proof.
        let mut enclosure = false;
        for (id, fields) in &nodes {
            // Excluded lights have no evaluated record or enclosure proof.
            if installed.light_plan.nodes.binary_search(id).is_err() { continue; }
            let node = &installed.nodes[*id].node;
            if let NodeKind::Light { shape, energy, color, temperature, .. } = &node.kind {
                let next_energy = serde_json::from_value(fields["energy"].clone())?;
                let next_color = serde_json::from_value(fields["color"].clone())?;
                let power = |energy, color| installed.light_plan.evaluated_power(*id, &node.name, shape, energy, color, *temperature);
                enclosure |= (power(*energy, *color)? == [0.; 3]) != (power(next_energy, next_color)? == [0.; 3]);
            }
        }
        let mut optics = Vec::new();
        if !changed.is_empty() {
            // Compare the bindings the installer would create, including
            // transitions between a native record and a graph callable.
            let mut normalized;
            let next = if changed.iter().any(|name| next.materials[*name].graph.is_some()) {
                normalized = next.clone();
                crate::pack_surface_graphs(&mut normalized)?;
                &normalized
            } else { next };
            for name in changed {
                let material = &next.materials[name];
                let old = if before.materials[name].graph.is_some() {
                    let Some(old) = installed.scene.materials.get(name) else {
                        return Ok(ValueEdit::Reinstall("graph material is absent from the installed world"));
                    };
                    if old.program != material.program {
                        return Ok(ValueEdit::Reinstall("graph material representation changed"));
                    }
                    old
                } else { &before.materials[name] };
                if old.program == "std/camera" && material.program == old.program {
                    if !camera_updates || installed.edit_animated_inputs.contains_key(name) || old.inputs.keys().chain(material.inputs.keys())
                        .any(|k| old.inputs.get(k) != material.inputs.get(k) && !super::view::IN_PLACE_OPTICS.contains(&k.as_str())) {
                        return Ok(ValueEdit::Reinstall("camera program or evaluation dependencies changed"));
                    }
                    let inputs = material.inputs.iter().map(|(k,v)| Ok((k.clone(),serde_json::to_value(v)?)))
                        .collect::<Result<std::collections::BTreeMap<_,_>>>()?;
                    for (id,camera) in installed.camera_programs.iter().enumerate().filter(|(_,c)|c.material == name) {
                        let words = camera.program.inputs.pack(&inputs, |_,_| anyhow::bail!("camera inputs must be numeric"))?;
                        optics.push((id, words));
                    }
                    if !installed.camera_programs.iter().any(|c|c.material == name) {
                        return Ok(ValueEdit::Reinstall("camera has no installed binding"));
                    }
                    continue;
                }
                // Installation only grants private bindings to materials without a medium stage.
                if installed.displacement.is_some() {
                    return Ok(ValueEdit::Reinstall("material may also feed displaced geometry"));
                }
                let Some((offset, signature, cached, record)) = installed.editable_bindings.get(name) else {
                    return Ok(ValueEdit::Reinstall("material has no private static surface binding"));
                };
                use vork_scene::v2::Input;
                let constant = |value: Option<&Input>| matches!(value, None | Some(Input::Number(_) | Input::Vector(_) | Input::Bool(_)));
                if old.inputs.keys().chain(material.inputs.keys()).any(|field| {
                    let a = old.inputs.get(field);
                    let b = material.inputs.get(field);
                    a != b && !(constant(a) && constant(b))
                }) {
                    return Ok(ValueEdit::Reinstall("resource or token binding changed"));
                }
                let Some(edit) = signature.edit(old, next, &installed.render.settings, name, |length| installed.material_table.words(*offset, length))? else {
                    return Ok(ValueEdit::Reinstall("material installation dependencies changed"));
                };
                if let crate::materials::BindingSignature::Program(program, ..) = signature
                    && program.capabilities.transmission
                    && !crate::proofs::Group::Constant.disabled()
                {
                    let abi = crate::programs::abi();
                    let old_words = installed.material_table.words(*offset, edit.words.len());
                    if program.constant_boundary_for(&abi, &old_words) != program.constant_boundary_for(&abi, &edit.words) {
                        return Ok(ValueEdit::Reinstall("material boundary optical proof changed"));
                    }
                }
                let surface = cached.then(|| {
                    let crate::materials::BindingSignature::Program(program, ..) = signature else {
                        unreachable!("only authored surfaces have packed answers")
                    };
                    cached_surface_write(installed, *record, *offset, program.constant_surface(&crate::programs::abi(), &edit.words))
                });
                let packed = (before.materials[name].graph.is_some() && material.graph.is_none())
                    .then(|| material.inputs.clone());
                bindings.push(BindingWrite { packed, name: name.to_owned(), offset: *offset, edit, surface });
                enclosure |= old.graph != material.graph || installed.sealed_materials.contains(record)
                    || ["emission_luminance", "emission_color"].iter().any(|field| old.inputs.get(*field) != material.inputs.get(*field));
            }
        }
        let mut poses = Vec::new();
        let mut object_poses = Vec::new();
        let mut camera_exterior = None;
        if !optics.is_empty() || nodes.iter().any(|(_,fields)| fields.get("translation").is_some()) {
            let mut proposed = installed.nodes.clone();
            let mut dirty = vec![false; proposed.len()];
            let mut worlds: Vec<_> = proposed.iter().map(|n| n.world).collect();
            for (index, fields) in &nodes {
                if fields.get("translation").is_some() {
                    let node = &mut proposed[*index].node;
                    node.transform.translation = serde_json::from_value(fields["translation"].clone())?;
                    node.transform.rotation = serde_json::from_value(fields["rotation"].clone())?;
                    node.transform.scale = serde_json::from_value(fields["scale"].clone())?;
                    dirty[*index] = true;
                }
            }
            for position in 0..proposed.len() {
                let index = installed.targets.order.get(position).copied().unwrap_or(position);
                let node = &mut proposed[index];
                if node.parent.is_some_and(|parent| dirty[parent]) { dirty[index] = true; }
                if !dirty[index] { continue; }
                match &node.node.kind {
                    NodeKind::Mesh { .. } if !node.dynamic => {}
                    NodeKind::Camera { .. } if installed.editable_poses.get(index) == Some(&true) => {}
                    _ => return Ok(ValueEdit::Reinstall("placement has an evaluated descendant")),
                }
                let parent = node.parent.map_or(glam::Mat4::IDENTITY, |p| worlds[p]);
                node.world = installed.targets.aim(index, parent * node.node.transform.matrix(), &worlds, &node.node, |_|false)?;
                worlds[index] = node.world;
                poses.push((index, node.node.transform.clone(), node.world));
            }
            if installed.targets.aims.iter().flatten().filter_map(|aim| aim.node()).any(|target| dirty[target])
                || installed.targets.focus.iter().any(|(_,target)| dirty[*target])
                || installed.targets.rig_dependencies.iter().flatten().any(|&target| dirty[target]) {
                return Ok(ValueEdit::Reinstall("a camera or rig depends on the edited placement"));
            }
            let moved: std::collections::BTreeSet<_> = poses.iter().map(|pose| pose.0)
                .filter(|&id| matches!(proposed[id].node.kind, NodeKind::Mesh { .. })).collect();
            if !moved.is_empty() {
                if installed.compute.is_some() || installed.has_media || installed.probes.is_some()
                    || installed.fibre.is_some() || !installed.image_order.is_empty()
                    || installed.rays.as_ref().is_some_and(|r| r.grouped_placements())
                {
                    return Ok(ValueEdit::Reinstall("an installed evaluation depends on the edited placement"));
                }
                for draw in &installed.draws {
                    let material = &installed.materials[draw.material];
                    for row in draw.instances.clone() {
                        let row = row as usize;
                        let root = &installed.roots[row];
                        if !moved.contains(&root.node) { continue; }
                        if root.frame() != root.node || draw.evaluated() || material.solid_transmission
                            || material.solid_absorption || material.subsurface || material.medium_boundary
                            || material.source_emission || draw.implicit.is_some() || draw.point_placement.is_some() {
                            return Ok(ValueEdit::Reinstall("placement changes an installed geometry or transport proof"));
                        }
                        let world = root.world(&worlds);
                        let before = installed.objects[row].model.determinant();
                        let after = world.determinant();
                        if before == 0. || after == 0. || before.signum() != after.signum() || !world.is_finite() {
                            return Ok(ValueEdit::Reinstall("placement changes handedness or visibility"));
                        }
                        object_poses.push((row, world));
                    }
                }
                if !installed.preserves_photon_geometry(None, |row| {
                    let root = &installed.roots[row];
                    if moved.contains(&root.node) { root.world(&worlds) } else { installed.objects[row].model }
                }) {
                    return Ok(ValueEdit::Reinstall("placement changes photon caustic eligibility"));
                }
            }
            for (id,words) in &optics {
                let node = &mut proposed[installed.camera_programs[*id].node];
                let state = node.camera.as_mut().unwrap();
                state.words.clone_from(words);
                for &[w,h] in installed.camera_views.get(&node.node.name).into_iter().flatten() {
                    state.calibration(w as f32/h as f32)?;
                }
            }
            match installed.camera_view_proofs(&proposed)? {
                Ok(exterior) => camera_exterior = exterior,
                Err(reason) => return Ok(ValueEdit::Reinstall(reason)),
            }
        }
        Ok(ValueEdit::Write(Updates { rebind: None, topology: None, motion: None, nodes, bindings, optics, poses, object_poses, camera_exterior, source: None, enclosure }))
    }

    /// Recheck the installation choices that depend on camera placement and optics
    /// for `proposed` nodes: projected curve and point tessellation, and the proof
    /// that camera rays start outside transmissive solids (its new value, if any).
    pub(crate) fn camera_view_proofs(&self, proposed: &[crate::install::EvalNode]) -> Result<std::result::Result<Option<bool>, &'static str>> {
        if !self.curve_sides.is_empty() && crate::curves::installed_sides(&self.scene,proposed,&self.curve_projection,
            &self.animation,&self.camera_views)? != self.curve_sides {
            return Ok(Err("edited view requires different curve or point tessellation"));
        }
        if self.camera_solids.is_empty() { return Ok(Ok(None)); }
        let resolutions: Vec<_> = std::iter::once(self.render.camera_film())
            .chain(self.camera_views.values().flatten().copied())
            .chain(self.scene.images.values().filter_map(|i|i.render.as_ref()).map(|v|v.resolution)).collect();
        let balls = crate::camera_program::origin_balls(&self.camera_programs,proposed,
            &self.edit_animated_inputs,&resolutions,&self.render,self.film_radius,
            |id|crate::passes::path::position_at_rest(id,proposed,&self.animation,&self.targets))?;
        Ok(Ok(Some(crate::passes::path::camera_exterior(&self.camera_solids,balls.as_deref()))))
    }

    fn geometry_changed(updates: &Updates) -> bool {
        !updates.object_poses.is_empty() || updates.topology.is_some() || updates.motion.as_ref().is_some_and(|motion| !motion.camera_only)
    }

    /// Refresh diagnostics from the same resolved scene as the proposed writes.
    pub(crate) fn edit_notices(updates: &Updates, next: &Scene, is_path: bool, notices: &mut crate::warnings::Notices) {
        use crate::warnings::WarningSource;
        if let Some(rebind) = &updates.rebind { rebind.rename_warning(notices, next, is_path); }
        for binding in &updates.bindings {
            notices.replace_warnings(&WarningSource::OpenPbr(binding.name.clone()),
                || crate::materials::openpbr_warnings(next, &binding.name, &Default::default(), is_path));
        }
        // The decoded triangles used for the install proof are released, so
        // an edit that can change it discards it until the next installation.
        if Self::geometry_changed(updates) || updates.enclosure {
            notices.replace_warnings(&WarningSource::SealedLights, Vec::new);
        }
        // Direct-lamp power edits affect enclosure proofs alone.
        if Self::geometry_changed(updates)
            || (updates.enclosure && (updates.source.is_some() || !updates.bindings.is_empty())) {
            notices.replace_warnings(&WarningSource::EmissiveBounce, Vec::new);
        }
        if !updates.nodes.is_empty() {
            notices.replace_warnings(&WarningSource::LightVisibility, || crate::lights::visibility_warnings(&next.nodes));
        }
    }

    /// Write planned value changes into the installation (`plan` proved them).
    pub(crate) fn write_values(&mut self, updates: Updates, next: &Scene, uploads: &crate::upload::Uploads) {
        self.release_reusable_slot();
        Self::edit_notices(&updates, next, self.render.settings.integrator.is_path(), &mut self.warnings);
        if Self::geometry_changed(&updates) || updates.enclosure {
            self.sealed_glass.clear();
        }
        if let Some(edit) = updates.topology { edit.publish(self, next, uploads); return; }
        if let Some(edit) = updates.rebind { edit.publish(self); }
        let installed = self;
        fn field<T: serde::de::DeserializeOwned>(fields: &serde_json::Value, name: &str) -> T {
            serde_json::from_value(fields[name].clone()).expect("planned update values come from a decoded scene")
        }
        if !updates.optics.is_empty() || updates.nodes.iter().any(|(_,fields)| fields.get("translation").is_some()) {
            installed.transients.submit.lock().unwrap().invalidate_captures();
        }
        if updates.motion.is_some() || !updates.poses.is_empty()
            || updates.source.is_some() || !updates.bindings.is_empty()
        {
            installed.camera_obstructions = Default::default();
        }
        if let Some(exterior) = updates.camera_exterior {
            installed.camera_exterior = exterior;
        }
        for (id,words) in updates.optics {
            let camera = &mut installed.camera_programs[id];
            installed.material_table.write_words(uploads,camera.offset,&words);
            installed.nodes[camera.node].camera.as_mut().unwrap().words.clone_from(&words);
            camera.words = words;
            installed.scene.materials.get_mut(&camera.material).unwrap().inputs.clone_from(&next.materials[&camera.material].inputs);
        }
        if updates.source.is_some() || !updates.bindings.is_empty() {
            // A retained ray slot owns proposal weights derived from material records.
            if installed.rays.as_ref().is_some_and(|rays| rays.emitter_weights.is_some()) {
                installed.ray_history = None;
            }
            installed.transients.submit.lock().unwrap().invalidate_captures();
            if let Some(shadows) = installed.shadows.get() {
                let mut changes = shadows.changes.lock().unwrap();
                changes.invalidate_probes();
                changes.changed(crate::values::LightingKey::Fibre, &[]);
            }
        }
        if let Some(edit) = updates.source {
            match edit.change {
                ProgramChange::Surface { program, trace, bindings } => {
                    installed.path.as_mut().unwrap().publish_surface(trace);
                    for (name, write) in bindings {
                        let binding = installed.editable_bindings.get_mut(&name).unwrap();
                        if let crate::materials::BindingSignature::Program(p, ..) = &mut binding.1 { *p=program.clone(); }
                        if let Some(write) = write { write.publish(installed, uploads, &name); }
                    }
                }
                ProgramChange::Medium { trace, writes, vacuum } => {
                    installed.path.as_mut().unwrap().publish_medium(*trace);
                    installed.medium_vacuum = vacuum;
                    for (offset, word) in writes { installed.material_table.write_words(uploads, offset, &[word]); }
                }
            }
            installed.scene.programs.insert(edit.program_name.clone(), next.programs[&edit.program_name].clone());
        }
        for BindingWrite { packed, name, offset, edit, surface } in updates.bindings {
            if let Some(write) = surface { write.publish(installed, uploads, &name); }
            installed.material_table.write_words(uploads, offset, &edit.words);
            if let Some(facts) = edit.program_facts {
                let (_, signature, _, record) = installed.editable_bindings.get_mut(&name).unwrap();
                let crate::materials::BindingSignature::Program(_, previous, _) = signature else {
                    unreachable!("program facts require a program binding");
                };
                if previous.emission_guide() != facts.emission_guide() {
                    // The next frame rebuilds emitter proposals from these records.
                    installed.material_table.write_program_emission_guide(uploads, *record, facts.emission_guide());
                }
                *previous = facts;
            }
            let stored = installed.scene.materials.get_mut(&name).expect("installed material");
            if let Some(inputs) = packed {
                stored.inputs = inputs;
            } else {
                stored.inputs.clone_from(&next.materials[&name].inputs);
                stored.graph.clone_from(&next.materials[&name].graph);
            }
        }
        if let Some(motion) = updates.motion {
            installed.transients.submit.lock().unwrap().invalidate_captures();
            for asset in &mut installed.assets { asset.attach_plan(motion.animation.clone()); }
            installed.animation = motion.animation;
            installed.nodes = motion.nodes;
            for (layer, index, track) in motion.tracks {
                installed.scene.animation[layer].tracks.as_mut().unwrap()[index] = track;
            }
            MotionEdit::set_translations(&mut installed.scene.nodes, &motion.translations);
        }
        if updates.nodes.is_empty() { return; }
        // Static rows were baked into the initial frame. Publish the new pose at
        // all shutter endpoints and let the ordinary instance evaluator own them
        // from here on. Its placement groups depend on the dynamic row set.
        if !updates.object_poses.is_empty() {
            installed.ray_history = None;
            installed.instance_poses.take();
            let objects = Arc::make_mut(&mut installed.objects);
            for (row, world) in updates.object_poses {
                let object = &mut objects[row];
                object.model = world;
                object.next_model = world;
                object.previous_model = world;
                installed.dynamic_objects.push(row);
            }
            installed.dynamic_objects.sort_unstable();
            installed.dynamic_objects.dedup();
        }
        for (index,transform,world) in updates.poses {
            installed.nodes[index].node.transform = transform;
            installed.nodes[index].world = world;
        }
        for (index, fields) in updates.nodes {
            if let NodeKind::Light { energy, color, .. } = &mut installed.nodes[index].node.kind {
                *energy = field(&fields, "energy");
                *color = field(&fields, "color");
            }
        }
        // The evaluated light plan reads the flattened nodes; diagnostics and
        // the next comparison read the authored tree.
        fn copy(nodes: &mut [Node], next: &[Node]) {
            for (old, new) in nodes.iter_mut().zip(next) {
                if let (NodeKind::Light { energy, color, .. }, NodeKind::Light { energy: e, color: c, .. }) = (&mut old.kind, &new.kind) {
                    *energy = *e;
                    *color = *c;
                }
                if matches!(old.kind, NodeKind::Camera { .. } | NodeKind::Mesh { .. }) { old.transform = new.transform.clone(); }
                copy(&mut old.children, &new.children);
            }
        }
        copy(&mut installed.scene.nodes, &next.nodes);
    }
}

fn environment_subtree_changed(before: &[Node], next: &[Node]) -> bool {
    before.iter().zip(next).any(|(old, new)| {
        (matches!(old.kind, NodeKind::Light { shape: vork_scene::LightShape::Environment, .. })
            && serde_json::to_value(old).expect("decoded node serializes") != serde_json::to_value(new).expect("decoded node serializes"))
            || environment_subtree_changed(&old.children, &new.children)
    })
}

/// Delivery can substitute one draw's material while other draws still use the
/// authored record. A write to that record alone cannot refresh the substitute.
pub(crate) fn retain_authored_bindings(installed: &mut InstalledScene, authored: &Scene) -> Result<()> {
    fn visit(old: &[Node], new: &[Node], remove: &mut impl FnMut(&str)) -> bool {
        if old.len() != new.len() { return false; }
        for (old, new) in old.iter().zip(new) {
            match &old.kind {
                NodeKind::Mesh { materials, .. } => {
                    for (slot, name) in materials.iter().enumerate() {
                        if !matches!(&new.kind, NodeKind::Mesh { materials, .. } if materials.get(slot) == Some(name)) { remove(name); }
                    }
                }
                NodeKind::Asset { materials, nodes, .. } => {
                    for (node, overrides) in nodes {
                        for (slot, name) in &overrides.materials {
                            if !matches!(&new.kind, NodeKind::Asset { nodes, .. } if nodes.get(node).and_then(|n| n.materials.get(slot)) == Some(name)) { remove(name); }
                        }
                    }
                    for (slot, name) in materials {
                        if !matches!(&new.kind, NodeKind::Asset { materials, .. } if materials.get(slot) == Some(name)) { remove(name); }
                    }
                }
                NodeKind::Light { material: Some(name), .. } => remove(name),
                _ => {}
            }
            if !visit(&old.children, &new.children, remove) { return false; }
        }
        true
    }
    installed.editable_poses = (0..installed.nodes.len()).map(|id|
        installed.displacement.is_none() && installed.probes.is_none() && installed.fibre.is_none()
            && (static_camera_placement(&installed.nodes, &installed.animation, id)
                || (installed.path.is_some() && !installed.nodes[id].dynamic
                    && installed.nodes[id].embedded.is_none()
                    && matches!(installed.nodes[id].node.kind, NodeKind::Mesh { .. })))).collect();
    installed.edit_animated_inputs = crate::materials::animated_inputs(authored)?;
    let bindings = &mut installed.editable_bindings;
    if bindings.is_empty() { return Ok(()); }
    bindings.retain(|name, _| !installed.edit_animated_inputs.contains_key(name) && authored.materials.get(name)
        .zip(installed.scene.materials.get(name)).is_some_and(|(old, stored)| old.inputs == stored.inputs && old.graph == stored.graph));
    // A session view is the last root node; the authored nodes precede it.
    let installed_nodes = &installed.scene.nodes[..installed.scene.nodes.len() - usize::from(installed.session_view.is_some())];
    if !visit(&authored.nodes, installed_nodes, &mut |name| { bindings.remove(name); }) {
        bindings.clear();
    }
    Ok(())
}

// Cameras are always evaluated for program uniforms, even with a static pose.
// Test transform/aim dependencies instead of the general evaluation flag.
fn static_camera_placement(nodes: &[crate::install::EvalNode], animation: &crate::animation::Plan, camera: usize) -> bool {
    use vork_scene::v2::{NodeProperty, TrackTarget};

    if !matches!(nodes[camera].node.kind, NodeKind::Camera { focus_object: None, .. }) { return false; }
    if matches!(nodes[camera].node.target, Some(vork_scene::AimTarget::Point(_)))
        && animation.targets().any(|target| matches!(target,
            TrackTarget::Node { node, property: NodeProperty::Target } if node == &nodes[camera].node.name))
    {
        return false;
    }
    let mut current = Some(camera);
    while let Some(index) = current {
        let node = &nodes[index];
        if node.embedded.is_some()
            || node.node.target.is_some() && !(index == camera && matches!(node.node.target, Some(vork_scene::AimTarget::Point(_))))
            || matches!(node.node.kind, NodeKind::Asset { .. })
            || animation.transforms_node(index)
        {
            return false;
        }
        current = node.parent;
    }
    true
}

/// The value changes between two decoded documents, or None when anything else
/// differs. Every unmasked byte is part of the installation identity, so a new
/// scene field fails closed without extending this classifier.
#[cfg(test)]
fn changes(before_scene: &Scene, after_scene: &Scene, cameras: &[bool], animation: &crate::animation::Plan) -> Result<Option<Vec<(usize, serde_json::Value)>>> {
    changes_with_bindings(before_scene, after_scene, cameras, animation, &[])
}
fn changes_with_bindings(before_scene: &Scene, after_scene: &Scene, cameras: &[bool], animation: &crate::animation::Plan, bindings: &[&str]) -> Result<Option<Vec<(usize, serde_json::Value)>>> {
    let mut before = serde_json::to_value(before_scene)?;
    let mut after = serde_json::to_value(after_scene)?;
    for &name in bindings {
        if before_scene.materials[name].graph.is_some() && after_scene.materials[name].graph.is_some() {
            before["materials"][name]["graph"] = serde_json::Value::Null;
            after["materials"][name]["graph"] = serde_json::Value::Null;
        }
        before["materials"][name]["inputs"] = serde_json::Value::Null;
        after["materials"][name]["inputs"] = serde_json::Value::Null;
    }
    let mut updates = Vec::new();
    // Only radiometric light values and eligible leaf poses are candidates.
    // The planner still checks their installed transport and placement facts.
    // Animated values have defaults captured by the plan and must be rebound.
    let animated_lights: std::collections::BTreeSet<_> = animation.targets().filter_map(|target| {
        use vork_scene::v2::{TrackTarget, NodeProperty};
        match target {
            TrackTarget::Node {node, property: NodeProperty::Energy | NodeProperty::Color} => Some(node.as_str()),
            _ => None,
        }
    }).collect();
    fn strip(value: &mut serde_json::Value, animated_lights: &std::collections::BTreeSet<&str>, cameras: &[bool], updates: &mut Vec<(usize, serde_json::Value)>, index: &mut usize) {
        for node in value.as_array_mut().into_iter().flatten() {
            let id = *index;
            *index += 1;
            let animated_light = node["name"].as_str().is_some_and(|name| animated_lights.contains(name));
            if node["type"] == "light" && !animated_light {
                let mut fields = serde_json::Map::new();
                for field in ["energy", "color"] {
                    if let Some(v) = node.as_object_mut().unwrap().remove(field) { fields.insert(field.into(), v); }
                }
                updates.push((id, fields.into()));
            }
            if (node["type"] == "camera" || node["type"] == "mesh")
                && cameras.get(id).copied().unwrap_or(false)
                && node["children"].as_array().is_none_or(|c| c.is_empty())
            {
                let mut fields = serde_json::Map::new();
                for field in ["translation", "rotation", "scale"] {
                    if let Some(v) = node.as_object_mut().unwrap().remove(field) { fields.insert(field.into(), v); }
                }
                updates.push((id, fields.into()));
            }
            strip(&mut node["children"], animated_lights, cameras, updates, index);
        }
    }
    let mut previous = Vec::new();
    strip(&mut before["nodes"], &animated_lights, cameras, &mut previous, &mut 0);
    strip(&mut after["nodes"], &animated_lights, cameras, &mut updates, &mut 0);
    if before != after { return Ok(None); }
    // Equal masked documents have the same node order, types and eligibility.
    let changed = updates.into_iter().zip(previous)
        .filter_map(|(new, old)| (new != old).then_some(new)).collect();
    Ok(Some(changed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extras_paths_are_found_under_any_node() {
        for (path, extras) in [
            (json!(["nodes", "a", "extras"]), true),
            (json!(["nodes", "a", "extras", "vp_id"]), true),
            (json!(["nodes", 0, "children", "b", "extras", "x", 3]), true),
            (json!(["nodes", "extras", "translation"]), false),
            (json!(["nodes", "a", "children", "extras"]), false),
            (json!(["nodes", "car", "nodes", "Wheel", "extras"]), false),
            (json!(["materials", "extras", "inputs"]), false),
            (json!(["file", "extras"]), false),
        ] {
            assert_eq!(node_extras(&path), extras, "{path}");
        }
    }

    #[test]
    fn reopen_dependency_comparisons_are_linear() {
        use std::{cell::Cell, cmp::Ordering};

        struct PathKey<'a>(usize, &'a Cell<usize>);

        impl PartialEq for PathKey<'_> {
            fn eq(&self, other: &Self) -> bool { self.cmp(other).is_eq() }
        }
        impl Eq for PathKey<'_> {}
        impl PartialOrd for PathKey<'_> {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
        }
        impl Ord for PathKey<'_> {
            fn cmp(&self, other: &Self) -> Ordering {
                self.1.set(self.1.get() + 1);
                self.0.cmp(&other.0)
            }
        }

        const N: usize = 1024;
        let comparisons = Cell::new(0);
        let key = |index| PathKey(index, &comparisons);
        let before: Vec<_> = (0..N).map(|index| (key(index), 0)).collect();

        assert_eq!(changed_file_versions(&before, &before).count(), 0);
        assert!(comparisons.get() <= 2 * N, "unchanged files took {} path comparisons", comparisons.get());

        comparisons.set(0);
        // The first path disappeared, the last is new, and two retained paths changed.
        let after: Vec<_> = (1..=N).map(|index| (key(index), usize::from(index <= 2 || index == N))).collect();
        let changed: Vec<_> = changed_file_versions(&before, &after).map(|file| file.0).collect();
        assert_eq!(changed, [1, 2]);
        assert!(comparisons.get() <= 2 * N, "edited files took {} path comparisons", comparisons.get());
    }

    #[test]
    fn audit_view_ray_uses_inherited_visibility_at_each_instance_time() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        for (property, shown, hidden) in [
            ("visible", json!(true), json!(false)),
            ("scale", json!([1, 1, 1]), json!([0, 1, 1])),
        ] {
            let document = json!({"version":2,
                "buffers":{
                    "positions":{"type":"vec3","data":[[0,0,0],[3,0,0]]},
                    "times":{"type":"f32","data":[0,1]}
                },
                "nodes":[{"type":"camera"},{"name":"parent","children":[
                    {"type":"mesh","name":"copies","geometry":{"std":"box","size":[1,1,1]},
                     "instances":{"attributes":{"TRANSLATION":"positions","time_offset":"times"}}}
                ]}],
                "animation":[{"tracks":[{"path":["nodes","parent",property],
                    "interpolation":"STEP","keys":[[0,shown],[1,hidden],[2,shown]]}]}]
            });
            let mut worker = Worker::new();
            worker.open(Source::Document { document, base })?;
            let answers = worker.ask(&json!([
                {"ray":{"origin":[0,0,4],"direction":[0,0,-1]},"at":[0,1]},
                {"ray":{"origin":[3,0,4],"direction":[0,0,-1]},"at":[0,1]}
            ]))?;
            assert_eq!(answers[0][0]["instance"], 0, "{property}: {answers}");
            assert_eq!(answers[0][1], serde_json::Value::Null, "{property}: {answers}");
            assert_eq!(answers[1][0], serde_json::Value::Null, "{property}: {answers}");
            assert_eq!(answers[1][1]["instance"], 1, "{property}: {answers}");
        }
        Ok(())
    }

    #[test]
    fn audit_view_ray_skips_placement_data_for_hidden_instances() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        for (property, hidden, shown) in [
            ("visible", json!(false), json!(true)),
            ("scale", json!([0, 1, 1]), json!([1, 1, 1])),
        ] {
            for shifted in [false, true] {
                let mut document = json!({"version":2,
                    "buffers":{
                        "positions":{"type":"vec3","data":[[0,0,0],[3,0,0]]},
                        "times":{"type":"f32","data":[1,2]}
                    },
                    "programs":{"move":{"schedule":"frame","dispatch":2,
                        "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { p_store(c.id.x, float3(0,0,0)); }"}},
                    "materials":{"move":{"program":"move","inputs":{"p":{"buffer":"positions"}}}},
                    "nodes":[{"type":"camera"},
                        {"type":"mesh","name":"target","geometry":{"std":"box","size":[1,1,1]}},
                        {"name":"parent","children":[
                            {"type":"mesh","name":"copies","geometry":{"std":"box","size":[1,1,1]},
                             "instances":{"attributes":{"TRANSLATION":"positions"}}}
                        ]}
                    ],
                    "animation":[{"tracks":[{"path":["nodes","parent",property],
                        "interpolation":"STEP","keys":[[0,shown],[1,hidden],[3,shown]]}]}]
                });
                let (hidden_at, visible_at) = if shifted {
                    document["nodes"][2]["children"][0]["instances"]["attributes"]["time_offset"] = json!("times");
                    (0, 1)
                } else {
                    (1, 3)
                };
                let mut worker = Worker::new();
                worker.open(Source::Document { document, base })?;
                let question = |at| json!([{"ray":{"origin":[0,0,4],"direction":[0,0,-1]},"at":at}]);
                let answer = worker.ask(&question(hidden_at))
                    .with_context(|| format!("{property}, shifted={shifted}: hidden placements should be skipped"))?;
                assert_eq!(answer[0]["node"], "target", "{answer}");
                let error = worker.ask(&question(visible_at)).unwrap_err();
                assert!(format!("{error:#}").contains("GPU program writing buffer \"positions\""), "{error:#}");
            }
        }
        Ok(())
    }

    fn audit_view_shot(base: &Path) -> Result<Shot> {
        Ok(Shot {
            out: vec![base.join("look.png").into()],
            profile: Some(vork_scene::Profile::load("std/final")?),
            settings: serde_json::from_value(json!({"samples":1,"denoise":false}))?,
            ..Default::default()
        })
    }

    #[test]
    #[ignore = "requires Vulkan and pinned Slang"]
    fn audit_view_reopen_defers_a_canvas_install() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut worker = Worker::new();
        let world = json!({"version":2,"render":{"resolution":[16,16]},
            "nodes":[{"type":"camera","name":"main"},{"type":"mesh","geometry":{"std":"box"}}]});
        worker.open(Source::Document { document: world, base })?;
        let plain = audit_view_shot(base)?;
        let mut view = plain.clone();
        view.view = Some(serde_json::from_value(json!({"translation":[0,0,4]}))?);
        worker.render(view.clone())?;
        let canvas = json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[16,16]},
            "nodes":[{"type":"path","d":"M0 0H16V16H0Z","fill":"white"}]});
        assert_eq!(worker.open(Source::Document { document: canvas, base })?.revision, 2);
        let delivery = worker.delivery_scene().unwrap();
        assert!(!view.admits_eager_replacement(&delivery));
        assert!(plain.admits_eager_replacement(&delivery));
        assert!(format!("{:#}", worker.render(view).unwrap_err()).contains("view requires a 3D world"));
        worker.render(plain)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan and pinned Slang"]
    fn audit_view_renders_a_camera_free_world() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut worker = Worker::new();
        let world = json!({"version":2,"render":{"resolution":[16,16]},
            "nodes":[{"type":"mesh","name":"box","geometry":{"std":"box"}}]});
        assert_eq!(worker.open(Source::Document { document: world, base })?.revision, 1);
        let plain = audit_view_shot(base)?;
        assert!(format!("{:#}", worker.render(plain.clone()).unwrap_err()).contains("at least one camera"));
        let mut view = plain;
        view.view = Some(serde_json::from_value(json!({"translation":[0,0,4]}))?);
        worker.render(view)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan and pinned Slang"]
    fn audit_view_warm_render_does_not_materialize_the_scene() -> Result<()> {
        use std::sync::atomic::Ordering;
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut worker = Worker::new();
        let world = json!({"version":2,"render":{"resolution":[16,16]},
            "nodes":[{"type":"camera"},{"type":"mesh","geometry":{"std":"box"}}]});
        worker.open(Source::Document { document: world, base })?;
        let mut shot = audit_view_shot(base)?;
        shot.view = Some(serde_json::from_value(json!({"translation":[0,0,4]}))?);
        let materializations = shot.view.as_ref().unwrap().materializations.clone();
        worker.render(shot.clone())?;
        assert_eq!(materializations.load(Ordering::Relaxed), 1);
        let (report, _) = worker.render(shot.clone())?;
        assert_eq!(report["install_reused"], true);
        assert_eq!(materializations.load(Ordering::Relaxed), 1);
        shot.resolution = Some([24, 16]);
        shot.view.as_mut().unwrap().translation[0] = 0.25;
        assert_eq!(worker.render(shot)?.0["install_reused"], true);
        assert_eq!(materializations.load(Ordering::Relaxed), 1);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan and pinned Slang"]
    fn audit_view_authored_name_reuses_and_accepts_a_view() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut worker = Worker::new();
        let world = json!({"version":2,"render":{"resolution":[16,16]},
            "materials":{"~view":{"program":"std/openpbr"}},
            "nodes":[{"type":"camera","translation":[0,0,4]},
                {"type":"mesh","name":"~view","geometry":{"std":"box"},"materials":["~view"]}]});
        let mut reserved = world.clone();
        reserved["nodes"][1]["name"] = json!(vork_scene::v2::Node::SESSION_VIEW_NAME);
        assert!(format!("{:#}", worker.open(Source::Document { document: reserved, base }).unwrap_err())
            .contains("'/' is not allowed in names"));
        worker.open(Source::Document { document: world.clone(), base })?;
        let mut shot = audit_view_shot(base)?;
        worker.render(shot.clone())?;
        assert_eq!(worker.render(shot.clone())?.0["install_reused"], true);
        shot.view = Some(serde_json::from_value(json!({"translation":[0,0,5]}))?);
        worker.render(shot.clone())?;
        let sidecar: serde_json::Value = serde_json::from_slice(&std::fs::read(base.join("look.png.meta.json"))?)?;
        assert_eq!(sidecar["frames"][0]["camera"], "~view");
        let mut edited = world;
        edited["nodes"][1]["translation"] = json!([0.15, 0, 0]);
        assert_eq!(worker.open(Source::Document { document: edited, base })?.revision, 2);
        assert_eq!(worker.render(shot)?.0["install_reused"], true);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn kept_scene_swap_releases_outgoing_buffers_before_delivery() -> Result<()> {
        struct DeliveryProbe<F>(F, std::sync::OnceLock<u64>);
        impl<F: Fn() -> u64 + Send + Sync> super::super::StopSignal for DeliveryProbe<F> {
            fn requested(&self) -> bool {
                self.1.get_or_init(&self.0);
                false
            }
        }

        let dir = tempfile::tempdir()?;
        let mut worker = Worker::new();
        worker.open(Source::Document { base: dir.path(), document: json!({
            "version":2, "render":{"resolution":[16,16]}, "nodes":[
                {"type":"camera","translation":[0,0,4]},
                {"type":"mesh","geometry":{"std":"sphere","radius":1}}
            ]
        }) })?;
        let shot = Shot { out: vec![dir.path().join("frame.png").into()], ..Default::default() };
        worker.render(shot.clone())?;
        let outgoing = worker.open.as_ref().unwrap().installed.as_ref().unwrap()
            .static_resources().unwrap().retained_buffer_bytes();
        assert!(outgoing() > 0, "the outgoing mesh must own live geometry buffers");
        let probe = Arc::new(DeliveryProbe(outgoing, Default::default()));
        let (report, _) = worker.render(Shot {
            edit: Some(|scene| { scene.nodes.truncate(1); Ok(()) }),
            stop: Some(probe.clone()),
            ..shot
        })?;
        assert_eq!(report["device_reused"], true);
        assert_eq!(report["install_reused"], false);
        assert_eq!(probe.1.get(), Some(&0), "outgoing GPU buffer bytes at frame delivery");
        Ok(())
    }

    fn photon_worker(dir: &tempfile::TempDir, reuse_first_map: bool) -> Result<(Worker, Arc<SessionRenderer>)> {
        let mut worker = Worker::new();
        worker.open(Source::Document { base: dir.path(), document: json!({
            "version": 2, "render": {"resolution": [64, 48]},
            "materials": {
                "matte": {"inputs": {"base_color": [0.5,0.5,0.5], "specular_weight": 0.0}},
                "glass": {"inputs": {"transmission_weight": 1.0, "specular_ior": 1.5, "specular_roughness": 0.01}}
            },
            "nodes": [
                {"type":"camera","translation":[0,2.8,4.4],"rotation":[-0.2756374,0,0,0.9612617]},
                {"type":"light","shape":"sun","energy":4,"angle":0.01,"rotation":[-0.9063078,0,0,0.4226183]},
                {"type":"mesh","geometry":{"std":"box","size":[14,0.1,14]},"translation":[0,-0.05,0],"materials":["matte"]},
                {"type":"mesh","geometry":{"std":"sphere","radius":0.5,"rings":20,"segments":36},"translation":[0,0.52,-0.4],"materials":["glass"]}
            ]
        }) })?;
        let mut renderer = crate::test_renderer()?;
        renderer.device_memory = 512 << 20;
        renderer.test_path_launches = Some(std::sync::Mutex::new(crate::graph::TestPathLaunches {
            max_rays: 8192, split_film: true, reuse_first_map, ..Default::default()
        }));
        let renderer = SessionRenderer::new(renderer);
        worker.renderer = Some(renderer.clone());
        Ok((worker, renderer))
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn retained_photon_resizes_retire_obsolete_backings() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (mut worker, renderer) = photon_worker(&dir, false)?;
        let profile = vork_scene::Profile::parse("fixed",
            br#"{"version":5,"base":"std/path","sampling":{"samples":18,"noise_target":null}}"#)?;
        let mut previous = std::sync::Weak::new();
        let layouts = (12..=20).map(|scale| (scale, 18))
            .chain([(20, 8), (20, 18)])
            .chain((12..20).rev().map(|scale| (scale, 18)));
        for (index, (scale, budget)) in layouts.enumerate() {
            let size = [4 * scale, 3 * scale];
            let (report, _) = worker.render(Shot {
                resolution: Some(size),
                out: vec![dir.path().join("resize-%06d.exr").into()],
                at: Some(vork_time::Clock::binary(0.0)),
                outputs: vec![super::super::Output::Color, super::super::Output::DenoisingAlbedo],
                profile: Some(profile.clone()),
                settings: serde_json::from_value(json!({"samples": budget}))?,
                sample_window: Some(super::super::SampleWindow { first: 0, end: budget, budget, denoise: Some(false) }),
                ..Default::default()
            })?;
            if index != 0 { assert_eq!(report["install_reused"], true); }
            assert!(previous.upgrade().is_none(), "previous slot storage still pinned");
            let Kept::World(world, _) = &worker.open.as_ref().unwrap().installed.as_ref().unwrap().kept else {
                panic!("expected retained path scene");
            };
            assert_eq!(world.render().resolution, size);
            assert_eq!(world.render().settings.samples as usize, budget);
            let bytes = world.transient_bytes().1;
            assert!(bytes > 0);
            // Compare with this slot's actual bindings. A background pipeline
            // promotion can change the live allocation at the same resolution.
            let live = world.transients.take_requested_backing_bytes();
            eprintln!("{size:?} at {budget} samples: {bytes} retained, {live} requested");
            assert_eq!(bytes, live, "{size:?} at {budget} samples");
            previous = Arc::downgrade(&world.transients.retain());
        }
        let launches = renderer.test_path_launches.as_ref().unwrap().lock().unwrap();
        assert!(!launches.emitted.is_empty());
        assert!(launches.subsets.iter().any(|&(_, count, interval)| count < interval));
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn cancelled_photon_reset_preserves_deferred_continuation() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Replacement(Arc<AtomicBool>);
        impl super::super::StopSignal for Replacement {
            fn requested(&self) -> bool { self.0.load(Ordering::Acquire) }
            fn superseding(&self) -> bool { true }
        }

        let dir = tempfile::tempdir()?;
        let (mut worker, renderer) = photon_worker(&dir, true)?;
        let launches = renderer.test_path_launches.as_ref().unwrap();
        let profile = vork_scene::Profile::parse("fixed",
            br#"{"version":5,"base":"std/path","sampling":{"samples":18,"noise_target":null}}"#)?;
        let shot = |name: &str, first, end| Shot {
            out: vec![dir.path().join(format!("{name}-%06d.exr")).into()],
            at: Some(vork_time::Clock::binary(0.0)),
            outputs: vec![super::super::Output::Color, super::super::Output::DenoisingAlbedo],
            profile: Some(profile.clone()),
            sample_window: Some(super::super::SampleWindow { first, end, budget: 18, denoise: Some(false) }),
            ..Default::default()
        };
        worker.render(shot("full", 0, 4))?;
        assert_eq!(std::mem::take(&mut launches.lock().unwrap().subsets), [(0,2,4), (2,2,4)]);
        worker.render(shot("prefix", 0, 2))?;
        assert!(!launches.lock().unwrap().reuse_first_map);
        let stop = Arc::new(AtomicBool::new(false));
        launches.lock().unwrap().stop_after_reset = Some(stop.clone());
        let (report, _) = worker.render(Shot {
            stop: Some(Arc::new(Replacement(stop.clone()))),
            ..shot("replacement", 0, 4)
        })?;
        assert!(stop.load(Ordering::Acquire));
        assert_eq!(report["interrupted"], true);
        worker.render(shot("resumed", 2, 4))?;
        let observed = launches.lock().unwrap();
        assert_eq!(observed.subsets, [(0,2,4), (2,2,4)]);
        assert_eq!(observed.emitted.len(), 3);
        let full = linear_pixels(&dir.path().join("full-000000.exr"))?;
        let resumed = linear_pixels(&dir.path().join("resumed-000000.exr"))?;
        assert!(full.iter().any(|p| p[0] > 0.5));
        assert!(full.iter().map(|p| p.map(f32::to_bits)).eq(resumed.iter().map(|p| p.map(f32::to_bits))));
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn mid_frame_supersedes_aborts_static_raster_and_recovers() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct MidFrameStop {
            checks: AtomicUsize,
            trigger_at: usize,
        }
        impl super::super::StopSignal for MidFrameStop {
            fn requested(&self) -> bool {
                self.checks.fetch_add(1, Ordering::AcqRel) + 1 >= self.trigger_at
            }
            fn superseding(&self) -> bool { true }
        }

        let dir = tempfile::tempdir()?;
        let mut worker = Worker::new();
        worker.open(Source::Document { base: dir.path(), document: json!({
            "version": 2, "render": {"resolution": [32, 32]}, "nodes": [
                {"type": "camera", "translation": [0, 0, 4]},
                {"type": "light", "shape": "sun", "energy": 3.0},
                {"type": "mesh", "geometry": {"std": "sphere", "radius": 1}}
            ]
        }) })?;
        // Warm installation with one normal render first.
        let pixels = std::sync::Arc::new(std::sync::OnceLock::new());
        let (warm, _) = worker.render(Shot {
            outputs: vec![super::super::Output::Color],
            reply_pixels: Some(pixels.clone()),
            no_write: true,
            profile: Some(vork_scene::Profile::load("std/final")?),
            ..Default::default()
        })?;
        assert_ne!(warm["interrupted"], true);
        assert_eq!(pixels.get().unwrap().len(), 32 * 32 * 4);

        // Trigger stop mid-frame during encode_sample (after frame loop check and sample loop check).
        let stop = Arc::new(MidFrameStop { checks: AtomicUsize::new(0), trigger_at: 4 });
        let aborted_pixels = std::sync::Arc::new(std::sync::OnceLock::new());
        let (aborted, _) = worker.render(Shot {
            outputs: vec![super::super::Output::Color],
            reply_pixels: Some(aborted_pixels.clone()),
            no_write: true,
            profile: Some(vork_scene::Profile::load("std/final")?),
            stop: Some(stop.clone()),
            ..Default::default()
        })?;
        assert_eq!(aborted["interrupted"], true, "mid-frame stop must mark shot interrupted");
        assert!(aborted_pixels.get().is_none(), "aborted frame must not deliver pixels");
        assert!(stop.checks.load(Ordering::Acquire) >= 4, "stop must be polled mid-frame");

        // Follow-up render must immediately succeed reusing the same installation.
        let next_pixels = std::sync::Arc::new(std::sync::OnceLock::new());
        let (recovered, _) = worker.render(Shot {
            outputs: vec![super::super::Output::Color],
            reply_pixels: Some(next_pixels.clone()),
            no_write: true,
            profile: Some(vork_scene::Profile::load("std/final")?),
            ..Default::default()
        })?;
        assert_ne!(recovered["interrupted"], true);
        assert_eq!(recovered["install_reused"], true);
        assert_eq!(next_pixels.get().unwrap().len(), 32 * 32 * 4);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn mid_frame_abort_rebuilds_cold_tlas_and_reuploads_moved_objects() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct StopAtCheck {
            checks: AtomicUsize,
            trigger_at: usize,
        }
        impl super::super::StopSignal for StopAtCheck {
            fn requested(&self) -> bool {
                self.checks.fetch_add(1, Ordering::AcqRel) + 1 >= self.trigger_at
            }
            fn superseding(&self) -> bool { true }
        }

        let dir = tempfile::tempdir()?;
        let document = json!({
            "version": 2,
            "render": {"resolution": [32, 32], "fps": 24, "duration": 2.0},
            "nodes": [
                {"type": "camera", "translation": [0, 0, 5]},
                {"type": "light", "shape": "sun", "energy": 3.0},
                {"type": "mesh", "name": "ball", "translation": [-1.5, 0, 0],
                 "geometry": {"std": "sphere", "radius": 0.9}}
            ],
            "animation": [{"tracks": [{
                "path": ["nodes", "ball", "translation"],
                "interpolation": "STEP",
                "keys": [[0, [-1.5, 0, 0]], [1, [1.5, 0, 0]]]
            }]}]
        });
        let path_shot = |at: f32, stop: Option<Arc<dyn super::super::StopSignal>>| {
            let pixels = Arc::new(std::sync::OnceLock::new());
            let shot = Shot {
                outputs: vec![super::super::Output::Color],
                reply_pixels: Some(pixels.clone()),
                no_write: true,
                at: Some(vork_time::Clock::binary(at)),
                profile: Some(vork_scene::Profile::load("std/path").unwrap()),
                settings: [("samples".into(), 1.into()), ("denoise".into(), false.into())].into_iter().collect(),
                stop,
                ..Default::default()
            };
            (shot, pixels)
        };

        let mut worker = Worker::new();
        worker.open(Source::Document { base: dir.path(), document: document.clone() })?;

        // Cold first exposure aborted right after Pass::Rays encodes into the
        // unsubmitted encoder must invalidate RayStructures so the follow-up
        // shot rebuilds the scene TLAS instead of tripping validation.
        let cold_stop = Arc::new(StopAtCheck { checks: AtomicUsize::new(0), trigger_at: 4 });
        let (shot, cold_aborted_pixels) = path_shot(0.0, Some(cold_stop.clone()));
        let (cold_aborted, _) = worker.render(shot)?;
        assert_eq!(cold_aborted["interrupted"], true);
        assert!(cold_aborted_pixels.get().is_none());

        let (shot, t0_pixels) = path_shot(0.0, None);
        let (t0_report, _) = worker.render(shot)?;
        assert_ne!(t0_report["interrupted"], true);
        assert_eq!(t0_report["install_reused"], true);
        let t0_bytes = t0_pixels.get().unwrap().clone();
        assert_eq!(t0_bytes.len(), 32 * 32 * 4);

        // Warm exposure at t=1 aborted after prepare_values updates CPU
        // object_values and Pass::Rays encodes must invalidate dirty_objects
        // and TLAS state so the follow-up render at t=1 publishes the moved
        // sphere rather than rendering stale t=0 geometry.
        let warm_stop = Arc::new(StopAtCheck { checks: AtomicUsize::new(0), trigger_at: 4 });
        let (shot, warm_aborted_pixels) = path_shot(1.0, Some(warm_stop));
        let (warm_aborted, _) = worker.render(shot)?;
        assert_eq!(warm_aborted["interrupted"], true);
        assert!(warm_aborted_pixels.get().is_none());

        let (shot, t1_pixels) = path_shot(1.0, None);
        let (t1_report, _) = worker.render(shot)?;
        assert_ne!(t1_report["interrupted"], true);
        assert_eq!(t1_report["install_reused"], true);
        let t1_bytes = t1_pixels.get().unwrap().clone();

        let mut reference_worker = Worker::new();
        reference_worker.open(Source::Document { base: dir.path(), document })?;
        let (shot, ref_t1_pixels) = path_shot(1.0, None);
        let (ref_report, _) = reference_worker.render(shot)?;
        assert_ne!(ref_report["interrupted"], true);
        let ref_t1_bytes = ref_t1_pixels.get().unwrap().clone();

        let mean_diff = |a: &[u8], b: &[u8]| -> f64 {
            a.iter().zip(b).map(|(&x, &y)| f64::from(x.abs_diff(y))).sum::<f64>() / a.len() as f64
        };
        let max_diff = |a: &[u8], b: &[u8]| -> u8 {
            a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y)).max().unwrap_or(0)
        };
        assert!(mean_diff(&t1_bytes, &t0_bytes) > 5.0,
            "t=1 must reflect the moved sphere rather than stale t=0 buffers (mean diff {:.2})",
            mean_diff(&t1_bytes, &t0_bytes));
        assert!(max_diff(&t1_bytes, &ref_t1_bytes) <= 2,
            "reused install after mid-frame abort must match fresh render at t=1 (max channel diff {})",
            max_diff(&t1_bytes, &ref_t1_bytes));
        Ok(())
    }

    #[test]
    fn frame_budget_refuses_2d_canvas() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut canvas_worker = Worker::new();
        canvas_worker.open(Source::Document { base: dir.path(), document: json!({
            "version": 2,
            "composition": {"space": "2d"},
            "render": {"resolution": [64, 64]},
            "nodes": []
        }) })?;
        let canvas_err = canvas_worker.render(Shot {
            outputs: vec![super::super::Output::Color],
            reply_pixels: Some(Arc::new(std::sync::OnceLock::new())),
            no_write: true,
            frame_budget: Some(crate::realtime::FrameBudget { target_ms: 33.3, min_scale: None }),
            ..Default::default()
        }).err().context("2D canvas must refuse frame_budget")?;
        assert_eq!(crate::failure::kind(&canvas_err), Some(crate::failure::FailureKind::Requires3dScene));
        assert_eq!(crate::failure::exit_code(&canvas_err), 2);
        canvas_worker.close();
        Ok(())
    }

    #[test]
    fn frame_budget_rechecks_the_prior_compiler_receipt_on_return() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let module = dir.path().join("indirect.slang");
        let original = b"public float value() { return 1.; }";
        std::fs::write(&module, original)?;
        let capture = crate::programs::session_inputs::Capture::default();
        capture.lock().unwrap().record_source(&module, original)?;
        let fonts = FontInputs::default();
        let inputs = |compiler| -> Result<PreviewInputs> {
            Ok(PreviewInputs {
                digest: blake3::hash(b"unchanged"), omissions: Default::default(),
                base: dir.path().into(), assets: Default::default(), host: Default::default(),
                fonts: fonts.clone(), compiler,
                settings: vork_scene::Profile::load("std/previs")?.resolve(&Default::default())?,
            })
        };
        let prior = inputs(Some(capture))?;
        let reopened = inputs(Some(Default::default()))?;
        assert!(prior.matches(&reopened, false));
        std::fs::write(module, "public float value() { return 2.; }")?;
        assert!(!prior.matches(&reopened, false));
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan and pinned Slang"]
    fn frame_budget_delivers_narrow_frames_and_preserves_custom_lens_aspect() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for (target, expected, custom) in [
            ([16, 16], [16, 16], false),
            ([16, 64], [16, 32], false),
            ([64, 16], [32, 16], false),
            ([20, 80], [16, 40], false),
            ([80, 20], [40, 16], false),
            ([16, 64], [16, 32], true),
            ([20, 80], [16, 40], true),
        ] {
            let mut worker = Worker::new();
            let mut document = json!({
                "version": 2, "render": {"resolution":target, "duration":1},
                "nodes":[{"type":"camera","name":"main"}]
            });
            if custom {
                document["render"]["camera"] = json!("main");
                document["nodes"] = json!([{"type":"camera","name":"other"},
                    {"type":"node","name":"rig","children":[{"type":"camera","name":"main","material":"lens"}]}]);
                document["materials"] = json!({"lens":{"program":"portrait"}});
                document["programs"] = json!({"portrait":{"source":r#"
                    struct Inputs {};
                    CameraRay camera(CameraContext ctx, Inputs i) {
                        CameraRay ray;
                        ray.origin = ctx.origin;
                        ray.direction = ctx.forward;
                        ray.t_min = 0.1;
                        ray.t_max = 1000.;
                        return ray;
                    }
                    CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {
                        CameraCalibration c;
                        c.screen = float4(aspect == 0.25 ? 1. : -1., 1., 0., 0.);
                        c.clip = float4(0.1, 1000., 0., 1.);
                        return c;
                    }
                "#}});
            }
            worker.open(Source::Document { base: dir.path(), document })?;
            let mut cached = None;
            for (t, size) in [(0.,target), (0.1,target), (0.2,expected), (0.25,expected), (0.25,expected)] {
                let pixels = Arc::new(std::sync::OnceLock::new());
                let (report, _) = worker.render(Shot {
                    outputs: vec![super::super::Output::Color],
                    reply_pixels: Some(pixels.clone()),
                    no_write: true,
                    at: Some(vork_time::Clock::binary(t)),
                    profile: Some(vork_scene::Profile::load("std/final")?),
                    frame_budget: Some(crate::realtime::FrameBudget { target_ms: 0.001, min_scale: Some(0.5) }),
                    ..Default::default()
                })?;
                assert_eq!(report["frame_budget"]["resolution"], json!(size));
                assert_eq!(pixels.get().unwrap().len(), size[0] * size[1] * 4);
                assert_eq!(report["frame_budget"]["scale"], if size == target { 1.0 } else { 0.5 });
                if size == expected && size != target {
                    assert_eq!(report["install_reused"], true);
                    let installed = worker.open.as_ref().unwrap().installed.as_ref().unwrap();
                    let scene = &installed.world_look.as_ref().unwrap().scene;
                    if let Some(previous) = &cached {
                        assert!(Arc::ptr_eq(previous, scene));
                    }
                    cached = Some(scene.clone());
                }
            }
            let rest = Arc::new(std::sync::OnceLock::new());
            let (report, _) = worker.render(Shot {
                outputs: vec![super::super::Output::Color],
                reply_pixels: Some(rest.clone()),
                no_write: true,
                at: Some(vork_time::Clock::binary(0.25)),
                profile: Some(vork_scene::Profile::load("std/final")?),
                ..Default::default()
            })?;
            assert!(report["frame_budget"].is_null());
            assert_eq!(rest.get().unwrap().len(), target[0] * target[1] * 4);
            // The locked rung must be applied to the edited film.
            if custom { continue; }
            for preview in [true, true, false] {
                let pixels = Arc::new(std::sync::OnceLock::new());
                let (report, _) = worker.render(Shot {
                    edit: Some(|scene| { scene.render_mut().resolution = [32,96]; Ok(()) }),
                    outputs: vec![super::super::Output::Color],
                    reply_pixels: Some(pixels.clone()),
                    no_write: true,
                    at: Some(vork_time::Clock::binary(0.3)),
                    profile: Some(vork_scene::Profile::load("std/final")?),
                    frame_budget: preview.then_some(crate::realtime::FrameBudget { target_ms: 0.001, min_scale: Some(0.5) }),
                    ..Default::default()
                })?;
                if preview {
                    assert_eq!(report["frame_budget"]["target_resolution"], json!([32,96]));
                    assert_eq!(report["frame_budget"]["resolution"], json!([16,48]));
                    assert_eq!(pixels.get().unwrap().len(), 16 * 48 * 4);
                } else {
                    assert_eq!(pixels.get().unwrap().len(), 32 * 96 * 4);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn frame_budget_path_camera_samples_the_whole_requested_film() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut worker = Worker::new();
        worker.open(Source::Document { base: dir.path(), document: json!({
            "version":2, "render":{"resolution":[16,64],"duration":1,"background":[1,1,1]},
            "nodes":[{"type":"camera","name":"main","material":"lens"}],
            "materials":{"lens":{"program":"split"}},
            "programs":{"split":{"source":r#"
                struct Inputs {};
                CameraRay camera(CameraContext ctx, Inputs i) {
                    CameraRay ray;
                    ray.origin = ctx.origin;
                    ray.direction = ctx.forward;
                    ray.t_min = 0.1;
                    ray.t_max = 1000.;
                    ray.weight = all(ctx.film_size == float2(16.,64.)) && ctx.uv.y > 0.5
                        ? float3(1.) : float3(0.);
                    return ray;
                }
            "#}}
        }) })?;
        for t in [0., 0.1, 0.2] {
            let pixels = Arc::new(std::sync::OnceLock::new());
            let (report, _) = worker.render(Shot {
                outputs: vec![super::super::Output::Color],
                reply_pixels: Some(pixels.clone()),
                no_write: true,
                at: Some(vork_time::Clock::binary(t)),
                profile: Some(vork_scene::Profile::load("std/path")?),
                frame_budget: Some(crate::realtime::FrameBudget { target_ms: 0.001, min_scale: Some(0.5) }),
                ..Default::default()
            })?;
            if t == 0.2 {
                assert_eq!(report["frame_budget"]["resolution"], json!([16,32]));
                let bytes = pixels.get().unwrap();
                // Rows 8 and 24 straddle the midpoint even with pixel filtering.
                assert!(bytes[4*(8*16+8)] < 16 && bytes[4*(24*16+8)] > 128);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn frame_budget_reopens_only_unchanged_documents_at_the_learned_scale() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut worker = Worker::new();
        let a = json!({
            "version": 2, "render": {"resolution": [96, 96], "camera": "cam"},
            "nodes": [{"type":"camera","name":"cam","translation":[0,0,4]},
                {"type":"mesh","geometry":{"std":"sphere","radius":1},"materials":["screen"]}],
            "images":{"feed":{"render":{"camera":"cam","root":"cam","resolution":[64,64]}}},
            "materials":{"screen":{"inputs":{"emission_color":{"image":"feed"},"emission_luminance":1}}}
        });
        let b = json!({"version":2, "render":{"resolution":[96,96]}, "nodes":[{"type":"camera"}]});
        let mut edited = a.clone();
        edited["images"]["feed"]["render"]["resolution"] = json!([32,32]);
        for (document, size) in [(&a,96), (&b,96), (&a,48), (&b,48), (&edited,96)] {
            worker.open(Source::Document { base: dir.path(), document: document.clone() })?;
            let pixels = Arc::new(std::sync::OnceLock::new());
            let (report, _) = worker.render(Shot {
                outputs: vec![super::super::Output::Color],
                reply_pixels: Some(pixels.clone()),
                no_write: true,
                profile: Some(vork_scene::Profile::load("std/previs")?),
                frame_budget: Some(crate::realtime::FrameBudget { target_ms: 0.001, min_scale: Some(0.5) }),
                ..Default::default()
            })?;
            assert_eq!(report["frame_budget"]["resolution"], json!([size,size]));
            assert_eq!(pixels.get().unwrap().len(), size * size * 4);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn frame_budget_adapts_while_moving_and_refines_to_unbudgeted_quality() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut worker = Worker::new();
        worker.open(Source::Document { base: dir.path(), document: json!({
            "version": 2,
            "render": {"resolution": [64, 64], "fps": 24, "duration": 2.0},
            "nodes": [
                {"type": "camera", "translation": [0, 0, 4]},
                {"type": "light", "shape": "sun", "energy": 3.0},
                {"type": "mesh", "geometry": {"std": "sphere", "radius": 1}}
            ]
        }) })?;

        // Reference unbudgeted std/final picture at t=0.2.
        let ref_pixels = Arc::new(std::sync::OnceLock::new());
        let (ref_report, _) = worker.render(Shot {
            outputs: vec![super::super::Output::Color],
            reply_pixels: Some(ref_pixels.clone()),
            no_write: true,
            at: Some(vork_time::Clock::binary(0.2)),
            profile: Some(vork_scene::Profile::load("std/final")?),
            ..Default::default()
        })?;
        assert!(ref_report["frame_budget"].is_null(), "unbudgeted render must not emit frame_budget");
        let ref_bytes = ref_pixels.get().unwrap().clone();
        assert_eq!(ref_bytes.len(), 64 * 64 * 4);

        // Moving frames with an impossible tight budget -> degrades to Direct and locks at the floor while reusing install.
        let budget = crate::realtime::FrameBudget { target_ms: 0.01, min_scale: Some(0.25) };
        let render_budgeted = |worker: &mut Worker, t: f64| -> Result<(serde_json::Value, Vec<u8>)> {
            let pixels = Arc::new(std::sync::OnceLock::new());
            let (report, _) = worker.render(Shot {
                outputs: vec![super::super::Output::Color],
                reply_pixels: Some(pixels.clone()),
                no_write: true,
                at: Some(vork_time::Clock::binary(t as f32)),
                profile: Some(vork_scene::Profile::load("std/final")?),
                frame_budget: Some(budget),
                ..Default::default()
            })?;
            Ok((report, pixels.get().unwrap().clone()))
        };

        let (m0, _) = render_budgeted(&mut worker, 0.0)?;
        assert_eq!(m0["install_reused"], true);
        assert_eq!(m0["frame_budget"]["tier"], "direct");
        assert_eq!(m0["frame_budget"]["refined"], false);

        // Entering a resolution can build the denoiser workspace. Allow one
        // more moving frame to supply a timing observation at that resolution.
        let (calibration, _) = render_budgeted(&mut worker, 0.05)?;
        assert_eq!(calibration["install_reused"], true);
        assert_eq!(calibration["frame_budget"]["tier"], "direct");

        let (m1, p1) = render_budgeted(&mut worker, 0.1)?;
        assert_eq!(m1["install_reused"], true);
        assert_eq!(m1["frame_budget"]["tier"], "direct");
        let locked_scale = m1["frame_budget"]["scale"].as_f64().unwrap();
        assert!(locked_scale < 1.0 && locked_scale >= 0.25, "expected downscaled moving frame, got {locked_scale}");
        let locked_len = p1.len();
        assert!(locked_len < ref_bytes.len());

        let (m2, p2) = render_budgeted(&mut worker, 0.2)?;
        assert_eq!(m2["install_reused"], true);
        assert_eq!(p2.len(), locked_len, "moving frames must hold one size through a movement");

        for at in [0.2, 0.2, 0.1, 0.1, 0.2, 0.1] {
            let (report, bytes) = render_budgeted(&mut worker, at)?;
            assert_eq!(report["frame_budget"]["tier"], "direct");
            assert_eq!(bytes.len(), locked_len);
        }
        let rest_pixels = Arc::new(std::sync::OnceLock::new());
        let (rest_report, _) = worker.render(Shot {
            outputs: vec![super::super::Output::Color],
            reply_pixels: Some(rest_pixels.clone()),
            no_write: true,
            at: Some(vork_time::Clock::binary(0.2)),
            profile: Some(vork_scene::Profile::load("std/final")?),
            ..Default::default()
        })?;
        assert_eq!(rest_report["install_reused"], true);
        assert_eq!(rest_pixels.get().unwrap(), &ref_bytes);
        assert_eq!(render_budgeted(&mut worker, 0.2)?.1.len(), locked_len);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn frame_budget_applies_planned_samples_without_secondary_passes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut worker = Worker::new();
        worker.open(Source::Document { base: dir.path(), document: json!({
            "version": 2,
            "render": {"resolution": [64, 64], "fps": 24, "duration": 2.0},
            "nodes": [
                {"type": "camera", "translation": [0, 0, 4]},
                {"type": "light", "shape": "sun", "energy": 3.0},
                {"type": "mesh", "geometry": {"std": "sphere", "radius": 1}}
            ]
        }) })?;

        let direct_profile = vork_scene::Profile::parse(
            "direct-8spp.json",
            br#"{"version":5,"primary":"raster","shading":"material","secondary":{"bounces":0},"sampling":{"samples":8},"reconstruct":"none"}"#,
        )?;
        let pose = |x: f32| -> Result<super::super::View> {
            Ok(serde_json::from_value(json!({"translation": [x, 0.0, 4.0]}))?)
        };

        // Unbudgeted 8-sample reference at pose B.
        let ref_pixels = Arc::new(std::sync::OnceLock::new());
        let (ref_report, _) = worker.render(Shot {
            outputs: vec![super::super::Output::Color],
            reply_pixels: Some(ref_pixels.clone()),
            no_write: true,
            view: Some(pose(0.25)?),
            profile: Some(direct_profile.clone()),
            ..Default::default()
        })?;
        assert!(ref_report["frame_budget"].is_null());
        assert_eq!(ref_report["render_settings"]["samples"], 8);
        let ref_bytes = ref_pixels.get().unwrap().clone();
        assert_eq!(ref_bytes.len(), 64 * 64 * 4);

        let render_budgeted = |worker: &mut Worker, x: f32, budget: crate::realtime::FrameBudget| -> Result<(serde_json::Value, Vec<u8>)> {
            let pixels = Arc::new(std::sync::OnceLock::new());
            let (report, _) = worker.render(Shot {
                outputs: vec![super::super::Output::Color],
                reply_pixels: Some(pixels.clone()),
                no_write: true,
                view: Some(pose(x)?),
                profile: Some(direct_profile.clone()),
                frame_budget: Some(budget),
                ..Default::default()
            })?;
            Ok((report, pixels.get().unwrap().clone()))
        };

        // Phase 1: tight budget -> first move is Final tier, 1.0x scale, 1 sample;
        // subsequent moves and repeats retain target_samples == 8 while downscaled.
        let tight = crate::realtime::FrameBudget { target_ms: 0.01, min_scale: Some(0.25) };
        let (m0, p0) = render_budgeted(&mut worker, 0.0, tight)?;
        assert_eq!(m0["install_reused"], true);
        assert_eq!(m0["render_settings"]["samples"], 1, "first moving frame must execute 1 planned sample, not all 8");
        assert_eq!(m0["frame_budget"]["tier"], "final");
        assert_eq!(m0["frame_budget"]["scale"].as_f64().unwrap(), 1.0);
        assert_eq!(m0["frame_budget"]["samples"], 1);
        assert_eq!(m0["frame_budget"]["target_samples"], 8);
        assert_eq!(m0["frame_budget"]["refined"], false);
        assert_eq!(p0.len(), ref_bytes.len());

        let (m1, p1) = render_budgeted(&mut worker, 0.25, tight)?;
        assert_eq!(m1["install_reused"], true);
        assert_eq!(m1["render_settings"]["samples"], 1);
        assert_eq!(m1["frame_budget"]["tier"], "final");
        let scaled = m1["frame_budget"]["scale"].as_f64().unwrap();
        assert!(scaled < 1.0 && scaled >= 0.25, "expected downscaled moving frame, got {scaled}");
        assert_eq!(m1["frame_budget"]["samples"], 1);
        assert_eq!(m1["frame_budget"]["target_samples"], 8, "downscaled Final-tier move must preserve target_samples");
        assert_eq!(m1["frame_budget"]["refined"], false);
        assert!(p1.len() < ref_bytes.len());

        // Return to pose A, then B, before explicitly settling on B.
        for x in [0.0, 0.25] {
            let (report, pixels) = render_budgeted(&mut worker, x, tight)?;
            assert_eq!(report["frame_budget"]["refined"], false);
            assert_eq!(pixels.len(), p1.len());
        }
        let rest = Arc::new(std::sync::OnceLock::new());
        worker.render(Shot {
            outputs: vec![super::super::Output::Color], reply_pixels: Some(rest.clone()),
            no_write: true, view: Some(pose(0.25)?), profile: Some(direct_profile.clone()),
            ..Default::default()
        })?;
        assert_eq!(rest.get().unwrap(), &ref_bytes);
        let (repeat, bytes) = render_budgeted(&mut worker, 0.25, tight)?;
        assert_eq!(repeat["render_settings"]["samples"], 1);
        assert_eq!(bytes.len(), p1.len());

        let generous = crate::realtime::FrameBudget { target_ms: 60_000.0, min_scale: Some(0.25) };
        let (g0, _) = render_budgeted(&mut worker, -0.25, generous)?;
        assert_eq!(g0["install_reused"], true);
        assert_eq!(g0["render_settings"]["samples"], 1);
        assert_eq!(g0["frame_budget"]["tier"], "final");
        assert_eq!(g0["frame_budget"]["scale"].as_f64().unwrap(), 1.0);
        assert_eq!(g0["frame_budget"]["samples"], 1);
        assert_eq!(g0["frame_budget"]["target_samples"], 8);
        assert_eq!(g0["frame_budget"]["refined"], false);

        let (g1, _) = render_budgeted(&mut worker, 0.5, generous)?;
        assert_eq!(g1["install_reused"], true);
        assert_eq!(g1["render_settings"]["samples"], 2, "fast full-res moving frame should execute 2 planned samples");
        assert_eq!(g1["frame_budget"]["tier"], "final");
        assert_eq!(g1["frame_budget"]["scale"].as_f64().unwrap(), 1.0);
        assert_eq!(g1["frame_budget"]["samples"], 2);
        assert_eq!(g1["frame_budget"]["target_samples"], 8);
        assert_eq!(g1["frame_budget"]["refined"], false);

        let (repeat, _) = render_budgeted(&mut worker, 0.5, generous)?;
        assert_eq!(repeat["render_settings"]["samples"], 2);
        Ok(())
    }

    #[test]
    #[ignore = "requires a render-capable GPU"]
    fn inline_wet_terrain_keeps_the_device_it_uses_for_expansion() -> Result<()> {
        let dir = tempfile::tempdir()?;
        // The shared geometry cache keys on options, so make this bake unique.
        let hash = blake3::hash(dir.path().as_os_str().as_encoded_bytes());
        let spacing = 1. + f64::from(u32::from_le_bytes(hash.as_bytes()[..4].try_into()?)) / f64::from(u32::MAX);
        let document = |steps, rain| json!({
            "version":2, "render":{"resolution":[32,24],"fps":24},
            "geometry":{"ground":{"geo":"terrain","spacing":spacing,
                "height":[[0,2,4],[1,3,5],[0,2,4]],"erode":{"steps":steps,"rain":rain}}},
            "nodes":[{"type":"camera","translation":[2,4,8]},
                {"type":"mesh","geometry":"ground"}]
        });
        let mut worker = Worker::new();
        let base = dir.path();
        worker.open(Source::Document { document: document(1, 0.), base })?;
        assert!(worker.renderer.is_none());
        worker.open(Source::Document { document: document(2, 0.4), base })?;
        let renderer = worker.renderer.clone().context("wet expansion did not admit a renderer")?;
        worker.open(Source::Document { document: document(3, 0.4), base })?;
        assert!(Arc::ptr_eq(&renderer, worker.renderer.as_ref().unwrap()));
        Ok(())
    }

    #[test]
    fn a_kept_session_builds_terrain_once_a_revision_draws_it_and_answers_for_it_before() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let mut document = json!({"version":2, "render":{"resolution":[16,12]},
            "geometry":{
                "drawn":{"geo":"terrain","spacing":1,"height":[[0,0.5],[0.5,1]]},
                "unused":{"geo":"terrain","spacing":0.5,"height":[[0,1,0],[1,2,1],[0,1,0]]}},
            "nodes":[{"type":"camera","translation":[0,3,6]},{"type":"mesh","name":"ground","geometry":"drawn"}]});
        let positions = |scene: &Scene| -> Result<usize> {
            let geometry = scene.geometry.get("unused").context("no unused geometry")?;
            let words = crate::buffers::SceneBuffers::decode(scene, base)?;
            Ok(words.data[&geometry.attributes["POSITION"]].words.len() / 3)
        };
        let mut worker = Worker::new();
        worker.open(Source::Document { document: document.clone(), base })?;
        // Nothing draws it yet, but an answer about it is the built mesh.
        let normal = worker.ask(&json!([{"field":"geometry.unused.attributes.NORMAL"}]))?;
        assert!(normal[0].is_string(), "{normal}");
        // The next revision draws it.
        document["nodes"][1]["geometry"] = "unused".into();
        worker.open(Source::Document { document, base })?;
        assert_eq!(positions(&worker.open.as_ref().unwrap().decoded.scene)?, 9);
        Ok(())
    }

    #[test]
    fn a_kept_session_keeps_the_terrain_its_answers_build() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let document = json!({"version":2, "render":{"resolution":[16,12]},
            "geometry":{
                "drawn":{"geo":"terrain","spacing":1,"height":[[0,0.5],[0.5,1]]},
                "unused":{"geo":"terrain","spacing":0.5,"height":[[0,1,0],[1,2,1],[0,1,0]]},
                "other":{"geo":"terrain","spacing":2,"height":[[0,1],[1,0]]}},
            "nodes":[{"type":"camera","translation":[0,3,6]},{"type":"mesh","name":"ground","geometry":"drawn"}]});
        let builds = || crate::DEFERRED_BUILDS.with(std::cell::Cell::get);
        let mut worker = Worker::new();
        worker.open(Source::Document { document, base })?;
        // An ordinary first answer reads no terrain and builds none.
        let before = builds();
        worker.ask(&json!([{"node":"ground","read":"bounds"}]))?;
        assert_eq!(builds(), before);
        let first = worker.ask(&json!([{"field":"geometry.unused.attributes.POSITION"}]))?;
        assert_eq!(builds() - before, 1);
        // Later answers, about it or anything else, reuse that build.
        let position = first[0].as_str().context("POSITION names a buffer")?;
        let second = worker.ask(&json!([{"field":"geometry.unused.attributes.POSITION"}, {"node":"ground","read":"bounds"},
            {"field":format!("buffers.{position}.data")}]))?;
        assert_eq!((builds() - before, &first[0]), (1, &second[0]));
        assert_eq!(second[2].as_array().map(Vec::len), Some(9));
        Ok(())
    }

    #[test]
    fn a_kept_session_reads_more_terrain_without_decoding_its_inputs_again() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let document = json!({"version":2, "render":{"resolution":[16,12]},
            "geometry":{
                "drawn":{"geo":"terrain","spacing":1,"height":[[0,0.5],[0.5,1]]},
                "unused":{"geo":"terrain","spacing":0.5,"height":[[0,1,0],[1,2,1],[0,1,0]]},
                "other":{"geo":"terrain","spacing":2,"height":[[0,1,2],[1,0,1]]}},
            "nodes":[{"type":"camera","translation":[0,3,6]},{"type":"mesh","name":"ground","geometry":"drawn"}]});
        std::fs::write(base.join("scene.json"), serde_json::to_vec(&document)?)?;
        let decoded = || crate::ask::evaluation::CPU_SCENES.with(std::cell::Cell::get);
        let builds = || crate::DEFERRED_BUILDS.with(std::cell::Cell::get);
        let mut worker = Worker::new();
        worker.open(Source::Document { document, base })?;
        let (scenes, built) = (decoded(), builds());
        worker.ask(&json!([{"node":"ground","read":"bounds"}]))?;
        assert_eq!(decoded() - scenes, 1);
        // Each first read of another terrain builds that terrain alone and
        // adds it to the inputs the session already decoded.
        let mut kept = Vec::new();
        for name in ["unused", "other"] {
            let answer = worker.ask(&json!([{"field":format!("geometry.{name}.attributes.POSITION")}]))?;
            let position = answer[0].as_str().context("POSITION names a buffer")?.to_owned();
            let rows = worker.ask(&json!([{"field":format!("buffers.{position}.data")}, {"node":"ground","read":"bounds"}]))?;
            kept.push((position, rows));
        }
        assert_eq!((decoded() - scenes, builds() - built), (1, 2));
        // Answers equal a one-shot reader's, which decodes everything at once.
        for (position, rows) in kept {
            let fresh = crate::ask::run(&base.join("scene.json"), &json!([{"field":format!("buffers.{position}.data")},
                {"node":"ground","read":"bounds"}]), None)?;
            assert_eq!(rows, fresh);
        }
        Ok(())
    }

    #[test]
    fn reopening_with_a_terrain_nothing_draws_reports_the_change() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let mut document = json!({"version":2, "render":{"resolution":[16,12]},
            "geometry":{"drawn":{"geo":"terrain","spacing":1,"height":[[0,0.5],[0.5,1]]}},
            "nodes":[{"type":"camera","translation":[0,3,6]},{"type":"mesh","name":"ground","geometry":"drawn"}]});
        let mut worker = Worker::new();
        worker.open(Source::Document { document: document.clone(), base })?;
        let digest = worker.open.as_ref().unwrap().decoded.digest;
        document["geometry"]["added"] = json!({"geo":"terrain","spacing":0.5,"height":[[0,1],[1,2]]});
        let opened = worker.open(Source::Document { document: document.clone(), base })?;
        // Render-equivalent: nothing draws the new terrain.
        assert_eq!(worker.open.as_ref().unwrap().decoded.digest, digest);
        assert!(opened.changed.contains(&json!(["geometry","added"])), "{:?}", opened.changed);
        // The same document again changes nothing.
        let opened = worker.open(Source::Document { document, base })?;
        assert!(opened.changed.is_empty(), "{:?}", opened.changed);
        Ok(())
    }

    #[test]
    fn reopening_terrain_reports_adjacent_large_noise_seeds() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let mut document = json!({"version":2, "geometry":{"hill":{"geo":"terrain",
            "spacing":1, "height":[[0,1],[2,3]], "noise":{"amplitude":1,"wavelength":2,
            "seed":9007199254740992_u64}}}, "nodes":[{"type":"camera"}]});
        let mut worker = Worker::new();
        worker.open(Source::Document { document: document.clone(), base })?;
        document["geometry"]["hill"]["noise"]["seed"] = json!(9007199254740993_u64);
        let opened = worker.open(Source::Document { document, base })?;
        assert_eq!(opened.changed, vec![json!(["geometry","hill","noise","seed"])]);
        Ok(())
    }

    #[test]
    fn a_kept_boolean_expands_again_when_its_operand_file_changes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        let cutter = |size: f32| -> Result<()> {
            let (positions, _) = crate::modelling::box_columns([size; 3]);
            std::fs::write(dir.path().join("opening.bin"), bytemuck::cast_slice::<[f32; 3], u8>(&positions))?;
            Ok(())
        };
        let (wall, indices) = crate::modelling::box_columns([4., 3., 0.3]);
        std::fs::write(&path, serde_json::to_vec(&json!({"version":2,
            "render":{"resolution":[32,24],"fps":24},
            "buffers":{"wall":{"type":"vec3","data":wall},"opening":{"type":"vec3","file":"opening.bin"},
                "box_indices":{"type":"u32","data":indices}},
            "geometry":{
                "wall":{"attributes":{"POSITION":"wall"},"indices":"box_indices"},
                "opening":{"attributes":{"POSITION":"opening"},"indices":"box_indices"},
                "cut":{"geo":"boolean","operation":"difference","inputs":["wall","opening"]}},
            "materials":{"m":{}},
            // The wall's faces and the cutter's reveal faces are two slots.
            "nodes":[{"type":"camera","translation":[0,0,6]},{"type":"mesh","name":"part","geometry":"cut","materials":["m","m"]}]}))?)?;
        let fresh = || -> Result<blake3::Hash> {
            let scene = decode(&std::fs::read(&path)?, &path)?;
            Ok(crate::identity::digest::<vork_scene::v2::SceneFields>(&scene)?)
        };
        cutter(1.)?;
        let mut worker = Worker::new();
        worker.open(Source::File(&path))?;
        let initial = fresh()?;
        assert_eq!(worker.open.as_ref().unwrap().decoded.digest, initial);
        // Replace only the cutter's positions: the document bytes are unchanged.
        cutter(2.)?;
        worker.open(Source::File(&path))?;
        let reopened = worker.open.as_ref().unwrap().decoded.digest;
        assert_ne!(reopened, initial);
        assert_eq!(reopened, fresh()?, "the reopened boolean must be the fresh one, not the kept expansion");
        Ok(())
    }

    #[test]
    fn graph_profile_is_selected_after_open_for_each_picture() -> Result<()> {
        let mut worker = Worker::new();
        worker.open(Source::Document { base: Path::new("."), document: json!({
            "version":2, "nodes":[{"type":"camera"}],
            "materials":{"paint":{"graph":{"surface":{"op":"open_pbr_surface"}}}}
        }) })?;
        let open = worker.open.as_ref().unwrap();
        for name in ["std/final", "std/path", "std/previs", "std/path"] {
            let profile = vork_scene::Profile::load(name)?;
            let settings = profile.resolve(&Default::default())?;
            super::super::admit_picture(open.decoded.scene.clone(), &open.path,
                &profile, settings, &Default::default(), None, None, true, true, true,
                crate::InputIdentity::Reuse, &open.sources.published.media)?;
        }
        Ok(())
    }

    #[test]
    fn default_camera_check_is_shared_per_decoded_revision() -> Result<()> {
        let base = Path::new(".");
        let mut worker = Worker::new();
        DEFAULT_CAMERA_CHECKS.with(|checks| checks.set(0));
        for cameras in [json!([{"type":"camera","name":"front"}]),
            json!([{"type":"camera","name":"front"}, {"type":"camera","name":"side"}])] {
            let ambiguous = cameras.as_array().unwrap().len() > 1;
            worker.open(Source::Document { document: json!({
                "version":2, "render":{"resolution":[32,24],"fps":24}, "nodes":cameras
            }), base })?;
            let revision = worker.open.as_ref().unwrap();
            for size in [None, Some([48,32]), None] {
                assert_eq!(worker.delivery_scene().unwrap().needs_camera_selection, ambiguous);
                let result = revision.decoded.validate_overrides(&Default::default(), Default::default(), size, false, false);
                assert_eq!(result.is_err(), ambiguous);
            }
            assert_eq!(DEFAULT_CAMERA_CHECKS.with(|checks| checks.get()), revision.revision as usize);
        }
        Ok(())
    }

    fn changes(before: &Scene, after: &Scene, cameras: &[bool]) -> Result<Option<Vec<(usize, serde_json::Value)>>> {
        let animation = crate::animation::Plan::compile(before, Path::new("."))?;
        super::changes(before, after, cameras, &animation)
    }
    #[test]
    #[ignore = "requires supported GPU, pinned Slang and ffmpeg"]
    fn canvas_resize_prepares_the_movie_on_the_retained_device() -> Result<()> {
        drop(crate::test_renderer()?);
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        std::fs::write(base.join("plate.mp4"), include_bytes!("../../tests/fixtures/small-movie.mp4"))?;
        let source = base.join("scene.json");
        std::fs::write(&source, json!({
            "version":2, "composition":{"space":"2d"}, "render":{"resolution":[64,48]},
            "images":{"plate":{"file":"plate.mp4"}},
            "nodes":[{"type":"path","d":"M0 0H64V48H0Z","fill":{"image":"plate","fit":"fill"}}]
        }).to_string())?;
        let mut worker = Worker::new();
        worker.open(Source::File(&source))?;
        let mut shot = Shot { scene:source, out:vec![base.join("large.png").into()],
            at:Some("0".parse()?), ..Default::default() };
        let assert_prepared = |worker: &Worker| -> Result<()> {
            let installed = worker.open.as_ref().unwrap().installed.as_ref().context("canvas was not retained")?;
            let Kept::Canvas(canvas) = &installed.kept else { anyhow::bail!("expected a retained canvas") };
            canvas.assert_movie_prepared(worker.renderer.as_ref().unwrap())
        };
        worker.render(shot.clone())?;
        assert_prepared(&worker)?;
        shot.resolution = Some([32,24]);
        shot.out = vec![base.join("resized.png").into()];
        let (report, _) = worker.render(shot.clone())?;
        assert_eq!(report["install_reused"], true, "{report}");
        assert_prepared(&worker)?;

        shot.out = vec![base.join("fresh.png").into()];
        drop(shot.render()?);
        assert_eq!(std::fs::read(base.join("resized.png"))?, std::fs::read(base.join("fresh.png"))?);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU, pinned Slang and ffmpeg"]
    fn canvas_resize_reuses_install_with_fresh_movie_and_static_image() -> Result<()> {
        drop(crate::test_renderer()?);
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        std::fs::write(base.join("plate.mp4"), include_bytes!("../../tests/fixtures/small-movie.mp4"))?;
        image::RgbaImage::from_pixel(4, 4, image::Rgba([30, 210, 80, 255])).save(base.join("badge.png"))?;
        let source = base.join("scene.json");
        std::fs::write(&source, json!({
            "version":2, "composition":{"space":"2d"}, "render":{"resolution":[64,48]},
            "images":{"plate":{"file":"plate.mp4"}, "badge":{"file":"badge.png"}},
            "nodes":[
                {"type":"path","d":"M0 0H64V48H0Z","fill":{"image":"plate","fit":"fill"}},
                {"type":"path","d":"M0 0H16V16H0Z","fill":{"image":"badge","fit":"fill"}}
            ]
        }).to_string())?;
        let mut worker = Worker::new();
        worker.open(Source::File(&source))?;
        let mut shot = Shot { scene: source, out: vec![base.join("large.png").into()],
            at: Some("0".parse()?), ..Default::default() };
        let assert_prepared = |worker: &Worker| -> Result<()> {
            let installed = worker.open.as_ref().unwrap().installed.as_ref().context("canvas was not retained")?;
            let Kept::Canvas(canvas) = &installed.kept else { anyhow::bail!("expected a retained canvas") };
            canvas.assert_movie_prepared(worker.renderer.as_ref().unwrap())
        };
        worker.render(shot.clone())?;
        assert_prepared(&worker)?;

        shot.resolution = Some([32, 24]);
        shot.out = vec![base.join("resized.png").into()];
        let (report, _) = worker.render(shot.clone())?;
        assert_eq!(report["install_reused"], true, "{report}");
        assert_prepared(&worker)?;

        shot.out = vec![base.join("fresh.png").into()];
        drop(shot.clone().render()?);
        assert_eq!(std::fs::read(base.join("resized.png"))?, std::fs::read(base.join("fresh.png"))?);

        // Replacing the static asset invalidates reuse on the next delivery.
        image::RgbaImage::from_pixel(4, 4, image::Rgba([220, 40, 30, 255])).save(base.join("badge.png"))?;
        shot.out = vec![base.join("replaced.png").into()];
        let (replaced, _) = worker.render(shot.clone())?;
        assert_eq!(replaced["install_reused"], false, "{replaced}");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn kept_delivery_sizes_canvas_views_and_worlds_from_the_current_frame() -> Result<()> {
        drop(crate::test_renderer()?);
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let nodes = json!([
            {"type":"camera","name":"camera","translation":[0,1,4],"target":[0,0.5,0]},
            {"type":"light","shape":"environment","color":[1,1,1],"energy":1},
            {"type":"mesh","name":"box","geometry":{"std":"box","size":[1,1,1]},"translation":[0,0.5,0]}
        ]);
        let mut worker = Worker::new();
        for canvas in [false, true] {
            let mut document = if canvas {
                json!({"version":2,"composition":{"space":"2d"},
                    "render":{"resolution":[64,48],"background":"#203040"},
                    "nodes":[{"name":"world","composition":{"space":"3d"},"children":nodes},
                        {"type":"path","d":"M52 36H64V48H52Z","fill":"#00ff88"}]})
            } else {
                json!({"version":2,"render":{"resolution":[64,48],"background":[0.1,0.2,0.3]},"nodes":nodes})
            };
            let source = base.join(if canvas { "canvas.json" } else { "world.json" });
            let output = base.join("kept.png");
            let fresh = base.join("fresh.png");
            std::fs::write(&source, document.to_string())?;
            worker.open(Source::File(&source))?;
            let profile = vork_scene::Profile::load("std/final")?;
            for (step, (size, samples)) in [([64,48], 1), ([32,24], 1), ([64,48], 1), ([80,40], 1), ([80,40], 2)].into_iter().enumerate() {
                if step == 2 {
                    let geometry = if canvas {
                        &mut document["nodes"][0]["children"][2]["geometry"]
                    } else {
                        &mut document["nodes"][2]["geometry"]
                    };
                    geometry["size"] = json!([1,1.2,1]);
                    std::fs::write(&source, document.to_string())?;
                    let opened = worker.open(Source::File(&source))?;
                    assert_eq!(opened.reuse, Reuse::Reloaded);
                }
                let mut shot = Shot { scene: source.clone(), out: vec![output.clone().into()], resolution: Some(size),
                    at: Some("0".parse()?), profile: Some(profile.clone()),
                    settings: serde_json::from_value(json!({"samples": samples, "denoise": false}))?, ..Default::default() };
                let (report, _) = worker.render(shot.clone())?;
                let actual = image::open(&output)?.to_rgba8();
                assert_eq!([actual.width(), actual.height()], size, "{report}");
                assert!(actual.pixels().all(|pixel| pixel[3] == 255), "canvas={canvas}, step={step}: {report}");
                if canvas && step == 2 {
                    assert_eq!(report["install_reused"], true, "{report}");
                }
                shot.out = vec![fresh.clone().into()];
                drop(shot.render()?);
                let expected = image::open(&fresh)?.to_rgba8();
                // Compare framing against a fresh delivery, allowing small
                // differences between retained and newly installed pipelines.
                assert_eq!(actual.dimensions(), expected.dimensions());
                let difference: u64 = actual.as_raw().iter().zip(expected.as_raw())
                    .map(|(actual, expected)| u64::from(actual.abs_diff(*expected))).sum();
                let mean = difference as f64 / actual.as_raw().len() as f64;
                assert!(mean < 1., "canvas={canvas}, step={step}: mean code difference {mean}");
            }
        }
        Ok(())
    }

    #[test]
    fn drag_size_preserves_canvas_coordinates_across_overrides() -> Result<()> {
        let mut canvas: Scene = serde_json::from_value(json!({"version":2,"composition":{"space":"2d"},
            "render":{"resolution":[1920,1080]},"nodes":[]}))?;
        super::super::set_output_resolution(&mut canvas, [480,270]);
        super::super::set_output_resolution(&mut canvas, [640,360]);
        assert_eq!(canvas.canvas_view_box(), [0.,0.,1920.,1080.]);
        assert_eq!(canvas.render.resolution, [640,360]);
        Ok(())
    }

    #[test]
    fn cached_answers_require_the_media_publication_and_compiler_receipt() -> Result<()> {
        let prior = RevisionSources { compiler: Some(Default::default()), ..Default::default() };
        let mut next = prior.clone();
        assert!(next.same_query_inputs(&prior));

        // A world with only a query movie has no relocated draw paths.
        next.published = Default::default();
        assert!(next.published.same_paths(&prior.published));
        assert!(!next.same_query_inputs(&prior));

        // Shared file/media bindings alone cannot vouch for a reflected default.
        next.published = prior.published.clone();
        let mut compiler = prior.compiler.as_ref().unwrap().lock().unwrap().clone();
        let dir = tempfile::tempdir()?;
        let helper = dir.path().join("helper.slang");
        let bytes = b"public static const float gain = 0.75;";
        std::fs::write(&helper, bytes)?;
        compiler.record_source(&helper, bytes)?;
        next.compiler = Some(Arc::new(std::sync::Mutex::new(compiler)));
        assert!(!next.same_query_inputs(&prior));
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn decoded_compositor_reads_follow_the_program_file() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        let shader = dir.path().join("ink.slang");
        let document = json!({"version":2, "composition":{"space":"2d","compositor":["ink"]},
            "nodes":[{"type":"path","d":"M0 0H1V1Z","fill":"white"}],
            "images":{"plate":{"file":"plate-%03d.png"}}, "programs":{"ink":{"file":"ink.slang"}},
            "materials":{"ink":{"program":"ink","inputs":{"film":{"image":"plate"}}}}});
        let program = |body: &str| format!("struct Inputs {{Image film;}}; float4 composite(CompositeContext c, Inputs i) {{return {body};}}");
        std::fs::write(&shader, program("float4(0,0,0,1)"))?;
        let before = Decoded::new(&document, &path, None)?;
        assert!(before.current());
        assert!(before.scene.compositor_image_reads(before.scene.compositor()).is_empty());
        std::fs::write(&shader, program("compositor_sample(i.film,c.uv)"))?;
        assert!(!before.current());
        let after = Decoded::new(&document, &path, None)?;
        assert!(after.current());
        assert!(after.scene.compositor_image_reads(after.scene.compositor()).contains("plate"));
        Ok(())
    }

    #[test]
    fn file_open_reports_json_syntax_as_a_scene_refusal() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        for bytes in [b"{".as_slice(), b"{} extra"] {
            std::fs::write(&path, bytes)?;
            let fresh = crate::load_scene_document(&path)
                .with_context(|| format!("load scene {}", path.display())).unwrap_err();
            let kept = Worker::new().open(Source::File(&path)).unwrap_err();
            assert_eq!(crate::failure::exit_code(&kept), 3);
            assert_eq!(format!("{kept:#}"), format!("{fresh:#}"));
        }
        Ok(())
    }

    #[test]
    fn ask_reads_open_document_without_device_or_revision_changes() -> Result<()> {
        let mut worker = Worker::new();
        let questions = json!([{"field":"nodes.key.energy"}]);
        assert!(worker.ask(&questions).is_err());
        let source = scene();
        worker.open = Some(Open {
            reader: Default::default(), sources: Default::default(),
            path: PathBuf::from("does-not-exist.json"), base: PathBuf::from("."),
            document: Arc::new(serde_json::to_value(&source)?),
            decoded: Decoded { digest: crate::identity::digest(&source)?, scene: Arc::new(source),
                default_camera_check: Default::default(), validated_overrides: Default::default(),
                file_bytes: None, expansion: Default::default() },
            revision: 7, rejected_inputs: None, installed: None, inactive: None,
        });
        let expected = serde_json::to_value(&worker.open.as_ref().unwrap().decoded.scene.nodes[0])?["energy"].clone();
        assert_eq!(worker.ask(&questions)?, json!([expected]));
        assert!(worker.ask(&json!([{"node":"absent","read":"bounds"}])).is_err());
        assert_eq!(worker.revision(), Some(7));
        assert_eq!(worker.installs(), 0);
        assert!(worker.renderer.is_none());
        assert!(worker.open.as_ref().unwrap().installed.is_none());
        worker.close();
        assert!(worker.ask(&questions).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn session_ask_simulates_from_the_published_seed() -> Result<()> {
        crate::test_renderer()?;
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let path = base.join("world.json");
        let seed = base.join("seed.bin");
        std::fs::write(&seed, 1f32.to_le_bytes())?;
        std::fs::write(&path, serde_json::to_vec(&json!({"version":2,"nodes":[{"type":"camera"}],
            "buffers":{"acc":{"type":"f32","file":"seed.bin","count":1}},
            "simulation":{"t0":0,"dt":1,"seed":0,"state":["acc"],"init":["keep"],"steps":["step"]},
            "materials":{"keep":{"program":"keep","inputs":{"acc":{"buffer":"acc"}}},"step":{"program":"step","inputs":{"acc":{"buffer":"acc"}}}},
            "programs":{"keep":{"dispatch":1,"schedule":"simulation",
                "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { acc_store(0, acc_load(0)); }"},
                "step":{"dispatch":1,"schedule":"simulation",
                "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { acc_store(0, acc_load(0) + 10.); }"}}}))?)?;
        let mut worker = Worker::new();
        worker.open(Source::File(&path))?;
        // The seed changes on disk after open; the open revision keeps its copy.
        std::fs::write(&seed, 1000f32.to_le_bytes())?;
        assert_eq!(worker.ask(&json!([{"buffer":"acc","at":2}]))?, json!([[21.0]]));
        std::fs::remove_file(&seed)?;
        assert_eq!(worker.ask(&json!([{"buffer":"acc","at":3}]))?, json!([[31.0]]));
        Ok(())
    }
    #[test]
    fn an_incomplete_installation_proof_still_publishes_known_query_inputs() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let path = base.join("world.json");
        let buffer = base.join("value.bin");
        std::fs::write(&buffer, 1f32.to_le_bytes())?;
        let document = json!({"version":2,"nodes":[{"type":"camera"}],
            "buffers":{"value":{"type":"f32","file":"value.bin","count":1}}});
        let decoded = Decoded::new(&document, &path, None)?;
        let media = Default::default();
        let mut inputs = crate::inspect_sources(&decoded.scene, base, crate::InputIdentity::Reuse, &media)?;
        inputs.complete = false;
        let sources = RevisionSources::capture(&decoded.scene, base, inputs, &media, published_files::Capture::new(decoded.host_inputs(), None))?;
        assert!(sources.reusable.is_none());
        let mut worker = Worker::new();
        worker.open = Some(Open { path, base: base.into(), document: Arc::new(document), decoded, sources, installed: None, inactive: None,
            reader: Default::default(), revision: 1, rejected_inputs: None });
        std::fs::write(&buffer, 2f32.to_le_bytes())?;
        assert!(worker.open(Source::Document { document: json!({"version":9}), base }).is_err());
        assert_eq!(worker.ask(&json!([{"buffer":"value"},{"field":"buffers.value.file"}]))?, json!([[1.0],"value.bin"]));
        Ok(())
    }

    #[test]
    #[ignore = "requires the installed OpenUSD reader"]
    fn usd_publication_resolves_removed_layers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let path = base.join("asset.usda");
        let layer = base.join("triangle.usda");
        std::fs::write(&path, "#usda 1.0\n(\n    metersPerUnit = 1\n    subLayers = [@triangle.usda@]\n)\n")?;
        std::fs::write(&layer, include_bytes!("../import/usd/tests/triangle.usda"))?;
        let document = json!({"version":2,"nodes":[{"type":"camera"},{"name":"model","type":"asset","file":"asset.usda"}]});
        let decoded = Decoded::new(&document, &base.join("world.json"), None)?;
        let media = Default::default();
        let mut capture = published_files::Capture::new(decoded.host_inputs(), None);
        let inputs = capture.inspect(&decoded.scene, base, &media)?;
        let sources = RevisionSources::capture(&decoded.scene, base, inputs, &media, capture)?;
        let published = &sources.published;
        let files = sources.reusable.as_deref().context("incomplete USD publication")?;
        assert!(published.saved(&path)?.is_some());
        assert!(published.saved(&layer)?.is_some());
        std::fs::remove_file(&path)?;
        std::fs::remove_file(&layer)?;
        for scene in [
            published.query_scene(&decoded.scene, base, true)?,
            published.install_scene(&decoded.scene, base, Some(files))?,
        ] {
            let NodeKind::Asset { file, .. } = &scene.nodes[1].kind else { panic!("missing asset") };
            assert_eq!(file, "asset.usda");
            let admitted = crate::inspect_sources(&scene, base, crate::InputIdentity::Reuse, &published.media)?;
            assert!(admitted.paths.contains(&path));
            assert!(admitted.paths.contains(&layer));
            let gltf = crate::import::open_published(&base.join(file), Some(&published.media.files))?;
            assert_eq!(gltf.meshes().count(), 1);
        }
        let mut worker = Worker::new();
        worker.open = Some(Open {
            path: base.join("world.json"), base: base.to_owned(), document: Arc::new(document),
            decoded, sources, revision: 1, installed: None, inactive: None,
            reader: Default::default(), rejected_inputs: None,
        });
        let answer = worker.ask(&json!([{"node":"model/Triangle","read":"bounds"}]))?;
        assert_eq!(answer, json!([[[0.,0.,0.],[1.,1.,0.]]]));
        Ok(())
    }

    #[test]
    #[ignore = "requires the installed OpenUSD reader"]
    fn usd_published_clip_samples_transforms_and_points_in_scene_seconds() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let motion = base.join("motion.usda");
        std::fs::write(&motion, include_bytes!("../import/usd/tests/motion.usda"))?;
        let document = json!({
            "version":2,"render":{"duration":2},
            "nodes":[{"type":"camera"},{"name":"model","type":"asset","file":"motion.usda"}],
            "animation":[{"clip":{"target":"model","index":0}}]
        });
        let mut worker = Worker::new();
        worker.open(Source::Document { document, base })?;
        std::fs::remove_file(motion)?;
        let answer = worker.ask(&json!([{"node":"model/Motion/Triangle","read":"bounds","at":[0.5,1.,1.5]}]))?;
        assert_eq!(answer, json!([[
            [[1.,0.,0.],[2.,1.,0.]],
            [[3.,0.,0.],[4.5,1.,0.]],
            [[5.,0.,0.],[7.,1.,0.]]
        ]]));
        Ok(())
    }

    fn usd_audit265_scene() -> serde_json::Value {
        json!({
            "version":2,"render":{"resolution":[32,32],"background":"transparent"},
            "nodes":[{"type":"camera","translation":[0.35,0.35,2]},
                     {"type":"asset","file":"asset.usda"}]
        })
    }

    fn usd_audit265_alpha(worker: &mut Worker, output: &Path) -> Result<u64> {
        let (receipt, _) = worker.render(Shot {
            out: vec![output.to_owned().into()],
            profile: Some(vork_scene::Profile::load("std/path")?),
            settings: serde_json::from_value(json!({"samples":4,"denoise":false}))?,
            ..Default::default()
        })?;
        assert!(
            receipt["warnings"].as_array().unwrap().iter().all(|warning| warning["code"] != "missing_image"),
            "{receipt}"
        );
        if let Some(directory) = std::env::var_os("VORK_TEST_OUTPUT") {
            std::fs::create_dir_all(&directory)?;
            std::fs::copy(output, Path::new(&directory).join(output.file_name().unwrap()))?;
        }
        Ok(image::open(output)?.into_rgba8().pixels().map(|p| u64::from(p[3])).sum())
    }

    #[test]
    #[ignore = "requires the installed OpenUSD reader"]
    fn usd_visibility_clip_evaluates_published_mesh_and_scatter() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let source = base.join("asset.usda");
        std::fs::write(&source, include_bytes!("../import/usd/tests/visibility.usda"))?;
        let mut document = usd_audit265_scene();
        document["render"]["duration"] = json!(3);
        document["nodes"][1]["name"] = json!("model");
        document["animation"] = json!([{"clip":{"target":"model","index":0}}]);
        let mut worker = Worker::new();
        worker.open(Source::Document { document, base })?;
        std::fs::remove_file(source)?;
        let answer = worker.ask(&json!([
            {"node":"model/Parent/Reset","read":"bounds","at":[0.999,1.,1.999,2.]},
            {"node":"model/Parent/Scatter/#0/Triangle","read":"bounds","at":[0.999,1.,1.999,2.]}
        ]))?;
        for (result, x) in answer.as_array().unwrap().iter().zip([3., 12.]) {
            let collapsed = json!([[0.,0.,0.],[0.,0.,0.]]);
            let visible = json!([[x,0.,0.],[x+1.,1.,0.]]);
            assert_eq!(*result, json!([collapsed, visible, visible, collapsed]));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the installed OpenUSD reader and supported GPU"]
    fn usd_audit265_publishes_the_selected_sublayer_texture() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        std::fs::create_dir(base.join("layers"))?;
        let layer = base.join("layers/sampled.usda");
        let selected = base.join("layers/selected.png");
        let weak = base.join("weak.usda");
        let root = base.join("asset.usda");
        std::fs::write(&root, include_bytes!("../import/usd/tests/sampled_texture.usda"))?;
        std::fs::write(&layer, include_bytes!("../import/usd/tests/sampled_texture_layer.usda"))?;
        std::fs::write(&weak, "#usda 1.0\nover \"Surface\" {\n over \"Image\" {\n asset inputs:file = @wrong.png@\n }\n}\n")?;
        let images = [selected.clone(), base.join("layers/early.png"), base.join("wrong.png"), base.join("selected.png")];
        for path in &images {
            image::save_buffer(path, &[0, 255, 0], 1, 1, image::ColorType::Rgb8)?;
        }
        let mut worker = Worker::new();
        let source = || Source::Document { document: usd_audit265_scene(), base };
        worker.open(source())?;
        let published = &worker.open.as_ref().unwrap().sources.published;
        assert!(published.saved(&selected)?.is_some(), "stage-start sublayer texture was not captured");
        assert!(published.saved(&base.join("selected.png"))?.is_none());
        assert!(published.saved(&base.join("layers/early.png"))?.is_none());
        assert!(published.saved(&base.join("wrong.png"))?.is_none());
        for path in [&root, &layer, &weak].into_iter().chain(&images) {
            std::fs::remove_file(path)?;
        }
        let asset = crate::import::open_published(&root, Some(&published.media.files))?;
        let material = asset.materials().next().context("missing USD material")?;
        let texture = material.pbr_metallic_roughness().base_color_texture().context("missing USD texture")?;
        let gltf::image::Source::Uri { uri, .. } = texture.texture().source().source() else {
            panic!("expected a USD texture URI");
        };
        assert_eq!(Path::new(uri.strip_prefix("file:").unwrap()), selected);
        // Ordinary renders refresh live files. A failed reopen replays the
        // last published revision, including its captured texture.
        let revision = worker.revision();
        assert!(worker.open(source()).is_err());
        assert_eq!(worker.revision(), revision);
        assert!(usd_audit265_alpha(&mut worker, &base.join("published.png"))? > 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires the installed OpenUSD reader and supported GPU"]
    fn usd_audit265_evaluates_scalar_texture_scale_and_bias_in_cutouts() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let asset = base.join("asset.usda");
        let source = include_str!("../import/usd/tests/scalar_transform.usda");
        image::save_buffer(base.join("mask.png"), &[0, 255, 0], 1, 1, image::ColorType::Rgb8)?;
        let mut worker = Worker::new();
        std::fs::write(&asset, source)?;
        worker.open(Source::Document { document: usd_audit265_scene(), base })?;
        let transformed = usd_audit265_alpha(&mut worker, &base.join("transformed.png"))?;
        let control = source.replace("float4 inputs:scale = (1, -1, 1, 1)", "float4 inputs:scale = (1, 1, 1, 1)")
            .replace("float4 inputs:bias = (0, 1, 0, 0)", "float4 inputs:bias = (0, 0, 0, 0)");
        std::fs::write(&asset, control)?;
        worker.open(Source::Document { document: usd_audit265_scene(), base })?;
        let raw = usd_audit265_alpha(&mut worker, &base.join("raw.png"))?;
        assert!(raw > 0, "the control triangle must be visible");
        assert_eq!(transformed, 0, "white green channel samples become zero after scale and bias");
        Ok(())
    }

    /// Audit 298: an OpenEXR diffuse texture declared sRGB is decoded as sRGB;
    /// undeclared (auto), its float values stay linear.
    #[test]
    #[ignore = "requires the installed OpenUSD reader and supported GPU"]
    fn usd_audit298_declared_srgb_exr_diffuse_is_decoded() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        std::fs::write(base.join("asset.usda"), include_bytes!("../import/usd/tests/diffuse_colorspace.usda"))?;
        image::Rgb32FImage::from_raw(1, 1, vec![0.5; 3]).unwrap().save(base.join("color.exr"))?;
        let mut worker = Worker::new();
        worker.open(Source::Document {
            document: json!({
                "version":2,"render":{"resolution":[64,32],"background":"transparent"},
                "nodes":[{"type":"light","shape":"environment","energy":1},
                         {"type":"camera","translation":[1.5,0.5,4]},
                         {"type":"asset","file":"asset.usda"}]
            }),
            base,
        })?;
        worker.render(Shot {
            out: vec![base.join("diffuse-%06d.exr").into()],
            profile: Some(vork_scene::Profile::load("std/path")?),
            settings: serde_json::from_value(json!({"samples":64,"denoise":false}))?,
            frame_end: Some(0),
            ..Default::default()
        })?;
        let output = base.join("diffuse-000000.exr");
        if let Some(directory) = std::env::var_os("VORK_TEST_OUTPUT") {
            std::fs::create_dir_all(&directory)?;
            std::fs::copy(&output, Path::new(&directory).join("audit298-diffuse.exr"))?;
        }
        let picture = image::open(&output)?.into_rgba32f();
        // The declared triangle is left of the image centre, the undeclared one right of it.
        let mean = |left: bool| {
            let (sum, count) = picture
                .enumerate_pixels()
                .filter(|(x, _, p)| (*x < picture.width() / 2) == left && p[3] > 0.99)
                .fold((0., 0), |(sum, count), (_, _, p)| (sum + p[1], count + 1));
            assert!(count > 20, "too few covered pixels ({count})");
            sum / count as f32
        };
        let ratio = mean(true) / mean(false);
        // sRGB decodes 0.5 to 0.214: about 0.43 of the linear reading.
        assert!((0.35..0.52).contains(&ratio), "declared/undeclared diffuse ratio {ratio}");
        Ok(())
    }

    /// Audit 090i-6: an 8-bit PNG whose gamma chunk says linear is read as stored
    /// under `auto`, as OpenUSD reads it, on a diffuse input as on scalar ones.
    #[test]
    #[ignore = "requires the installed OpenUSD reader and supported GPU"]
    fn usd_audit090i_auto_diffuse_follows_the_file_gamma() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let fixture = include_str!("../import/usd/tests/diffuse_colorspace.usda")
            .replace("@color.exr@", "@linear.png@")
            .replace("token inputs:sourceColorSpace = \"sRGB\"", "token inputs:sourceColorSpace = \"raw\"");
        std::fs::write(base.join("asset.usda"), fixture)?;
        let mut png = Vec::new();
        let mut encoder = png::Encoder::new(&mut png, 1, 1);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_gamma(png::ScaledFloat::new(1.));
        encoder.write_header()?.write_image_data(&[128; 3])?;
        std::fs::write(base.join("linear.png"), png)?;
        let mut worker = Worker::new();
        worker.open(Source::Document {
            document: json!({
                "version":2,"render":{"resolution":[64,32],"background":"transparent"},
                "nodes":[{"type":"light","shape":"environment","energy":1},
                         {"type":"camera","translation":[1.5,0.5,4]},
                         {"type":"asset","file":"asset.usda"}]
            }),
            base,
        })?;
        worker.render(Shot {
            out: vec![base.join("gamma-%06d.exr").into()],
            profile: Some(vork_scene::Profile::load("std/path")?),
            settings: serde_json::from_value(json!({"samples":64,"denoise":false}))?,
            frame_end: Some(0),
            ..Default::default()
        })?;
        let output = base.join("gamma-000000.exr");
        if let Some(directory) = std::env::var_os("VORK_TEST_OUTPUT") {
            std::fs::create_dir_all(&directory)?;
            std::fs::copy(&output, Path::new(&directory).join("audit090i-gamma.exr"))?;
        }
        let picture = image::open(&output)?.into_rgba32f();
        // The raw triangle is left of the image centre, the auto one right of it.
        let mean = |left: bool| {
            let (sum, count) = picture
                .enumerate_pixels()
                .filter(|(x, _, p)| (*x < picture.width() / 2) == left && p[3] > 0.99)
                .fold((0., 0), |(sum, count), (_, _, p)| (sum + p[1], count + 1));
            assert!(count > 20, "too few covered pixels ({count})");
            sum / count as f32
        };
        let ratio = mean(true) / mean(false);
        // Decoding the auto map as sRGB made it 0.216 against 0.502: a ratio near 2.3.
        assert!((0.9..1.1).contains(&ratio), "raw/auto diffuse ratio {ratio}");
        Ok(())
    }

    /// Audit 090b-8, 9 and 10, drawn: a white diffuse map scaled to red is red,
    /// an emissive texture on a black diffuse glows, and a red|blue map clamped
    /// past its right edge is blue.
    #[test]
    #[ignore = "requires the installed OpenUSD reader and supported GPU"]
    fn usd_audit090b_texture_inputs_are_drawn() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        std::fs::write(base.join("asset.usda"), include_bytes!("../import/usd/tests/texture_inputs.usda"))?;
        crate::import::usd::tests::texture_inputs_images(base)?;
        let mut worker = Worker::new();
        worker.open(Source::Document {
            document: json!({
                "version":2,"render":{"resolution":[160,32],"background":"transparent"},
                "nodes":[{"type":"light","shape":"environment","energy":1},
                         {"type":"camera","translation":[3.5,0.5,10]},
                         {"type":"asset","file":"asset.usda"}]
            }),
            base,
        })?;
        worker.render(Shot {
            out: vec![base.join("inputs-%06d.exr").into()],
            profile: Some(vork_scene::Profile::load("std/path")?),
            settings: serde_json::from_value(json!({"samples":64,"denoise":false}))?,
            frame_end: Some(0),
            ..Default::default()
        })?;
        let output = base.join("inputs-000000.exr");
        if let Some(directory) = std::env::var_os("VORK_TEST_OUTPUT") {
            std::fs::create_dir_all(&directory)?;
            std::fs::copy(&output, Path::new(&directory).join("audit090b-inputs.exr"))?;
        }
        let picture = image::open(&output)?.into_rgba32f();
        // The quads, left to right: runs of columns with covered pixels.
        let covered = |x: u32| (0..picture.height()).any(|y| picture.get_pixel(x, y)[3] > 0.99);
        let mut runs: Vec<std::ops::Range<u32>> = Vec::new();
        for x in (0..picture.width()).filter(|&x| covered(x)) {
            match runs.last_mut() {
                Some(run) if run.end == x => run.end += 1,
                _ => runs.push(x..x + 1),
            }
        }
        assert_eq!(runs.len(), 4, "{runs:?}");
        let mean = |run: &std::ops::Range<u32>| {
            let (sum, count) = picture
                .enumerate_pixels()
                .filter(|(x, _, p)| run.contains(x) && p[3] > 0.99)
                .fold(([0.; 3], 0), |(sum, count), (_, _, p)| {
                    ([sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]], count + 1)
                });
            assert!(count > 20, "too few covered pixels ({count})");
            sum.map(|v| v / count as f32)
        };
        let [scaled, glowing, clamped] = [0, 1, 2].map(|i| mean(&runs[i]));
        // Scale (1, 0, 0) leaves only red and the specular lobe.
        assert!(scaled[1] < 0.25 * scaled[0], "scaled diffuse {scaled:?}");
        // White emission outshines a white-lit red diffuse's red; the specular
        // lobe alone is a few percent of it.
        assert!(glowing[1] > 0.5 * scaled[0], "emissive {glowing:?} against {scaled:?}");
        // Clamped at u = 1.1..1.4: the right, blue edge; repeating reads red.
        assert!(clamped[2] > 3. * clamped[0], "clamped {clamped:?}");
        Ok(())
    }

    #[test]
    #[ignore = "requires the installed OpenUSD reader and supported GPU"]
    fn usd_scalar_colorspace_controls_cutout() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let asset = base.join("asset.usda");
        let source = include_str!("../import/usd/tests/scalar_colorspace.usda");
        image::save_buffer(base.join("mask.png"), &[128; 4], 1, 1, image::ColorType::Rgba8)?;
        let mut worker = Worker::new();
        let mut render = |source: &str, name: &str| -> Result<u64> {
            std::fs::write(&asset, source)?;
            worker.open(Source::Document {
                document: usd_audit265_scene(),
                base,
            })?;
            usd_audit265_alpha(&mut worker, &base.join(name))
        };
        let with_color_space = |source: &str, color_space: &str| {
            source.replace(
                "asset inputs:file",
                &format!("uniform token inputs:sourceColorSpace = \"{color_space}\"\n        asset inputs:file"),
            )
        };
        let raw = render(&with_color_space(source, "raw"), "scalar-raw.png")?;
        let srgb = render(&with_color_space(source, "sRGB"), "scalar-srgb.png")?;
        let alpha = render(&source.replace("Image.outputs:r>", "Image.outputs:a>"), "scalar-alpha.png")?;
        let identity = source
            .replace("(0.8, 0.7, 0.6, 0.8)", "(1, 1, 1, 1)")
            .replace("(0.02, 0.1, 0.2, 0.02)", "(0, 0, 0, 0)");
        let identity_srgb = render(&with_color_space(&identity, "sRGB"), "scalar-identity-srgb.png")?;
        let identity_raw = render(
            &with_color_space(&identity, "raw"),
            "scalar-identity-raw.png",
        )?;
        let low_cutoff = source.replace("opacityThreshold = 0.3", "opacityThreshold = 0.17");
        let srgb_low_cutoff = render(&with_color_space(&low_cutoff, "sRGB"), "scalar-srgb-low-cutoff.png")?;
        assert!(
            raw > 0 && alpha > 0 && identity_raw > 0,
            "raw RGB and linear alpha should pass the cutoff"
        );
        assert_eq!(srgb, 0, "sRGB red should be decoded before scale and bias");
        assert_eq!(identity_srgb, 0, "sRGB red should be decoded with identity scale and bias");
        assert!(srgb_low_cutoff > 0, "decoding after scale and bias would fail the lower cutoff");
        let omitted = render(source, "scalar-default.png")?;
        let auto = render(&with_color_space(&identity, "auto"), "scalar-auto.png")?;
        assert_eq!([omitted, auto], [0, 0], "auto decodes untagged 8-bit RGBA red");
        Ok(())
    }

    #[test]
    fn publication_uses_the_container_that_named_its_sidecars() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let path = base.join("a.gltf");
        let container = |uri| json!({"asset":{"version":"2.0"},"buffers":[{"byteLength":4,"uri":uri}]}).to_string();
        std::fs::write(&path, container("x.bin"))?;
        std::fs::write(base.join("x.bin"), b"abcd")?;
        std::fs::write(base.join("y.bin"), b"efgh")?;
        let document = json!({"version":2,"nodes":[{"type":"camera"},{"type":"asset","file":"a.gltf"}]});
        let decoded = Decoded::new(&document, &base.join("world.json"), None)?;
        let media = Default::default();
        let mut capture = published_files::Capture::new(decoded.host_inputs(), None);
        let inputs = capture.inspect(&decoded.scene, base, &media)?;
        let next = base.join("next.gltf");
        std::fs::write(&next, container("y.bin"))?;
        std::fs::rename(next, &path)?;
        let sources = RevisionSources::capture(&decoded.scene, base, inputs, &media, capture)?;
        let published = &sources.published;
        assert_eq!(std::fs::read_to_string(published.saved(&path)?.unwrap())?, container("x.bin"));
        assert!(published.saved(&base.join("x.bin"))?.is_some());
        assert!(published.saved(&base.join("y.bin"))?.is_none());
        published.install_scene(&decoded.scene, base, sources.reusable.as_deref())?;
        assert!(!sources.current());
        Ok(())
    }

    #[test]
    fn audio_delivery_with_missing_picture_inputs_keeps_query_bindings() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let path = base.join("world.json");
        let document = json!({"version":2,"render":{"duration":1},"nodes":[{"type":"camera"},{"audio":{"file":"tone.wav"}}],
            "buffers":{"gate":{"type":"f32","file":"gate.bin","count":1},"value":{"type":"f32","file":"value.bin","count":1}}});
        for name in ["gate.bin", "value.bin"] { std::fs::write(base.join(name), 1f32.to_le_bytes())?; }
        vork_audio::write_wav(&base.join("tone.wav"), &[[0.25, 0.25]; 48])?;
        let decoded = Decoded::new(&document, &path, None)?;
        let media = Default::default();
        let mut capture = published_files::Capture::new(decoded.host_inputs(), None);
        let inputs = capture.inspect(&decoded.scene, base, &media)?;
        let sources = RevisionSources::capture(&decoded.scene, base, inputs, &media, capture)?;
        let mut worker = Worker::new();
        worker.open = Some(Open { path, base: base.into(), document: Arc::new(document), decoded, sources, revision: 1,
            installed: None, inactive: None, reader: Default::default(), rejected_inputs: None });
        std::fs::remove_file(base.join("gate.bin"))?;
        for name in ["first.wav", "second.wav"] {
            let (report, reuse) = worker.render(Shot {
                out: vec![base.join(name).into()], outputs: vec![], frame_end: Some(0), ..Default::default()
            })?;
            assert_eq!(worker.installs(), 0, "{report}");
            assert_eq!(report["_internal"]["install_count"], 0, "{report}");
            assert_eq!(report["_internal"]["install_ms"], 0, "{report}");
            assert_eq!(reuse, Reuse::Reused, "{report}");
            assert_eq!(report["_internal"]["reuse"], "reused", "{report}");
        }
        std::fs::write(base.join("value.bin"), 2f32.to_le_bytes())?;
        assert!(worker.open(Source::Document { document: json!({"version":9}), base }).is_err());
        assert_eq!(worker.ask(&json!([{"buffer":"value"}]))?, json!([[1.0]]));
        Ok(())
    }

    #[test]
    fn identical_file_reopen_keeps_the_parsed_document() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("canvas.json");
        let mut document = json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[32,32]},
            "nodes":[{"name":"square","type":"path","d":"M0 0H10V10H0Z","fill":"red"}]});
        std::fs::write(&path, serde_json::to_vec(&document)?)?;
        let mut worker = Worker::new();
        worker.open(Source::File(&path))?;
        let original = worker.open.as_ref().unwrap().document.clone();

        let reopened = worker.open(Source::File(&path))?;
        assert!(reopened.changed.is_empty());
        assert!(Arc::ptr_eq(&original, &worker.open.as_ref().unwrap().document));

        document["nodes"][0]["fill"] = json!("blue");
        std::fs::write(&path, serde_json::to_vec(&document)?)?;
        let changed = worker.open(Source::File(&path))?;
        assert_eq!(changed.changed, [json!(["nodes","square","fill"])]);
        assert!(!Arc::ptr_eq(&original, &worker.open.as_ref().unwrap().document));
        Ok(())
    }

    #[test]
    fn reopening_a_formatted_file_reports_its_current_authored_location() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let path = base.join("world.json");
        let document = json!({"version":2,"nodes":[{"type":"camera"},
            {"type":"mesh","geometry":{"attributes":{"POSITION":"position"}}}],
            "buffers":{"position":{"type":"vec3","file":"mesh.bin","count":3}}});
        let bytes = Arc::new(serde_json::value_to_vec(&document)?);
        let decoded = Decoded::new(&document, &path, Some(bytes))?;
        let mut worker = Worker::new();
        worker.open = Some(Open { path: path.clone(), base: base.into(), document: Arc::new(document.clone()), decoded,
            sources: Default::default(), installed: None, inactive: None, reader: Default::default(), revision: 1, rejected_inputs: None });

        // A short buffer diagnoses the mesh use, including its authored line.
        std::fs::write(base.join("mesh.bin"), [])?;
        let formatted = serde_json::to_string_pretty(&document)?;
        let line = formatted.lines().position(|line| line.contains("\"POSITION\"")).unwrap() + 1;
        std::fs::write(&path, formatted)?;
        for spelling in [path, base.join("./world.json")] {
            let kept = worker.open(Source::File(&spelling)).unwrap_err();
            let fresh = Worker::new().open(Source::File(&spelling)).unwrap_err();
            assert_eq!(format!("{kept:#}"), format!("{fresh:#}"));
            assert!(format!("{kept:#}").contains(&format!("{}: scene.nodes[1].geometry.attributes[\"POSITION\"] (line {line})", spelling.display())));
        }
        Ok(())
    }
    fn scene() -> Scene {
        Scene::from_json(br#"{"version":2,"nodes":[{"name":"key","type":"light","shape":"point","energy":10},{"name":"camera","type":"camera"}]}"#).unwrap()
    }
    fn changed(before: serde_json::Value, after: serde_json::Value) -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        diff(&before, &after, &mut Vec::new(), &mut out);
        out
    }
    #[test]
    fn audit_nested_geometry_rows_compare_numbers_by_value() {
        let before = json!({"data":[[1,-2,0]]});
        let equal = serde_json::from_str(r#"{"data":[[1e0,-2.00,-0.0]]}"#).unwrap();
        assert!(changed(before.clone(), equal).is_empty());
        let different = serde_json::from_str(r#"{"data":[[1.00000000000000001,-2,0]]}"#).unwrap();
        assert_eq!(changed(before, different), vec![json!(["data"])]);
    }

    #[test]
    fn changed_clock_arrays_preserve_decimal_precision() {
        let before = serde_json::from_str(r#"{"times":[0.1,2.00]}"#).unwrap();
        let after = serde_json::from_str(r#"{"times":[0.10000000000000001,2e0]}"#).unwrap();
        assert_eq!(changed(before, after), vec![json!(["times"])]);
    }

    #[test]
    fn diff_pairs_list_items_by_name_then_position() {
        let before = json!({"version":2,"composition":{"space":"3d","compositor":["offset","gain"]},"render":{"resolution":[64,48]},
            "nodes":[{"name":"key","type":"light","energy":10,"color":[1,1,1]},{"name":"cam","type":"camera","children":[{"name":"rig","type":"node"}]},{"type":"node"}],
            "materials":{"a":{"inputs":{"base_color":[1,0,0]}},"b":{}}});
        // Equal, including 1 == 1.0 and key order.
        let same = json!({"nodes":[{"type":"light","name":"key","color":[1.0,1,1],"energy":10.0},{"name":"cam","type":"camera","children":[{"name":"rig","type":"node"}]},{"type":"node"}],
            "materials":{"b":{},"a":{"inputs":{"base_color":[1,0,0]}}},"composition":{"space":"3d","compositor":["offset","gain"]},"render":{"resolution":[64,48]},"version":2});
        assert_eq!(changed(before.clone(), same), Vec::<serde_json::Value>::new());
        // Named items match by name wherever they sit; a pure reorder names the list.
        let mut reordered = before.clone();
        let nodes = reordered["nodes"].as_array_mut().unwrap();
        nodes.swap(0, 1);
        assert_eq!(changed(before.clone(), reordered), vec![json!(["nodes"])]);
        // A value, a nested child, a table entry, an unnamed compositor position.
        let mut edited = before.clone();
        edited["nodes"][0]["energy"] = 20.into();
        edited["nodes"][1]["children"][0]["translation"] = json!([1,0,0]);
        edited["materials"]["a"]["inputs"]["base_color"] = json!([0,1,0]);
        edited["composition"]["compositor"] = json!(["gain","offset"]);
        assert_eq!(changed(before.clone(), edited), vec![
            json!(["composition","compositor"]), json!(["materials","a","inputs","base_color"]), json!(["nodes","key","energy"]),
            json!(["nodes","cam","children","rig","translation"])]);
        // Added, removed and renamed items are reported at the list; an unnamed
        // item pairs with the next unnamed item on the other side.
        let mut shaped = before.clone();
        shaped["nodes"].as_array_mut().unwrap().remove(2);
        shaped["nodes"].as_array_mut().unwrap().push(json!({"name":"fill","type":"light"}));
        shaped["nodes"][0]["name"] = "sun".into();
        shaped["materials"].as_object_mut().unwrap().remove("b");
        assert_eq!(changed(before.clone(), shaped), vec![
            json!(["materials","b"]), json!(["nodes","key"]), json!(["nodes",2]), json!(["nodes","sun"]), json!(["nodes","fill"])]);
        assert!(touches_program(&json!(["programs","custom","source"])));
        assert!(touches_program(&json!(["materials","a","program","source"])));
        assert!(touches_program(&json!(["composition","compositor",0,"material","program"])));
        assert!(touches_program(&json!(["materials","a","program"])));
        assert!(!touches_program(&json!(["materials","a","inputs","gain"])));
    }
    #[test]
    fn camera_program_evaluation_is_not_placement_animation() -> Result<()> {
        let scene = scene();
        let mut nodes: Vec<_> = scene.nodes.iter().map(|node| crate::install::EvalNode {
            node: node.clone(), camera: None, parent: None, world: node.transform.matrix(), dynamic: true, embedded: None,
        }).collect();
        let plan = crate::animation::Plan::compile(&scene, Path::new("."))?;
        assert!(static_camera_placement(&nodes, &plan, 1));
        nodes[1].node.target = Some(vork_scene::v2::AimTarget::Point([0., 0., 0.]));
        assert!(static_camera_placement(&nodes, &plan, 1));
        nodes[1].node.target = Some(vork_scene::AimTarget::Node("key".into()));
        assert!(!static_camera_placement(&nodes, &plan, 1));
        Ok(())
    }
    #[test]
    fn values_update_but_new_install_facts_do_not() -> Result<()> {
        let before = scene();
        let mut after = before.clone();
        if let NodeKind::Light { energy, color, .. } = &mut after.nodes[0].kind {
            *energy = Some(20.);
            *color = Some([0.2, 0.4, 0.8]);
        }
        let planned = changes(&before, &after, &[false, true])?.unwrap();
        assert_eq!(planned.iter().map(|(index, _)| *index).collect::<Vec<_>>(), [0]);
        after.nodes[1].transform.translation[0] = 2.;
        assert!(changes(&before, &after, &[false, true])?.is_some());
        assert!(changes(&before, &after, &[false, false])?.is_none());
        after = before.clone();
        if let NodeKind::Light { radius, .. } = &mut after.nodes[0].kind { *radius = 0.5; }
        assert!(changes(&before, &after, &[false, true])?.is_none());
        after = before.clone();
        after.nodes.push(before.nodes[1].clone());
        assert!(changes(&before, &after, &[false, true])?.is_none());
        after = before.clone();
        after.render.resolution = [32, 32];
        assert!(changes(&before, &after, &[false, true])?.is_none());
        Ok(())
    }
    #[test]
    fn simulation_relight_checks_the_rest_of_the_document() -> Result<()> {
        let document = json!({
            "version":2,
            "buffers":{"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}},
            "geometry":{"g":{"attributes":{"POSITION":"p"}}},
            "nodes":[{"type":"mesh","name":"body","geometry":"g"},{"type":"light","name":"key","shape":"point"},{"type":"camera"}],
            "programs":{"move":{"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) {}",
                "schedule":"simulation","dispatch":3}},
            "materials":{"input":{"program":"move","inputs":{"p":{"buffer":"p"},"gain":1}}},
            "animation":[{"tracks":[{"path":["materials","input","inputs","gain"],"keys":[[0,0],[1,1]]}]}],
            "simulation":{"seed":0,"t0":0,"dt":"1/8","state":["p"],"init":["move"],"steps":["move"]}
        });
        let decode = |value: &serde_json::Value| Scene::from_json(&serde_json::to_vec(value)?);
        let before = decode(&document)?;
        let mut relit = document.clone();
        relit["nodes"][1]["energy"] = json!(7);
        assert!(changes(&before, &decode(&relit)?, &[])?.is_some());
        for (pointer, value) in [
            ("/buffers/p/data/1/0", json!(2)),
            ("/simulation/seed", json!(2)),
            ("/simulation/dt", json!("1/16")),
            ("/simulation/t0", json!(1)),
            ("/simulation/steps", json!(["move","move"])),
            ("/programs/move/dispatch", json!(1)),
            ("/materials/input/inputs/gain", json!(2)),
            ("/animation/0/tracks/0/keys/1/1", json!(2)),
            ("/nodes/0/name", json!("different_query_target")),
        ] {
            let mut mixed = relit.clone();
            *mixed.pointer_mut(pointer).unwrap() = value;
            assert!(changes(&before, &decode(&mixed)?, &[])?.is_none(), "{pointer}");
        }
        Ok(())
    }

    #[test]
    fn environment_energy_updates_but_animated_defaults_require_reinstall() -> Result<()> {
        let before = Scene::from_json(br#"{"version":2,"nodes":[{"name":"world","type":"light","shape":"environment","energy":1},{"name":"camera","type":"camera"}]}"#)?;
        let mut after = before.clone();
        if let NodeKind::Light { energy, .. } = &mut after.nodes[0].kind { *energy = Some(2.); }
        assert!(changes(&before, &after, &[])?.is_some());
        let before = Scene::from_json(br#"{"version":2,"nodes":[{"name":"key","type":"light","shape":"point","energy":10},{"name":"camera","type":"camera"}],"animation":[{"tracks":[{"path":["nodes","key","energy"],"keys":[[0,10],[1,20]]}]}]}"#)?;
        let mut after = before.clone();
        if let NodeKind::Light { energy, .. } = &mut after.nodes[0].kind { *energy = Some(20.); }
        assert!(changes(&before, &after, &[])?.is_none());
        Ok(())
    }
    #[test]
    fn node_owned_animated_light_defaults_require_reinstall() -> Result<()> {
        for (ancestor, property) in [false, true].into_iter().flat_map(|ancestor| ["energy", "color"].map(|property| (ancestor, property))) {
            let light = json!({"name":"key","type":"light","shape":"point","energy":10,"color":[1,1,1]});
            let mut owner = if ancestor { json!({"name":"rig","type":"node","children":[light]}) } else {light};
            let path = if ancestor {json!(["children","key",property])} else {json!([property])};
            let value = if property == "energy" {json!(20)} else {json!([0.2,0.4,0.8])};
            owner["animation"] = json!([{"weight":0.5,"tracks":[{"path":path,"keys":[[0,value],[1,value]]}]}]);
            let before = Scene::from_json(&serde_json::to_vec(&json!({"version":2,"nodes":[owner,{"type":"camera"}]}))?)?;
            let mut after = before.clone();
            let light = if ancestor {&mut after.nodes[0].children[0]} else {&mut after.nodes[0]};
            if let NodeKind::Light {energy,color,..} = &mut light.kind {
                if property == "energy" { *energy = Some(30.); } else { *color = Some([0.6,0.5,0.4]); }
            }
            assert!(changes(&before, &after, &[])?.is_none(), "ancestor {ancestor}, property {property}");
        }
        Ok(())
    }

    #[test]
    fn animation_names_are_not_light_value_dependencies() -> Result<()> {
        let before = Scene::from_json(br#"{"version":2,"nodes":[{"name":"key","type":"light","shape":"point","energy":10},{"name":"camera","type":"camera"}],"animation":[{"name":"key","tracks":[{"path":["nodes","camera","translation"],"keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}]}"#)?;
        let mut after = before.clone();
        if let NodeKind::Light { energy, .. } = &mut after.nodes[0].kind { *energy = Some(30.); }
        assert!(changes(&before, &after, &[])?.is_some());
        Ok(())
    }

    #[test]
    fn node_owned_clips_participate_in_installation_identity() -> Result<()> {
        let base = std::env::temp_dir().join(format!("vork-worker-clips-{}", std::process::id()));
        std::fs::create_dir_all(&base)?;
        let document = json!({"asset":{"version":"2.0"},"buffers":[{"uri":"motion%20data.bin","byteLength":4}]});
        std::fs::write(base.join("motion.gltf"), serde_json::to_vec(&document)?)?;
        std::fs::write(base.join("asset.gltf"), br#"{"asset":{"version":"2.0"}}"#)?;
        std::fs::write(base.join("motion data.bin"), [0u8;4])?;
        for ancestor in [false, true] {
            let asset = json!({"name":"model","type":"asset","file":"asset.gltf"});
            let mut owner = if ancestor { json!({"name":"rig","type":"node","children":[asset]}) } else {asset};
            owner["animation"] = json!([{"clip":{"target":"model","file":"motion.gltf","index":0}}]);
            let scene = Scene::from_json(&serde_json::to_vec(&json!({"version":2,"nodes":[owner,{"type":"camera"}]}))?)?;
            let before = tracked_files(crate::validate_files(&scene, &base)?).unwrap();
            assert!(before.iter().any(|(path,_)|path == &base.join("motion.gltf")));
            assert!(before.iter().any(|(path,_)|path == &base.join("motion data.bin")));
            std::fs::write(base.join("motion data.bin"), [u8::from(!ancestor)+1;4])?;
            assert_ne!(before, tracked_files(crate::validate_files(&scene, &base)?).unwrap());
            std::fs::remove_file(base.join("motion data.bin"))?;
            assert!(crate::validate_files(&scene, &base).is_err());
            std::fs::write(base.join("motion data.bin"), [0u8;4])?;
            std::fs::remove_file(base.join("motion.gltf"))?;
            assert!(crate::validate_files(&scene, &base).is_err());
            std::fs::write(base.join("motion.gltf"), serde_json::to_vec(&document)?)?;
        }
        std::fs::remove_dir_all(base)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn tracked_files_detect_a_retargeted_link_with_identical_bytes() -> Result<()> {
        let base = std::env::temp_dir().join(format!("vork-worker-symlink-{}", std::process::id()));
        std::fs::create_dir_all(&base)?;
        let link = base.join("asset");
        let paths = Some(std::collections::BTreeSet::from([link.clone()]));
        for name in ["first", "second"] { std::fs::write(base.join(name), b"same")?; }
        std::os::unix::fs::symlink("first", &link)?;
        let before = tracked_files(paths.clone()).unwrap();
        std::fs::remove_file(&link)?;
        std::os::unix::fs::symlink("second", &link)?;
        assert_ne!(before, tracked_files(paths).unwrap());
        std::fs::remove_dir_all(base)?;
        Ok(())
    }

    #[test]
    fn painted_sequences_compare_the_order_and_rate_bound_to_the_reader() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let pattern = base.join("f%d.png");
        let first = base.join("f1.png");
        let second = base.join("f2.png");
        std::fs::write(&first, b"one")?;
        std::fs::write(&second, b"two")?;
        let scene = decode(&serde_json::value_to_vec(&json!({"version":2,"composition":{"space":"2d"},
            "images":{"paint":{"file":"f%d.png"},"query":{"file":"unused%d.png"}},
            "nodes":[{"type":"path","d":"M0 0H1V1Z","fill":{"image":"paint"}}]}))?, &base.join("scene.json"))?;
        let capture = |files: Vec<PathBuf>, fps: u32| -> Result<RevisionSources> {
            let media = crate::footage::Opened::default();
            media.pin_sequence(&pattern, Ok(crate::footage::Source::Sequence {
                files, fps: Some(vork_time::Time::integer(fps.into())), inputs: Default::default(),
            }))?;
            let inputs = crate::inspect_sources(&scene, base, crate::InputIdentity::Reuse, &media)?;
            RevisionSources::capture(&scene, base, inputs, &media, published_files::Capture::new(Default::default(), None))
        };
        let members = vec![first.clone(), second.clone()];
        let original = capture(members.clone(), 24)?;
        assert!(original.same_files(&capture(members.clone(), 24)?));
        assert!(!original.same_files(&capture(members.clone(), 30)?));
        assert!(!original.same_files(&capture(vec![second.clone(), first], 24)?));
        std::fs::write(&second, b"new")?;
        assert!(!original.same_files(&capture(members.clone(), 24)?));
        std::fs::remove_file(&second)?;
        assert!(capture(members, 24)?.reusable.is_none());
        assert_eq!(original.published.media.files.source(&second).read()?, b"two");
        Ok(())
    }

    #[test]
    fn publication_checks_the_font_bytes_that_generated_geometry() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path();
        let font = base.join("font.ttf");
        let regular = include_bytes!("../../../vork-std/tests/fonts/LiberationSans-Regular.ttf");
        let bold = include_bytes!("../../../vork-std/tests/fonts/LiberationSans-Bold.ttf");
        std::fs::write(&font, regular)?;
        let document = json!({"version":2, "nodes":[{"type":"camera"},{"type":"mesh","name":"title","geometry":{
            "std":"text","body":"A","font":"./font.ttf"}}]});
        let scene = decode(&serde_json::value_to_vec(&document)?, &base.join("scene.json"))?;
        let media = Default::default();
        let inputs = crate::inspect_sources(&scene, base, crate::InputIdentity::Reuse, &media)?;
        std::fs::write(&font, bold)?;
        let result = RevisionSources::capture(&scene, base, inputs, &media, published_files::Capture::new(Default::default(), None));
        let error = result.err().expect("changed geometry source must fail").to_string();
        let expected = blake3::hash(regular);
        let found = blake3::hash(bold);
        assert_eq!(error, format!(
            r#"node "title", file "./font.ttf": expected BLAKE3 digest {expected}, found {found} (file changed during expansion). Retry the command."#
        ));
        Ok(())
    }

    #[test]
    fn untracked_dependencies_and_changed_files_fail_closed() -> Result<()> {
        let base = std::env::temp_dir().join(format!("vork-worker-files-{}", std::process::id()));
        std::fs::create_dir_all(&base)?;
        let mut scene = scene();
        scene.buffers.insert("data".into(), serde_json::from_value(json!({"type":"f32","file":"values.bin","count":1}))?);
        std::fs::write(base.join("values.bin"), 1f32.to_le_bytes())?;
        let before = tracked_files(crate::validate_files(&scene, &base)?).unwrap();
        std::fs::write(base.join("values.bin"), 2f32.to_le_bytes())?;
        assert_ne!(before, tracked_files(crate::validate_files(&scene, &base)?).unwrap());
        scene.images.insert("frames".into(), serde_json::from_value(json!({"file":"frame.%04d.png"}))?);
        assert!(tracked_files(crate::validate_files(&scene, &base)?).is_some());
        // Identity failure after admission must only disable retention.
        let paths = crate::validate_files(&scene, &base)?;
        std::fs::remove_file(base.join("values.bin"))?;
        assert!(tracked_files(paths).is_none());
        std::fs::write(base.join("values.bin"), 2f32.to_le_bytes())?;
        scene.images.clear();
        scene.programs.insert("custom".into(), serde_json::from_value(json!({"source":"import sibling;"}))?);
        assert!(tracked_files(crate::validate_files(&scene, &base)?).is_none());
        std::fs::remove_dir_all(base)?;
        Ok(())
    }
    #[test]
    fn audit158_missing_fbx_texture_keeps_source_reuse() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        std::fs::write(base.join("paint.fbx"),
            include_bytes!("../../../vork-cli/tests/fixtures/ask-asset/paint.fbx"))?;
        let document = json!({"version":2,"nodes":[{"type":"asset","file":"paint.fbx"},{"type":"camera"}]});
        let mut worker = Worker::new();
        let source = || Source::Document { document: document.clone(), base };
        worker.open(source())?;
        let first = worker.open.as_ref().unwrap().sources.clone();
        let texture = base.join("paint.png");
        assert!(first.absent.contains_key(&texture));
        worker.open(source())?;
        assert!(worker.open.as_ref().unwrap().sources.same_files(&first));

        std::fs::write(&texture, include_bytes!("../../../vork-cli/tests/fixtures/ask-asset/paint.png"))?;
        worker.open(source())?;
        let restored = &worker.open.as_ref().unwrap().sources;
        assert!(!restored.same_files(&first));
        assert!(restored.reusable.as_ref().unwrap().iter().any(|(p, _)| p == &texture));
        Ok(())
    }

    #[test]
    fn retention_uses_admitted_sources_without_an_extension_policy() -> Result<()> {
        let base = std::env::temp_dir().join(format!("vork-worker-sources-{}", std::process::id()));
        std::fs::create_dir_all(&base)?;
        let image_scene = |file: &str| -> Result<Scene> { Ok(Scene::from_json(&serde_json::to_vec(&json!({
            "version":2, "images":{"plate":{"file":file}},
            "materials":{"world":{"program":"std/environment_image","inputs":{"image":{"image":"plate"}}}},
            "nodes":[{"type":"light","shape":"environment","material":"world"},{"type":"camera"}]
        }))?)?) };
        // Admission owns format support. Retention hashes the file it supplies,
        // including formats the former worker extension list left untracked.
        std::fs::write(base.join("plate.tif"), b"source bytes")?;
        let scene = Arc::new(image_scene("plate.tif")?);
        let files = tracked_files(crate::validate_files(&scene, &base)?).unwrap();
        assert_eq!(files[0].0, base.join("plate.tif"));
        // The source changes after its receipt, then changes back after the
        // decoder's read. Only the private copy can establish which bytes it read.
        let published = PublishedFiles::capture(&files, &Default::default(), &Default::default(), Default::default())?;
        std::fs::write(base.join("plate.tif"), b"temporary replacement")?;
        let install = published.install_scene(&scene, &base, Some(&files))?;
        let name = base.join(install.images["plate"].file.as_ref().unwrap());
        assert_eq!(name, base.join("plate.tif"));
        let source = published.media.files.source(&name);
        let consumed = source.read()?;
        let decode = crate::texture_source::decode_context(anyhow::anyhow!("invalid image"), "decode image", &source.name);
        let diagnostic = crate::failure::scene(decode).context("install scene");
        let message = format!("{diagnostic:#}");
        assert!(message.contains("plate.tif") && message.contains("invalid image"), "{message}");
        assert!(!message.contains("vork-revision-"), "{message}");
        std::fs::write(base.join("plate.tif"), b"source bytes")?;
        assert_eq!(consumed, b"source bytes");
        assert_eq!(FileVersion::read(&files[0].0).as_ref().ok(), Some(&files[0].1));
        // Every composition's compositor supplies its sources, a world's inside a canvas included (source
        // admission reads bindings; it compiles no program).
        let nested = Scene::from_json(&serde_json::to_vec(&json!({
            "version":2, "composition":{"space":"2d"}, "images":{"plate":{"file":"plate.tif"}},
            "materials":{"grade":{"program":"std/environment_image","inputs":{"image":{"image":"plate"}}}},
            "nodes":[{"name":"world","composition":{"space":"3d","compositor":["grade"]},"children":[{"type":"camera","name":"camera"}]}]
        }))?)?;
        assert_eq!(tracked_files(crate::validate_files(&nested, &base)?).unwrap()[0].0, base.join("plate.tif"));
        let missing = image_scene("missing.png")?;
        assert!(tracked_files(crate::validate_files(&missing, &base)?).is_none());
        // Enumeration uses the same sequence reader as ordinary admission.
        for name in ["0001.png", "0002.png", "1.png", "2.png", "movie.MOV"] {
            std::fs::write(base.join(name), b"source bytes")?;
        }
        for file in ["%04d.png", "%d.png", "movie.MOV"] {
            assert!(tracked_files(crate::validate_files(&image_scene(file)?, &base)?).is_none(), "{file}");
        }
        // glTF dependencies use ordinary URI decoding, including BOM admission.
        std::fs::write(base.join("mesh data.payload"), [0u8; 4])?;
        let mut gltf = b"\xef\xbb\xbf".to_vec();
        gltf.extend(serde_json::to_vec(&json!({"asset":{"version":"2.0"},
            "buffers":[{"uri":"mesh%20data.payload","byteLength":4}]}))?);
        std::fs::write(base.join("asset.gltf"), gltf)?;
        let scene = Scene::from_json(&serde_json::to_vec(&json!({"version":2,
            "nodes":[{"type":"asset","file":"asset.gltf"},{"type":"camera"}]}))?)?;
        let before = tracked_files(crate::validate_files(&scene, &base)?).unwrap();
        assert!(before.iter().any(|(path,_)| path == &base.join("mesh data.payload")));
        std::fs::write(base.join("mesh data.payload"), [1u8; 4])?;
        assert_ne!(before, tracked_files(crate::validate_files(&scene, &base)?).unwrap());
        std::fs::remove_dir_all(base)?;
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn world_looks_share_admission_until_its_inputs_change() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let asset = base.join("value.bin");
        std::fs::write(&asset, 1f32.to_le_bytes())?;
        let document = json!({"version":2,"nodes":[{"type":"camera"}],
            "buffers":{"value":{"type":"f32","file":"value.bin","count":1}}});
        let shot = Shot { out: vec![base.join("look.png").into()], resolution: Some([32, 24]),
            profile: Some(vork_scene::Profile::load("std/draft")?),
            settings: serde_json::from_value(json!({"samples":1,"denoise":false}))?,
            ..Default::default() };
        let mut worker = Worker::new();
        let retained = |worker: &Worker| -> Arc<Scene> {
            worker.open.as_ref().unwrap().installed.as_ref().unwrap().world_look.as_ref().unwrap().scene.clone()
        };
        worker.open(Source::Document { document: document.clone(), base })?;
        let authored = worker.open.as_ref().unwrap().decoded.scene.clone();
        worker.render(shot.clone())?;
        let first = retained(&worker);
        let mut renamed = shot.clone();
        renamed.profile = Some(vork_scene::Profile::parse("local-copy.json",
            include_bytes!("../../../../libraries/std/profiles/final.json"))?);
        worker.render(renamed)?;
        assert!(Arc::ptr_eq(&first, &retained(&worker)));
        worker.open(Source::Document { document, base })?;
        worker.render(shot.clone())?;
        assert!(Arc::ptr_eq(&first, &retained(&worker)));

        let mut resized = shot.clone();
        resized.resolution = Some([48, 32]);
        worker.render(resized.clone())?;
        let next = retained(&worker);
        assert!(!Arc::ptr_eq(&first, &next));
        std::fs::write(&asset, 2f32.to_le_bytes())?;
        let bad = json!({"version":2,"nodes":[{"type":"unknown"}]});
        assert!(worker.open(Source::Document { document: bad, base }).is_err());
        let questions = json!([{"buffer":"value"},{"field":"buffers.value.file"}]);
        assert_eq!(worker.ask(&questions)?, json!([[1.0],"value.bin"]));
        std::fs::write(&asset, 3f32.to_le_bytes())?;
        worker.render(resized)?;
        assert_eq!(worker.ask(&questions)?, json!([[3.0],"value.bin"]));
        assert!(!Arc::ptr_eq(&next, &retained(&worker)));
        // Neither delivery nor a plain buffer is a geometry expansion input.
        assert!(Arc::ptr_eq(&authored, &worker.open.as_ref().unwrap().decoded.scene));
        Ok(())
    }

    /// A session admits an imported asset's files from its private revisions of them;
    /// an output over the authored file is refused all the same, on a session's first
    /// render and on one that reuses an earlier admission.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn a_reused_world_look_still_protects_an_assets_own_files() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let texture = base.join("skin.png");
        image::RgbaImage::from_pixel(1, 1, image::Rgba([9, 8, 7, 255])).save(&texture)?;
        let bytes = std::fs::read(&texture)?;
        std::fs::write(base.join("model.gltf"), serde_json::to_vec(&json!({"asset":{"version":"2.0"},
            "scene":0, "scenes":[{"nodes":[0]}], "nodes":[{"name":"empty"}], "images":[{"uri":"skin.png"}]}))?)?;
        let document = json!({"version":2,"nodes":[{"type":"asset","file":"model.gltf"},{"type":"camera"}]});
        let shot = Shot { out: vec![base.join("look.png").into()], resolution: Some([32, 24]),
            profile: Some(vork_scene::Profile::load("std/draft")?),
            settings: serde_json::from_value(json!({"samples":1,"denoise":false}))?,
            ..Default::default() };
        let over = Shot { out: vec![texture.clone().into()], ..shot.clone() };
        let refuses = |worker: &mut Worker, case: &str| -> Result<()> {
            let error = format!("{:#}", worker.render(over.clone()).err().with_context(|| format!("{case}: an output over the asset's texture refuses"))?);
            assert!(error.contains("that the scene reads") && error.contains("skin.png"), "{case}: {error}");
            assert_eq!(std::fs::read(&texture)?, bytes, "{case}");
            Ok(())
        };
        let mut first = Worker::new();
        first.open(Source::Document { document: document.clone(), base })?;
        refuses(&mut first, "first render")?;
        let mut worker = Worker::new();
        worker.open(Source::Document { document, base })?;
        worker.render(shot)?;
        assert!(worker.open.as_ref().unwrap().installed.as_ref().unwrap().world_look.is_some(), "the next render reuses admission");
        refuses(&mut worker, "reused admission")
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn conflicting_stage_read_preserves_the_previous_png_and_completion() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        let scene = root.join("scene.json");
        let png = root.join("look.png");
        let completion = crate::output_run::sidecar(&png, "meta.json", None);
        let module = root.join("grade.slang");
        let source = |rgb: &str| format!("struct Inputs {{}}; ViewResult view(ViewContext c, Inputs i) {{ return view_from_codes(float3({rgb}), c.display); }}");
        let red = source("1.,0.,0.");
        let green = source("0.,1.,0.");
        std::fs::write(&scene, serde_json::to_vec(&json!({"version":2,
            "composition":{"space":"2d","view":{"program":"grade"}}, "render":{"resolution":[16,16]},
            "programs":{"grade":{"file":"grade.slang"}},
            "nodes":[{"type":"path","d":"M0 0H16V16H0Z","fill":"white"}]}))?)?;
        std::fs::write(&module, &red)?;
        let shot = Shot { scene, out: vec![png.clone().into()], ..Default::default() };
        drop(shot.clone().render()?);
        let before = std::fs::read(&png)?;
        let meta = std::fs::read(&completion)?;

        let native = crate::programs::session_inputs::Capture::default();
        let mut publication = RevisionSources { compiler: Some(native.clone()), ..Default::default() };
        let active = publication.begin_canvas_render(Some(Default::default()), false)?;
        // Interleave the native reader and the new stage after the rollback receipt was frozen.
        native.lock().unwrap().record_source(&module, red.as_bytes())?;
        std::fs::write(&module, &green)?;
        {
            let _compiler = crate::programs::session_inputs::enter(active);
            let error = shot.clone().render().err().context("expected a conflicting compiler read")?;
            let diagnostic = format!("{error:#}");
            assert!(diagnostic.contains("grade.slang") && diagnostic.contains("changed during"), "{diagnostic}");
        }
        assert_eq!(std::fs::read(&png)?, before);
        assert_eq!(std::fs::read(&completion)?, meta);
        assert!(publication.compiler.unwrap().lock().unwrap().is_empty());
        drop(shot.render()?);
        assert_ne!(std::fs::read(png)?, before);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn installation_consumes_the_receipted_image_after_a_concurrent_replacement() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let path = base.join("scene.json");
        let texture = base.join("world.png");
        let write = |color| image::RgbImage::from_pixel(16, 16, image::Rgb(color)).save(&texture);
        let mut document = json!({"version":2,"render":{"resolution":[32,24]},
            "images":{"plate":{"file":"world.png"}},
            "materials":{"world":{"program":"std/environment_image","inputs":{"image":{"image":"plate"}}}},
            "nodes":[{"type":"light","shape":"environment","material":"world"},{"type":"camera"}]});
        let fresh = base.join("fresh.png");
        let shot = Shot {scene:path.clone(),out:vec![fresh.clone().into()],
            profile:Some(vork_scene::Profile::load("std/draft")?),settings:serde_json::from_value(json!({"denoise":false,"samples":1}))?,
            ..Default::default()};
        write([0,255,0])?;
        let mut worker = Worker::new();
        worker.open(Source::Document {document:document.clone(), base})?;
        worker.render(shot.clone())?;
        // Force a new world on the retained device. Pause between identity collection
        // and candidate installation so the decoder would see B through a live path.
        document["nodes"][1]["name"] = json!("replacement");
        std::fs::write(&path, serde_json::to_vec(&document)?)?;
        drop(shot.clone().render()?);
        let green = std::fs::read(&fresh)?;
        let decoded = Decoded::new(&document, &path, None)?;
        let files = tracked_files(crate::validate_inputs(&decoded.scene,base)?).unwrap();
        let previous = &worker.open.as_ref().unwrap().sources;
        let published = PublishedFiles::capture(&files,&previous.published, &Default::default(), Default::default())?;
        write([255,0,255])?;
        drop(shot.clone().render()?);
        assert_ne!(std::fs::read(&fresh)?,green);
        let host_current = previous.host_current();
        let Prepared { installed, .. } = worker.prepare(Some(&shot), &decoded, base, &path, Some(&files),
            &published, &published.media, host_current, &[])?;
        assert!(installed.is_some());
        write([0,255,0])?;
        let open = worker.open.as_mut().unwrap();
        open.document = Arc::new(document);
        open.decoded = Decoded::new(&open.document, &path, None)?;
        open.installed = installed;
        let (report,_) = worker.render(shot)?;
        assert_eq!(report["install_reused"],true);
        assert_eq!(std::fs::read(fresh)?,green);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn camera_cut_refits_the_automatic_probe_volume() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let path = base.join("cut.json");
        let document = json!({"version":2,"render":{"resolution":[64,48],"duration":1},
            "nodes":[{"type":"mesh","name":"floor","geometry":{"std":"grid","size":[12,12]}},
            {"type":"mesh","name":"ball","translation":[0,0.5,0],"geometry":{"std":"sphere","radius":0.5}},
            {"type":"light","shape":"point","translation":[1,3,2],"energy":180},
            {"type":"camera","name":"near","translation":[0,1,3]},
            {"type":"camera","name":"wide","translation":[1.25,1,4],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":4}}}],
            "animation":[{"tracks":[{"path":["render","camera"],"keys":[[0,"near"],[0.5,"wide"]]}]}]});
        std::fs::write(&path,serde_json::to_vec(&document)?)?;
        let mut worker = Worker::new();
        worker.open(Source::File(&path))?;
        let mut shot = Shot {scene:path.clone(),out:vec![base.join("kept.png").into()],
            profile:Some(vork_scene::Profile::load("std/draft")?),settings:serde_json::from_value(json!({"denoise":false,"samples":1}))?,
            test_techniques:serde_json::from_value(json!({"probes":{}}))?,at:Some("0".parse()?),
            ..Default::default()};
        worker.render(shot.clone())?;
        let installed = worker.open.as_ref().unwrap().installed.as_ref().expect("first look retained");
        assert!(matches!(&installed.kept,Kept::World(scene,_) if scene.probes.is_some()));
        shot.at = Some("0.75".parse()?);
        let (result,_) = worker.render(shot.clone())?;
        shot.out = vec![base.join("fresh.png").into()];
        drop(shot.render()?);
        assert_eq!(std::fs::read(base.join("fresh.png"))?,std::fs::read(base.join("kept.png"))?);
        assert_eq!(result["install_reused"],false);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn reopen_replays_camera_selecting_edit_before_validation() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut scene = json!({"version":2,"render":{"resolution":[16,16],"camera":"front"},"nodes":[
            {"type":"camera","name":"front","translation":[0,0,4]},
            {"type":"camera","name":"side","translation":[0,0,5]},
            {"type":"mesh","geometry":{"std":"sphere","radius":1}}
        ]});
        let shot = Shot {
            edit: Some(|scene| {
                scene.render.camera = Some("side".into());
                Ok(())
            }),
            ..edit_picture_shot(base, "std/final", "edited")?
        };
        let mut worker = Worker::new();
        worker.open(Source::Document { document: scene.clone(), base })?;
        let selected = || -> Result<serde_json::Value> {
            let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(base.join("edited.exr.meta.json"))?)?;
            Ok(meta["frames"][0]["camera"].clone())
        };
        worker.render(shot.clone())?;
        assert_eq!(selected()?, "side");

        scene["render"].as_object_mut().unwrap().remove("camera");
        scene["nodes"][2]["geometry"]["radius"] = json!(0.75);
        let revised = worker.open(Source::Document { document: scene.clone(), base })?;
        assert_eq!(revised.revision, 2);
        assert_eq!(worker.open.as_ref().unwrap().decoded.scene.render.camera, None);

        scene["nodes"][1]["name"] = json!("other");
        assert!(worker.open(Source::Document { document: scene.clone(), base }).is_err());
        worker.render(shot.clone())?;
        assert_eq!(selected()?, "side");
        assert_eq!(worker.open.as_ref().unwrap().revision, 2);

        // Keep the explicit selector after the replayed edit, even when the
        // reopened document now has an authored default.
        let mut explicit = shot;
        explicit.settings.insert("camera".into(), json!("front"));
        worker.render(explicit.clone())?;
        assert_eq!(selected()?, "front");
        scene["render"]["camera"] = json!("front");
        let reopened = worker.open(Source::Document { document: scene, base })?;
        assert_eq!(reopened.revision, 3);
        worker.render(explicit)?;
        assert_eq!(selected()?, "front");
        Ok(())
    }

    fn edit_picture_shot(base: &Path, profile: &str, output: &str) -> Result<Shot> {
        Ok(Shot {
            scene: base.join("scene.json"),
            out: vec![base.join(format!("{output}-%06d.exr")).into()],
            at: Some("0".parse()?),
            profile: Some(vork_scene::Profile::load(profile)?),
            settings: serde_json::from_value(json!({"samples":4,"denoise":profile == "std/path"}))?,
            test_techniques: if profile == "std/draft" {
                serde_json::from_value(json!({"probes":{}}))?
            } else { Default::default() },
            ..Default::default()
        })
    }

    #[test]
    #[ignore = "child process for kept_value_edit_pictures"]
    fn fresh_value_edit_picture() -> Result<()> {
        let Some(base) = std::env::var_os("VORK_EDIT_PICTURE_DIR") else { return Ok(()) };
        let mut shot = edit_picture_shot(Path::new(&base), &std::env::var("VORK_EDIT_PICTURE_PROFILE")?, "fresh")?;
        shot.resolution = Some([48,32]);
        shot.render()?;
        Ok(())
    }

    fn linear_pixels(path: &Path) -> Result<Vec<[f32; 4]>> {
        let image = exr::prelude::read_first_rgba_layer_from_file(path,
            |size, _| (size, vec![[0.; 4]; size.area()]),
            |(size, pixels), at, (r,g,b,a): (f32,f32,f32,f32)| {
                pixels[at.flat_index_for_size(*size)] = [r,g,b,a];
            })?;
        Ok(image.layer_data.channel_data.pixels.1)
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn a_retained_worker_republishes_its_held_sequence_frame() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let red = image::Rgba([224, 32, 16, 255]);
        for (ordinal, color) in [red, image::Rgba([0, 192, 0, 255])].into_iter().enumerate() {
            image::RgbaImage::from_pixel(32, 32, color).save(base.join(format!("plate-{ordinal:03}.png")))?;
        }
        let film = json!({"version":2, "composition":{"space":"2d"},
            "render":{"resolution":[32,32]},
            "images":{"film":{"file":"plate-%03d.png"}},
            "nodes":[{"type":"path","d":"M0 0H32V32H0Z","fill":{"image":"film","fit":"fill"}}]});
        let empty = json!({"version":2, "composition":{"space":"2d"},
            "render":{"resolution":[32,32],"background":"black"}, "nodes":[]});
        let look = |worker: &mut Worker, name: &str| -> Result<_> {
            let path = base.join(name);
            let (report, reuse) = worker.render(Shot {
                out: vec![path.clone().into()], at: Some("0".parse()?), ..Default::default()
            })?;
            Ok((report, reuse, image::open(path)?.to_rgba8()))
        };
        let mut first = Worker::new();
        first.open(Source::Document { document: film, base })?;
        let (_, _, before) = look(&mut first, "before.png")?;
        assert!(before.pixels().all(|p| *p == red));
        let mut other = Worker::new();
        other.open(Source::Document { document: empty, base })?;
        look(&mut other, "other.png")?;
        let (report, reuse, after) = look(&mut first, "after.png")?;
        assert_eq!(reuse, Reuse::Reused);
        assert_eq!(report["install_reused"], true);
        assert_eq!(before, after);
        Ok(())
    }

    #[test]
    #[ignore = "requires staged path support and pinned Slang"]
    fn kept_source_edit_preserves_stage_callables() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut scene: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/kept-source-callables.json"
        ))?;
        let mut shot = edit_picture_shot(base, "std/path", "kept")?;
        shot.settings = serde_json::from_value(json!({"samples":16,"seed":17,"denoise":false}))?;
        let mut worker = Worker::new();
        worker.open(Source::Document { document: scene.clone(), base })?;
        worker.render(shot.clone())?;
        let before = linear_pixels(&base.join("kept-000000.exr"))?;
        let source = &mut scene["programs"]["hero"]["source"];
        *source = json!(source.as_str().unwrap().replace(".45,.32,.21", ".13,.85,.25"));
        std::fs::write(&shot.scene, serde_json::to_vec(&scene)?)?;
        let opened = worker.open(Source::Document { document: scene, base })?;
        assert_eq!(opened.reuse, Reuse::Updated);
        worker.render(shot.clone())?;
        let kept = linear_pixels(&base.join("kept-000000.exr"))?;
        assert_ne!(before, kept, "the edited diffuse tint must be visible");
        let device = Arc::downgrade(&worker.renderer.as_ref().unwrap().0);
        drop(worker);
        assert!(device.upgrade().is_none(), "compiler retained the renderer after session shutdown");
        shot.out = vec![base.join("fresh-%06d.exr").into()];
        shot.render()?;
        assert_eq!(kept, linear_pixels(&base.join("fresh-000000.exr"))?);
        Ok(())
    }

    #[test]
    #[ignore = "requires staged path support and pinned Slang"]
    fn kept_medium_edit_ignores_inactive_displace_stage() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let medium_displace = "import vork; struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) { MediumCoefficients m = {}; m.absorption = float3(0.5); m.emission = float3(0.8, 0.1, 0.1); return m; } float3 displace(DisplacementContext ctx, Inputs i) { return float3(0., 0.25, 0.); }";
        let custom_surface = "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) { return unlit(float3(0.2, 0.7, 0.3)); }";
        let mut scene = json!({
            "version": 2,
            "composition": {"space": "3d", "view": {"program": "std/standard", "inputs": {}}},
            "render": {"dither": false, "resolution": [32, 32]},
            "buffers": {
                "pos": {"type": "vec3", "data": [[0.0, 0.0, 0.0]]},
                "w": {"type": "f32", "data": [0.8]}
            },
            "geometry": {
                "pts": {"topology": "points", "attributes": {"POSITION": "pos"}, "widths": "w"},
                "ball": crate::test_geometry::latitude_longitude(0.4, 16, 8)
            },
            "programs": {
                "med_disp": {"source": medium_displace},
                "surf": {"source": custom_surface}
            },
            "materials": {
                "med_disp": {"program": "med_disp"},
                "surf": {"program": "surf"}
            },
            "nodes": [
                {"type": "mesh", "name": "cloud", "geometry": "pts", "materials": ["med_disp"]},
                {"type": "mesh", "name": "ball", "translation": [1.0, 0.0, 0.0], "geometry": "ball", "materials": ["surf"]},
                {"type": "camera", "name": "cam", "translation": [0.5, 0.0, 3.5], "target": [0.5, 0.0, 0.0], "material": {"program": "std/camera", "inputs": {"lens": 40}}}
            ]
        });
        let mut shot = edit_picture_shot(base, "std/path", "kept")?;
        shot.settings = serde_json::from_value(json!({"samples":16,"seed":17,"denoise":false}))?;
        let mut worker = Worker::new();
        worker.open(Source::Document { document: scene.clone(), base })?;
        worker.render(shot.clone())?;
        let before = linear_pixels(&base.join("kept-000000.exr"))?;
        let source = &mut scene["programs"]["med_disp"]["source"];
        *source = json!(source.as_str().unwrap().replace("0.8, 0.1, 0.1", "0.1, 0.2, 0.9"));
        std::fs::write(&shot.scene, serde_json::to_vec(&scene)?)?;
        let opened = worker.open(Source::Document { document: scene, base })?;
        assert_eq!(opened.reuse, Reuse::Updated);
        worker.render(shot.clone())?;
        let kept = linear_pixels(&base.join("kept-000000.exr"))?;
        assert_ne!(before, kept, "the edited medium emission must be visible");
        drop(worker);
        shot.out = vec![base.join("fresh-%06d.exr").into()];
        shot.render()?;
        assert_eq!(kept, linear_pixels(&base.join("fresh-000000.exr"))?);
        Ok(())
    }

    fn proposal(worker: &mut Worker) -> Result<Vec<f32>> {
        let renderer = worker.renderer.as_ref().unwrap();
        let Kept::World(world, _) = &mut worker.open.as_mut().unwrap().installed.as_mut().unwrap().kept else {
            panic!("expected a path world");
        };
        let mut slot = world.create_frame_slot(renderer, crate::ReadbackPrecision::Float)?;
        slot.submit_outputs(world, renderer, 0., crate::ReadbackOutputs {
            float: crate::FloatOutputs { color: true, ..Default::default() },
            ..Default::default()
        })?;
        slot.collect(renderer)?;
        let weights = slot.rays.as_ref().unwrap().emitter_weights.as_ref().unwrap();
        crate::emitter_weights::tests::read(renderer, &weights.buffer)
    }

    #[test]
    #[ignore = "requires a ray-query GPU and pinned Slang"]
    fn retained_edits_recheck_reflective_photon_lamp() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let positions = |z: f32| json!({"type":"vec3","data":[[-0.1,-0.1,z],[0.1,-0.1,z],[0,0.1,z]]});
        let mut document = json!({"version":2,"render":{"resolution":[32,32]},
            "buffers":{"p":positions(0.)},
            "geometry":{"panel":{"attributes":{"POSITION":"p"}}},
            "materials":{"metal":{"inputs":{"base_metalness":1,"specular_roughness":0.01}},
                         "matte":{"inputs":{"specular_weight":0}}},
            "nodes":[{"type":"camera","translation":[0,0,4]},
                     {"type":"mesh","name":"panel","geometry":"panel","materials":["metal"]},
                     {"type":"mesh","geometry":{"std":"box","size":[4,0.1,4]},"translation":[0,-0.4,0],"materials":["matte"]},
                     {"type":"light","shape":"point","translation":[0,0,0.65],"radius":0.25,"energy":3}]});
        let shot = Shot {
            settings: serde_json::from_value(json!({"samples":4,"seed":17,"denoise":false}))?,
            ..edit_picture_shot(base, "std/path", "metal")?
        };
        let mut worker = Worker::new();
        let enabled = |worker: &Worker| {
            let Kept::World(world, _) = &worker.open.as_ref().unwrap().installed.as_ref().unwrap().kept
                else { panic!("expected a path scene") };
            world.photon_caustics
        };
        worker.open(Source::Document { document: document.clone(), base })?;
        worker.render(shot.clone())?;
        assert!(!enabled(&worker));
        // The aperture radius is sqrt(0.02). Moving away takes the effective
        // distance from about 0.51 to 1.51, then a local edit moves it back.
        for (z, expected, reuse) in [(-1., true, Reuse::Reloaded), (-1.1, true, Reuse::Updated),
                                     (0., false, Reuse::Reloaded)] {
            if z != 0. {
                document["nodes"][1]["translation"] = json!([0,0,z]);
            } else {
                document["buffers"].as_object_mut().unwrap().remove("p");
                document["buffers"]["q"] = positions(1.1);
                document["geometry"]["panel"]["attributes"]["POSITION"] = json!("q");
            }
            let edit = worker.open(Source::Document { document: document.clone(), base })?;
            assert_eq!(edit.reuse, reuse);
            worker.render(shot.clone())?;
            assert_eq!(enabled(&worker), expected);
            let edited = linear_pixels(&base.join("metal-000000.exr"))?;
            let mut fresh = Worker::new();
            fresh.open(Source::Document { document: document.clone(), base })?;
            fresh.render(shot.clone())?;
            assert_eq!(enabled(&fresh), expected);
            assert!(edited == linear_pixels(&base.join("metal-000000.exr"))?);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a ray-query GPU and pinned Slang"]
    fn retained_nested_scale_and_replaced_mesh_attribute_match_fresh() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut document = json!({"version":2,"render":{"resolution":[64,64]},
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[0,1,0]]},
                       "old":{"type":"vec2","file":"old.bin"}},
            "geometry":{"panel":{"attributes":{"POSITION":"p","TEXCOORD_0":"old"}}},
            "programs":{"paint":{"source":"import vork; struct Inputs { float gain=1.; }; Closure surface(ShadingContext ctx, Inputs i){ Closure c={}; c.base_color=float3(ctx.TEXCOORD_0.xy,0.1)*i.gain; c.specular_roughness=0.5; return c; }"}},
            "materials":{"mat":{"program":"paint"}},
            "nodes":[{"type":"camera","translation":[0,0,4]},
                     {"name":"parent","children":[{"type":"mesh","name":"leaf","geometry":"panel","materials":["mat"]}]},
                     {"type":"light","shape":"sun","energy":3}]});
        for (file, u) in [("old.bin", 1.0f32), ("new.bin", 0.25)] {
            std::fs::write(base.join(file), bytemuck::cast_slice(&[0.,0.,u,0.,0.,1.]))?;
        }
        let shot = Shot {
            settings: serde_json::from_value(json!({"samples":4,"seed":17,"denoise":false}))?,
            ..edit_picture_shot(base, "std/path", "panel")?
        };
        let mut worker = Worker::new();
        let pixels = || linear_pixels(&base.join("panel-000000.exr"));
        worker.open(Source::Document { document: document.clone(), base })?;
        worker.render(shot.clone())?;
        let mut previous = pixels()?;
        for scale in [true, false] {
            if scale {
                document["nodes"][1]["children"][0]["scale"] = json!([0.5,1,1]);
            } else {
                document["buffers"].as_object_mut().unwrap().remove("old");
                document["buffers"]["new"] = json!({"type":"vec2","file":"new.bin"});
                document["geometry"]["panel"]["attributes"]["TEXCOORD_0"] = json!("new");
            }
            let edit = worker.open(Source::Document { document: document.clone(), base })?;
            assert_eq!(edit.reuse, Reuse::Updated);
            worker.render(shot.clone())?;
            let edited = pixels()?;
            assert!(edited != previous);
            let mut fresh = Worker::new();
            fresh.open(Source::Document { document: document.clone(), base })?;
            fresh.render(shot.clone())?;
            assert!(edited == pixels()?);
            previous = edited;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a ray-query GPU and pinned Slang"]
    fn triangle_index_edit_preserves_other_sphere_emitter() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut scene = json!({"version":2,"render":{"resolution":[16,16],"background":[0,0,0]},
            "buffers":{
                "corners":{"type":"vec3","data":[[2,0,1],[2,1,1],[3,0,1],[3,1,1]]},
                "faces":{"type":"u32","data":[0,1,2]},
                "center":{"type":"vec3","data":[[0.5,0,1.5]]},"width":{"type":"f32","data":[0.3]}},
            "geometry":{"panel":{"attributes":{"POSITION":"corners"},"indices":"faces"},
                "point":{"topology":"points","attributes":{"POSITION":"center"},"widths":"width"}},
            "materials":{"source":{"inputs":{"emission_luminance":10}},
                "receiver":{"inputs":{"base_color":[1,1,1],"specular_weight":0}}},
            "nodes":[{"type":"camera","translation":[0,0,5],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1}}},
                {"type":"mesh","geometry":"panel","materials":["source"]},
                {"type":"mesh","geometry":"point","materials":["source"]},
                {"type":"mesh","geometry":{"std":"box","size":[1,1,1]},"materials":["receiver"]},
                {"type":"light","shape":"environment","energy":0}]});
        let shot = Shot {
            settings: serde_json::from_value(json!({"samples":32,"seed":17,"denoise":false}))?,
            ..edit_picture_shot(base, "std/path", "emitters")?
        };
        let topology = |worker: &Worker| -> Result<Vec<u32>> {
            let Kept::World(world, _) = &worker.open.as_ref().unwrap().installed.as_ref().unwrap().kept else {
                panic!("expected a retained path scene");
            };
            let rays = world.rays.as_ref().unwrap();
            let data = crate::emitter_weights::tests::read(worker.renderer.as_ref().unwrap(), &rays.alpha)?;
            let table = &data[rays.emitters as usize..];
            let sources = table[0].to_bits() as usize;
            let instances = table[2].to_bits() as usize;
            Ok(table[..3 + instances + 3*sources].iter().map(|v| v.to_bits()).collect())
        };
        let mut worker = Worker::new();
        worker.open(Source::Document { document: scene.clone(), base })?;
        worker.render(shot.clone())?;
        scene["buffers"]["faces"]["data"] = json!([0,1,2,2,1,3]);
        let edit = worker.open(Source::Document { document: scene.clone(), base })?;
        assert_eq!(edit.reuse, Reuse::Updated);
        let (receipt, _) = worker.render(shot.clone())?;
        assert_eq!(receipt["install_reused"], true);
        let edited = linear_pixels(&base.join("emitters-000000.exr"))?;
        let weights = proposal(&mut worker)?;
        let mut fresh = Worker::new();
        fresh.open(Source::Document { document: scene, base })?;
        fresh.render(shot)?;
        let table = topology(&worker)?;
        assert_eq!(table, topology(&fresh)?);
        assert_eq!(&table[..2], &[2,3], "two sources cover three primitives");
        let mut prior = 0;
        let mut counts = Vec::new();
        for entry in table[3 + table[2] as usize..].chunks_exact(3) {
            counts.push(entry[2] - prior);
            prior = entry[2];
        }
        counts.sort_unstable();
        assert_eq!(counts, [1,2], "one sphere and two replacement triangles");
        let reference = proposal(&mut fresh)?;
        let leaves = reference.len() / 12;
        assert_eq!(reference[leaves..2*leaves].iter().filter(|w| **w > 0.).count(), 3);
        assert_eq!(weights, reference);
        assert!(edited.iter().any(|pixel| pixel[0] > 0.));
        assert_eq!(edited, linear_pixels(&base.join("emitters-000000.exr"))?);
        Ok(())
    }

    #[test]
    #[ignore = "requires a ray-query GPU and pinned Slang"]
    fn audit69_procedural_emitter_gain_retains_world_and_refreshes_weights() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut scene = json!({"version":2, "render":{"resolution":[16,16]},
            "programs":{"source":{"source":"struct Inputs {float gain;}; Closure surface(ShadingContext ctx, Inputs i) {Closure c={}; c.emission_color=float3(1.); c.emission_luminance=i.gain*lerp(.45,1.,abs(dot(normalize(ctx.NORMAL),normalize(ctx.incoming)))); return c;}"}},
            "materials":{"source":{"program":"source","inputs":{"gain":2}}},
            "nodes":[{"type":"camera","translation":[0,0,4]},
                {"type":"mesh","geometry":{"std":"rounded_box","size":[1,1,0.1],"radius":0},"materials":["source"]}]
        });
        let shot = Shot {
            settings: serde_json::from_value(json!({"samples":2,"denoise":false}))?,
            ..edit_picture_shot(base, "std/path", "gain")?
        };
        let mut worker = Worker::new();
        worker.open(Source::Document { document: scene.clone(), base })?;
        worker.render(shot.clone())?;
        let before = proposal(&mut worker)?;
        scene["materials"]["source"]["inputs"]["gain"] = json!(8);
        let opened = worker.open(Source::Document { document: scene.clone(), base })?;
        assert_eq!(opened.reuse, Reuse::Updated);
        let (receipt, reuse) = worker.render(shot.clone())?;
        assert_eq!(reuse, Reuse::Reused);
        assert_eq!(receipt["install_reused"], true);
        let retained = proposal(&mut worker)?;
        // The six planes end with flux. Procedural emitters keep area in the
        // first plane for the area-weighted branch of the sampling mixture.
        let root_flux = 5 * (before.len() / 6) + 1;
        assert!((retained[root_flux] / before[root_flux] - 4.).abs() < 1e-6,
            "root flux {} -> {}", before[root_flux], retained[root_flux]);
        let mut fresh = Worker::new();
        fresh.open(Source::Document { document: scene, base })?;
        fresh.render(shot)?;
        assert_eq!(retained, proposal(&mut fresh)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn kept_fractional_coverage_edit_reuses_installation() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut scene = json!({
            "version":2, "render":{"resolution":[32,32]},
            "programs":{"paint":{"source":"import vork; struct Inputs { float opacity; }; Closure surface(ShadingContext c, Inputs i) { Closure result = {}; result.geometry_opacity = i.opacity; return result; }"}},
            "materials":{"paint":{"program":"paint","inputs":{"opacity":0.2}}},
            "nodes":[{"type":"camera","translation":[0,0,4]},
                {"type":"mesh","geometry":{"std":"sphere","radius":1},"materials":["paint"]}]
        });
        let shot = edit_picture_shot(base, "std/path", "kept")?;
        let mut worker = Worker::new();
        worker.open(Source::Document { document: scene.clone(), base })?;
        worker.render(shot.clone())?;
        scene["materials"]["paint"]["inputs"]["opacity"] = json!(0.3);
        let opened = worker.open(Source::Document { document: scene.clone(), base })?;
        assert_eq!(opened.reuse, Reuse::Updated);
        worker.render(shot)?;
        scene["materials"]["paint"]["inputs"]["opacity"] = json!(1.);
        let opened = worker.open(Source::Document { document: scene, base })?;
        assert_eq!(opened.reuse, Reuse::Reloaded);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn simulation_relight_keeps_clock_and_invalidates_solver_inputs() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let module = base.join("forcing.slang");
        std::fs::write(&module, "public float force_scale() { return 1.; }")?;
        let mut scene = json!({
            "version":2, "render":{"resolution":[64,48],"duration":2},
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[0,1,0]]},
                "rest":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[0,1,0]]}},
            "geometry":{"surface":{"attributes":{"POSITION":"p"}},
                "collider":{"attributes":{"POSITION":"rest","NORMAL":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1]]}}}},
            "programs":{"advance":{"schedule":"simulation","dispatch":3,
                "source":"import vork; import forcing; struct Inputs { Geometry body; float gain; }; void compute(ComputeContext c,Inputs i){float3 x=geometry_to_world(i.body,geometry_POSITION_load(i.body,c.id.x)); p_store(c.id.x,x+float3(i.gain*force_scale(),0,1));}"}},
            "materials":{"solver":{"program":"advance","inputs":{"p":{"buffer":"p"},"body":{"geometry":"body"},"gain":0.1}}},
            "simulation":{"t0":0,"dt":"1/8","seed":7,"state":["p"],"init":["advance"],"steps":["advance"]},
            "nodes":[{"type":"mesh","name":"water","geometry":"surface"},
                {"type":"mesh","name":"body","geometry":"collider"},
                {"type":"light","name":"key","shape":"point","translation":[0,1,3],"energy":30},
                {"type":"camera","translation":[0,0,5]}],
            "animation":[{"tracks":[{"path":["nodes","body","translation"],"keys":[[0,[0,0,0]],[1,[0.5,0,0]]]}]}]
        });
        let path = base.join("picture.png");
        let shot = Shot { out: vec![path.clone().into()], at: Some("1".parse()?),
            profile: Some(vork_scene::Profile::parse("scene-light-relight", br#"{"version":2,"base":"std/previs","fragment":null}"#)?), ..Default::default() };
        let render = |worker: &mut Worker| -> Result<_> {
            worker.render(shot.clone())?;
            Ok(image::open(&path)?.to_rgb8())
        };
        let ticks = |worker: &Worker| {
            let kept = &worker.open.as_ref().unwrap().installed.as_ref().unwrap().kept;
            let Kept::World(world, _) = kept else { panic!("expected installed world") };
            world.compute.as_ref().unwrap().cursor.lock().unwrap().replay_ticks
        };
        let mut worker = Worker::new();
        worker.open(Source::Document { document: scene.clone(), base })?;
        let original = render(&mut worker)?;
        let solved = ticks(&worker);
        assert!(solved > 0);
        render(&mut worker)?;
        assert_eq!(ticks(&worker), solved);
        scene["nodes"][2]["energy"] = json!(100);
        scene["nodes"][2]["color"] = json!([0.1,0.5,1]);
        assert_eq!(worker.open(Source::Document { document: scene.clone(), base })?.reuse, Reuse::Updated);
        let mut previous = render(&mut worker)?;
        assert_ne!(previous, original);
        assert_eq!(worker.installs(), 1);
        assert_eq!(ticks(&worker), solved);
        for edit in ["gain", "collider motion", "compiler import"] {
            match edit {
                "gain" => scene["materials"]["solver"]["inputs"]["gain"] = json!(0.45),
                "collider motion" => scene["animation"][0]["tracks"][0]["keys"][1][1] = json!([-0.75,0,0]),
                _ => std::fs::write(&module, "public float force_scale() { return 2.; }")?,
            }
            let installs = worker.installs();
            worker.open(Source::Document { document: scene.clone(), base })?;
            let edited = render(&mut worker)?;
            assert!(worker.installs() > installs, "{edit}");
            assert_ne!(edited, previous, "{edit}");
            let mut fresh = Worker::new();
            fresh.open(Source::Document { document: scene.clone(), base })?;
            assert_eq!(edited, render(&mut fresh)?, "{edit}");
            previous = edited;
        }
        Ok(())
    }

    fn normalize_edit_picture_metadata(mut meta: serde_json::Value, prefix: &str) -> serde_json::Value {
        // Completion receipts record destination-specific names (`output`, `files[].name`)
        // and the per-run timings sidecar digest. Verify those fields and normalize only
        // the destination prefix and timings digest so every stable metadata field and the
        // published EXR payload digest stay strictly compared across kept vs fresh renders.
        assert_eq!(meta["output"], json!([format!("{prefix}-%06d.exr")]), "{prefix} receipt output");
        meta["output"] = json!(["<output>-%06d.exr"]);
        let timings_name = format!("{prefix}.exr.timings.json");
        let files = meta["files"].as_array_mut().expect("receipt files array");
        assert!(!files.is_empty(), "{prefix} receipt files");
        for entry in files {
            let name = entry["name"].as_str().expect("receipt file name").to_owned();
            let suffix = name.strip_prefix(prefix)
                .unwrap_or_else(|| panic!("expected {prefix} prefix on receipt file {name:?}"));
            let digest = entry["sha256"].as_str().expect("receipt file sha256");
            assert_eq!(digest.len(), 64, "{name} sha256 length");
            assert!(digest.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')), "{name} sha256 hex");
            entry["name"] = json!(format!("<output>{suffix}"));
            if name == timings_name {
                entry["sha256"] = json!("<timings>");
            }
        }
        meta
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn kept_value_edit_pictures() -> Result<()> {
        for (profile, field, value) in [
            ("std/previs","base_color",json!([0.1,0.7,0.2])),
            ("std/draft","base_color",json!([0.1,0.7,0.2])),
            ("std/path","base_color",json!([0.1,0.7,0.2])),
            ("std/path","tint",json!([0.1,0.7,0.2])),
            ("std/path","emission_luminance",json!(5)),
            ("std/path","transmission_weight",json!(0.8)),
            ("std/previs","energy",json!(200)),
            ("std/path","translation",json!([0.3,0,4])),
        ] {
            let directory = tempfile::tempdir()?;
            let base = directory.path();
            let mut scene = json!({"version":2,"render":{"resolution":[48,32]},
                "nodes":[{"type":"camera","translation":[0,0,4]},
                    {"name":"key","type":"light","shape":"point","translation":[1,2,3],"energy":80},
                    {"type":"mesh","geometry":{"std":"sphere","radius":1},"materials":["paint"]}],
                "materials":{"paint":{"program":"std/openpbr","inputs":{"base_color":[0.8,0.1,0.1],
                    "emission_color":[1,1,1],"emission_luminance":0,"transmission_weight":0}}}});
            if field == "energy" {
                scene["materials"]["paint"]["inputs"]["emission_luminance"] = json!(0.1);
            }
            if field == "tint" {
                scene["programs"] = json!({"paint":{"source":
                    "import vork; struct Inputs { float3 tint; }; Closure surface(ShadingContext c, Inputs i) { Closure result = {}; result.base_color = i.tint; result.specular_roughness = 0.6; return result; }"}});
                scene["materials"]["paint"] = json!({"program":"paint","inputs":{"tint":[0.8,0.1,0.1]}});
            }
            // Start with two identical named records. Only the left sphere is edited.
            scene["materials"]["control"] = scene["materials"]["paint"].clone();
            if profile == "std/draft" {
                scene["materials"]["paint"]["inputs"]["base_diffuse_roughness"] = json!(0.4);
            }
            if field == "energy" || (profile == "std/previs" && field == "base_color") {
                scene["materials"]["control"]["inputs"]["base_diffuse_roughness"] = json!(0.4);
            }
            scene["nodes"][2]["translation"] = json!([-0.6,0,0]);
            scene["nodes"][2]["geometry"]["radius"] = json!(0.55);
            let mut control = scene["nodes"][2].clone();
            control["translation"] = json!([0.6,0,0]);
            control["materials"] = json!(["control"]);
            scene["nodes"].as_array_mut().unwrap().push(control);
            let mut shot = edit_picture_shot(base, profile, "kept")?;
            shot.resolution = Some([48,32]);
            let mut worker = Worker::new();
            worker.open(Source::Document {document:scene.clone(), base})?;
            worker.render(shot.clone())?;
            let before = linear_pixels(&base.join("kept-000000.exr"))?;
            let metadata = |prefix| -> Result<serde_json::Value> {
                let raw = serde_json::from_slice(&std::fs::read(base.join(format!("{prefix}.exr.meta.json")))?)?;
                Ok(normalize_edit_picture_metadata(raw, prefix))
            };

            let previous_meta = metadata("kept")?;
            if profile == "std/draft" {
                let world = worker.open.as_ref().unwrap().installed.as_ref().unwrap();
                assert!(matches!(&world.kept, Kept::World(s, _) if s.probes.is_some()));
            }
            if field == "energy" {
                scene["nodes"][1][field] = value;
            } else if field == "translation" {
                scene["nodes"][0][field] = value;
            } else {
                scene["materials"]["paint"]["inputs"][field] = value;
                if field == "base_color" && profile == "std/previs" {
                    scene["materials"]["paint"]["inputs"]["base_diffuse_roughness"] = json!(0.4);
                }
                if profile == "std/draft" {
                    scene["materials"]["paint"]["inputs"]["base_diffuse_roughness"] = json!(0);
                }
            }
            std::fs::write(&shot.scene, serde_json::to_vec(&scene)?)?;
            let opened = worker.open(Source::Document {document:scene, base})?;
            let expected = if matches!(field, "base_color" | "tint" | "energy" | "translation") { Reuse::Updated } else { Reuse::Reloaded };
            assert_eq!(opened.reuse, expected, "{profile} {field}");
            worker.render(shot)?;
            let kept = linear_pixels(&base.join("kept-000000.exr"))?;
            drop(worker);
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact","shot::worker::tests::fresh_value_edit_picture","--ignored"])
                .env("VORK_EDIT_PICTURE_DIR", base).env("VORK_EDIT_PICTURE_PROFILE", profile).status()?;
            assert!(status.success());
            let kept_meta = metadata("kept")?;
            assert_eq!(kept_meta, metadata("fresh")?, "{profile} {field} metadata");
            if field == "energy" {
                // Clay omits emitter lighting. The control material still reports
                // its authored roughness approximation across the light edit.
                let warnings = kept_meta["warnings"].as_array().unwrap();
                assert_eq!(warnings.len(), 1, "{kept_meta}");
                assert_eq!(warnings[0]["code"], "openpbr_approximation");
                assert_eq!(warnings[0]["requested"], json!({"material":"control","inputs":["base_diffuse_roughness"]}));
                assert_eq!(kept_meta["warnings"], previous_meta["warnings"]);
            }
            let fresh = linear_pixels(&base.join("fresh-000000.exr"))?;
            assert_eq!(fresh.len(), 48 * 32);
            assert_eq!(kept.len(), fresh.len());
            if profile == "std/previs" && matches!(field, "base_color" | "energy") {
                assert_eq!(before, fresh, "previs uses clay and studio lighting");
            } else {
                assert_ne!(before, fresh, "{profile} {field} must visibly change the fixture");
            }
            for (&actual, &expected) in kept.iter().flatten().zip(fresh.iter().flatten()) {
                assert!(actual.is_finite() && expected.is_finite());
                assert_eq!(actual.to_bits(), expected.to_bits(), "{profile} {field}: kept {actual}, fresh {expected}");
            }
        }
        Ok(())
    }

    #[test]
    fn reopen_before_the_first_render_validates_without_a_device() -> Result<()> {
        let base = std::env::temp_dir().join(format!("vork-worker-open-{}", std::process::id()));
        std::fs::create_dir_all(&base)?;
        let path = base.join("scene.json");
        let document = json!({"version":2,"nodes":[{"name":"key","type":"light","shape":"point","energy":10},{"name":"cam","type":"camera"}]});
        std::fs::write(&path, serde_json::to_vec(&document)?)?;
        let mut worker = Worker::new();
        assert!(format!("{:#}", worker.render(Shot::default()).unwrap_err()).contains("no scene is open"));
        let check = |opened: Opened, revision, changed| {
            let reuse = if revision == 1 { Reuse::Reinstalled } else { Reuse::Reloaded };
            assert_eq!((opened.revision, opened.reuse, opened.changed), (revision, reuse, changed));
            assert_eq!(opened.preparation["revision"], revision);
            assert_eq!(opened.preparation["install_count"], 0);
        };
        check(worker.open(Source::File(&path))?, 1, vec![]);
        // Explicit defaults compare equal, and the first installation waits for render.
        let mut explicit = document.clone();
        explicit["nodes"][0]["radius"] = 0.into();
        explicit["nodes"][1]["scale"] = json!([1,1,1]);
        check(worker.open(Source::Document { document: explicit, base: &base })?, 2, vec![]);
        // The changed paths include the explicit defaults dropped by this revision.
        let mut brighter = document.clone();
        brighter["nodes"][0]["energy"] = 20.into();
        check(worker.open(Source::Document { document: brighter.clone(), base: &base })?, 3,
            vec![json!(["nodes","key","energy"]), json!(["nodes","key","radius"]), json!(["nodes","cam","scale"])]);
        // A geometry change also needs its first install.
        let mut reshaped = brighter.clone();
        reshaped["nodes"].as_array_mut().unwrap().push(json!({"name":"ball","type":"mesh","geometry":{"std":"sphere","radius":0.5}}));
        let opened = worker.open(Source::Document { document: reshaped, base: &base })?;
        assert_eq!(opened.reuse, Reuse::Reloaded);
        assert!(opened.changed.contains(&json!(["nodes","ball"])), "{opened:?}");
        // A value the schema refuses fails at its authored path and keeps the revision and
        // document; so does a file the install needs (programs are covered by the CLI test).
        let mut broken = brighter.clone();
        broken["nodes"][0]["energy"] = "bright".into();
        let error = worker.open(Source::Document { document: broken, base: &base }).unwrap_err();
        assert!(format!("{error:#}").contains("energy"), "{error:#}");
        let mut unreadable = brighter.clone();
        unreadable["buffers"] = json!({"positions":{"type":"vec3","file":"missing.bin","count":3}});
        unreadable["nodes"].as_array_mut().unwrap().push(json!({"name":"tri","type":"mesh","geometry":{"attributes":{"POSITION":"positions"}}}));
        let error = worker.open(Source::Document { document: unreadable, base: &base }).unwrap_err();
        assert!(format!("{error:#}").contains("missing.bin"), "{error:#}");
        assert_eq!(worker.revision(), Some(4));
        assert!(worker.renderer.is_none());
        assert_eq!(worker.open.as_ref().unwrap().document["nodes"].as_array().unwrap().len(), 3);
        assert_eq!(worker.installs(), 0);
        worker.close();
        assert_eq!(worker.revision(), None);
        std::fs::remove_dir_all(base)?;
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn audit69_fresh_worker_renders_keyed_opacity_on_path() -> Result<()> {
        crate::test_renderer()?;
        let document = serde_json::from_str(include_str!("../../tests/fixtures/previs-keyed-opacity.json"))?;
        let directory = tempfile::tempdir()?;
        let mut worker = Worker::new();
        worker.open(Source::Document { document, base: directory.path() })?;
        assert!(worker.renderer.is_none());
        let output = directory.path().join("path.png");
        let (receipt, _) = worker.render(Shot {
            out: vec![output.clone().into()],
            profile: Some(vork_scene::Profile::load("std/path")?),
            settings: serde_json::from_value(json!({"samples":4,"denoise":false}))?,
            at: Some("0.5".parse()?),
            ..Default::default()
        })?;
        assert_eq!(receipt["device_reused"], false);
        assert!(output.is_file());
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn previs_edits_keep_the_device_and_render_authored_coverage() -> Result<()> {
        crate::test_renderer()?;
        let document: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/previs-keyed-opacity.json"))?;
        let mut baseline = document.clone();
        baseline.as_object_mut().unwrap().remove("animation");
        baseline["render"]["resolution"] = json!([48,48]);
        baseline["render"]["background"] = json!("transparent");
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        // The studio fragment supplies an opaque background. Use scene lighting
        // so the output alpha measures the material's authored coverage.
        let previs = vork_scene::Profile::parse("previs-coverage.json",
            br#"{"version":1,"base":"std/previs","fragment":null}"#)?;
        let mut worker = Worker::new();
        let render = |worker: &mut Worker, name: &str, at: &str| -> Result<_> {
            let output = base.join(format!("{name}.png"));
            let (receipt, _) = worker.render(Shot {
                out: vec![output.clone().into()],
                profile: Some(previs.clone()),
                settings: serde_json::from_value(json!({"denoise":false}))?,
                at: Some(at.parse()?),
                ..Default::default()
            })?;
            let alpha: u64 = image::open(output)?.to_rgba8().pixels().map(|p| u64::from(p[3])).sum();
            Ok((receipt, alpha))
        };
        worker.open(Source::Document { document: baseline.clone(), base })?;
        let (first, _) = render(&mut worker, "baseline", "0")?;
        assert_eq!(first["device_reused"], false);
        assert!(!worker.renderer.as_ref().unwrap().needs.ray_queries);

        let mut propagation = baseline.clone();
        propagation["programs"]["bend"] = json!({"source":
            "struct Inputs {}; PropagationStep propagation(PropagationContext c, Inputs i) {PropagationStep s;s.direction=c.direction;s.distance=0.125;return s;}"});
        propagation["propagation"] = json!({"program":"bend","bounds":[[-1,-1,-1],[1,1,1]]});
        worker.open(Source::Document { document: propagation, base })?;
        let (propagated, _) = render(&mut worker, "straight", "0")?;
        assert_eq!(propagated["device_reused"], true);
        assert!(propagated["warnings"].as_array().unwrap().iter().any(|w| w["requested"]["feature"] == "curved propagation"));

        let mut keyed = baseline;
        keyed["animation"] = document["animation"].clone();
        worker.open(Source::Document { document: keyed, base })?;
        let (early, early_alpha) = render(&mut worker, "early", "0")?;
        let (late, late_alpha) = render(&mut worker, "late", "1")?;
        assert_eq!(early["device_reused"], true);
        assert_eq!(late["device_reused"], true);
        assert!(early_alpha > 0 && late_alpha > early_alpha * 3 / 2, "{early_alpha} -> {late_alpha}");

        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn the_device_gains_what_a_later_scene_needs_and_keeps_it() -> Result<()> {
        let probe = crate::test_renderer()?;
        drop(probe);
        let base = std::env::temp_dir().join(format!("vork-worker-needs-{}", std::process::id()));
        std::fs::create_dir_all(&base)?;
        let canvas = json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[64,64]},
            "nodes":[{"name":"shape","type":"path","d":"M0 0H32V32H0Z","fill":"red"}]});
        let world = json!({"version":2,"render":{"resolution":[64,64]},
            "nodes":[{"name":"cam","type":"camera","translation":[0,0,5]},{"name":"ball","type":"mesh","geometry":{"std":"sphere","radius":0.5}}]});
        let shot = |name: &str| -> Result<Shot> {
            Ok(Shot { out: vec![base.join(name).into()], profile: Some(vork_scene::Profile::load("std/path")?), ..Default::default() })
        };
        let rays = |worker: &Worker| worker.renderer.as_ref().is_some_and(|renderer| renderer.needs.ray_queries);
        let mut worker = Worker::new();
        // A canvas opens and renders on a device without ray queries.
        worker.open(Source::Document { document: canvas.clone(), base: &base })?;
        assert!(worker.renderer.is_none());
        let (report, _) = worker.render(shot("canvas.png")?)?;
        assert_eq!(report["device_reused"], false);
        assert!(!rays(&worker));
        // A world that does not install is refused on the device opened beside the canvas's: the canvas
        // keeps its device and its installation.
        let mut broken = world.clone();
        broken["nodes"][1]["materials"] = json!([{"program":{"source":"THIS IS NOT A VALID SLANG PROGRAM"}}]);
        assert!(worker.open(Source::Document { document: broken, base: &base }).is_err());
        assert!(!rays(&worker) && worker.open.as_ref().is_some_and(|open| open.installed.is_some()));
        let (report, _) = worker.render(shot("canvas.png")?)?;
        assert_eq!((&report["device_reused"], &report["install_reused"]), (&json!(true), &json!(true)));
        // A path-traced world needs them: its candidate is proven on a device that provides them, which
        // then replaces the canvas's.
        worker.open(Source::Document { document: world, base: &base })?;
        assert!(rays(&worker));
        let (report, reuse) = worker.render(shot("world.png")?)?;
        assert_eq!(reuse, Reuse::Reused, "{report}");
        assert_eq!(report["device_reused"], true);
        // The canvas again: the device stays, and draws the picture the first device drew.
        worker.open(Source::Document { document: canvas, base: &base })?;
        let (report, _) = worker.render(shot("canvas-again.png")?)?;
        assert_eq!(report["device_reused"], true);
        assert!(rays(&worker));
        assert_eq!(image::open(base.join("canvas.png"))?.to_rgba8(), image::open(base.join("canvas-again.png"))?.to_rgba8());
        worker.close();
        std::fs::remove_dir_all(base)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn frame_budget_renders_provisional_fallback_while_authored_shader_compiles() -> Result<()> {
        crate::test_renderer()?;
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        // Unique salt guarantees this custom Slang material is cold in the disk
        // shader cache so install must use the provisional fallback rather than
        // blocking on a foreground Slang compile.
        let salt = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let shader = format!(
            "// cold-provisional-test-{}-{salt}\nimport vork;\nstruct Inputs {{}};\n\
             Closure surface(ShadingContext ctx, Inputs inputs) {{\n\
                 Closure c = {{}};\n\
                 c.base_color = float3(0.05, 0.92, 0.12);\n\
                 c.emission_color = float3(0.05, 0.92, 0.12);\n\
                 c.emission_luminance = 2.5;\n\
                 return c;\n\
             }}\n",
            std::process::id(),
        );
        let document = json!({
            "version": 2,
            "render": {"resolution": [96, 64]},
            "materials": {
                "neon": {"program": {"source": shader}}
            },
            "nodes": [
                {"name": "cam", "type": "camera", "translation": [0, 0, 3.2]},
                {"name": "sun", "type": "light", "shape": "sun", "energy": 2.0, "rotation": {"euler": [-0.5, 0.3, 0.0]}},
                {"name": "ball", "type": "mesh", "geometry": {"std": "sphere", "radius": 0.9}, "materials": ["neon"]}
            ]
        });
        let final_profile = vork_scene::Profile::load("std/final")?;
        let budget = Some(crate::realtime::FrameBudget { target_ms: 33.3, min_scale: None });
        let mut worker = Worker::new();
        worker.open(Source::Document { document, base })?;

        let first_png = base.join("frame0.png");
        let (first_report, _) = worker.render(Shot {
            out: vec![first_png.clone().into()],
            profile: Some(final_profile.clone()),
            settings: serde_json::from_value(json!({"samples": 2, "denoise": false}))?,
            frame_budget: budget,
            ..Default::default()
        })?;
        assert!(first_png.is_file());
        // The cold authored evaluator (and any cold secondary pass) must have been
        // deferred to background compilation rather than compiled synchronously.
        let deferred = match worker.open.as_ref().and_then(|o| o.installed.as_ref()) {
            Some(Installed { kept: Kept::World(world, _), .. }) => world.deferred_variants(),
            _ => 0,
        };
        assert!(deferred >= 1, "expected provisional background compile, got deferred={deferred}, report={first_report}");

        // Render the full-quality still after the provisional frame.
        let refined_png = base.join("refined.png");
        let (report, _) = worker.render(Shot {
            out: vec![refined_png.clone().into()],
            profile: Some(final_profile.clone()),
            settings: serde_json::from_value(json!({"samples": 2, "denoise": false}))?,
            ..Default::default()
        })?;
        assert_eq!(report["install_reused"], true);

        // Compare refined frame against an unbudgeted std/final render of the exact same scene.
        let reference_png = base.join("reference.png");
        let (ref_report, _) = worker.render(Shot {
            out: vec![reference_png.clone().into()],
            profile: Some(final_profile),
            settings: serde_json::from_value(json!({"samples": 2, "denoise": false}))?,
            ..Default::default()
        })?;
        assert!(ref_report.get("frame_budget").is_none());

        let refined_img = image::open(&refined_png)?.to_rgba8();
        let ref_img = image::open(&reference_png)?.to_rgba8();
        assert_eq!(refined_img.dimensions(), ref_img.dimensions());
        assert_eq!(refined_img, ref_img, "refined picture must match unbudgeted render after shader swap");

        // Verify the green emissive custom shader actually replaced the neutral grey fallback.
        let center = refined_img.get_pixel(48, 32);
        assert!(center[1] > 180 && center[1] > center[0].saturating_add(30) && center[1] > center[2].saturating_add(30),
            "center pixel should show green custom shader, got {:?}", center.0);
        worker.close();
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn frame_budget_surfaces_failed_provisional_shader_without_waiting_for_unrelated_workers() -> Result<()> {
        struct ReleaseGate(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
        impl Drop for ReleaseGate {
            fn drop(&mut self) {
                *self.0.0.lock().unwrap() = true;
                self.0.1.notify_all();
            }
        }

        crate::test_renderer()?;
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let salt = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        // Cold custom Slang shader: foreground install defers the cold evaluator
        // via provisional_key() and draws the fallback while the gated background
        // worker waits, then fails with the injected error after frame 0.
        let injected_cause = "injected provisional shader compile failure";
        let shader = format!(
            "// cold-provisional-fail-{}-{salt}\nimport vork;\nstruct Inputs {{}};\n\
             Closure surface(ShadingContext ctx, Inputs inputs) {{\n\
                 Closure c = {{}};\n\
                 c.base_color = float3(0.1, 0.8, 0.2);\n\
                 return c;\n\
             }}\n",
            std::process::id(),
        );
        let document = json!({
            "version": 2,
            "render": {"resolution": [96, 64]},
            "materials": {
                "custom": {"program": {"source": shader}}
            },
            "nodes": [
                {"name": "cam", "type": "camera", "translation": [0, 0, 3.2]},
                {"name": "sun", "type": "light", "shape": "sun", "energy": 2.0, "rotation": {"euler": [-0.5, 0.3, 0.0]}},
                {"name": "ball", "type": "mesh", "geometry": {"std": "sphere", "radius": 0.9}, "materials": ["custom"]}
            ]
        });
        let final_profile = vork_scene::Profile::load("std/final")?;
        let budget = Some(crate::realtime::FrameBudget { target_ms: 33.3, min_scale: None });
        let gate: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)> = Default::default();
        let _release_gate = ReleaseGate(gate.clone());
        let unrelated_gate: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)> = Default::default();
        let _release_unrelated = ReleaseGate(unrelated_gate.clone());

        let mut worker = Worker::new();
        worker.open(Source::Document { document, base })?;

        let first_png = base.join("frame0.png");
        let (first_report, _) = worker.render(Shot {
            out: vec![first_png.clone().into()],
            profile: Some(final_profile.clone()),
            settings: serde_json::from_value(json!({"samples": 2, "denoise": false}))?,
            frame_budget: budget,
            test_provisional_variants: Some(crate::pipelines::VariantCompile::GatedFail(
                gate.clone(),
                injected_cause.into(),
            )),
            ..Default::default()
        })?;
        assert!(first_png.is_file());
        assert!(
            first_report["frame_budget"]["shaders_pending"].as_u64().unwrap_or(0) >= 1,
            "first provisional frame must report pending shaders: {first_report}"
        );
        assert_eq!(first_report["frame_budget"]["refined"], false);

        // Start an unrelated background worker that stays blocked while we poll.
        let compiler = worker.renderer.as_ref().expect("retained renderer").compiler.clone();
        compiler.spawn_variant(
            crate::pipelines::VariantCompile::Gated(unrelated_gate.clone()),
            || Ok(()),
        );

        // Release the provisional shader gate so the background build fails,
        // then wait only for this installed scene's pending count to clear
        // without waiting on the unrelated worker.
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        let mut saw_error = false;
        while std::time::Instant::now() < deadline {
            let pending = match worker.open.as_ref().and_then(|o| o.installed.as_ref()) {
                Some(Installed { kept: Kept::World(world, _), .. }) => {
                    if world.check_deferred_shaders().is_err() {
                        saw_error = true;
                    }
                    world.pending_shaders()
                }
                _ => 0,
            };
            if saw_error && pending == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(saw_error, "failed provisional shader should record its terminal error");

        // The next budgeted poll must terminate immediately with the failure cause
        // without blocking on the unrelated gated worker.
        let poll_png = base.join("frame1.png");
        let poll_start = std::time::Instant::now();
        let poll_error = worker.render(Shot {
            out: vec![poll_png.into()],
            profile: Some(final_profile.clone()),
            settings: serde_json::from_value(json!({"samples": 2, "denoise": false}))?,
            frame_budget: budget,
            ..Default::default()
        }).expect_err("next budgeted poll must surface failed provisional shader instead of looping");
        assert!(
            poll_start.elapsed() < std::time::Duration::from_secs(10),
            "poll waited unexpectedly long: {:?}", poll_start.elapsed()
        );
        let message = format!("{poll_error:#}");
        assert!(
            message.contains(injected_cause),
            "poll error should carry the failed shader cause ({injected_cause}), got: {message}"
        );
        assert!(
            worker.renderer.is_some(),
            "failed provisional shader must keep the healthy renderer instead of dropping and blocking on unrelated workers"
        );
        assert!(!compiler.is_idle(), "unrelated worker should still be blocked on its gate");

        // Release the unrelated worker so teardown settles cleanly.
        *unrelated_gate.0.lock().unwrap() = true;
        unrelated_gate.1.notify_all();

        // Re-rendering the same scene (budgeted then unbudgeted) on the same worker
        // must succeed cleanly: neither the registry pipeline slot nor the unbudgeted
        // reuse wait may remain poisoned by the earlier provisional failure.
        let retry_budget_png = base.join("retry_budget.png");
        let (retry_report, _) = worker.render(Shot {
            out: vec![retry_budget_png.clone().into()],
            profile: Some(final_profile.clone()),
            settings: serde_json::from_value(json!({"samples": 2, "denoise": false}))?,
            frame_budget: budget,
            ..Default::default()
        })?;
        assert!(retry_budget_png.is_file(), "retry budgeted render should succeed: {retry_report}");
        let unbudgeted_png = base.join("retry_unbudgeted.png");
        let (unbudgeted_report, _) = worker.render(Shot {
            out: vec![unbudgeted_png.clone().into()],
            profile: Some(final_profile),
            settings: serde_json::from_value(json!({"samples": 2, "denoise": false}))?,
            ..Default::default()
        })?;
        assert!(unbudgeted_png.is_file(), "unbudgeted reuse after prior failure should succeed: {unbudgeted_report}");
        worker.close();
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn exr_vector_uses_adjacent_scene_frames_when_scrubbing() -> Result<()> {
        use super::super::Output;
        let dir = tempfile::tempdir()?;
        let mut worker = Worker::new();
        worker.open(Source::Document { base: dir.path(), document: json!({
            "version":2,"render":{"resolution":[64,64],"fps":4,"duration":1},
            "nodes":[{"type":"camera","name":"first","translation":[0,0,8],"material":{"program":"std/camera",
                "inputs":{"projection":"ortho","ortho_scale":8}}},
                {"type":"camera","name":"second","translation":[0.5,0,8],"material":{"program":"std/camera",
                    "inputs":{"projection":"ortho","ortho_scale":8}}},
                {"type":"mesh","name":"ball","geometry":{"std":"sphere","radius":2}}],
            "animation":[{"tracks":[{"path":["render","camera"],"interpolation":"STEP","keys":[[0,"first"],[0.125,"second"]]},
                {"path":["nodes","ball","translation"],"interpolation":"LINEAR",
                "keys":[[0,[-1,-0.5,0]],[0.25,[0,0,0]],[0.5,[0.25,0.75,0]]]}]}]
        }) })?;
        // Motion resets across the cut at 0.125 even when scrubbing back.
        // Vector still projects the two adjacent scene frames.
        for (i, (time, motion)) in [(0.25,[0.,0.]), (0.25,[0.,0.]), (0.5,[2.,-6.]), (0.25,[0.,0.])].into_iter().enumerate() {
            let pattern = dir.path().join(format!("frame{i}-%06d.exr"));
            worker.render(Shot { at: Some(vork_time::Clock::binary(time)), out: vec![pattern.into()],
                profile: Some(vork_scene::Profile::load("std/path")?),
                settings: serde_json::from_value(json!({"samples":1,"denoise":false}))?,
                outputs: vec![Output::Motion, Output::Vector], ..Default::default() })?;
            let frame = (time * 4.) as usize;
            let file = dir.path().join(format!("frame{i}-{frame:06}.exr"));
            let image = exr::prelude::read_all_flat_layers_from_file(file)?;
            let channels = &image.layer_data[0].channel_data.list;
            let centre = |name: &str| channels.iter().find(|c| c.name.to_string() == name)
                .unwrap().sample_data.values_as_f32().nth(32 * 64 + 32).unwrap();
            for (name, expected) in ["motion.X","motion.Y"].into_iter().zip(motion) {
                assert!((centre(name)-expected).abs()<0.02, "request {i}, {name}");
            }
            if time == 0.25 {
                for (name, expected) in ["Vector.X","Vector.Y","Vector.Z","Vector.W"].into_iter().zip([-4.,-4.,-2.,-6.]) {
                    assert!((centre(name)-expected).abs()<0.02, "request {i}, {name}");
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn frame_budget_provisional_fallback_preserves_blended_surfaces_and_tinted_shadows() -> Result<()> {
        crate::test_renderer()?;
        let final_profile = vork_scene::Profile::load("std/final")?;
        let budget = Some(crate::realtime::FrameBudget { target_ms: 33.3, min_scale: None });

        let render_and_refine = |document: serde_json::Value, base: &std::path::Path| -> Result<(image::RgbaImage, image::RgbaImage, image::RgbaImage, usize)> {
            let mut worker = Worker::new();
            worker.open(Source::Document { document, base })?;
            let first_png = base.join("frame0.png");
            let (_first_report, _) = worker.render(Shot {
                out: vec![first_png.clone().into()],
                profile: Some(final_profile.clone()),
                settings: serde_json::from_value(json!({"samples": 2, "denoise": false}))?,
                frame_budget: budget,
                ..Default::default()
            })?;
            let deferred = match worker.open.as_ref().and_then(|o| o.installed.as_ref()) {
                Some(Installed { kept: Kept::World(world, _), .. }) => world.deferred_variants(),
                _ => 0,
            };
            let refined_png = base.join("refined.png");
            let (report, _) = worker.render(Shot {
                out: vec![refined_png.clone().into()],
                profile: Some(final_profile.clone()),
                settings: serde_json::from_value(json!({"samples": 2, "denoise": false}))?,
                ..Default::default()
            })?;
            assert_eq!(report["install_reused"], true);
            let reference_png = base.join("reference.png");
            let _ = worker.render(Shot {
                out: vec![reference_png.clone().into()],
                profile: Some(final_profile.clone()),
                settings: serde_json::from_value(json!({"samples": 2, "denoise": false}))?,
                ..Default::default()
            })?;
            worker.close();
            Ok((
                image::open(&first_png)?.to_rgba8(),
                image::open(&refined_png)?.to_rgba8(),
                image::open(&reference_png)?.to_rgba8(),
                deferred,
            ))
        };

        // 1. Blended built-in table surface against a contrasting bright red background:
        //    provisional fallback must preserve blended color & alpha on frame 0.
        {
            let directory = tempfile::tempdir()?;
            let document = json!({
                "version": 2,
                "render": {"resolution": [96, 64]},
                "materials": {
                    "bg": {"inputs": {"base_color": [0.95, 0.04, 0.04], "emission_color": [0.95, 0.04, 0.04], "emission_luminance": 2.0}},
                    "pane": {"opacity": "transmittance", "inputs": {"base_color": [0.04, 0.85, 0.95], "emission_color": [0.04, 0.85, 0.95], "emission_luminance": 2.0, "geometry_opacity": 0.6, "transmission_weight": 0.0}}
                },
                "nodes": [
                    {"name": "cam", "type": "camera", "translation": [0, 0, 4]},
                    {"name": "sun", "type": "light", "shape": "sun", "energy": 1.0, "rotation": {"euler": [-0.3, 0.2, 0.0]}},
                    {"name": "bg_quad", "type": "mesh", "geometry": {"std": "grid", "size": [12, 12]}, "rotation": {"euler": [1.5707963, 0, 0]}, "translation": [0, 0, -2], "materials": ["bg"]},
                    {"name": "front_pane", "type": "mesh", "geometry": {"std": "grid", "size": [3, 3]}, "rotation": {"euler": [1.5707963, 0, 0]}, "translation": [0, 0, 0], "materials": ["pane"]}
                ]
            });
            let (first, refined, reference, _) = render_and_refine(document, directory.path())?;
            assert_eq!(refined, reference, "blended refined picture must match unbudgeted render");
            let c0 = first.get_pixel(first.width() / 2, first.height() / 2);
            let cr = refined.get_pixel(refined.width() / 2, refined.height() / 2);
            assert!(cr[2] > cr[0], "refined center should show cyan blended over red, got {:?}", cr.0);
            assert!(c0[2] > c0[0] && c0[2].abs_diff(cr[2]) <= 30,
                "frame 0 dropped blended table surface: first={:?}, refined={:?}", c0.0, cr.0);
        }

        // 2. Cold authored receiver behind a tinted thin-walled transmissive blocker:
        //    provisional fallback must keep colored shadow transmission on frame 0.
        {
            let directory = tempfile::tempdir()?;
            let salt = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let receiver_shader = format!(
                "// cold-tinted-shadow-{}-{salt}\nimport vork;\nstruct Inputs {{}};\n\
                 Closure surface(ShadingContext ctx, Inputs inputs) {{\n\
                     Closure c = {{}};\n\
                     c.base_weight = 1.0;\n\
                     c.base_color = clamp(float3(0.9, 0.9, 0.9) + float3(ctx.POSITION.x * 1e-4, 0.0, 0.0), 0.0, 1.0);\n\
                     c.specular_weight = 0.0;\n\
                     return c;\n\
                 }}\n",
                std::process::id(),
            );
            let document = json!({
                "version": 2,
                "render": {"resolution": [96, 64]},
                "materials": {
                    "receiver": {"program": {"source": receiver_shader}, "double_sided": true},
                    "green_glass": {
                        "double_sided": true,
                        "inputs": {
                            "base_weight": 0.0,
                            "transmission_weight": 1.0,
                            "transmission_color": [0.02, 0.98, 0.02],
                            "specular_roughness": 0.0,
                            "specular_ior": 1.0,
                            "geometry_thin_walled": true,
                            "geometry_opacity": 1.0
                        }
                    }
                },
                "nodes": [
                    {"name": "cam", "type": "camera", "translation": [0, 0, 4]},
                    {"name": "sun", "type": "light", "shape": "sun", "energy": 4.0, "angle": 0.0},
                    {"name": "env", "type": "light", "shape": "environment", "color": [0, 0, 0], "energy": 0.0},
                    {"name": "wall", "type": "mesh", "geometry": {"std": "grid", "size": [10, 10]}, "rotation": {"euler": [1.5707963, 0, 0]}, "translation": [0, 0, -2], "materials": ["receiver"]},
                    {"name": "blocker", "type": "mesh", "geometry": {"std": "grid", "size": [10, 10]}, "rotation": {"euler": [1.5707963, 0, 0]}, "translation": [0, 0, 0], "visible_camera": false, "materials": ["green_glass"]}
                ]
            });
            let (first, refined, reference, deferred) = render_and_refine(document, directory.path())?;
            assert!(deferred >= 1, "expected provisional background compile for cold receiver, got deferred={deferred}");
            assert_eq!(refined, reference, "tinted shadow refined picture must match unbudgeted render");
            let c0 = first.get_pixel(first.width() / 2, first.height() / 2);
            let cr = refined.get_pixel(refined.width() / 2, refined.height() / 2);
            assert!(cr[1] > 80 && cr[1] > cr[0].saturating_add(40) && cr[1] > cr[2].saturating_add(40),
                "refined receiver should show green tinted shadow, got {:?}", cr.0);
            assert!(c0[1] > 60 && c0[1] > c0[0].saturating_add(30) && c0[1] > c0[2].saturating_add(30),
                "frame 0 dropped colored shadow transmission: first={:?}, refined={:?}", c0.0, cr.0);
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn first_orbit_view_reuses_installation_without_reinstalling() -> Result<()> {
        crate::test_renderer()?;
        let dir = tempfile::tempdir()?;
        let mut worker = Worker::new();
        worker.open(Source::Document { base: dir.path(), document: json!({
            "version": 2,
            "render": {"resolution": [64, 64]},
            "nodes": [
                {"name": "cam", "type": "camera", "translation": [0, 0, 4]},
                {"type": "light", "shape": "sun", "energy": 3.0},
                {"type": "mesh", "geometry": {"std": "sphere", "radius": 1}}
            ]
        }) })?;
        let mut shot = audit_view_shot(dir.path())?;
        let camera = || -> Result<serde_json::Value> {
            let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.path().join("look.png.meta.json"))?)?;
            Ok(meta["frames"][0]["camera"].clone())
        };
        worker.render(shot.clone())?;
        assert_eq!(camera()?, "cam");

        shot.view = Some(serde_json::from_value(json!({
            "translation": [1.0, 0.5, 3.8],
            "rotation": {"euler": [-0.1, 0.25, 0.0]}
        }))?);
        let (orbit, _) = worker.render(shot.clone())?;
        assert_eq!(orbit["install_reused"], true, "first orbit from scene camera must reuse install: {orbit}");
        assert_eq!(camera()?, "~view");

        shot.view = None;
        let (restored, _) = worker.render(shot)?;
        assert_eq!(restored["install_reused"], true, "returning to scene camera must reuse install: {restored}");
        assert_eq!(camera()?, "cam");
        worker.close();
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn moving_view_reuses_capped_raster_point_mesh() -> Result<()> {
        crate::test_renderer()?;
        let dir = tempfile::tempdir()?;
        let mut worker = Worker::new();
        let positions = vec![[0., 0., 0.]; 1024];
        worker.open(Source::Document { base: dir.path(), document: json!({
            "version": 2, "render": {"resolution": [128, 128]},
            "buffers": {"p": {"type":"vec3","data":positions},
                        "w": {"type":"f32","data":vec![2.; 1024]}},
            "geometry": {"cloud": {"topology":"points","widths":"w","attributes":{"POSITION":"p"}}},
            "nodes": [{"type":"camera","name":"cam","translation":[0,0,4]},
                      {"type":"mesh","geometry":"cloud"}]
        }) })?;
        let profile = vork_scene::Profile::load("std/final")?;
        for (i, x) in [0., 0.01].into_iter().enumerate() {
            let (report, _) = worker.render(Shot {
                outputs: vec![super::super::Output::Color],
                reply_pixels: Some(Arc::new(std::sync::OnceLock::new())),
                no_write: true,
                profile: Some(profile.clone()),
                view: Some(serde_json::from_value(json!({
                    "translation":[x,0.,4.], "rotation":[0.,0.,0.,1.]
                }))?),
                ..Default::default()
            })?;
            if i == 1 { assert_eq!(report["install_reused"], true, "{report}"); }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn frame_budget_std_path_renders_provisional_fallback_and_refines() -> Result<()> {
        crate::test_renderer()?;
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let salt = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let shader = format!(
            "// cold-provisional-path-{}-{salt}\nimport vork;\nstruct Inputs {{}};\n\
             Closure surface(ShadingContext ctx, Inputs inputs) {{\n\
                 Closure c = {{}};\n\
                 c.base_color = float3(0.05, 0.92, 0.12);\n\
                 c.emission_color = float3(0.05, 0.92, 0.12);\n\
                 c.emission_luminance = 2.5;\n\
                 return c;\n\
             }}\n",
            std::process::id(),
        );
        let document = json!({
            "version": 2,
            "render": {"resolution": [96, 64]},
            "materials": {
                "neon": {"program": {"source": shader}}
            },
            "nodes": [
                {"name": "cam", "type": "camera", "translation": [0, 0, 3.2]},
                {"name": "sun", "type": "light", "shape": "sun", "energy": 2.0, "rotation": {"euler": [-0.5, 0.3, 0.0]}},
                {"name": "ball", "type": "mesh", "geometry": {"std": "sphere", "radius": 0.9}, "materials": ["neon"]}
            ]
        });
        let path_profile = vork_scene::Profile::load("std/path")?;
        let budget = Some(crate::realtime::FrameBudget { target_ms: 33.3, min_scale: None });
        let mut worker = Worker::new();
        worker.open(Source::Document { document, base })?;

        let first_png = base.join("path_frame0.png");
        let (first_report, _) = worker.render(Shot {
            out: vec![first_png.clone().into()],
            profile: Some(path_profile.clone()),
            settings: serde_json::from_value(json!({"samples": 4, "denoise": false}))?,
            frame_budget: budget,
            ..Default::default()
        })?;
        assert!(first_png.is_file());
        let deferred = match worker.open.as_ref().and_then(|o| o.installed.as_ref()) {
            Some(Installed { kept: Kept::World(world, _), .. }) => world.deferred_variants(),
            _ => 0,
        };
        assert!(deferred >= 1, "expected provisional std/path background compile, got deferred={deferred}, report={first_report}");

        // Render the full-quality still after the provisional frame.
        let refined_png = base.join("path_refined.png");
        let (report, _) = worker.render(Shot {
            out: vec![refined_png.clone().into()],
            profile: Some(path_profile.clone()),
            settings: serde_json::from_value(json!({"samples": 4, "denoise": false}))?,
            ..Default::default()
        })?;
        assert_eq!(report["install_reused"], true);

        let reference_png = base.join("path_reference.png");
        let (ref_report, _) = worker.render(Shot {
            out: vec![reference_png.clone().into()],
            profile: Some(path_profile),
            settings: serde_json::from_value(json!({"samples": 4, "denoise": false}))?,
            ..Default::default()
        })?;
        assert!(ref_report.get("frame_budget").is_none());

        let refined_img = image::open(&refined_png)?.to_rgba8();
        let ref_img = image::open(&reference_png)?.to_rgba8();
        assert_eq!(refined_img.dimensions(), ref_img.dimensions());
        assert_eq!(refined_img, ref_img, "refined std/path picture must match unbudgeted render after shader swap");

        let center = refined_img.get_pixel(48, 32);
        assert!(center[1] > 180 && center[1] > center[0].saturating_add(30) && center[1] > center[2].saturating_add(30),
            "center pixel should show green custom shader in std/path, got {:?}", center.0);
        worker.close();
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn split_blas_parts_preserve_primitive_ids_across_index_edits() -> Result<()> {
        crate::test_renderer()?;
        let mut positions = Vec::new();
        let mut faces = Vec::new();
        for face in 0..6_u32 {
            let x = (face % 3) as f64 - 1.0;
            let y = 0.5 - (face / 3) as f64;
            positions.push([x - 0.47, y - 0.42, 0.0]);
            positions.push([x + 0.47, y - 0.42, 0.0]);
            positions.push([x, y + 0.42, 0.0]);
            faces.extend([face as f64; 3]);
        }
        let source = r#"
import vork;
struct Inputs { Attribute<float> face; Aov ordinal; Aov attribute_value; };
Closure surface(ShadingContext ctx, Inputs i) {
    return unlit(float3(read_attribute(i.face,ctx).value));
}
void aov(ShadingContext ctx, Inputs i, inout AovOutputs output) {
    write_aov(output,i.ordinal,float(ctx.primitive_id));
    write_aov(output,i.attribute_value,read_attribute(i.face,ctx).value);
}"#;
        let indices: Vec<u32> = (0..positions.len() as u32).collect();
        let mut document = json!({
            "version": 2,
            "render": {
                "resolution": [96, 96],
                "aovs": [
                    {"name": "ordinal", "type": "value"},
                    {"name": "face", "type": "value"},
                ],
            },
            "programs": {"probe": {"source": source}},
            "materials": {"first": {"program": "probe", "inputs": {
                "face": {"attribute": "face"},
                "ordinal": {"aov": "ordinal"},
                "attribute_value": {"aov": "face"},
            }}},
            "geometry": {"mesh": {"attributes": {"POSITION": "positions", "face": "faces"}, "indices": "indices"}},
            "buffers": {
                "positions": {"type": "vec3", "data": positions},
                "faces": {"type": "f32", "data": faces},
                "indices": {"type": "u32", "data": indices},
            },
            "nodes": [
                {"type": "mesh", "geometry": "mesh", "materials": ["first"]},
                {"type": "camera", "name": "camera", "translation": [0, 0, 4],
                 "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 3}}},
            ],
        });
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let path_profile = vork_scene::Profile::load("std/path")?;
        let blas_limit = std::num::NonZeroU32::new(2);
        let outputs = vec![
            crate::shot::Output::Color,
            "aov:ordinal".parse().map_err(anyhow::Error::msg)?,
            "aov:face".parse().map_err(anyhow::Error::msg)?,
        ];
        let blas_parts = |worker: &Worker| -> Vec<(u32, u32)> {
            match worker.open.as_ref().and_then(|open| open.installed.as_ref()) {
                Some(Installed { kept: Kept::World(world, _), .. }) => {
                    world.draws.iter().map(|draw| (draw.primitive_start, draw.count / 3)).collect()
                }
                _ => Vec::new(),
            }
        };
        let capture = |worker: &mut Worker, doc: &serde_json::Value, label: &str| -> Result<Vec<(f32, f32)>> {
            worker.open(Source::Document { document: doc.clone(), base })?;
            let pattern = base.join(format!("{label}-%06d.exr"));
            worker.render(Shot {
                out: vec![pattern.into()],
                outputs: outputs.clone(),
                profile: Some(path_profile.clone()),
                at: Some("0".parse()?),
                settings: serde_json::from_value(json!({"samples": 1, "denoise": false}))?,
                exr_codec: crate::ExrCodec::None,
                test_blas_triangle_limit: blas_limit,
                ..Default::default()
            })?;
            let path = base.join(format!("{label}-000000.exr"));
            let image = {
                use exr::prelude::*;
                read()
                    .no_deep_data()
                    .largest_resolution_level()
                    .all_channels()
                    .all_layers()
                    .all_attributes()
                    .from_file(&path)?
            };
            let layer = &image.layer_data[0];
            assert_eq!((layer.size.width(), layer.size.height()), (96, 96));
            let channel = |name: &str| -> Vec<f32> {
                layer.channel_data.list.iter()
                    .find(|c| c.name == exr::prelude::Text::from(name))
                    .unwrap_or_else(|| panic!("missing EXR channel {name}"))
                    .sample_data
                    .values_as_f32()
                    .collect()
            };
            let ordinal = channel("ordinal.X");
            let face = channel("face.X");
            let mut samples = Vec::with_capacity(6);
            for y in [32_usize, 64] {
                for x in [16_usize, 48, 80] {
                    samples.push((ordinal[y * 96 + x], face[y * 96 + x]));
                }
            }
            Ok(samples)
        };
        let check_samples = |actual: &[(f32, f32)], expected: &[(f32, f32)]| {
            assert_eq!(actual.len(), expected.len(), "actual={actual:?} expected={expected:?}");
            for (&(ord_a, face_a), &(ord_e, face_e)) in actual.iter().zip(expected) {
                assert_eq!(ord_a, ord_e, "actual={actual:?} expected={expected:?}");
                assert!((face_a - face_e).abs() < 1e-4, "actual={actual:?} expected={expected:?}");
            }
        };

        let expected_parts = vec![(0, 2), (2, 2), (4, 2)];
        let mut expected: Vec<(f32, f32)> = (0..6).map(|i| (i as f32, i as f32)).collect();

        let mut worker = Worker::new();
        let initial = capture(&mut worker, &document, "initial")?;
        assert_eq!(worker.installs(), 1);
        assert_eq!(blas_parts(&worker), expected_parts);
        check_samples(&initial, &expected);

        // Exchange the first and last face in the authored index stream.
        {
            let data = document["buffers"]["indices"]["data"].as_array_mut().unwrap();
            let last = data.len() - 3;
            for offset in 0..3 {
                data.swap(offset, last + offset);
            }
        }
        let edited = capture(&mut worker, &document, "edited")?;
        assert_eq!(worker.installs(), 2);
        assert_eq!(blas_parts(&worker), expected_parts);
        worker.close();

        let mut fresh_worker = Worker::new();
        let fresh = capture(&mut fresh_worker, &document, "fresh")?;
        assert_eq!(fresh_worker.installs(), 1);
        assert_eq!(blas_parts(&fresh_worker), expected_parts);
        fresh_worker.close();

        expected[0] = (5.0, 0.0);
        expected[5] = (0.0, 5.0);
        check_samples(&edited, &expected);
        check_samples(&fresh, &expected);
        Ok(())
    }
}
