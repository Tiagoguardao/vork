//! Visible losses are render results, not debug logging. A shot owns its collector;
//! installation workers explicitly inherit it, so concurrent shots stay isolated.
use std::io::Write as _;
use std::{cell::RefCell, collections::HashSet, hash::{Hash, Hasher}, path::{Path, PathBuf}, sync::{Arc, Mutex, Weak, atomic::{AtomicU64, Ordering}}};
use serde::Serialize;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct RenderWarning {
    pub code: &'static str,
    /// Authored object, program, binding or value; runtime losses name the output frame and counters.
    pub requested: serde_json::Value,
    /// Omitted/substituted behaviour.
    pub dropped: String,
}

/// Warnings delivered while processing one session request, in emission order.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct SessionWarning {
    pub code: &'static str,
    pub message: String,
    pub subject: serde_json::Value,
}

pub fn session_warnings<T>(request: impl FnOnce() -> T) -> (T, Vec<SessionWarning>) {
    let collector = Collector::for_receipt();
    let _scope = collector.enter();
    let result = request();
    let notices = collector.recorded.notices.lock().unwrap();
    let mut seen = HashSet::new();
    let mut warnings = Vec::new();
    for notice in &notices.ordered {
        let mut append = |warning: SessionWarning| {
            if seen.insert(warning.clone()) { warnings.push(warning); }
        };
        if let Notice::Diagnostic(message) = notice {
            append(message.clone());
        }
        for warning in notice.warnings() {
            append(SessionWarning { code: warning.code, message: warning.dropped.clone(), subject: warning.requested.clone() });
        }
    }
    (result, warnings)
}

/// Capture the render warnings belonging to one developer-worker request.
#[cfg(feature = "test-support")]
pub fn capture_render_warnings<T>(render: impl FnOnce() -> T) -> (T, Vec<RenderWarning>) {
    let collector = Collector::default();
    let _scope = collector.enter();
    (render(), collector.snapshot())
}
#[derive(Clone, Debug, PartialEq)]
enum Notice {
    Warning(Arc<RenderWarning>),
    FirstWarning(Arc<RenderWarning>),
    WarningOnce(Arc<RenderWarning>),
    Diagnostic(SessionWarning),
    Refreshable(WarningSource, Vec<Arc<RenderWarning>>),
}

/// A producer whose payload can be recomputed when a kept world changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WarningSource {
    LightVisibility,
    SealedLights,
    EmissiveBounce,
    OpenPbr(String),
}

impl Notice {
    fn warnings(&self) -> &[Arc<RenderWarning>] {
        match self {
            Self::Warning(warning) | Self::FirstWarning(warning) | Self::WarningOnce(warning) => std::slice::from_ref(warning),
            Self::Diagnostic(_) => &[],
            Self::Refreshable(_, warnings) => warnings,
        }
    }
}

/// Ordered notices from one piece of work, kept with the value it produced.
#[derive(Clone, Default)]
pub(crate) struct Notices(Vec<Notice>);

#[derive(Clone, Debug, Serialize)]
pub(crate) struct SimulationGrowth {
    count: String,
    tick: u32,
    required: u32,
    previous: u32,
    capacity: u32,
}

impl std::fmt::Display for SimulationGrowth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f, "{} grew from {} to {} rows ({} required at tick {})",
            self.count, self.previous, self.capacity, self.required, self.tick,
        )
    }
}

#[derive(Default)]
struct Recorded {
    notices: Mutex<RecordedNotices>,
    emissions: AtomicU64,
    simulation_growth: Mutex<Option<SimulationGrowth>>,
}

/// Index only retained warnings. Refreshable producers keep their ordered
/// positions and may carry warnings already present in these sets.
#[derive(Default)]
struct RecordedNotices {
    ordered: Vec<Notice>,
    full: HashSet<Arc<RenderWarning>>,
    requests: HashSet<WarningRequest>,
    codes: HashSet<&'static str>,
}

#[derive(Eq)]
struct WarningRequest(Arc<RenderWarning>);

impl PartialEq for WarningRequest {
    fn eq(&self, other: &Self) -> bool {
        self.0.code == other.0.code && self.0.requested == other.0.requested
    }
}

impl Hash for WarningRequest {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.code.hash(state);
        self.0.requested.hash(state);
    }
}

#[derive(Clone, Default)]
pub(crate) struct Collector {
    recorded: Arc<Recorded>,
    quiet: bool,
    defer_receipt_lines: bool,
    parent: Option<Arc<Collector>>,
    sources: Option<crate::asset_revision::SourceFiles>,
}

thread_local! { static CURRENT: RefCell<Option<Collector>> = const { RefCell::new(None) }; }
pub(crate) struct Guard(Option<Collector>);
impl Drop for Guard {
    fn drop(&mut self) { CURRENT.with(|c| *c.borrow_mut() = self.0.take()); }
}
impl Collector {
    /// CPU read-back and candidate checks collect notices without printing them.
    pub(crate) fn quiet() -> Self { Self { quiet: true, ..Default::default() } }
    /// The caller presents receipt-line warnings from the returned report.
    pub(crate) fn for_receipt() -> Self { Self { defer_receipt_lines: true, parent: Self::current().map(Arc::new), ..Default::default() } }
    pub(crate) fn with_sources(&self, sources: &crate::asset_revision::SourceFiles) -> Self {
        Self { sources: Some(sources.clone()), ..self.clone() }
    }
    pub(crate) fn enter(&self) -> Guard {
        Guard(CURRENT.with(|c| c.replace(Some(self.clone()))))
    }
    pub(crate) fn current() -> Option<Self> { CURRENT.with(|c| c.borrow().clone()) }
    pub(crate) fn snapshot(&self) -> Vec<RenderWarning> {
        let recorded = self.recorded.notices.lock().unwrap();
        let mut seen = HashSet::new();
        recorded.ordered.iter().flat_map(Notice::warnings)
            .map(Arc::as_ref)
            .filter(|&warning| seen.insert(warning))
            .cloned()
            .collect()
    }

    pub(crate) fn record_simulation_growth(
        &self, count: &str, tick: u32, required: u32, previous: u32, capacity: u32,
    ) {
        if let Some(parent) = &self.parent {
            parent.record_simulation_growth(count, tick, required, previous, capacity);
        }
        let mut largest = self.recorded.simulation_growth.lock().unwrap();
        if largest.as_ref().is_none_or(|entry| capacity - previous > entry.capacity - entry.previous) {
            *largest = Some(SimulationGrowth { count: count.into(), tick, required, previous, capacity });
        }
    }

    pub(crate) fn simulation_growth(&self) -> Option<SimulationGrowth> {
        self.recorded.simulation_growth.lock().unwrap().clone()
    }

    fn record(&self, notice: Notice) {
        if matches!(notice, Notice::Diagnostic(_)) || !notice.warnings().is_empty() {
            self.recorded.emissions.fetch_add(1, Ordering::Relaxed);
        }
        // Keep duplicate emissions flowing to the request for warning tracking.
        // Structured warnings are reported once, at their first occurrence.
        let mut notices = self.recorded.notices.lock().unwrap();
        let duplicate = match &notice {
            Notice::WarningOnce(warning) if notices.codes.contains(warning.code) => return,
            Notice::Warning(warning) => notices.full.contains(warning),
            Notice::FirstWarning(warning) => notices.requests.contains(&WarningRequest(warning.clone())),
            _ => false,
        };
        if let Some(parent) = &self.parent {
            parent.record(notice.clone());
        }
        if duplicate {
            return;
        }

        let print = self.parent.is_none() && !self.quiet;
        if print && let Notice::Diagnostic(message) = &notice {
            let _ = writeln!(std::io::stderr(), "{}", message.message);
        }
        for warning in notice.warnings() {
            let first_full = notices.full.insert(warning.clone());
            if first_full {
                let first_code = notices.codes.insert(warning.code);
                notices.requests.insert(WarningRequest(warning.clone()));
                let repeat_frame = !first_code && warning_frame(&warning.requested).is_some();
                if print && !repeat_frame && !(self.defer_receipt_lines && warning_receipt_line(warning.code)) {
                    print_warning(warning);
                }
            }
        }
        // Retain producer positions even when they currently emit nothing.
        notices.ordered.push(notice);
    }
}

impl Notices {
    /// Observe exactly the producer being memoized. Also deliver its notices to
    /// the enclosing request, including those emitted before a refusal.
    pub(crate) fn capture<T>(work: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<(T, Self)> {
        let parent = Collector::current();
        let collector = Collector {
            sources: parent.as_ref().and_then(|collector| collector.sources.clone()),
            parent: parent.map(Arc::new),
            ..Default::default()
        };
        let (result, notices) = Self::record_with(collector, work);
        result.map(|value| (value, notices))
    }

    /// A parallel producer hands notices back with its result. The caller
    /// replays them in input order when it joins the work.
    pub(crate) fn defer<T>(work: impl FnOnce() -> T) -> (T, Self) {
        let collector = Collector {
            quiet: true,
            sources: Collector::current().and_then(|collector| collector.sources),
            ..Default::default()
        };
        Self::record_with(collector, work)
    }

    fn record_with<T>(collector: Collector, work: impl FnOnce() -> T) -> (T, Self) {
        let _scope = collector.enter();
        let value = work();
        let notices = std::mem::take(&mut *collector.recorded.notices.lock().unwrap());
        (value, Self(notices.ordered))
    }

    pub(crate) fn replay(&self) {
        for notice in &self.0 { emit(notice.clone()); }
    }

    pub(crate) fn replace_warnings(&mut self, source: &WarningSource, warnings: impl FnOnce() -> Vec<RenderWarning>) {
        let mut matches = self.0.iter_mut().filter_map(|notice| match notice {
            Notice::Refreshable(key, current) if key == source => Some(current),
            _ => None,
        }).peekable();
        if matches.peek().is_some() {
            let warnings: Vec<_> = warnings().into_iter().map(Arc::new).collect();
            for current in matches { current.clone_from(&warnings); }
        }
    }

    pub(crate) fn rebind_warnings(&mut self, previous: &WarningSource, replacement: WarningSource,
        warnings: impl FnOnce() -> Vec<RenderWarning>) {
        for notice in &mut self.0 {
            if let Notice::Refreshable(key, _) = notice && key == previous {
                *key = replacement.clone();
            }
        }
        self.replace_warnings(&replacement, warnings);
    }

    pub(crate) fn contains_code(&self, code: &str) -> bool {
        self.0.iter().flat_map(Notice::warnings).any(|warning| warning.code == code)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.iter().all(|notice| !matches!(notice, Notice::Diagnostic(_)) && notice.warnings().is_empty())
    }
}

/// Detect a notice from a cached frame evaluation, even if the request has
/// already reported the same warning. The token does not retain the request.
pub(crate) struct Checkpoint(Weak<Recorded>, u64);

impl Checkpoint {
    pub(crate) fn current() -> Option<Self> {
        let collector = Collector::current()?;
        Some(Self(Arc::downgrade(&collector.recorded), collector.recorded.emissions.load(Ordering::Relaxed)))
    }

    pub(crate) fn emitted(&self) -> bool {
        self.0.upgrade().is_some_and(|recorded| recorded.emissions.load(Ordering::Relaxed) != self.1)
    }

    pub(crate) fn same_request(&self, other: &Self) -> bool { self.0.ptr_eq(&other.0) }
}

/// Keep a private asset snapshot's filename out of authored diagnostics.
pub(crate) fn source_name(path: &Path) -> PathBuf {
    CURRENT.with(|current| {
        current.borrow().as_ref().and_then(|collector| collector.sources.as_ref())
            .map_or_else(|| path.to_owned(), |sources| sources.authored_name(path))
    })
}

/// Plain diagnostics go to stderr verbatim and retain their position among
/// other notices. They are not structured render warnings.
pub(crate) fn diagnostic(message: &str) {
    scoped_diagnostic("diagnostic", serde_json::Value::Null, message.to_owned());
}

pub(crate) fn scoped_diagnostic(code: &'static str, subject: serde_json::Value, message: String) {
    emit(Notice::Diagnostic(SessionWarning { code, message, subject }));
}

pub(crate) fn dropped(code: &'static str, requested: serde_json::Value, dropped: String) {
    emit(Notice::Warning(Arc::new(RenderWarning { code, requested, dropped })));
}
pub(crate) fn dropped_once(code: &'static str, requested: serde_json::Value, dropped: String) {
    emit(Notice::WarningOnce(Arc::new(RenderWarning { code, requested, dropped })));
}
pub(crate) fn approximated(code: &'static str, requested: serde_json::Value, approximation: String) {
    dropped(code, requested, approximation);
}

/// Keep the first observation of a warning identity, including its sample time.
pub(crate) fn first_approximation(code: &'static str, requested: serde_json::Value, dropped: String) {
    emit(Notice::FirstWarning(Arc::new(RenderWarning { code, requested, dropped })));
}

pub(crate) fn refreshable(source: WarningSource, warnings: Vec<RenderWarning>) {
    emit(Notice::Refreshable(source, warnings.into_iter().map(Arc::new).collect()));
}

fn emit(notice: Notice) {
    if let Some(collector) = Collector::current() { collector.record(notice); }
    else {
        match &notice {
            Notice::Diagnostic(message) => { let _ = writeln!(std::io::stderr(), "{}", message.message); },
            _ => notice.warnings().iter().for_each(|warning| print_warning(warning)),
        }
    }
}

enum Presentation {
    ReceiptLine,
    DetailAndSummary,
    LineAndSummary,
    LineOnly,
}

fn presentation(code: &str) -> Presentation {
    if vork_scene::v2::SimReceipt::is_line_only_code(code) {
        return Presentation::LineOnly;
    }
    match code {
        "photon_caustics_unavailable" => Presentation::ReceiptLine,
        "nonfinite_samples"
        | "authored_normal_nonfinite"
        | "camera_inside_mesh"
        | "light_encloses_scene"
        | "light_sealed_in_mesh"
        | "raster_emissive_bounces"
        | "raster_light_through_shade"
        // Remove when caustics go default-on. Known limits:
        // - A 3D sequence may miss a receiver first seen after its initial camera pose.
        // - Off-screen placements can exhaust the enclosure budget before a visible receiver.
        // - Very closely spaced parallel panes can be classified as coplanar.
        | "object_sealed_in_glass"
        | "near_black_frame"
        | "font_collection_face_unavailable"
        | "rig_weight_in_gated_layer"
        | "motion_blur_unavailable"
        | "motion_blur_copies"
        | "previs_motion_blur"
        | "clay_custom_materials"
        | "unverified_glass_cavity"
        | "ambiguous_solid_transmission"
        | "inverted_solid_transmission"
        | "open_solid_transmission"
        | "output_leftovers" => Presentation::LineOnly,
        "budget_camera_rays"
        | "raster_approximation"
        | "openpbr_approximation"
        | "medium_majorant_loose"
        | "medium_tracking_work"
        | "incomplete_picture_coverage"
        | "sparse_volume_binding" => Presentation::LineAndSummary,
        _ => Presentation::DetailAndSummary,
    }
}

pub fn warning_in_summary(code: &str) -> bool {
    !matches!(presentation(code), Presentation::LineOnly | Presentation::ReceiptLine)
}

pub fn warning_receipt_line(code: &str) -> bool {
    matches!(presentation(code), Presentation::ReceiptLine)
}

fn warning_frame(requested: &serde_json::Value) -> Option<u64> {
    requested.get("frame").and_then(serde_json::Value::as_u64)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum FrameSubject {
    Node(String),
    UnresolvedObjectRow(u64),
    None,
}

impl FrameSubject {
    fn from_requested(requested: &serde_json::Value) -> Self {
        if let Some(node) = requested.get("node").and_then(serde_json::Value::as_str) {
            Self::Node(node.to_owned())
        } else if requested.get("node").is_some_and(serde_json::Value::is_null)
            && let Some(row) = requested.get("object_row").and_then(serde_json::Value::as_u64)
        {
            Self::UnresolvedObjectRow(row)
        } else {
            Self::None
        }
    }

    fn describe(&self) -> Option<String> {
        match self {
            Self::Node(name) => Some(format!("node {name:?}")),
            Self::UnresolvedObjectRow(row) => Some(format!("unresolved object row {row}")),
            Self::None => None,
        }
    }
}

fn format_frame_ranges(frames: &std::collections::BTreeSet<u64>) -> String {
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for &frame in frames {
        match ranges.last_mut() {
            Some((_, end)) if frame == *end + 1 => *end = frame,
            _ => ranges.push((frame, frame)),
        }
    }
    let format_range = |(start, end): (u64, u64)| {
        if start == end { start.to_string() } else { format!("{start}-{end}") }
    };
    const MAX_RANGES: usize = 6;
    if ranges.len() <= MAX_RANGES {
        ranges.into_iter().map(format_range).collect::<Vec<_>>().join(", ")
    } else {
        let mut parts: Vec<String> = ranges[..4].iter().copied().map(format_range).collect();
        parts.push("...".into());
        parts.push(format_range(*ranges.last().unwrap()));
        parts.join(", ")
    }
}

fn format_frame_span(frames: &std::collections::BTreeSet<u64>) -> String {
    if frames.len() == 1 {
        format!("frame {}", frames.iter().next().unwrap())
    } else {
        format!("{} frames: {}", frames.len(), format_frame_ranges(frames))
    }
}

/// Format the deduplicated CLI warning summary line from structured report warnings.
pub fn warning_summary_line(warnings: &[serde_json::Value]) -> Option<String> {
    let mut order: Vec<&str> = Vec::new();
    let mut by_code: std::collections::HashMap<&str, Vec<&serde_json::Value>> = std::collections::HashMap::new();
    for warning in warnings {
        let Some(code) = warning.get("code").and_then(serde_json::Value::as_str) else { continue };
        if !warning_in_summary(code) { continue; }
        let entries = by_code.entry(code).or_insert_with(|| {
            order.push(code);
            Vec::new()
        });
        entries.push(warning);
    }
    if order.is_empty() {
        return None;
    }
    let items: Vec<String> = order.into_iter().map(|code| {
        let entries = &by_code[code];
        let mut subject_order: Vec<FrameSubject> = Vec::new();
        let mut subject_frames: std::collections::HashMap<FrameSubject, std::collections::BTreeSet<u64>> = std::collections::HashMap::new();
        let mut all_frames = std::collections::BTreeSet::new();
        let mut unframed = 0usize;
        for entry in entries {
            let requested = entry.get("requested").unwrap_or(&serde_json::Value::Null);
            if let Some(frame) = warning_frame(requested) {
                all_frames.insert(frame);
                let subject = FrameSubject::from_requested(requested);
                subject_frames.entry(subject.clone()).or_insert_with(|| {
                    subject_order.push(subject);
                    std::collections::BTreeSet::new()
                }).insert(frame);
            } else {
                unframed += 1;
            }
        }
        if all_frames.is_empty() {
            return if entries.len() == 1 {
                code.to_owned()
            } else {
                format!("{code} ({} occurrences)", entries.len())
            };
        }
        let mut detail = if subject_order.len() <= 3 {
            subject_order.iter().map(|subject| {
                let span = format_frame_span(&subject_frames[subject]);
                match subject.describe() {
                    Some(desc) => format!("{span} at {desc}"),
                    None => span,
                }
            }).collect::<Vec<_>>().join("; ")
        } else {
            let span = format_frame_span(&all_frames);
            let described: Vec<String> = subject_order.iter().filter_map(FrameSubject::describe).collect();
            if described.is_empty() {
                span
            } else {
                let shown = described.len().min(3);
                let listed = described[..shown].join(", ");
                let extra = described.len() - shown;
                if extra > 0 {
                    format!("{span} at {listed} and {extra} more")
                } else {
                    format!("{span} at {listed}")
                }
            }
        };
        if unframed > 0 {
            detail.push_str(&format!("; {unframed} non-frame"));
        }
        format!("{code} ({detail})")
    }).collect();
    Some(format!(
        "WARNING: {} RENDER WARNING(S): {}. Review the detailed warnings above and in render metadata before accepting this render.",
        items.len(),
        items.join(", "),
    ))
}

fn print_warning(warning: &RenderWarning) {
    if !matches!(presentation(warning.code), Presentation::DetailAndSummary) {
        let _ = writeln!(std::io::stderr(), "WARNING: {}", warning.dropped);
    } else {
        // No ANSI or TTY detection: the same conspicuous record survives logs.
        let _ = writeln!(std::io::stderr(), "\nWARNING: REQUESTED EFFECT DROPPED [{}]\n  requested: {}\n  dropped: {}\n",
            warning.code, warning.requested, warning.dropped
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn session_collects_diagnostics_and_render_losses_once_in_order() {
        let (_, warnings) = session_warnings(|| {
            let shot = Collector::for_receipt();
            let _scope = shot.enter();
            scoped_diagnostic("test_detail", serde_json::json!("lens"), "first".into());
            for _ in 0..2 { dropped("test_loss", serde_json::json!("fog"), "second".into()); }
        });
        assert_eq!(warnings.iter().map(|w| (w.code, w.message.as_str(), w.subject.as_str())).collect::<Vec<_>>(),
            [("test_detail", "first", Some("lens")), ("test_loss", "second", Some("fog"))]);
        assert!(session_warnings(|| ()).1.is_empty());
    }

    #[test]
    fn direct_collector_prints_photon_unavailable_once() -> anyhow::Result<()> {
        const CHILD: &str = "VORK_TEST_PHOTON_WARNING_CHILD";
        const MESSAGE: &str = "Photon caustics are unavailable in this test.";
        if let Ok(mode) = std::env::var(CHILD) {
            let collector = if mode == "receipt" { Collector::for_receipt() } else { Collector::default() };
            let _scope = collector.enter();
            for _ in 0..2 {
                dropped_once("photon_caustics_unavailable", serde_json::Value::Null, MESSAGE.into());
            }
            assert_eq!(collector.snapshot().len(), 1);
        } else {
            for (mode, count) in [("direct", 1), ("receipt", 0)] {
                let output = std::process::Command::new(std::env::current_exe()?)
                    .args(["--exact", "warnings::tests::direct_collector_prints_photon_unavailable_once", "--nocapture"])
                    .env(CHILD, mode).output()?;
                assert!(output.status.success(), "{output:?}");
                let stderr = String::from_utf8(output.stderr)?;
                assert_eq!(stderr.matches(&format!("WARNING: {MESSAGE}")).count(), count, "{mode}: {stderr}");
            }
        }
        Ok(())
    }

    #[test]
    fn warning_indexes_preserve_identity_order_and_refresh_replay() {
        let requested = serde_json::json!({"node": "first"});
        let refresh_warning = RenderWarning {
            code: "refresh", requested: requested.clone(), dropped: "old detail".into(),
        };
        let ((), mut notices) = Notices::defer(|| {
            dropped("ordinary", requested.clone(), "ordinary".into());
            first_approximation("ordinary", requested.clone(), "same request".into());
            dropped("ordinary", requested.clone(), "different detail".into());
            dropped("ordinary", requested.clone(), "ordinary".into());
            refreshable(WarningSource::SealedLights, vec![refresh_warning.clone(); 2]);
            dropped_once("refresh", serde_json::Value::Null, "same code".into());
            first_approximation("refresh", requested.clone(), "same refresh request".into());
            first_approximation("refresh", serde_json::json!({"node": "second"}), "different request".into());
        });
        assert_eq!(notices.0.len(), 4);
        notices.replace_warnings(&WarningSource::SealedLights, || {
            vec![RenderWarning { dropped: "new detail".into(), ..refresh_warning }; 2]
        });
        let collector = Collector::quiet();
        let _scope = collector.enter();
        notices.replay();
        notices.replay();
        let warnings = collector.snapshot();
        assert_eq!(warnings.iter().map(|warning| warning.dropped.as_str()).collect::<Vec<_>>(),
            ["ordinary", "different detail", "new detail", "different request"]);
    }

    #[test]
    fn simulation_growth_keeps_largest_increase_out_of_warnings() {
        let collector = Collector::quiet();
        let _scope = collector.enter();
        let checkpoint = Checkpoint::current().unwrap();
        assert!(collector.simulation_growth().is_none());
        collector.record_simulation_growth("pairs", 1, 230, 1, 230);
        collector.record_simulation_growth("pairs", 2, 234, 230, 460);
        collector.record_simulation_growth("clip", 3, 260, 256, 260);
        let receipt = serde_json::to_value(collector.simulation_growth().unwrap()).unwrap();
        assert_eq!(receipt, serde_json::json!({
            "count":"pairs","tick":2,"required":234,"previous":230,"capacity":460
        }));
        assert!(collector.snapshot().is_empty());
        assert!(!checkpoint.emitted());
        assert!(Collector::quiet().simulation_growth().is_none());
    }

    #[test]
    fn provisional_environment_selection_does_not_decide_admission() {
        let scene = vork_scene::v2::Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera"},{"type":"light","shape":"environment"},{"type":"light","shape":"environment"},{"type":"light","shape":"environment"}]}"#).unwrap();
        let collector = Collector::default();
        let _scope = collector.enter();
        let settings = crate::environment_node::Settings::from_scene(&scene).unwrap();
        assert_eq!(settings.source, Some(1));
        let warnings = collector.snapshot();
        assert!(warnings.is_empty());
    }

    #[test]
    fn capture_replays_order_and_detects_duplicate_frame_emissions() -> anyhow::Result<()> {
        let warn = |code| dropped(code, serde_json::Value::Null, code.into());
        let first = Collector::quiet();
        let _request = first.enter();
        warn("admission");
        let ((), installed) = Notices::capture(|| {
            warn("admission");
            let worker = Collector::current().unwrap();
            std::thread::spawn(move || {
                let _scope = worker.enter();
                dropped("install", serde_json::Value::Null, "install".into());
            }).join().unwrap();
            diagnostic("compiler");
            Ok(())
        })?;
        let frame = Checkpoint::current().unwrap();
        warn("install");
        assert!(frame.emitted());
        warn("frame");

        let second = Collector::quiet();
        let _request = second.enter();
        assert!(!frame.same_request(&Checkpoint::current().unwrap()));
        warn("admission");
        installed.replay();
        assert_eq!(second.recorded.notices.lock().unwrap().ordered, &first.recorded.notices.lock().unwrap().ordered[..3]);
        warn("frame");
        assert_eq!(first.snapshot(), second.snapshot());
        Ok(())
    }

    #[test]
    fn collectors_isolate_shots_and_inherit_workers_without_duplicate_records() {
        let first = Collector::default();
        let _scope = first.enter();
        dropped("test", serde_json::json!({"node":"a","stage":"lit"}), "lit stage; retaining surface".into());
        let worker = Collector::current().unwrap();
        std::thread::spawn(move || {
            let _scope = worker.enter();
            dropped("test", serde_json::json!({"node":"a","stage":"lit"}), "lit stage; retaining surface".into());
        }).join().unwrap();
        let second = Collector::default();
        { let _scope = second.enter(); dropped("other", serde_json::json!({"node":"b"}), "displacement".into()); }
        assert_eq!(first.snapshot().len(), 1);
        assert_eq!(second.snapshot().len(), 1);
        assert_eq!(first.snapshot()[0].requested["stage"], "lit");
        assert_eq!(serde_json::to_value(first.snapshot()).unwrap()[0]["code"], "test");
    }

    #[test]
    fn per_frame_warnings_print_once_to_stderr_while_retaining_all_frame_records() -> anyhow::Result<()> {
        const CHILD: &str = "VORK_TEST_FRAME_WARNING_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let collector = Collector::default();
            let _scope = collector.enter();
            for frame in 0..10u32 {
                dropped(
                    "transparent_crossing_limit",
                    serde_json::json!({"node": "wine_liquid", "frame": frame}),
                    format!("warning: frame {frame}"),
                );
            }
            // Non-frame warnings with the same code still print each distinct subject.
            dropped("missing_image", serde_json::json!({"file": "a.png"}), "missing a".into());
            dropped("missing_image", serde_json::json!({"file": "b.png"}), "missing b".into());
            assert_eq!(collector.snapshot().len(), 12);
        } else {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "warnings::tests::per_frame_warnings_print_once_to_stderr_while_retaining_all_frame_records", "--nocapture"])
                .env(CHILD, "1").output()?;
            assert!(output.status.success(), "{output:?}");
            let stderr = String::from_utf8(output.stderr)?;
            assert_eq!(stderr.matches("REQUESTED EFFECT DROPPED [transparent_crossing_limit]").count(), 1, "{stderr}");
            assert_eq!(stderr.matches("REQUESTED EFFECT DROPPED [missing_image]").count(), 2, "{stderr}");
        }
        Ok(())
    }

    #[test]
    fn summary_line_deduplicates_per_frame_codes_and_preserves_ranges_and_nodes() {
        use serde_json::json;
        assert!(warning_summary_line(&[]).is_none());
        assert!(warning_summary_line(&[
            json!({"code": "near_black_frame", "requested": {"frame": 0}}),
            json!({"code": "photon_caustics_unavailable", "requested": null}),
        ]).is_none());

        let wine: Vec<_> = (0..108u64).map(|frame| {
            json!({"code": "transparent_crossing_limit", "requested": {"node": "wine_liquid", "frame": frame}})
        }).collect();
        assert_eq!(
            warning_summary_line(&wine).as_deref(),
            Some("WARNING: 1 RENDER WARNING(S): transparent_crossing_limit (108 frames: 0-107 at node \"wine_liquid\"). Review the detailed warnings above and in render metadata before accepting this render.")
        );

        let mixed = vec![
            json!({"code": "openpbr_approximation", "requested": {"material": "paint"}}),
            json!({"code": "transparent_crossing_limit", "requested": {"node": "wine_liquid", "frame": 0}}),
            json!({"code": "transparent_crossing_limit", "requested": {"node": "wine_liquid", "frame": 1}}),
            json!({"code": "transparent_crossing_limit", "requested": {"node": "wine_liquid", "frame": 2}}),
            json!({"code": "transparent_crossing_limit", "requested": {"node": "wine_bottle", "frame": 5}}),
            json!({"code": "transparent_crossing_limit", "requested": {"node": "wine_liquid", "frame": 8}}),
            json!({"code": "transparent_crossing_limit", "requested": {"node": null, "frame": 9, "object_row": 80}}),
            json!({"code": "cryptomatte_rank_truncation", "requested": {"frame": 0, "levels": 6}}),
            json!({"code": "cryptomatte_rank_truncation", "requested": {"frame": 1, "levels": 6}}),
            json!({"code": "missing_image", "requested": {"file": "a.png"}}),
            json!({"code": "missing_image", "requested": {"file": "b.png"}}),
        ];
        assert_eq!(
            warning_summary_line(&mixed).as_deref(),
            Some("WARNING: 4 RENDER WARNING(S): openpbr_approximation, transparent_crossing_limit (4 frames: 0-2, 8 at node \"wine_liquid\"; frame 5 at node \"wine_bottle\"; frame 9 at unresolved object row 80), cryptomatte_rank_truncation (2 frames: 0-1), missing_image (2 occurrences). Review the detailed warnings above and in render metadata before accepting this render.")
        );

        let many_shards: Vec<_> = (0..45u64).map(|frame| {
            json!({"code": "transparent_crossing_limit", "requested": {"node": format!("shard_{}", frame % 10), "frame": frame}})
        }).collect();
        assert_eq!(
            warning_summary_line(&many_shards).as_deref(),
            Some("WARNING: 1 RENDER WARNING(S): transparent_crossing_limit (45 frames: 0-44 at node \"shard_0\", node \"shard_1\", node \"shard_2\" and 7 more). Review the detailed warnings above and in render metadata before accepting this render.")
        );

        let sparse: Vec<_> = (0..10u64).map(|i| {
            json!({"code": "cryptomatte_rank_truncation", "requested": {"frame": i * 2}})
        }).collect();
        assert_eq!(
            warning_summary_line(&sparse).as_deref(),
            Some("WARNING: 1 RENDER WARNING(S): cryptomatte_rank_truncation (10 frames: 0, 2, 4, 6, ..., 18). Review the detailed warnings above and in render metadata before accepting this render.")
        );
    }
}
