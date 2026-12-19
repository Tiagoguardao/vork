//! effects/mask.rs — group/container clip masks.
//!
//! Coverage resolution: a mask's coverage texture is rendered at the frame's
//! canvas→pixel scale,
//! quantised up to a power of two so zooming re-renders a mask only when it
//! crosses a power of two and panning never does, and capped by the device's
//! texture limit. Native coverage cores read feather halos. The coverage draw is 4× MSAA
//! resolved into the r8 texture, so a mask's edge is anti-aliased at output
//! resolution (it used to be a dpr-1 single-sample staircase, magnified — the
//! old web-golden quirk Q-20, dropped).
//!
//! Pinned quirks:
//! - Q-21: image-alpha clipping only for fillable mask shapes with
//!   `fillPriority: 'pattern'` + `fillPatternRepeat: 'no-repeat'`, no
//!   corner-pin perspective; containers/tiling/loading/failed → geometry.
//! - Masked content is ALWAYS transparent-phase.
//! - The effective page clip additionally intersects ancestor RECTANGLE
//!   group-mask AABBs and container AABBs (coarse hint; exact clipping is
//!   the R8 sample). An empty intersection leaves the plain page clip in
//!   place (`effective_page_clip` returns `None` → no override).
//!
//! Image sources decode `data:` URIs inline and delegate external/preloaded
//! bindings to `moda-assets`; missing images fall back to geometry coverage.

use std::io::Write as _;
use std::collections::HashMap;

use anyhow::{anyhow, Context, Result};
use moda_scene::types::RawNode;
use moda_scene::{transform, Scene};

use crate::paint::stroke_stencil::{StrokeStencil, append_reversed_triangles};
use crate::seams::{MaskDraw, MaskImage, MaskPaint, MaskPlan, MaskRef, MaskText, MaskType};

/// GPU texture views for rendered masks and registered captures.
pub type SurfaceViews = std::collections::HashMap<String, wgpu::TextureView>;
use crate::shape_to_path;
use crate::tess::{self, moda_engine_path_types as pt};

// ---------------------------------------------------------------------------
// Plan side (GPU-free)
// ---------------------------------------------------------------------------

/// The page index keeps the structural reads of isolated cameras alongside its
/// other selection predicates. Several masks on a page share this inventory.
#[derive(Default, Debug, Clone)]
pub(crate) struct MaskPageScope {
    membership: Option<std::sync::Arc<MaskMembership>>,
}

#[derive(Debug, Default)]
struct MaskMembership {
    owners: HashMap<String, Vec<String>>,
    // Rows whose visibility or composition can select a different raster mode
    // for a sibling (backdrop MSAA and analytic shape pipelines).
    raster: HashMap<String, RasterInput>,
    ambiguous: std::collections::HashSet<String>,
    document_context: u64,
    wrap_free: bool,
}

impl MaskMembership {
    fn of(scene: &Scene) -> Self {
        let mut membership = Self::default();
        scene.visit_effective_nodes(|id, node| {
            if let Some(source) = moda_scene::display_list::clip_mask_source_of(scene, id) {
                membership.owners.entry(source).or_default().push(id.to_owned());
            }
            if let Some(input) = RasterInput::of(scene, node) {
                membership.raster.insert(id.to_owned(), input);
            }
        });
        membership.wrap_free = scene.text_flow().wrap_ids.is_empty();
        for owners in membership.owners.values_mut() { owners.sort_unstable(); }
        let mut seen = std::collections::HashSet::new();
        let pages: std::collections::HashSet<_> = scene.doc().pages.iter().map(|page| page.id()).collect();
        // Canvas roots live in their own document list. A canonical group can
        // itself be named "canvas" (the host's viewBox transform group).
        let edges = scene.children_by_parent().iter().map(|(id, children)|
            ((!pages.contains(id.as_str())).then_some(id.as_str()), children));
        for (parent, children) in edges.chain(std::iter::once((None, &scene.doc().canvas_root_node_ids))) {
            for id in children {
                if !seen.insert(id) || scene.parent_map().get(id).map(String::as_str) != parent {
                    membership.ambiguous.insert(id.clone());
                }
            }
        }
        membership.document_context = document_context(scene);
        membership
    }
}

fn observe_camera_mode(scene: &Scene, node: &RawNode, flags: &mut [bool; 3]) {
    for (flag, contribution) in flags.iter_mut().zip(crate::frame::SourceEffects::raster(scene, node, true)) {
        *flag |= contribution;
    }
}

/// A sibling contributes only these camera flags, regardless of its own pixels.
/// When ancestry can change its flags under isolation, the next composition
/// write to its branch asks the ordinary planner again.
#[derive(Debug, PartialEq, Eq)]
enum RasterInput {
    Visible([bool; 3]),
    DependsOnAncestors,
}

impl RasterInput {
    fn of(scene: &Scene, node: &RawNode) -> Option<Self> {
        use crate::backdrop::{blend, plan};
        let blur = plan::has_active_background_blur(node);
        let body = blend::precludes_shape_sdf(scene, node, true);
        let composite = blend::composite_blend_split(node).is_some();
        let grouped = crate::paint::layers::stack_needs_split_at(node, 0.5, true);
        let opaque = crate::paint::layers::stack_needs_split_at(node, 1., true);
        if !(blur || body || composite || grouped || opaque) { return None; }
        if composite || grouped != opaque || scene.hidden_from_paint_order(node.id())
            || scene.transform_parent_chain(node.id()).iter().any(|id|
                scene.node(id).is_some_and(|n| matches!(n.node_type(), "section" | "boolean"))) {
            Some(Self::DependsOnAncestors)
        } else {
            Some(Self::Visible([blur, body, opaque]))
        }
    }
}

/// The same read set decides both the capture key and what can be isolated.
/// Generated geometry, sibling clipping and document text flow keep their
/// ordinary complete-document dependencies.
struct MaskInputs<'a> {
    sources: std::collections::BTreeSet<&'a str>,
    outside_clips: Vec<(&'a str, &'a str)>,
}

impl<'a> MaskInputs<'a> {
    fn read(scene: &'a Scene, root: &'a str, ancestors: &[String], membership: &'a MaskMembership) -> Option<Self> {
        if ancestors.iter().any(|id| {
            membership.ambiguous.contains(id) || scene.node(id).is_none_or(|node| node.str("_transformSourceId").is_some())
                || scene.boolean_source_by_id().contains_key(id) || scene.group_appearance_by_id().contains_key(id)
                || scene.transient_by_parent().contains_key(id)
        }) { return None; }
        let mut sources = std::collections::BTreeSet::new();
        let mut references = Vec::new();
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            if !sources.insert(id) { continue; }
            let node = scene.node(id)?;
            if node.node_type() == "blend" { references.extend(moda_scene::blend::dependency_ids(node)); }
            references.extend(node.str("clipMaskNodeId").filter(|id| !id.is_empty()));
            // A clip to the layer below reads preceding siblings. Only the root
            // can read siblings outside this occurrence. Derived geometry and
            // unrevisioned or document-dependent text need their full context.
            if membership.ambiguous.contains(id) || scene.boolean_source_by_id().contains_key(id) || scene.transient_by_parent().contains_key(id)
                || scene.group_appearance_by_id().contains_key(id) || node.str("_transformSourceId").is_some()
                || (id == root && node.truthy("clipToBelow"))
                || (node.node_type() == "richtext" && !crate::text_draw::layout_is_local(scene, node)) {
                return None;
            }
            pending.extend(scene.children_by_parent().get(id).into_iter().flatten().map(String::as_str));
        }
        if references.iter().any(|id| !sources.contains(id)) { return None; }
        let mut outside_clips = Vec::new();
        for id in sources.iter().copied().chain(ancestors.iter().map(String::as_str)) {
            // A rendered matte explicitly selects its root. Other owners of
            // that root are disabled in this camera; readers of its children
            // still affect the ordinary display list.
            if id == root { continue; }
            if let Some((target, owners)) = membership.owners.get_key_value(id) {
                for owner in owners {
                    if !sources.contains(owner.as_str()) && !ancestors.contains(owner) {
                        outside_clips.push((target.as_str(), owner.as_str()));
                    }
                }
            }
        }
        Some(Self { sources, outside_clips })
    }

    fn document(&self, scene: &Scene, root: &str, ancestors: &[String], membership: &MaskMembership) -> Option<(moda_scene::types::SceneDocument, std::collections::HashSet<u32>)> {
        use moda_scene::types::{is_page_bg_id, SceneDocument};
        let doc = scene.doc();
        if !membership.ambiguous.is_empty() || !self.outside_clips.is_empty()
            || scene.transient_by_id().keys().any(|id| !is_page_bg_id(id) || scene.node(id).is_some()) {
            return None;
        }
        // Keep the branches whose visibility selects a camera pipeline as well
        // as the isolated occurrence. An unrelated blur needs its own row and
        // placement in the tree, even though its body will never be emitted.
        let mut included = self.sources.clone();
        let mut branches = vec![root];
        for id in membership.raster.keys() {
            if self.sources.contains(id.as_str()) || ancestors.contains(id) || is_page_bg_id(id) { continue; }
            branches.push(id);
            let mut pending = vec![id.as_str()];
            while let Some(id) = pending.pop() {
                if included.insert(id) {
                    pending.extend(scene.children_by_parent().get(id).into_iter().flatten().map(String::as_str));
                }
            }
        }
        let mut children = HashMap::<&str, std::collections::BTreeSet<&str>>::new();
        let mut roots = std::collections::BTreeSet::new();
        for mut child in branches {
            while let Some(parent) = scene.parent_map().get(child) {
                let kept = children.entry(parent).or_default();
                if !kept.insert(child) { break; }
                child = parent;
            }
            if !scene.parent_map().contains_key(child) { roots.insert(child); }
        }
        let mut nodes = Vec::with_capacity(included.len() + children.len());
        for id in &included { nodes.push(scene.node(id)?.mask_snapshot()); }
        let mut pruned = std::collections::HashSet::new();
        for (id, kept) in children {
            if included.contains(id) { continue; }
            let node = scene.node(id)?;
            // A resolved boolean or painted grouping reads even its omitted siblings.
            if scene.boolean_source_by_id().contains_key(id) || scene.group_appearance_by_id().contains_key(id) {
                return None;
            }
            let mut fields = node.fields().iter().filter(|(k, _)| *k != "children")
                .map(|(k, v)| (k.clone(), v.clone())).collect::<moda_scene::types::JsonMap>();
            let ordered: Vec<_> = if kept.len() == 1 { kept.into_iter().collect() } else {
                scene.children_by_parent().get(id)?.iter().map(String::as_str).filter(|id| kept.contains(id)).collect()
            };
            fields.insert("children".into(), moda_scene::value::json!(ordered));
            nodes.push(node.with_fields(fields));
            pruned.insert(scene.row_of(id)?);
        }
        nodes.sort_unstable_by_key(|node| scene.row_of(node.id()));
        // Page order and dimensions position even a source on an otherwise empty page.
        let pages = doc.pages.iter().map(|page| {
            let mut projected = moda_scene::types::RawPage(page.0.iter().filter(|(k, _)| *k != "nodeIds")
                .map(|(k, v)| (k.clone(), v.clone())).collect());
            let on_page: Vec<_> = roots.iter().copied().filter(|id|
                scene.page_id_by_node().get(*id).is_some_and(|p| p == page.id())).collect();
            let ordered = if on_page.len() < 2 { on_page.into_iter().map(str::to_owned).collect() } else {
                scene.children_by_parent().get(page.id()).into_iter().flatten()
                    .filter(|id| on_page.contains(&id.as_str())).cloned().collect()
            };
            projected.set_node_ids(ordered);
            projected
        }).collect();
        let canvas = doc.canvas_root_node_ids.iter().filter(|id| roots.contains(&id.as_str())).cloned().collect();
        Some((SceneDocument {
            nodes, pages, config: doc.config.clone(), canvas_root_node_ids: canvas,
            layout_mode: doc.layout_mode.clone(), grid_columns: doc.grid_columns,
            unknown_envelope_keys: Vec::new(), unknown_node_types: Vec::new(),
        }, pruned))
    }
}

impl MaskPageScope {
    fn membership(&mut self, scene: &Scene) -> &MaskMembership {
        self.membership.get_or_insert_with(|| std::sync::Arc::new(MaskMembership::of(scene)))
    }

    pub(crate) fn clip_bindings(&self) -> impl Iterator<Item = (&String, &String)> {
        self.membership.iter().flat_map(|m| &m.owners)
            .flat_map(|(target, owners)| owners.iter().map(move |owner| (owner, target)))
    }

    /// The ordinary composition writer visits descendants of changed ancestors.
    /// A previously invisible blur or split can now participate in a capture.
    pub(crate) fn raster_stands(&self, scene: &Scene, node: &RawNode) -> bool {
        self.membership.as_ref().is_none_or(|m| {
            if m.wrap_free != scene.text_flow().wrap_ids.is_empty() { return false; }
            let was = m.raster.get(node.id());
            was != Some(&RasterInput::DependsOnAncestors) && was == RasterInput::of(scene, node).as_ref()
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.membership.as_ref().map_or(0, |m| std::mem::size_of::<MaskMembership>()
            + 2 * std::mem::size_of::<usize>() + m.owners.capacity() * std::mem::size_of::<(String, Vec<String>)>()
            + m.owners.iter().map(|(id, owners)| id.capacity() + owners.capacity() * std::mem::size_of::<String>()
                + owners.iter().map(String::capacity).sum::<usize>()).sum::<usize>()
            + m.ambiguous.capacity() * std::mem::size_of::<String>() + m.ambiguous.iter().map(String::capacity).sum::<usize>()
            + m.raster.capacity() * std::mem::size_of::<(String, RasterInput)>() + m.raster.keys().map(String::capacity).sum::<usize>())
    }
}

/// Per-page mask planning state: builds `MaskPlan`s lazily per owner.
pub(crate) enum RetainedMask<'a> { Current(&'a MaskPlan), Place(&'a MaskPlan), Project(&'a MaskPlan) }
pub(crate) type MatteSources = std::cell::RefCell<HashMap<String, std::sync::Weak<crate::seams::MatteSource>>>;
pub(crate) struct RetainedMaskLookup<'a> {
    pub get: &'a dyn Fn(&str) -> Option<RetainedMask<'a>>,
    pub sources: &'a MatteSources,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PathPlacement {
    local: (f64, f64, f64, f64),
    bands: tess::curve_quality::PathBands,
    opacity: f32,
}

impl PathPlacement {
    fn place(self, scene: &Scene, node: &RawNode, mask: &MaskPlan) -> Option<MaskPlan> {
        let affine = scene.node_canvas_affine(node.id())?;
        if !self.bands.matches(&affine) || self.opacity.to_bits() != mask_opacity(node).to_bits() { return None; }
        let (x0, y0, x1, y1) = transform::transformed_aabb(self.local, affine);
        let (x, y, w, h) = union_aabb(Some((x0, y0, x1 - x0, y1 - y0)),
            positions_canvas_aabb(scene, node, &mask.positions))?;
        if !(w > 0.0 && h > 0.0) { return None; }
        let mut mask = mask.clone();
        mask.origin = [x, y];
        mask.size = [w, h];
        mask.model_matrix = coverage_matrix(affine);
        Some(mask)
    }
}

fn same_vector_path(a: &RawNode, b: &RawNode) -> bool {
    fn fields(node: &RawNode) -> impl Iterator<Item = (&moda_scene::value::Key, &moda_scene::value::Value)> {
        node.fields().iter().filter(|(key, _)| !matches!(key.as_str(), "id" | "x" | "y" | "rotation" | "scaleX" | "scaleY"))
    }
    let shared_points = matches!((a.shared_points(), b.shared_points()), (Some(a), Some(b)) if std::sync::Arc::ptr_eq(a, b));
    (shared_points || a.same_field(b, "points")) && fields(a).eq(fields(b))
}

fn mask_opacity(node: &RawNode) -> f32 {
    node.f64("opacity").filter(|v| v.is_finite()).unwrap_or(1.0).clamp(0.0, 1.0) as f32
}

impl MaskPlan {
    pub(crate) fn needs_coverage_filter(&self) -> bool {
        self.invert || self.feather > 0.0
    }

    pub(crate) fn placement_current(&self, scene: &Scene, at: u64) -> bool {
        use moda_scene::stamps::Group;
        self.path_placement.is_some() && scene.row_of(&self.source_node_id).is_some_and(|row| scene.placeable(row)
            && [Group::Content, Group::Paint, Group::Structure].into_iter().all(|g| scene.stamps().current(row, g, at)))
    }

    /// A named path has no bounding-box or rounded-frame clip baked into its
    /// consumers. Placement changes its coverage and sampling table together.
    pub(crate) fn place_named_path(&self, scene: &Scene, at: u64) -> Option<Self> {
        let owner = scene.node(&self.owner_node_id)?;
        if owner.node_type() != "group" || owner.str("clipMaskNodeId") != Some(self.source_node_id.as_str())
            || !self.placement_current(scene, at) { return None; }
        self.path_placement?.place(scene, scene.node(&self.source_node_id)?, self)
    }
}

fn coverage_matrix(a: moda_scene::types::Affine) -> [f32; 16] {
    [a.a as f32, a.b as f32, 0., 0., a.c as f32, a.d as f32, 0., 0.,
        0., 0., 1., 0., a.e as f32, a.f as f32, 0., 1.]
}

/// Canonical row addresses of a bounded isolated camera. A new field snapshot
/// can use this projection while content selectors and hierarchy still stand.
struct MatteCamera {
    document: std::sync::Weak<moda_scene::types::SceneDocument>,
    scene: moda_scene::scene::MaskCamera,
}

pub(crate) struct MatteProjection {
    camera: std::sync::Mutex<Option<Box<MatteCamera>>>,
    document: Vec<(u32, bool)>,
    sources: Vec<u32>,
    ancestors: Vec<u32>,
}

impl MatteProjection {
    pub(crate) fn bytes(&self, first: &mut impl FnMut(usize) -> bool) -> usize {
        let camera = self.camera.lock().unwrap();
        camera.as_ref().map_or(0, |c| std::mem::size_of::<MatteCamera>() + c.scene.retained_heap(first)) +
        self.document.capacity() * std::mem::size_of::<(u32, bool)>() + (self.sources.capacity() + self.ancestors.capacity()) * std::mem::size_of::<u32>()
    }

    fn compile(scene: &Scene, doc: &moda_scene::types::SceneDocument, pruned: &std::collections::HashSet<u32>, reads: &MaskInputs, ancestors: &[String]) -> Option<Self> {
        Some(Self {
            camera: Default::default(),
            document: doc.nodes.iter().map(|n| scene.row_of(n.id()).map(|r| (r, pruned.contains(&r)))).collect::<Option<_>>()?,
            sources: reads.sources.iter().map(|id| scene.row_of(id)).collect::<Option<_>>()?,
            ancestors: ancestors.iter().map(|id| scene.row_of(id)).collect::<Option<_>>()?,
        })
    }

    pub(crate) fn with_camera<T>(projection: Option<&Self>, doc: &std::sync::Arc<moda_scene::types::SceneDocument>,
        work: impl FnOnce(&Scene) -> T) -> anyhow::Result<T> {
        let Some(projection) = projection else { return Ok(work(&Scene::from_document((**doc).clone())?)); };
        let mut slot = projection.camera.lock().unwrap();
        let key = std::sync::Arc::downgrade(doc);
        if !slot.as_ref().is_some_and(|camera| camera.document.ptr_eq(&key)) {
            let rebound = slot.as_mut().is_some_and(|camera|
                camera.document.upgrade().is_some_and(|old| camera.scene.try_rebind(&old, doc)));
            if !rebound {
                *slot = Some(Box::new(MatteCamera { scene: moda_scene::scene::MaskCamera::new(doc)?, document: key.clone() }));
            }
            slot.as_mut().unwrap().document = key;
        }
        Ok(slot.as_mut().unwrap().scene.read(work))
    }

    fn current(&self, scene: &Scene, source: &crate::seams::MatteSource) -> bool {
        use moda_scene::stamps::Group;
        [Group::Structure, Group::Content].into_iter().all(|g| scene.stamps().latest(g) <= source.projected_at)
            && scene.stamps().all() <= source.projected_at
    }

    fn snapshot(&self, scene: &Scene, source: &crate::seams::MatteSource) -> Option<moda_scene::types::SceneDocument> {
        let mut doc = (*source.document).clone();
        for (&(row, pruned), old) in self.document.iter().zip(&mut doc.nodes) {
            if scene.stamps().row_revision(row) <= source.projected_at { continue; }
            let mut node = scene.row(row)?.mask_snapshot();
            // The isolated document may have pruned siblings. Reinstall its
            // original child list on the freshly read canonical fields.
            if pruned {
                let children = old.json_field("children")?;
                let mut fields = node.fields().iter().filter(|(k, _)| *k != "children")
                    .map(|(k, v)| (k.clone(), v.clone())).collect::<moda_scene::types::JsonMap>();
                fields.insert("children".into(), children.clone());
                node = node.with_fields(fields);
            }
            if self.ancestors.contains(&row) { strip_matte_ancestor(&mut node); }
            *old = node;
        }
        Some(doc)
    }
}

fn strip_matte_ancestor(node: &mut RawNode) {
    let fields = node.fields_mut();
    for name in ["clipMaskNodeId", "clipContent", "clipToBelow", "effects", "blendMode"] { fields.remove(name); }
    fields.insert("opacity".into(), moda_scene::value::json!(1));
}

pub struct PlanMasks<'a> {
    pub(crate) scope: MaskPageScope,
    pub masks: Vec<MaskPlan>,
    /// Sources already proved current by the parent unit's ordinary row dependencies.
    pub(crate) retained: Option<RetainedMaskLookup<'a>>,
    owner_to_id: HashMap<String, Option<usize>>,
    sources: MatteSources,
    // Named vector paths can share local triangles and draw records across
    // their placed rows in the same tessellation band.
    vector_paths: HashMap<(u64, tess::curve_quality::PathBands), usize>,
    /// Actual mask reads made by the shared planner while recording retained units.
    reads: Option<Vec<usize>>,
    /// Fail-closed mask refusals (`PlanWarnings::dropped`): a mask whose
    /// coverage geometry lyon refused. Such a mask is built with ZERO
    /// coverage — it clips everything — never the full-quad fallback, which
    /// would render the owner's children unclipped across the whole box.
    /// Drained into the plan's warnings by `into_masks`.
    dropped: Vec<String>,
    /// Tolerated degradations (`PlanWarnings::skipped`), e.g. a variable-width
    /// stroke mask filled in cells or drawn uniform.
    skipped: Vec<String>,
    /// Whether richtext (text-as-mask) coverage is built
    /// (`RenderOptions::text_masks_available`, default yes). It is built on
    /// every page: the export path built it on page index 0 only (a copied
    /// browser quirk, Q-95), so page 2 of a PDF or a slide deck baked a text
    /// mask's children UNCLIPPED while the editor clipped them.
    text_masks_available: bool,
    /// Better-tier text-mask raster (mask:text-alpha engine fix): when the
    /// frame's text engine is the GA `TextEngine::Vector`, richtext mask
    /// sources render their raster through the vector outline lane
    /// (`moda_text::vector::render_mask_raster`) with the Degraded raster as
    /// the per-node fallback — mirroring the visible-text routing, so one
    /// export no longer draws two different letterform sets for the same
    /// string. `false` (msdf/hybrid engines, plus `Default` for the legacy
    /// tests/tools) keeps the pure Degraded raster.
    vector_text_masks: bool,
    /// Whether the plan is for an engine that blends in another encoding than sRGB
    /// (`RenderOptions::working`). A luminance mask is the luminance of the mask's picture as sRGB. The
    /// shortcut for one shape reduces each of its paints to luminance and blends those, which is the picture's
    /// luminance where the picture blends sRGB code values, and in any encoding where the shape is one layer
    /// of one solid colour (`one_color_layer`). Otherwise, in a working colour, the mask is its rendered
    /// picture (`build_rendered_mask`), which the engine converts back and reduces once.
    working_color: bool,
    shader_time_s: f64,
}

impl Default for PlanMasks<'_> {
    /// Default: text masks available.
    fn default() -> Self {
        PlanMasks {
            scope: Default::default(),
            masks: Vec::new(),
            retained: None,
            owner_to_id: HashMap::new(),
            sources: Default::default(),
            vector_paths: Default::default(),
            reads: None,
            dropped: Vec::new(),
            skipped: Vec::new(),
            text_masks_available: true,
            vector_text_masks: false,
            working_color: false,
            shader_time_s: 0.0,
        }
    }
}

impl PlanMasks<'_> {
    pub(crate) fn record_reads(&mut self) { self.reads.get_or_insert_with(Vec::new); }

    pub(crate) fn reads(&self) -> &[usize] { self.reads.as_deref().unwrap_or(&[]) }

    /// Explicit text-mask availability (`RenderOptions::text_masks_available`).
    pub fn with_text_masks(text_masks_available: bool) -> Self {
        PlanMasks {
            text_masks_available,
            ..Self::default()
        }
    }

    /// Route richtext mask rasters through the vector text lane (with the
    /// Degraded raster as per-node fallback). Callers pass
    /// `opts.text_engine == TextEngine::Vector` — the mask tier follows the
    /// frame's text engine so mask and visible letterforms agree.
    pub fn with_vector_text_masks(mut self, enabled: bool) -> Self {
        self.vector_text_masks = enabled;
        self
    }

    /// Plan for an engine that blends in another encoding than sRGB (`RenderOptions::working`).
    pub fn in_working_color(mut self, working_color: bool) -> Self {
        self.working_color = working_color;
        self
    }

    pub fn at_shader_time(mut self, shader_time_s: f64) -> Self {
        self.shader_time_s = shader_time_s;
        self
    }

    /// The finished mask table; refused masks are reported into
    /// `warnings.dropped` on the way out.
    pub fn into_masks(self, warnings: &mut crate::frame::PlanWarnings) -> Vec<MaskPlan> {
        warnings.dropped.extend(self.dropped);
        warnings.skipped.extend(self.skipped);
        self.masks
    }

    /// A range can reuse the page's clip owners and raster inputs. Only a full
    /// collection can install them in both the segment and its page effects.
    pub(crate) fn into_range_masks(self, page: &MaskPageScope, warnings: &mut crate::frame::PlanWarnings) -> Option<Vec<MaskPlan>> {
        if page.membership.is_none() && self.scope.membership.is_some() { return None; }
        Some(self.into_masks(warnings))
    }

    /// Nearest mask context for a node (`getActiveMaskContextForNode`): the node's own clip to the layer below,
    /// else its parents' — a clipping group or frame, or a clipped parent's base — first with a buildable mask wins
    /// (its coverage already composes ITS ancestors).
    pub fn mask_ref_for_node(&mut self, scene: &Scene, node_id: &str) -> Option<MaskRef> {
        self.mask_ref_walk(scene, node_id, false)
    }

    /// [`Self::mask_ref_for_node`] for drawing a node's body: a clipping frame whose clip changes nothing for the
    /// node ([`container_clip_is_redundant`]) is passed over, so a body that fills its frame exactly is not cut a
    /// second time at the frame's edge. Use `mask_ref_for_node` to decide whether the node is clipped at all.
    pub fn clip_mask_ref_for_node(&mut self, scene: &Scene, node_id: &str) -> Option<MaskRef> {
        self.mask_ref_walk(scene, node_id, true)
    }

    fn mask_ref_walk(
        &mut self,
        scene: &Scene,
        node_id: &str,
        skip_redundant: bool,
    ) -> Option<MaskRef> {
        let mut from = (node_id.to_string(), true);
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        while let Some(owner) = next_mask_owner(scene, &from.0, from.1) {
            if !seen.insert(owner.key()) {
                break; // cycle guard — corrupt parent data must not hang the renderer
            }
            let redundant = skip_redundant
                && match &owner {
                    MaskOwner::Clip(owner_id) => scene
                        .canonical_or_transient(owner_id)
                        .is_some_and(|c| container_clip_is_redundant(scene, c, node_id)),
                    MaskOwner::Below { .. } => false,
                };
            if !redundant {
                if let Some(id) = self.ensure_owner(scene, &owner) {
                    return Some(self.mask_ref_at(id));
                }
            }
            from = owner.continue_from();
        }
        None
    }

    /// The reference to mask `id` of this table.
    fn mask_ref_at(&mut self, id: usize) -> MaskRef {
        if let Some(reads) = &mut self.reads { reads.push(id); }
        MaskRef { mask_id: id as u64 }
    }

    /// Build (or fetch) the mask plan for `owner`. Returns the index into `self.masks`, or None when the owner
    /// can't produce a mask (missing mask node, degenerate bounds) — matching `getOrCreateMask`'s nulls.
    fn ensure_owner(&mut self, scene: &Scene, owner: &MaskOwner) -> Option<usize> {
        let key = owner.key();
        if let Some(cached) = self.owner_to_id.get(&key) {
            return *cached;
        }
        // Insert a tombstone first so recursion on a (malformed) cyclic
        // ancestor chain terminates.
        self.owner_to_id.insert(key.clone(), None);
        let built = match owner {
            MaskOwner::Clip(id) => self.build_mask(scene, id),
            MaskOwner::Below { clipped, base } => self.build_clip_below(scene, clipped, base),
        };
        self.owner_to_id.insert(key, built);
        built
    }

    /// Clip to the layer below: the clipped layers draw inside their base's rendered alpha (its paint alpha × layer
    /// and node opacity, as an alpha mask of the base), composed with the base's own mask context. A hidden base
    /// hides them too (zero coverage), as in Photoshop.
    fn build_clip_below(&mut self, scene: &Scene, clipped: &str, base_id: &str) -> Option<usize> {
        let key = MaskOwner::Below { clipped: clipped.to_string(), base: base_id.to_string() }.key();
        let ancestor = next_mask_owner(scene, clipped, false).and_then(|o| self.ensure_owner(scene, &o));
        let hidden = scene.canonical_or_transient(base_id).is_some_and(|n| n.truthy("hidden"));
        self.build_mask_of(scene, &key, base_id, MaskType::Alpha, ancestor, hidden)
    }

    fn build_mask(&mut self, scene: &Scene, owner_id: &str) -> Option<usize> {
        let owner = scene.canonical_or_transient(owner_id)?;
        let mask_node_id = match owner.node_type() {
            "group" => owner.str("clipMaskNodeId")?.to_string(),
            "container" => {
                if !owner.truthy("clipContent") {
                    return None;
                }
                owner_id.to_string()
            }
            _ => return None,
        };
        // E7.18: a group's mask masks by its `maskType`; a clipping container
        // clips to its box.
        let mask_type = if owner.node_type() == "group" {
            MaskType::from_node_value(
                scene.effective_node(&mask_node_id)?
                    .str("maskType"),
            )
        } else {
            MaskType::Vector
        };
        // Nearest ancestor mask of the OWNER (recursive — grandparents are
        // already composed into it). `getAncestorMaskOwnerIds(owner)[0]`; a
        // clipped owner's own clip to the layer below counts.
        let ancestor = next_mask_owner(scene, owner_id, true).and_then(|o| self.ensure_owner(scene, &o));
        self.build_mask_of(scene, owner_id, &mask_node_id, mask_type, ancestor, false)
    }

    /// A mask plan keyed `owner_id` whose coverage is `mask_node_id`'s, by `mask_type`, composed with mask
    /// `ancestor`. `empty`: zero coverage (it clips everything away).
    fn build_mask_of(
        &mut self,
        scene: &Scene,
        owner_id: &str,
        mask_node_id: &str,
        mask_type: MaskType,
        ancestor: Option<usize>,
        empty: bool,
    ) -> Option<usize> {
        let prior = self.retained.as_ref().and_then(|r| (r.get)(owner_id)).and_then(|input| {
            let previous = match input { RetainedMask::Current(m) | RetainedMask::Place(m) | RetainedMask::Project(m) => m };
            if previous.source_node_id != mask_node_id || previous.mask_type != mask_type { return None; }
            match input {
                RetainedMask::Current(m) if empty == m.positions.is_empty() => Some(m.clone()),
                RetainedMask::Place(m) if !empty => m.path_placement?.place(scene, scene.node(mask_node_id)?, m),
                _ => None,
            }
        });
        if let Some(mut mask) = prior {
            mask.ancestor = ancestor;
            let id = self.masks.len();
            self.masks.push(mask);
            return Some(id);
        }
        let node = scene.effective_node(mask_node_id)?;
        let shared = (mask_type == MaskType::Vector && !empty && node.node_type() == "path")
            .then(|| {
                let source = node.json_field("vorkMaskSource")?.as_u64()?;
                let affine = scene.node_canvas_affine(mask_node_id)?;
                Some((source, tess::curve_quality::PathBands::record(&affine)))
            }).flatten();
        let reused = shared.and_then(|key| {
            let previous = &self.masks[*self.vector_paths.get(&key)?];
            let previous_node = scene.effective_node(&previous.source_node_id)?;
            if !same_vector_path(node, previous_node) { return None; }
            previous.path_placement?.place(scene, node, previous)
        });
        if let Some(mut mask) = reused {
            mask.source_node_id = mask_node_id.to_owned();
            mask.owner_node_id = owner_id.to_owned();
            mask.ancestor = ancestor;
            let i = self.masks.len();
            self.masks.push(mask);
            return Some(i);
        }
        let id = self.build_mask_of_inner(scene, owner_id, mask_node_id, mask_type, ancestor, empty)?;
        if let Some(key) = shared.filter(|_| self.masks[id].path_placement.is_some()) {
            self.vector_paths.insert(key, id);
        }
        let invert = node.truthy("maskInvert");
        let feather = node.f64("maskFeather").filter(|value| value.is_finite()).unwrap_or(0.0).max(0.0);
        if !invert && feather == 0.0 {
            return Some(id);
        }
        let affine = scene.node_canvas_affine(mask_node_id)?;
        let feather = feather * affine.a.hypot(affine.b).max(affine.c.hypot(affine.d));
        let mask = &mut self.masks[id];
        mask.invert = invert;
        mask.feather = feather;
        let mut bounds = Some((mask.origin[0], mask.origin[1], mask.size[0], mask.size[1]));
        if invert {
            let isolate = std::collections::HashSet::from([owner_id]);
            let mut lists: Vec<_> = scene.doc().pages.iter()
                .map(|page| moda_scene::display_list::build_display_list(scene, page.id())).collect();
            lists.push(moda_scene::display_list::build_display_list_for_canvas(scene));
            for item in lists.iter().flat_map(|list| &list.items) {
                if !scene.is_node_isolated(&item.node_id, &isolate) { continue; }
                let visual = crate::cull::item_visual_bounds(scene, item);
                if visual.iter().all(|value| value.is_finite()) {
                    bounds = union_aabb(bounds, Some((visual[0], visual[1], visual[2] - visual[0], visual[3] - visual[1])));
                }
            }
        }
        let (bx, by, bw, bh) = bounds?;
        let padding = (1.5 * feather).max(if invert { 1.0 } else { 0.0 });
        mask.origin = [bx - padding, by - padding];
        mask.size = [bw + 2.0 * padding, bh + 2.0 * padding];
        if mask.mode == 3 {
            mask.model_matrix[12] = mask.origin[0] as f32;
            mask.model_matrix[13] = mask.origin[1] as f32;
            let width = mask.size[0] as f32;
            let height = mask.size[1] as f32;
            if !mask.positions.is_empty() {
                mask.positions = vec![0.0, 0.0, width, 0.0, width, height, 0.0, 0.0, width, height, 0.0, height].into();
            }
            if let Some(image) = &mut mask.image {
                image.dims = [width, height];
            }
        }
        Some(id)
    }

    fn build_mask_of_inner(
        &mut self,
        scene: &Scene,
        owner_id: &str,
        mask_node_id: &str,
        mask_type: MaskType,
        ancestor: Option<usize>,
        empty: bool,
    ) -> Option<usize> {
        let mask_node_id = mask_node_id.to_string();
        let mask_node = scene.effective_node(&mask_node_id)?;
        let source_type = scene.canonical_or_transient(&mask_node_id)
            .map_or(mask_node.node_type(), |node| node.node_type());
        if mask_type != MaskType::Vector
            && ((mask_type == MaskType::Luminance && self.working_color && !one_color_layer(mask_node))
                || !matches!(source_type, "rectangle" | "ellipse" | "polygon" | "star" | "path" | "line" | "richtext" | "container" | "boolean")
                || mask_reads_store_image(mask_node)
                || crate::layer_blur::plan::needs_layer_capture(mask_node)
                || (mask_node.node_type() == "container" && scene.children_by_parent().get(mask_node.id()).is_some_and(|children| !children.is_empty()))
                || (mask_node.node_type() == "line" && (mask_node.str("textContent").is_some_and(|text| !text.is_empty())
                    || gradient_line_matte(mask_node)))
                || crate::effects::shadow::has_drop_shadow_quad(mask_node))
        {
            return self.build_rendered_mask(scene, owner_id, &mask_node_id, mask_type, ancestor, empty);
        }
        let geometry = mask_geometry_positions(mask_node, Some(scene));
        let warning_counts = (self.dropped.len(), self.skipped.len());
        let mut same_vertices = mask_type == MaskType::Vector;

        // Canvas-space AABB of the mask node (Scene.getNodeBoundsCanvas),
        // grown to the drawn geometry: a stroke reaches past the outline (and a
        // straight brushed one has no area at all), so the texture covers the
        // stroke too (the visual bounds, BB8; E7.18 masks with the stroke).
        // Richtext keeps its box: its coverage is the raster quad.
        let (bx, by, mut bw, mut bh) = if mask_node.node_type() == "richtext" {
            node_canvas_aabb(scene, mask_node)?
        } else {
            union_aabb(
                node_canvas_aabb(scene, mask_node),
                positions_canvas_aabb(scene, mask_node, &geometry.positions),
            ).or_else(|| {
                // An empty supported outline may not have a control-point box.
                // Keep a zero-area mask at its origin so it still clips content.
                if geometry.box_fallback || !geometry.positions.is_empty() { return None; }
                let affine = scene.node_canvas_affine(mask_node.id())?;
                Some((affine.e, affine.f, 0.0, 0.0))
            })?
        };
        // A mask with no area (a rect keyed to height 0, a collapsed path) covers nothing: it clips everything away,
        // as a mask of zero size does in Figma and Illustrator, rather than leaving the content unclipped.
        let empty = empty || !(bw > 0.0 && bh > 0.0);
        if !(bw > 0.0 && bh > 0.0) {
            if !(bx.is_finite() && by.is_finite()) {
                return None;
            }
            (bw, bh) = (1.0, 1.0);
        }

        // M4d — text-as-mask (renderCoverage :943-952 text branch): a
        // richtext mask source samples the Canvas2D standalone texture's
        // alpha; natively that texture is the Degraded-tier raster
        // (moda_text::degraded). The coverage quad is `(0,0,logicalSize)`
        // at the node affine and `textOrigin` is the node's canvas
        // position — verticalAlign does NOT move the silhouette (top-left
        // anchored; see the quirk ledger). The raster carries the authored fill alpha.
        let text = if mask_node.node_type() == "richtext" {
            if !self.text_masks_available {
                return None;
            }
            match text_mask_source(scene, mask_node, self.vector_text_masks) {
                Ok(t) => t,
                Err(e) => {
                    // Production parity: when the standalone texture isn't
                    // available, getOrCreateMask returns null and children
                    // render UNMASKED this frame (:576-583).
                    let _ = writeln!(std::io::stderr(), "moda-render: warning: text mask {}: {e} (children render unmasked)",
                        mask_node.id()
                    );
                    return None;
                }
            }
        } else {
            None
        };

        // Geometry: same shape→path converters as rendering, tessellated
        // fill+stroke. Empty supported geometry keeps zero coverage.
        // A REFUSED fill (`MaskGeometry::fill_dropped`) is not "empty": the
        // node has geometry the engine could not produce, so it takes ZERO
        // coverage (the pass below clears to 0 and draws no vertices —
        // children clip away entirely) and is reported fail-closed. The
        // full-quad arm is reserved for node kinds with no geometry at all.
        let MaskGeometry {
            mut positions,
            fill_dropped,
            stroke_dropped,
            note,
            box_fallback,
            ..
        } = geometry;
        let mut quad = false;
        if let Some(note) = note {
            self.skipped.push(format!(
                "mask {} (clips {owner_id}): {note}",
                mask_node.id()
            ));
        }
        if let Some(why) = &fill_dropped {
            self.dropped.push(format!(
                "mask {} (clips {owner_id}): fill dropped: {why}",
                mask_node.id()
            ));
            positions.clear();
        }
        if let Some(t) = &text {
            // The texture starts `pad_top` above the node's top (ink over its first line).
            let (w, top) = (t.raster.logical_w as f32, -t.raster.pad_top as f32);
            let h = top + t.raster.logical_h as f32;
            positions = vec![
                0.0, top, w, top, w, h, //
                0.0, top, w, h, 0.0, h,
            ];
        } else if box_fallback && fill_dropped.is_none() {
            quad = true;
            // Only node kinds without an outline use their box. Successful
            // empty tessellation covers nothing. A distort warp moves the
            // box corners — use the
            // warped quad so coverage matches where the node actually paints.
            // Richtext is EXCLUDED here exactly like node_canvas_aabb above:
            // its coverage lane is the unwarped Degraded raster (accepted
            // gap), so its texture bounds AND fallback quad must both
            // stay unwarped or they would disagree with each other.
            let warp = if mask_node.node_type() != "richtext" {
                crate::paint::node_distort(mask_node)
            } else {
                None
            };
            if let Some(d) = warp {
                let c = &d.corners;
                positions = vec![
                    c[0].x as f32,
                    c[0].y as f32,
                    c[1].x as f32,
                    c[1].y as f32,
                    c[2].x as f32,
                    c[2].y as f32,
                    c[0].x as f32,
                    c[0].y as f32,
                    c[2].x as f32,
                    c[2].y as f32,
                    c[3].x as f32,
                    c[3].y as f32,
                ];
            } else {
                let w = mask_node.f64("width").unwrap_or(bw);
                let h = mask_node.f64("height").unwrap_or(bh);
                positions = vec![
                    0.0, 0.0, w as f32, 0.0, w as f32, h as f32, //
                    0.0, 0.0, w as f32, h as f32, 0.0, h as f32,
                ];
            }
        }

        // Coverage draws (E7.18). Text masks sample their raster; a vector
        // mask, a refused one, and the full-quad fallback draw their geometry
        // at the node's opacity (vector: full coverage); an alpha or luminance
        // shape draws each paint layer on its own geometry.
        let node_opacity = mask_opacity(mask_node);
        let vector = mask_type == MaskType::Vector;
        let count = (positions.len() / 2) as u32;
        let whole = |paint: MaskPaint| {
            vec![MaskDraw {
                first: 0,
                count,
                stroke_once: false,
                paint,
            }]
        };
        let white = |a: f32| MaskPaint::Solid([1.0, 1.0, 1.0, a]);
        let mut image = None;
        let draws = if text.is_some() {
            // Vector: the glyph outlines (the raster's coverage); alpha and
            // luminance: the rendered text, with its per-source fill alpha.
            let opacity = if vector {
                1.0
            } else {
                node_opacity
            };
            whole(MaskPaint::Source { opacity })
        } else if vector {
            if let Some(why) = &stroke_dropped {
                self.dropped.push(format!("mask {mask_node_id} (clips {owner_id}): stroke dropped: {why}"));
            }
            whole(white(1.0))
        } else if quad || fill_dropped.is_some() {
            whole(white(node_opacity))
        } else {
            let layered = paint_layer_draws(scene, mask_node, node_opacity);
            for why in layered.strokes_dropped {
                self.dropped.push(format!("mask {mask_node_id} (clips {owner_id}): stroke dropped: {why}"));
            }
            if let Some(why) = layered.fill_dropped {
                // The whole geometry tessellated, a layer clone's did not:
                // fail closed as for the combined geometry above.
                self.dropped.push(format!(
                    "mask {} (clips {owner_id}): fill dropped: {why}",
                    mask_node.id()
                ));
                positions.clear();
                Vec::new()
            } else {
                for n in layered.notes {
                    self.skipped
                        .push(format!("mask {} (clips {owner_id}): {n}", mask_node.id()));
                }
                same_vertices = positions == layered.positions;
                positions = layered.positions;
                image = layered.image;
                layered.draws
            }
        };
        let (draws, mode) = if empty {
            // Zero coverage: the pass clears to 0 and draws nothing.
            positions.clear();
            (Vec::new(), 0)
        } else {
            let mode = if text.is_some() {
                1
            } else if image.is_some() {
                2
            } else {
                0
            };
            (draws, mode)
        };

        let affine = scene.node_canvas_affine(&mask_node_id)?;
        let model_matrix = coverage_matrix(affine);
        // These paints and outlines read only their canonical row and tessellation
        // band. Bounds use the same two ordered reductions on every placement.
        let path_placement = (!empty && mode == 0 && same_vertices && !quad && !positions.is_empty()
            && mask_node.node_type() == "path" && scene.row_of(mask_node.id()).is_some_and(|row| scene.placeable(row))
            && mask_node.str("_transformSourceId").is_none() && crate::paint::node_distort(mask_node).is_none()
            && !mask_node.truthy("maskInvert") && mask_node.f64("maskFeather").unwrap_or(0.) == 0.
            && warning_counts == (self.dropped.len(), self.skipped.len())
            && moda_scene::paint::node_strokes_shared(mask_node).is_empty()
            && moda_scene::paint::node_fills_shared(mask_node).iter().all(|fill| matches!(fill.paint,
                moda_scene::paint::Paint::Solid(_) | moda_scene::paint::Paint::Linear(_)
                | moda_scene::paint::Paint::Radial(_) | moda_scene::paint::Paint::Conic(_) | moda_scene::paint::Paint::Diamond(_))))
            .then(|| local_path_box(mask_node).map(|local| PathPlacement { local, bands: tess::curve_quality::PathBands::record(&affine), opacity: node_opacity })).flatten();

        let id = self.masks.len();
        self.masks.push(MaskPlan {
            visible_grid: None,
            path_placement,
            source_node_id: mask_node_id.to_string(),
            owner_node_id: owner_id.to_string(),
            origin: [bx, by],
            size: [bw, bh],
            model_matrix,
            positions: positions.into(),
            mask_type,
            invert: false,
            feather: 0.0,
            draws: draws.into(),
            mode,
            image,
            text,
            ancestor,
        });
        Some(id)
    }
}

impl PlanMasks<'_> {
    fn build_rendered_mask(
        &mut self,
        scene: &Scene,
        owner_id: &str,
        mask_node_id: &str,
        mask_type: MaskType,
        ancestor: Option<usize>,
        empty: bool,
    ) -> Option<usize> {
        let sources = self.retained.as_ref().map_or(&self.sources, |r| r.sources);
        let existing = sources.borrow().get(mask_node_id).and_then(std::sync::Weak::upgrade);
        let source = match existing {
            Some(source) => source,
            None => {
                let previous = self.retained.as_ref().and_then(|r| match (r.get)(owner_id)? {
                    RetainedMask::Project(m) if m.source_node_id == mask_node_id => m.image.as_ref()?.rendered.as_deref(),
                    _ => None,
                });
                let source = std::sync::Arc::new(self.project_matte(scene, mask_node_id, previous)?);
                self.retained.as_ref().map_or(&self.sources, |r| r.sources).borrow_mut()
                    .insert(mask_node_id.to_owned(), std::sync::Arc::downgrade(&source));
                source
            }
        };
        let [bx, by, bw, bh] = source.bounds;
        let id = self.masks.len();
        self.masks.push(MaskPlan {
            visible_grid: None,
            path_placement: None,
            source_node_id: mask_node_id.to_string(),
            owner_node_id: owner_id.to_string(),
            origin: [bx, by],
            size: [bw, bh],
            model_matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, bx as f32, by as f32, 0.0, 1.0],
            positions: if empty { Vec::new() } else { vec![0.0, 0.0, bw as f32, 0.0, bw as f32, bh as f32, 0.0, 0.0, bw as f32, bh as f32, 0.0, bh as f32] }.into(),
            mask_type,
            invert: false,
            feather: 0.0,
            draws: vec![MaskDraw { first: 0, count: if empty { 0 } else { 6 }, stroke_once: false, paint: MaskPaint::Source { opacity: 1.0 } }].into(),
            mode: 3,
            image: Some(MaskImage {
                rgba: Default::default(), width: 1, height: 1, offset: [0.0; 2],
                dims: [bw as f32, bh as f32], scale: [1.0; 2], rotation_rad: 0.0,
                surface: Some(format!("rendered-mask:{owner_id}")),
                rendered: Some(std::sync::Arc::new(crate::seams::RenderedMask {
                    source, shader_time_s: self.shader_time_s,
                    prepared: Default::default(), shader_clock: Default::default(), asset_reads: Default::default(),
                })),
            }),
            text: None,
            ancestor,
        });
        Some(id)
    }

    fn project_matte(&mut self, scene: &Scene, mask_node_id: &str, previous: Option<&crate::seams::RenderedMask>) -> Option<crate::seams::MatteSource> {
        let membership = self.scope.membership(scene);
        let document_context = membership.document_context;
        let retained = previous.and_then(|m| Some((m, m.projection.as_ref()?)))
            .filter(|(m, projection)| projection.current(scene, m));
        let (ancestors, inputs, mut document, projection) = if let Some((m, projection)) = retained {
            let ancestors = projection.ancestors.iter().map(|&r| Some(scene.row(r)?.id().to_owned())).collect::<Option<Vec<_>>>()?;
            let sources = projection.sources.iter().map(|&r| Some(scene.row(r)?.id())).collect::<Option<_>>()?;
            (ancestors, Some(MaskInputs { sources, outside_clips: Vec::new() }), projection.snapshot(scene, m)?, Some(projection.clone()))
        } else {
            let ancestors = scene.transform_parent_chain(mask_node_id);
            let inputs = MaskInputs::read(scene, mask_node_id, &ancestors, membership);
            let projected = inputs.as_ref().and_then(|reads| reads.document(scene, mask_node_id, &ancestors, membership));
            let projection = projected.as_ref().and_then(|(doc, pruned)| MatteProjection::compile(scene, doc, pruned, inputs.as_ref()?, &ancestors))
                .map(std::sync::Arc::new);
            let mut doc = projected.map(|(doc, _)| doc).unwrap_or_else(|| scene.doc().mask_snapshot());
            for node in &mut doc.nodes {
                if ancestors.iter().any(|id| id == node.id()) { strip_matte_ancestor(node); }
            }
            (ancestors, inputs, doc, projection)
        };
        for node in &mut document.nodes {
            if node.node_type() == "group" && node.str("clipMaskNodeId") == Some(mask_node_id) {
                // The capture draws the source itself. A second owner can
                // otherwise hide it globally even after its parents are stripped.
                node.fields_mut().remove("clipMaskNodeId");
            }
        }
        let document = std::sync::Arc::new(document);
        let measure = |capture_scene: &Scene| {
            let mut paint_bindings = Vec::new();
            let isolate = std::collections::HashSet::from([mask_node_id]);
            let mut bounds: Option<(f64, f64, f64, f64)> = None;
            let mut camera_modes = Vec::new();
            let mut lists: Vec<_> = capture_scene.doc().pages.iter()
                .map(|page| {
                    if inputs.is_none() {
                        return moda_scene::display_list::build_display_list(capture_scene, page.id());
                    }
                    let mut mode = [false; 3];
                    let list = moda_scene::display_list::build_page_list(capture_scene, page.id(), true, |node| {
                        observe_camera_mode(capture_scene, node, &mut mode);
                    });
                    camera_modes.push(mode);
                    list
                })
                .collect();
            lists.push(moda_scene::display_list::build_display_list_for_canvas(capture_scene));
            if inputs.is_some() && capture_scene.is_freeform() {
                let mut mode = [false; 3];
                for id in capture_scene.flattened_z_order_for_canvas() {
                    if let Some(node) = capture_scene.effective_node(&id) { observe_camera_mode(capture_scene, node, &mut mode); }
                }
                camera_modes.push(mode);
            }
            for item in lists.iter().flat_map(|list| &list.items) {
                if !capture_scene.is_node_isolated(&item.node_id, &isolate) {
                    continue;
                }
                if let Some(node) = capture_scene.effective_node(&item.node_id).filter(|node| node.node_type() == "blend") {
                    if let moda_scene::blend::BlendExpansion::Paths { page_index, nodes } = moda_scene::blend::expand_blend_node(
                        capture_scene, node, &|source| crate::frame::blend_shape_to_abs_points(capture_scene, source),
                    ) {
                        let (px, py) = page_index.map_or((0.0, 0.0), |index| capture_scene.page_position(index));
                        for step in nodes {
                            let geometry = mask_geometry_positions(&step, Some(capture_scene));
                            if let Some([x0, y0, x1, y1]) = crate::geometry_bounds::positions_bounds(&geometry.positions) {
                                bounds = union_aabb(bounds, Some((x0 + px, y0 + py, x1 - x0, y1 - y0)));
                            }
                        }
                    }
                    continue;
                }
                if let Some(node) = capture_scene.effective_node(&item.node_id).filter(|node| node.node_type() == "richtext") {
                    match crate::text_draw::host_text_batch(node).map(|batch| batch.and_then(|batch| {
                        paint_bindings.extend(batch.paint_bindings().copied());
                        batch.local_bounds()
                    })) {
                        Ok(Some([x0, y0, x1, y1])) => {
                            if let Some(m) = capture_scene.node_canvas_affine(node.id()) {
                                let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                                    .map(|(x, y)| (m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f));
                                let lo_x = corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                                let lo_y = corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                                let hi_x = corners.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                                let hi_y = corners.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                                bounds = union_aabb(bounds, Some((lo_x, lo_y, hi_x - lo_x, hi_y - lo_y)));
                                continue;
                            }
                        }
                        Err(error) => { self.dropped.push(format!("mask {mask_node_id}: {error:#}")); return None; }
                        Ok(None) => {}
                    }
                }
                let visual = crate::cull::item_visual_bounds(capture_scene, item);
                let candidate = if visual.iter().all(|value| value.is_finite()) {
                    Some((visual[0], visual[1], visual[2] - visual[0], visual[3] - visual[1]))
                } else {
                    item.bounds_canvas.as_ref().map(|rect| (rect.x, rect.y, rect.width, rect.height))
                };
                bounds = union_aabb(bounds, candidate);
                if !visual.iter().all(|value| value.is_finite()) {
                    if let Some(node) = capture_scene.effective_node(&item.node_id) {
                        let geometry = mask_geometry_positions(node, Some(capture_scene));
                        bounds = union_aabb(bounds, positions_canvas_aabb(capture_scene, node, &geometry.positions));
                    }
                }
            }
            let (bx, by, bw, bh) = bounds.unwrap_or((0.0, 0.0, 1.0, 1.0));
            // Capture on the canvas pixel grid. Fractional viewports round their texture dimensions
            // upward, then rescale the glyph coverage when sampled back into the mask atlas.
            let (right, bottom) = ((bx + bw).ceil(), (by + bh).ceil());
            let (bx, by) = (bx.floor(), by.floor());
            let bw = (right - bx).max(1.0);
            let bh = (bottom - by).max(1.0);
            let source_fingerprint = match &inputs {
                Some(reads) => fingerprint_rows(scene, reads.sources.iter().copied()),
                None => rendered_mask_fingerprint(scene, mask_node_id),
            };
            let cache_key = inputs.as_ref().and_then(|reads| {
                use std::hash::{Hash, Hasher};
                let mut key = rustc_hash::FxHasher::default();
                document_context.hash(&mut key);
                for id in &ancestors {
                    crate::residency::node_hashes_in(scene, scene.effective_node(id)?).full.hash(&mut key);
                }
                source_fingerprint.hash(&mut key);
                reads.outside_clips.hash(&mut key);
                camera_modes.hash(&mut key);
                Some(key.finish())
            });
            // The same isolated source rows that own this capture key supply its
            // program bindings. Unbounded sources retain the full document.
            let mut publications = std::collections::BTreeSet::new();
            for row in &document.nodes {
                if inputs.as_ref().is_some_and(|reads| !reads.sources.contains(row.id())) { continue; }
                let Some(node) = capture_scene.effective_node(row.id()) else { continue };
                let fills = moda_scene::paint::node_fills_shared(node);
                let strokes = moda_scene::paint::node_strokes_shared(node);
                for paint in fills.iter().map(|f| &f.paint).chain(strokes.iter().map(|s| &s.paint)) {
                    match paint {
                        moda_scene::paint::Paint::Program(binding) => paint_bindings.push(*binding),
                        moda_scene::paint::Paint::Image(image) => {
                            if inputs.is_some() || capture_scene.is_node_isolated(row.id(), &isolate) {
                                publications.extend(image.src.iter().filter(|s| s.starts_with(PIXEL_SINK_SRC_PREFIX)).cloned());
                            }
                        }
                        _ => {}
                    }
                }
            }
            let mut rows = Vec::new();
            if let Some(reads) = inputs.filter(|_| cache_key.is_some()) {
                for id in reads.sources.into_iter().chain(ancestors.iter().map(String::as_str)) {
                    rows.push(scene.row_of(id)?);
                }
                rows.sort_unstable();
                rows.dedup();
            }
            Some(([bx, by, bw, bh], source_fingerprint, cache_key, paint_bindings, publications, rows))
        };
        let (bounds, source_fingerprint, cache_key, paint_bindings, publications, rows) =
            MatteProjection::with_camera(projection.as_deref(), &document, measure).ok()??;
        let named_source = scene.effective_node(mask_node_id).and_then(|n| n.json_field("vorkMaskSource")?.as_u64())
            .zip(scene.node_canvas_affine(mask_node_id)).map(|(id, a)| (id, [a.a, a.b, a.c, a.d, a.e, a.f].map(f64::to_bits)));
        Some(crate::seams::MatteSource {
            named_source, publications,
            document, node_id: mask_node_id.to_owned(), source_fingerprint,
            cache_key, paint_bindings, rows, projection, projected_at: scene.stamps().clock(), bounds,
        })
    }
}

/// Page layout and root membership stand for the lifetime of the parent topology.
fn document_context(scene: &Scene) -> u64 {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    h.write(b"rendered-mask");
    let doc = scene.doc();
    h.write(&moda_scene::value::to_vec(&(
        &doc.canvas_root_node_ids, &doc.layout_mode, &doc.grid_columns,
    )).expect("mask capture document inputs"));
    for page in &doc.pages {
        h.write(&moda_scene::value::to_vec(&page.0).expect("mask capture page"));
    }
    h.finish()
}

fn rendered_mask_fingerprint(scene: &Scene, mask_node_id: &str) -> u64 {
    let mut pending = vec![mask_node_id.to_string()];
    let mut sources = std::collections::BTreeSet::new();
    while let Some(node_id) = pending.pop() {
        if !sources.insert(node_id.clone()) {
            continue;
        }
        for children in [scene.children_by_parent().get(&node_id), scene.transient_by_parent().get(&node_id)].into_iter().flatten() {
            pending.extend(children.iter().cloned());
        }
        if let Some(node) = scene.effective_node(&node_id) {
            pending.extend(node.str("clipMaskNodeId").filter(|id| !id.is_empty()).map(str::to_owned));
            if node.node_type() == "blend" {
                pending.extend(moda_scene::blend::dependency_ids(node).into_iter().map(str::to_string));
            }
        }
    }
    fingerprint_rows(scene, sources.iter().map(String::as_str))
}

fn fingerprint_rows<'a>(scene: &Scene, sources: impl Iterator<Item = &'a str>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut fingerprint = rustc_hash::FxHasher::default();
    fingerprint.write(&moda_scene::value::to_vec(&&scene.doc().config.raw).expect("mask document inputs"));
    for node_id in sources {
        node_id.hash(&mut fingerprint);
        if let Some(node) = scene.effective_node(&node_id) {
            crate::residency::node_hashes_in(scene, node).full.hash(&mut fingerprint);
        }
        if let Some(transform) = scene.node_canvas_affine(&node_id) {
            for value in [transform.a, transform.b, transform.c, transform.d, transform.e, transform.f] {
                value.to_bits().hash(&mut fingerprint);
            }
        }
    }
    fingerprint.finish()
}

fn is_mask_owner(node: &RawNode) -> bool {
    (node.node_type() == "group" && node.truthy("clipMaskNodeId"))
        || (node.node_type() == "container" && node.truthy("clipContent"))
}

/// What owns a mask context: a clipping group or frame (by id), or a layer clipped to the layer below (its base's
/// alpha; `Scene::clip_below_base`).
#[derive(Debug, Clone)]
enum MaskOwner {
    Clip(String),
    Below { clipped: String, base: String },
}

impl MaskOwner {
    /// The mask table key: the owner's id, or the base's (consecutive clipped layers share one mask).
    fn key(&self) -> String {
        match self {
            MaskOwner::Clip(id) => id.clone(),
            MaskOwner::Below { base, .. } => format!("clip-below:{base}"),
        }
    }

    /// Where the walk goes on past this owner: above a clipping group (its own clip below included), or above a
    /// clipped layer's own clip.
    fn continue_from(&self) -> (String, bool) {
        match self {
            MaskOwner::Clip(id) => (id.clone(), true),
            MaskOwner::Below { clipped, .. } => (clipped.clone(), false),
        }
    }
}

/// The nearest mask owner of `start`: its own clip to the layer below (when `include_self`), else walking its
/// parents (through transient hosts), a clipping group or frame, or a parent clipped to the layer below.
fn next_mask_owner(scene: &Scene, start: &str, include_self: bool) -> Option<MaskOwner> {
    if include_self {
        if let Some(base) = scene.clip_below_base(start) {
            return Some(MaskOwner::Below { clipped: start.to_string(), base: base.clone() });
        }
    }
    let mut cursor = start;
    let mut visited = moda_scene::scene::SeenIds::default();
    while let Some(parent_id) = scene
        .group_parent_of(cursor)
        .or_else(|| scene.transient_parent_of().get(cursor))
        .map(String::as_str)
    {
        if !visited.insert(parent_id) {
            break; // cycle guard
        }
        // Transient groups (an envelope's bent content, E8.17) own masks too.
        if scene.canonical_or_transient(parent_id).is_some_and(is_mask_owner) {
            return Some(MaskOwner::Clip(parent_id.to_string()));
        }
        if let Some(base) = scene.clip_below_base(parent_id) {
            return Some(MaskOwner::Below { clipped: parent_id.to_string(), base: base.clone() });
        }
        cursor = parent_id;
    }
    None
}

/// The canvas-space box a `clipContent` container clips its descendants to, as
/// `[min_x, min_y, max_x, max_y]`, or `None` when `node` is not a clipping
/// container. Every descendant paint is limited to it: bodies sample the
/// container's R8 mask, whose coverage is 0 outside this box (the texture spans
/// exactly `node_canvas_aabb`), and text / shadows / strokes take the effective
/// page clip, which `effective_page_clip` intersects with the same box.
pub fn container_clip_aabb(scene: &Scene, node: &RawNode) -> Option<[f64; 4]> {
    if node.node_type() != "container" || !node.truthy("clipContent") {
        return None;
    }
    // A degenerate box builds no mask (`build_mask` returns None) and the children
    // draw unclipped, so it bounds nothing.
    let (x, y, w, h) = node_canvas_aabb(scene, node)?;
    (x.is_finite() && y.is_finite() && w > 0.0 && h > 0.0 && w.is_finite() && h.is_finite())
        .then_some([x, y, x + w, y + h])
}

/// Whether a `clipContent` container's clip changes nothing for `node`: the container clips to its plain box (square
/// corners, axis-aligned, undistorted) and `node` paints only inside its own box (a fill-only shape: no visible
/// stroke, effect, fill/stroke effect, distort or label text), which lies within the container's. Such a node
/// skips the container's R8 mask and its box in the page clip. Both cut at the box's edge (the mask anti-aliased,
/// the page clip stepped), so on a fractional edge they cut into the node's own anti-aliased edge a second time:
/// two frames that abut at x = 333.33, each filled to its edge, left a light seam between them.
fn container_clip_is_redundant(scene: &Scene, container: &RawNode, node_id: &str) -> bool {
    const EPS: f64 = 1e-3;
    let Some([cx0, cy0, cx1, cy1]) = container_clip_aabb(scene, container) else {
        return false;
    };
    let square = moda_scene::shape_outline::expand_corner_radii(container.json_field("cornerRadius"))
        .iter()
        .all(|r| *r <= 1e-6);
    let axis_aligned = scene
        .node_canvas_affine(container.id())
        .is_some_and(|a| a.b.abs() <= 1e-9 && a.c.abs() <= 1e-9);
    if !square || !axis_aligned || crate::paint::node_distort(container).is_some() {
        return false;
    }
    let Some(node) = scene.effective_node(node_id) else {
        return false;
    };
    // Qualify the source shape, not its derived rendering path: booleans and
    // other composite nodes can resolve to paths but still need their clips.
    let fill_only = scene.canonical_or_transient(node_id).is_some_and(|source| {
        matches!(
            source.node_type(),
            "rectangle" | "ellipse" | "polygon" | "star" | "path" | "container"
        )
    }) && !moda_scene::paint::strokes_visibly(node)
        && !moda_scene::effect::node_effects_json(node)
            .iter()
            .any(moda_scene::effect::is_visible_json)
        && !crate::paint::layers::has_entry_effects(node)
        && crate::paint::node_distort(node).is_none()
        && node.str("textContent").is_none_or(str::is_empty);
    if !fill_only {
        return false;
    }
    node_canvas_aabb(scene, node).is_some_and(|(x, y, w, h)| {
        [x, y, w, h].iter().all(|v| v.is_finite())
            && x >= cx0 - EPS
            && y >= cy0 - EPS
            && x + w <= cx1 + EPS
            && y + h <= cy1 + EPS
    })
}

/// `Scene.getNodeBoundsCanvas` for mask nodes: transformed AABB of the
/// node-local box (w/h shapes) or the path's rendered outline. Distort-warped
/// GEOMETRY nodes use the warped local quad's AABB — their
/// coverage geometry warps, so the texture must cover the warped extent.
/// Richtext keeps the unwarped AABB (its coverage is the unwarped Degraded
/// raster — texture bounds must match the coverage lane).
fn node_canvas_aabb(scene: &Scene, node: &RawNode) -> Option<(f64, f64, f64, f64)> {
    let affine = scene.node_canvas_affine(node.id())?;
    // Richtext mask sources are EXCLUDED from the warped AABB: their coverage
    // is the UNWARPED Degraded raster quad (the accepted Degraded-
    // lane gap, see render_coverage), so the texture bounds must match that
    // unwarped coverage — a warped (contracting) AABB would crop the clip.
    if node.node_type() != "richtext" {
        if let Some(d) = crate::paint::node_distort(node) {
            // Map each warped local corner through the affine, THEN take the
            // AABB (matching `backdrop/plan.rs`). Taking the local AABB first
            // and transforming it would over-approximate under rotation.
            let apply = |x: f64, y: f64| {
                (
                    affine.a * x + affine.c * y + affine.e,
                    affine.b * x + affine.d * y + affine.f,
                )
            };
            let corners = [
                apply(d.corners[0].x, d.corners[0].y),
                apply(d.corners[1].x, d.corners[1].y),
                apply(d.corners[2].x, d.corners[2].y),
                apply(d.corners[3].x, d.corners[3].y),
            ];
            let min_x = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
            let max_x = corners
                .iter()
                .map(|c| c.0)
                .fold(f64::NEG_INFINITY, f64::max);
            let min_y = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
            let max_y = corners
                .iter()
                .map(|c| c.1)
                .fold(f64::NEG_INFINITY, f64::max);
            return Some((min_x, min_y, max_x - min_x, max_y - min_y));
        }
    }
    let local: (f64, f64, f64, f64) = if node.node_type() == "path" {
        local_path_box(node)?
    } else {
        let w = node.f64("width")?;
        let h = node.f64("height")?;
        (0.0, 0.0, w, h)
    };
    let (x0, y0, x1, y1) = transform::transformed_aabb(local, affine);
    Some((x0, y0, x1 - x0, y1 - y0))
}

fn local_path_box(node: &RawNode) -> Option<(f64, f64, f64, f64)> {
    let b = tess::drawn_node_path_bounds(node)?;
    Some((b.min_x, b.min_y, b.max_x - b.min_x, b.max_y - b.min_y))
}

/// Coverage geometry of a mask node. `fill_dropped` is the fail-closed
/// refusal of any part's fill (a non-finite coordinate, lyon's vertex cap);
/// `positions` then still holds whatever stroke bands tessellated, which
/// `build_mask` discards — a refused mask covers nothing.
#[derive(Default)]
struct MaskGeometry {
    stroke_uv: Vec<f32>,
    positions: Vec<f32>,
    /// This node kind has no outline implementation and uses its box.
    box_fallback: bool,
    /// Per-vertex kind, parallel to `positions` pairs: 0 fill, 1 stroke band
    /// (the tessellator's `vertex_types`). Empty when unknown.
    vertex_types: Vec<f32>,
    /// The path's geometric bounds `[x0, y0, x1, y1]` (what gradients span,
    /// `paint::gradient_box`), when the node is a path-like shape.
    path_bounds: Option<[f64; 4]>,
    fill_dropped: Option<String>,
    stroke_dropped: Option<String>,
    /// A tolerated degradation to report (`PlanWarnings::skipped`).
    note: Option<String>,
}

/// Canvas AABB `(x, y, w, h)` of node-local mask positions.
fn positions_canvas_aabb(
    scene: &Scene,
    node: &RawNode,
    positions: &[f32],
) -> Option<(f64, f64, f64, f64)> {
    let affine = scene.node_canvas_affine(node.id())?;
    let (mut x0, mut y0, mut x1, mut y1) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for p in positions.chunks_exact(2) {
        let (x, y) = (p[0] as f64, p[1] as f64);
        let (cx, cy) = (
            affine.a * x + affine.c * y + affine.e,
            affine.b * x + affine.d * y + affine.f,
        );
        x0 = x0.min(cx);
        y0 = y0.min(cy);
        x1 = x1.max(cx);
        y1 = y1.max(cy);
    }
    (x0 <= x1 && y0 <= y1).then(|| (x0, y0, x1 - x0, y1 - y0))
}

fn union_aabb(
    a: Option<(f64, f64, f64, f64)>,
    b: Option<(f64, f64, f64, f64)>,
) -> Option<(f64, f64, f64, f64)> {
    match (a, b) {
        (Some(a), Some(b)) => {
            let (x0, y0) = (a.0.min(b.0), a.1.min(b.1));
            let (x1, y1) = ((a.0 + a.2).max(b.0 + b.2), (a.1 + a.3).max(b.1 + b.3));
            Some((x0, y0, x1 - x0, y1 - y0))
        }
        (a, b) => a.or(b),
    }
}

/// Mask node → tessellated coverage positions (fill + stroke vertices) in
/// node-local space — `renderCoverage`'s geometry branch via the same
/// shape→path converters (`tessellatePathNodeForMask`).
fn mask_geometry_positions(node: &RawNode, scene: Option<&Scene>) -> MaskGeometry {
    // Masks outline the same stroke the canvas draws: same miter limit.
    tess::with_miter_limit(node.miter_limit(), || {
        mask_geometry_positions_inner(node, scene)
    })
}

fn mask_geometry_positions_inner(node: &RawNode, scene: Option<&Scene>) -> MaskGeometry {
    // Brush plan (#107): an art / scatter / pattern stroke masks with its
    // placed artwork (plus the path's own fill), as it draws.

    let w = node.f64("width").unwrap_or(0.0);
    let h = node.f64("height").unwrap_or(0.0);
    // Line masks tessellate per part: no arrows → the integrated line path
    // (`convertLineToPathNode`); any arrow → body + arrowhead paths, all
    // positions concatenated. Each part carries its own strokeWidth/cap/join
    // (arrow fills tessellate with strokeWidth 0); strokeAlign defaults to
    // center.
    if node.node_type() == "line" {
        use tess::line_to_path as ltp;
        let mut spec = ltp::LineSpec::from_json(|k| node.json_field(k));
        let dash = spec.dash.take();
        let parts = ltp::line_parts(&spec);
        let parameterized = tess::stroke_param::needs_stroke_uv(node);
        let reference = parameterized.then(|| crate::frame::line_stroke_centerline(&parts));
        let trim = tess::curve_quality::trim_params_from_node(node);
        let dash_offset = moda_scene::paint::node_stroke_style(node).dash_offset.unwrap_or(0.0);
        let mut result = MaskGeometry::default();
        for part in &parts {
            if part.kind == ltp::LinePartKind::Body {
                result.path_bounds = tess::path_bounds(&part.cmds);
            }
            let mut geometry = crate::frame::tessellate_line_part(
                part, trim, dash.as_deref(), dash_offset, parameterized);
            let is_fill = part.kind == ltp::LinePartKind::ArrowFill;
            let split = geometry.vertex_types.partition_point(|&kind| kind < 0.5);
            if is_fill {
                geometry.positions.truncate(2 * split);
                geometry.vertex_types.truncate(split);
            } else {
                geometry.positions.drain(..2 * split);
                geometry.vertex_types.drain(..split);
            }
            let dropped = if is_fill { geometry.fill_dropped.take() } else { geometry.stroke_dropped.take() };
            result.stroke_dropped = result.stroke_dropped.or(dropped);
            // Arrow fills also use the line's stroke paint and its coordinates.
            geometry.vertex_types.fill(1.0);
            if let Some(line) = &reference {
                if let Some(projected) = tess::stroke_param::stroke_uv(&geometry, line, true) {
                    geometry = projected;
                }
                result.stroke_uv.extend_from_slice(&geometry.stroke_uv);
            }
            result.vertex_types.extend_from_slice(&geometry.vertex_types);
            result.positions.extend_from_slice(&geometry.positions);
        }
        return result;
    }
    if node.node_type() == "path" {
        let cmds = tess::path_cmds_for_node(node);
        let style = moda_scene::paint::node_stroke_style(node);
        let scale = scene
            .and_then(|s| s.node_canvas_affine(moda_scene::scene::paint_transform_id(node)))
            .map_or(1.0, |a| tess::curve_quality::affine_max_scale(&a));
        let _node_scale = tess::curve_quality::enter_node_scale(scale);
        let geometry = tess::tessellate_body(
            node,
            &cmds,
            node.path_closure(),
            crate::paint::painted_stroke_width(node),
            pt::fill_rule_from_str(node.str("fillRule")),
            &style,
        );
        return MaskGeometry {
            positions: geometry.positions.clone(),
            stroke_uv: geometry.stroke_uv.clone(),
            vertex_types: geometry.vertex_types.clone(),
            path_bounds: tess::path_bounds(&cmds),
            fill_dropped: geometry.fill_dropped.clone(),
            stroke_dropped: geometry.stroke_dropped.clone(),
            ..Default::default()
        };
    }
    let cmds = match node.node_type() {
        "rectangle" => shape_to_path::rect_outline_cmds(w, h, node.json_field("cornerRadius"), node.json_field("cornerSmoothing"), node.json_field("cornerStyle")),
        "container" => shape_to_path::rect_outline_cmds(w, h, node.json_field("cornerRadius"), node.json_field("cornerSmoothing"), node.json_field("cornerStyle")),
        "ellipse" => shape_to_path::ellipse_to_path_cmds(
            w,
            h,
            node.f64("startAngle"),
            node.f64("sweepAngle"),
            node.f64("innerRadiusRatio"),
        ),
        // M2 converters, same cmds as the render path (frame.rs body arms):
        // `convertStarToPathNode` / `convertPolygonToPathNode` with center
        // (w/2, h/2), rotation 0, `cornerRadius || 0`.
        "star" => tess::shape_paths::star_to_path_cmds(
            w,
            h,
            node.f64("numPoints").unwrap_or(f64::NAN),
            node.f64("innerRadiusRatio"),
            node.f64("cornerRadius")
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
        ),
        "polygon" => tess::shape_paths::polygon_to_path_cmds(
            w,
            h,
            node.f64("sides").unwrap_or(f64::NAN),
            node.f64("cornerRadius")
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
        ),
        // Remaining types (image/blend/table/...) have no geometry arm in the
        // browser either (`renderCoverage`'s if-chain falls through with
        // empty vertices) — the full-quad fallback IS production behavior.
        _ => {
            return MaskGeometry {
                positions: Vec::new(),
                box_fallback: true,
                fill_dropped: None,
                ..Default::default()
            }
        }
    };
    // A distort-warped mask source clips to the WARPED silhouette —
    // the same pre-warp the render path applies (frame.rs build_body_item). On
    // warp fallback the unwarped cmds stay while the texture AABB above is
    // warped (a contracting warp then under-covers the unwarped geometry) —
    // acceptable: only sub-3-point degenerate outlines can decline.
    let cmds = match crate::paint::node_distort(node) {
        Some(d) => tess::shape_paths::warp_path_cmds(&cmds, &d.local).unwrap_or(cmds),
        None => cmds,
    };
    // Mask coverage matches the painted silhouette: an unpainted stroke emits no
    // band in the body lane, so it must not widen the mask either.
    let stroke_width = crate::paint::painted_stroke_width(node);
    let style = moda_scene::paint::node_stroke_style(node);

    let geometry = tess::tessellate_combined(
        &cmds,
        stroke_width,
        true,
        pt::line_cap_from_str(style.cap.as_deref()),
        pt::line_join_from_str(style.join.as_deref()),
        pt::fill_rule_from_str(node.str("fillRule")),
        pt::stroke_align_from_str(style.align.as_deref()),
    );
    MaskGeometry {
        positions: geometry.positions,
        vertex_types: geometry.vertex_types,
        path_bounds: tess::path_bounds(&cmds),
        fill_dropped: geometry.fill_dropped,
        ..Default::default()
    }
}

/// Store-backed image paints use the ordinary pattern sampler, including its mip chain
/// and working-colour conversion. Capture that drawn mask just as for a group of paints.
fn mask_reads_store_image(node: &RawNode) -> bool {
    use moda_scene::paint as sp;
    let stored = |paint: &sp::Paint| {
        let sp::Paint::Image(image) = paint else { return false };
        image.src.as_deref().is_some_and(|src| !src.starts_with("data:")
            && !src.starts_with(PIXEL_SINK_SRC_PREFIX)
            && moda_assets::engine_seam::resolve_loaded(src).is_some())
    };
    sp::node_fills(node).iter().any(|f| sp::evaluates(&f.paint, f.visible, f.opacity) && stored(&f.paint))
        || sp::node_strokes(node).iter().any(|s| sp::evaluates(&s.paint, s.visible, s.opacity) && s.width > 0. && stored(&s.paint))
}

/// Line gradients use the visible line renderer's stroke coordinates, including
/// the body bounds for box gradients and the centreline for along/across modes.
fn gradient_line_matte(node: &RawNode) -> bool {
    use moda_scene::paint::{evaluates, node_strokes_shared, Paint};
    let strokes = node_strokes_shared(node);
    let mut visible = strokes.iter().filter(|s| s.width > 0. && evaluates(&s.paint, s.visible, s.opacity));
    let gradient = |paint: &Paint| matches!(paint, Paint::Linear(_) | Paint::Radial(_) | Paint::Diamond(_));
    let mut found = false;
    for stroke in &mut visible {
        // Programmed line strokes are evaluated by the coverage path.
        if matches!(stroke.paint, Paint::Program(_)) { return false; }
        found |= gradient(&stroke.paint);
    }
    found
}

/// One solid or programmable fill or stroke can compute its colour on the coverage triangles.
/// Reducing that paint to luminance is then the luminance of the shape's picture in whatever encoding the
/// engine blends in: the picture is that colour, converted there and back. Several layers blend in the
/// engine's encoding before they are reduced; a gradient's picture is interpolated in its own space, which the
/// coverage shader's gradient does not model; and text, an image or a shader is a picture of its own.
fn one_color_layer(node: &RawNode) -> bool {
    use moda_scene::paint as sp;
    if node.node_type() == "richtext" {
        return false;
    }
    let authored = |paint: &sp::Paint| matches!(paint, sp::Paint::Solid(_) | sp::Paint::Program(_));
    let fills: Vec<sp::Fill> = if node.node_type() == "line" {
        Vec::new()
    } else {
        sp::node_fills(node).into_iter().filter(|f| sp::evaluates(&f.paint, f.visible, f.opacity)).collect()
    };
    let strokes: Vec<sp::Stroke> =
        sp::node_strokes(node).into_iter().filter(|s| sp::evaluates(&s.paint, s.visible, s.opacity) && s.width > 0.0).collect();
    fills.len() + strokes.len() <= 1
        && fills.iter().all(|fill| authored(&fill.paint))
        && strokes.iter().all(|stroke| authored(&stroke.paint))
}

/// An alpha or luminance mask's coverage draws (E7.18): every visible fill
/// layer on the node's fill geometry, bottom to top, then every visible
/// stroke layer on its stroke band, each as a clone of the node carrying just
/// that layer (as the body lanes draw a paint stack, `paint::layers`). Blend
/// modes are ignored: source-over of the layers' alpha is the stack's alpha
/// whatever the modes (luminance composites the colours source-over too).
struct LayerDraws {
    positions: Vec<f32>,
    draws: Vec<MaskDraw>,
    image: Option<MaskImage>,
    fill_dropped: Option<String>,
    strokes_dropped: Vec<String>,
    notes: Vec<String>,
}

impl LayerDraws {
    fn push(&mut self, positions: &[f32], mut paint: MaskPaint, stroke: bool) {
        if positions.is_empty() {
            return;
        }
        let stroke_once = stroke && match &paint {
            MaskPaint::Solid(c) => c[3] < 1.,
            MaskPaint::Gradient { opacity, stops, .. } => *opacity < 1. || stops.iter().any(|stop| stop[4] < 1.),
            MaskPaint::Program { .. } | MaskPaint::Source { .. } => true,
        };
        let first = (self.positions.len() / 2) as u32;
        match &mut paint {
            MaskPaint::Program { stroke_uv, .. } if !stroke_uv.is_empty() => {
                append_reversed_triangles(&mut self.positions, positions);
                std::sync::Arc::make_mut(stroke_uv).as_chunks_mut::<6>().0.reverse();
            }
            _ => self.positions.extend_from_slice(positions),
        }
        self.draws.push(MaskDraw {
            first,
            stroke_once,
            count: (positions.len() / 2) as u32,
            paint,
        });
    }
}

fn paint_layer_draws(scene: &Scene, node: &RawNode, node_opacity: f32) -> LayerDraws {
    use moda_scene::paint as sp;
    let mut out = LayerDraws {
        positions: Vec::new(),
        draws: Vec::new(),
        image: None,
        fill_dropped: None,
        strokes_dropped: Vec::new(),
        notes: Vec::new(),
    };
    let layer_opacity = |o: Option<f64>| o.unwrap_or(1.0).clamp(0.0, 1.0) as f32;
    // A line has strokes only (its arrowheads fill with the stroke paint).
    let fills: Vec<sp::Fill> = if node.node_type() == "line" {
        Vec::new()
    } else {
        sp::node_fills(node)
            .into_iter()
            .filter(|f| sp::evaluates(&f.paint, f.visible, f.opacity))
            .collect()
    };
    let strokes: Vec<sp::Stroke> = sp::node_strokes(node)
        .into_iter()
        .filter(|s| sp::evaluates(&s.paint, s.visible, s.opacity) && s.width > 0.0)
        .collect();
    let fill_stroke_width = crate::paint::painted_stroke_width(node);
    // The mask has one source texture: the topmost image fill samples it.
    let image_layer = fills
        .iter()
        .rposition(|f| matches!(f.paint, sp::Paint::Image(_)));
    for (i, fill) in fills.iter().enumerate() {
        let mut m = node.fields().clone();
        sp::set_fills(&mut m, vec![fill.clone()]);
        sp::clear_strokes(&mut m);
        let g = mask_geometry_positions(&node.with_fields(m), Some(scene));
        if g.fill_dropped.is_some() {
            out.fill_dropped = g.fill_dropped;
            return out;
        }
        let opacity = node_opacity * layer_opacity(fill.opacity);
        let paint = match &fill.paint {
            sp::Paint::Image(img) if Some(i) == image_layer => match image_mask_source(node, img) {
                Some(src) => {
                    out.image = Some(src);
                    MaskPaint::Source { opacity }
                }
                None => {
                    out.notes.push(
                        "image fill masks as opaque (a tiled, distorted or undecoded image)".into(),
                    );
                    MaskPaint::Solid([1.0, 1.0, 1.0, opacity])
                }
            },
            paint => layer_paint(paint, opacity, &g, false, fill_stroke_width, &mut out.notes),
        };
        out.push(&g.positions, paint, false);
    }
    for stroke in &strokes {
        let mut m = node.fields().clone();
        sp::set_fills(&mut m, Vec::new());
        sp::set_strokes(&mut m, vec![stroke.clone()]);
        let g = mask_geometry_positions(&node.with_fields(m), Some(scene));
        if let Some(why) = &g.stroke_dropped {
            out.strokes_dropped.push(why.clone());
        }
        // The clone's geometry is fill + stroke band: keep the band.
        let band: Vec<f32> = if g.vertex_types.len() * 2 == g.positions.len() {
            g.positions
                .chunks_exact(6)
                .zip(g.vertex_types.chunks_exact(3))
                .filter(|(_, t)| t.iter().all(|t| *t == 1.0))
                .flat_map(|(tri, _)| tri.iter().copied())
                .collect()
        } else {
            g.positions.clone()
        };
        let opacity = node_opacity * layer_opacity(stroke.opacity);
        let paint = layer_paint(&stroke.paint, opacity, &g, true, stroke.width, &mut out.notes);
        out.push(&band, paint, true);
    }
    out
}

/// A fill or stroke layer's paint as a coverage paint, alpha × `opacity`.
/// Gradients span the path's geometric bounds, as they draw
/// (`paint::gradient_box`). Paints a mask can't evaluate (a non-top image,
/// video, shaders) mask as opaque, with a note.
fn layer_paint(
    paint: &moda_scene::paint::Paint,
    opacity: f32,
    g: &MaskGeometry,
    stroke: bool,
    stroke_width: f64,
    notes: &mut Vec<String>,
) -> MaskPaint {
    use moda_scene::paint::Paint;
    match paint {
        Paint::Program(binding) => {
            let bounds = g.path_bounds.map_or([0.; 4], |[x, y, right, bottom]|
                [x as f32, y as f32, (right-x) as f32, (bottom-y) as f32]);
            let stroke_uv = if stroke && binding.stroke_uv {
                g.stroke_uv.chunks_exact(6).zip(g.vertex_types.chunks_exact(3))
                    .filter(|(_, types)| types.iter().all(|t| *t == 1.))
                    .flat_map(|(triangle, _)| triangle.iter().copied()).collect()
            } else { Default::default() };
            MaskPaint::Program { body: crate::seams::ProgramBody { binding: *binding, bounds, stroke }, opacity, stroke_uv }
        }
        Paint::Solid(_) => {
            let c = crate::paint::gradient::solid_fill_color(Some(paint));
            MaskPaint::Solid([c.r as f32, c.g as f32, c.b as f32, c.a as f32 * opacity])
        }
        Paint::Linear(_) | Paint::Radial(_) | Paint::Conic(_) | Paint::Diamond(_) => {
            let gp = crate::paint::gradient::fill_gradient_paint(Some(paint), false);
            MaskPaint::Gradient {
                fill_type: gp.fill_type,
                start: gp.gradient_start,
                end: gp.gradient_end,
                rotation: gp.gradient_rotation,
                stops: gp.gradient_stops,
                bounds: crate::paint::gradient_box(
                    g.path_bounds,
                    stroke_width,
                    positions_local_box(&g.positions),
                ),
                opacity,
            }
        }
        other => {
            let kind = match other {
                Paint::Image(_) => "image",
                Paint::Video(_) => "video",

                _ => "shader",
            };
            notes.push(format!("{kind} paint masks as opaque"));
            MaskPaint::Solid([1.0, 1.0, 1.0, opacity])
        }
    }
}

/// Node-local `[x, y, w, h]` of positions (zeros when empty).
fn positions_local_box(positions: &[f32]) -> [f32; 4] {
    let (mut x0, mut y0, mut x1, mut y1) = (
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    for p in positions.chunks_exact(2) {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    if x0 > x1 || y0 > y1 {
        return [0.0; 4];
    }
    [x0, y0, x1 - x0, y1 - y0]
}

/// `getImageMaskSrc` + `computeImagePlacement` + decode, for an alpha or
/// luminance mask's topmost image fill (E7.18: a vector mask ignores the
/// image). Decodes `data:` URIs inline and resolves preloaded assets through
/// `moda-assets`; unresolved textures mask as an opaque fill over the geometry.
/// Distort-capable nodes fall back to geometric coverage rather than sampling
/// the unwarped image mask.
///   by geometry instead of by image alpha. It follows THIS gate's distort
///   rule, since this is the primary engine.
/// The src scheme of a pixel sink's image (an image the pixel graph hands back to the stack through the installed
/// asset store); a mask samples its alpha (see [`image_mask_source`]).
pub const PIXEL_SINK_SRC_PREFIX: &str = "moda-pixel-sink://";

fn image_mask_source(node: &RawNode, image: &moda_scene::paint::ImagePaint) -> Option<MaskImage> {
    if matches!(node.node_type(), "container" | "richtext") {
        return None;
    }
    let src = image.src.as_deref()?;
    if image.placement.mode() == "tile" {
        return None;
    }
    // A valid distort falls back to geometry coverage (which IS
    // warped, see mask_geometry_positions) — the image-mask placement math
    // cannot represent the warp. An invalid distort renders unwarped
    // everywhere, so it keeps the image-mask path, consistently.
    if crate::paint::node_distort(node).is_some() {
        return None;
    }
    // A pixel sink's image (an image rectangle the size of its domain): its
    // pixels are in the installed asset store, and a layer clipped to or masked
    // by it follows its drawn alpha (e.g. a blurred base clips softly), not the
    // bounding rectangle.
    if src.starts_with(PIXEL_SINK_SRC_PREFIX) {
        let publication = crate::external_texture::published_asset(src);
        let frame_slot = publication.is_some();
        let resolved = publication.or_else(|| moda_assets::engine_seam::resolve(src))?;
        if resolved.state != moda_assets::ImageFillState::Loaded {
            return None;
        }
        // Its pixels on the heap, or (a 3D unit kept on the GPU) its registered texture.
        let (rgba, surface) = match resolved.pixels {
            moda_assets::engine_seam::ResolvedPixels::Heap(rgba) => (rgba, None),
            moda_assets::engine_seam::ResolvedPixels::Capture { .. }
                if frame_slot || crate::external_texture::capture_texture(src).is_some() =>
                (Default::default(), Some(src.to_string())),
            _ => return None,
        };
        let (w, h) = (resolved.width, resolved.height);
        let (fx, fy) = resolved.scale_factor;
        let placement = image.placement.resolve(
            moda_scene::paint::node_image_box(node).unwrap_or([0.0; 4]),
            Some((w as f64 / fx, h as f64 / fy)),
        );
        return Some(MaskImage {
            rgba,
            width: w,
            height: h,
            offset: [placement.offset.0 as f32, placement.offset.1 as f32],
            dims: [w.max(1) as f32, h.max(1) as f32],
            scale: [(placement.scale.0 / fx) as f32, (placement.scale.1 / fy) as f32],
            rotation_rad: placement.rotation.to_radians() as f32,
            surface,
            rendered: None,
        });
    }
    let (rgba, w, h) = decode_data_uri(src).ok()?;

    // The scale mode resolved against the node's box (Fill / Fit re-fit live).
    let placement = image.placement.resolve(
        moda_scene::paint::node_image_box(node).unwrap_or([0.0; 4]),
        Some((w as f64, h as f64)),
    );
    let offset = [placement.offset.0 as f32, placement.offset.1 as f32];
    let scale = [placement.scale.0 as f32, placement.scale.1 as f32];
    let rotation_rad = placement.rotation.to_radians() as f32;

    Some(MaskImage {
        rgba: rgba.into(),
        width: w,
        height: h,
        offset,
        // Texture dims from the DECODED image (textureManager
        // getTextureDimensions), min 1; scaleFactor 1 for raster sources.
        dims: [w.max(1) as f32, h.max(1) as f32],
        scale,
        rotation_rad,
        surface: None,
        rendered: None,
    })
}

fn decode_data_uri(src: &str) -> Result<(Vec<u8>, u32, u32)> {
    let (_, bytes) = moda_assets::source::decode_data_uri(src)?;
    let img = image::load_from_memory(&bytes).context("image decode")?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok((rgba.into_raw(), w, h))
}

/// M4d: build the text-alpha mask source for a richtext mask node — the
/// native analogue of `getStandaloneTextureForMask` (raster + the node's
/// canvas position as `originCanvas`).
///
/// Q-104 (amended): the BROWSER always rasterizes the Canvas2D texture for
/// masks under every engine flag (`getStandaloneTextureForMask` is Canvas2D
/// unconditionally) — but natively that Canvas2D stand-in was the cosmic-text
/// Degraded raster, whose letterforms measurably deviate from Chromium's
/// (IoU 0.605 vs the browser golden on `masks/text-alpha`) AND from the
/// native vector lane the SAME node takes as visible text (IoU 0.65
/// mask-vs-visible). That self-inconsistency is a true quality gap, so under
/// the GA vector engine (`vector_masks`, from `opts.text_engine`) the raster
/// is now built from the exact vector glyph outlines
/// (`moda_text::vector::render_mask_raster`) at the same texture geometry
/// (Degraded `canvas_logical_size` sizing and the Q-68 top-left anchor
/// unchanged); ANY vector decline falls back to the Degraded
/// raster — byte-identical to the old behavior. msdf/hybrid engines keep the
/// pure Degraded raster (their comparison target is the default-config
/// golden). This function still never enters `text_draw::build_batch`.
fn text_mask_source(scene: &Scene, node: &RawNode, vector_masks: bool) -> Result<Option<MaskText>> {
    let mut spec = crate::text_draw::node_to_text_spec_in(scene, node);
    // The mask samples the HTML's per-run alphas, not the node's text fill (`moda_text::vector::render_mask_raster`
    // clears it the same way): the Degraded raster now draws `fill_override`, so the fallback below clears it too.
    spec.fill_override = None;
    if spec.html.is_empty() {
        // Empty HTML falls back to geometry/full-quad coverage, whereas
        // non-empty blank markup (e.g. "<p></p>") rasterizes to zero coverage
        // and hides the masked children.
        return Ok(None); // no content → geometry/full-quad coverage
    }
    #[cfg(test)]
    crate::test_fonts();
    let engine = moda_text::degraded::engine().map_err(|e| anyhow!("degraded engine: {e}"))?;
    let vector_raster = if vector_masks {
        vector_text_mask_raster(&spec, &engine)
    } else {
        None
    };
    let raster = match vector_raster {
        Some(r) => r,
        None => engine
            .render_node(&spec)
            .map_err(|e| anyhow!("degraded raster: {e}"))?,
    };
    let affine = scene
        .node_canvas_affine(node.id())
        .ok_or_else(|| anyhow!("no canvas affine"))?;
    let origin_canvas = [affine.e, affine.f - raster.pad_top];
    Ok(Some(MaskText {
        raster: std::sync::Arc::new(raster),
        origin_canvas,
    }))
}

/// Try the vector-lane mask raster; `None` = fall back to the Degraded
/// raster (missing vector store/host, sizing engine without fonts, or a
/// per-node decline from `render_mask_raster` — silhouette-affecting
/// features, non-vector-servable runs).
fn vector_text_mask_raster(
    spec: &moda_text::ops::TextNodeSpec,
    degraded: &moda_text::degraded::DegradedEngine,
) -> Option<moda_text::degraded::DegradedRaster> {
    let (store, host) = crate::text_draw::vector_store_and_host().ok()?;
    // `canvas_logical_size` shapes via cosmic-text and panics on an empty
    // fontdb; without degraded fonts the legacy path errors out anyway.
    if !degraded.has_fonts() {
        return None;
    }
    let (logical_w, logical_h) = degraded.canvas_logical_size(spec);
    match moda_text::vector::render_mask_raster(spec, logical_w, logical_h, &store, &host.catalog) {
        Ok(r) => Some(r),
        Err(_) => None,
    }
}

/// Intersect the plain page clip with the AABBs of ancestor RECTANGLE
/// group-mask nodes and clipping container bounds.
///
/// An empty intersection short-circuits the walk and returns `None`; callers
/// handle `None` differently:
/// - shape/line bodies keep the plain page clip; the R8 mask they sample still
///   produces the exact (empty) coverage;
/// - richtext draws nothing when the effective clip is empty (text does not
///   sample the R8 mask).
pub fn effective_page_clip(scene: &Scene, node_id: &str, base: [f32; 4]) -> Option<[f32; 4]> {
    effective_page_clip_until(scene, node_id, base, None)
}

/// [`effective_page_clip`] counting only the clipping ancestors up to and
/// including `stop` (a subtree capture's root: its descendants clip as they
/// do inside it, not by what clips the root).
pub fn effective_page_clip_until(
    scene: &Scene,
    node_id: &str,
    base: [f32; 4],
    stop: Option<&str>,
) -> Option<[f32; 4]> {
    let mut current = [
        base[0] as f64,
        base[1] as f64,
        base[2] as f64,
        base[3] as f64,
    ];
    let mut cursor = node_id;
    let mut visited = moda_scene::scene::SeenIds::default();
    // Step THROUGH transient hosts (see mask_ref_for_node).
    while let Some(parent_id) = scene
        .group_parent_of(cursor)
        .or_else(|| scene.transient_parent_of().get(cursor))
        .map(String::as_str)
    {
        if !visited.insert(parent_id) {
            break; // cycle guard — corrupt parent data must not hang the renderer
        }
        let Some(parent) = scene.canonical_or_transient(parent_id) else {
            cursor = parent_id;
            continue;
        };
        let rect: Option<(f64, f64, f64, f64)> =
            if parent.node_type() == "group" && parent.truthy("clipMaskNodeId") {
                parent
                    .str("clipMaskNodeId")
                    .and_then(|mid| scene.effective_node(mid))
                    // A stroked mask reaches past its box (E7.18 masks with
                    // the stroke): no box hint then.
                    .filter(|m| m.node_type() == "rectangle" && !moda_scene::paint::strokes_visibly(m)
                        && !m.truthy("maskInvert") && m.f64("maskFeather").unwrap_or(0.0) <= 0.0
                        && !crate::layer_blur::plan::needs_layer_capture(m)
                        && !crate::effects::shadow::has_drop_shadow_quad(m))
                    .and_then(|m| node_canvas_aabb(scene, m))
            } else if parent.node_type() == "container"
                && parent.truthy("clipContent")
                && !container_clip_is_redundant(scene, parent, node_id)
            {
                node_canvas_aabb(scene, parent)
            } else {
                None
            };
        if let Some((mx, my, mw, mh)) = rect {
            match intersect_rect(current, [mx, my, mw, mh]) {
                Some(r) => current = r,
                None => return None, // production: computeEffectivePageClip → null
            }
        }
        if stop == Some(parent_id) {
            break;
        }
        cursor = parent_id;
    }
    Some([
        current[0] as f32,
        current[1] as f32,
        current[2] as f32,
        current[3] as f32,
    ])
}

/// Whether a clip-mask group above `node_id` clips by more than the box
/// [`effective_page_clip`] takes from it (#2148). Text binds no R8 mask, so the
/// effective clip is all that clips it: exact for a mask that covers its box
/// fully and nothing else (an unstroked, square-cornered, axis-aligned
/// rectangle, opaque in its mask type), and missing every other mask (a path,
/// an ellipse, a rounded or rotated rectangle, a translucent or luminance one).
pub fn has_non_box_clip_mask(scene: &Scene, node_id: &str) -> bool {
    let mut cursor = node_id;
    let mut visited = moda_scene::scene::SeenIds::default();
    while let Some(parent_id) = scene
        .group_parent_of(cursor)
        .or_else(|| scene.transient_parent_of().get(cursor))
        .map(String::as_str)
    {
        if !visited.insert(parent_id) {
            break; // cycle guard
        }
        if let Some(mid) = scene
            .canonical_or_transient(parent_id)
            .filter(|p| p.node_type() == "group" && p.truthy("clipMaskNodeId"))
            .and_then(|p| p.str("clipMaskNodeId"))
        {
            if !scene.effective_node(mid).is_some_and(|m| clip_mask_is_box(scene, m)) {
                return true;
            }
        }
        cursor = parent_id;
    }
    false
}

/// Whether a text body can consume this mask as an ordinary box clip.
pub(crate) fn clip_mask_is_box(scene: &Scene, m: &RawNode) -> bool {
    const EPS: f64 = 1e-6;
    if m.node_type() != "rectangle"
        || m.truthy("maskInvert")
        || m.f64("maskFeather").unwrap_or(0.0) > 0.0
        || moda_scene::paint::strokes_visibly(m)
        || crate::layer_blur::plan::needs_layer_capture(m)
        || crate::effects::shadow::has_drop_shadow_quad(m)
        || moda_scene::shape_outline::expand_corner_radii(m.json_field("cornerRadius"))
            .iter()
            .any(|r| *r > EPS)
        || scene
            .node_canvas_affine(m.id())
            .is_none_or(|a| a.b.abs() > EPS || a.c.abs() > EPS)
    {
        return false;
    }
    match MaskType::from_node_value(m.str("maskType")) {
        MaskType::Vector => true,
        MaskType::Luminance => false,
        MaskType::Alpha => {
            m.f64("opacity").unwrap_or(1.0) >= 1.0
                && moda_scene::paint::node_fills_shared(m).iter().any(|f| {
                    f.visible != Some(false)
                        && f.opacity.unwrap_or(1.0) >= 1.0
                        && matches!(f.paint, moda_scene::paint::Paint::Solid(_))
                        && crate::paint::gradient::solid_fill_color(Some(&f.paint)).a >= 1.0
                })
        }
    }
}

/// The rounded corners of the innermost rounded clipping frame (`container`
/// with `clipContent` and a corner radius) above `node_id`, in canvas space —
/// what a quad clipped only to [`effective_page_clip`]'s box would still
/// paint outside of. `None` when no clipping frame above is rounded, or the
/// innermost rounded one is rotated or sheared (then its box is all the quad
/// is clipped to). Smoothed corners (`cornerSmoothing`) are taken as circular.
pub fn clip_rounded_rect(scene: &Scene, node_id: &str) -> Option<crate::seams::ClipRRect> {
    clip_rounded_rect_until(scene, node_id, None)
}

/// [`clip_rounded_rect`] counting only the clipping frames up to and including `stop` (a capture's root: what
/// it holds is clipped as inside it, [`effective_page_clip_until`]'s twin).
pub fn clip_rounded_rect_until(scene: &Scene, node_id: &str, stop: Option<&str>) -> Option<crate::seams::ClipRRect> {
    const EPS: f64 = 1e-6;
    let mut cursor = node_id;
    let mut visited = moda_scene::scene::SeenIds::default();
    while let Some(parent_id) = scene
        .group_parent_of(cursor)
        .or_else(|| scene.transient_parent_of().get(cursor))
        .map(String::as_str)
    {
        if !visited.insert(parent_id) {
            break;
        }
        if let Some(parent) = scene
            .node(parent_id)
            .filter(|p| p.node_type() == "container" && p.truthy("clipContent"))
        {
            let w = parent.f64("width").unwrap_or(0.0);
            let h = parent.f64("height").unwrap_or(0.0);
            let radii = moda_scene::shape_outline::normalize_rounded_rect_radii(
                w,
                h,
                parent.json_field("cornerRadius"),
            );
            if radii.iter().any(|r| *r > EPS) {
                let a = scene.node_canvas_affine(parent_id)?;
                if a.b.abs() > EPS || a.c.abs() > EPS {
                    return None;
                }
                let (x, y, bw, bh) = node_canvas_aabb(scene, parent)?;
                let (sx, sy) = (a.a.abs(), a.d.abs());
                // Mirrored axes swap which corner lands where.
                let [mut tl, mut tr, mut br, mut bl] = radii;
                if a.a < 0.0 {
                    (tl, tr, br, bl) = (tr, tl, bl, br);
                }
                if a.d < 0.0 {
                    (tl, tr, br, bl) = (bl, br, tr, tl);
                }
                let s = sx.min(sy);
                return Some(crate::seams::ClipRRect {
                    rect: [x as f32, y as f32, bw as f32, bh as f32],
                    radii: [tl, tr, br, bl].map(|r| (r * s) as f32),
                });
            }
        }
        if stop == Some(parent_id) {
            break;
        }
        cursor = parent_id;
    }
    None
}

/// Table cell text overflow: narrow an already-effective clip to the
/// node's OWN canvas AABB, but ONLY for a node carrying a truthy
/// `clipTextToBounds`.
///
/// Richtext is otherwise deliberately NOT clipped to its own rect (see
/// `build_richtext_item`'s doc) — overflowing text is a designed affordance on
/// a free-standing text node. Table CELLS are the exception: a cell's text must
/// not bleed into its neighbours, so `expand_table_node` sets the flag on every
/// cell's richtext content node and the renderer clips there.
///
/// No flag ⇒ `Some(clip)` verbatim.
///
/// Note on rotation: the clip is an axis-aligned box, so it is loose under
/// rotation — a rotated cell clips to the AABB of its rotated box, not the box
/// itself, and glyphs can still show in the corner slack. This matches
/// container `clipContent` and group rect masks in `effective_page_clip` above
/// (which take `node_canvas_aabb` too). Tight rotated clipping would need the
/// R8 coverage-mask path, which the text pipelines do not bind.
///
/// Note on distort / outside stroke: `node_canvas_aabb` deliberately keeps
/// richtext unwarped and does not expand for outside strokes;
/// `expand_table_node` sets neither `distort` nor a stroke on a cell's content
/// node.
pub fn clip_to_node_box(scene: &Scene, node: &RawNode, clip: [f32; 4]) -> Option<[f32; 4]> {
    if !node.truthy("clipTextToBounds") {
        return Some(clip);
    }
    // A node with no resolvable affine/box cannot narrow anything; keep the
    // incoming clip rather than blanking the text, so a malformed node degrades
    // to the (pre-flag) unclipped draw instead of disappearing.
    let Some((bx, by, bw, bh)) = node_canvas_aabb(scene, node) else {
        return Some(clip);
    };
    // Same `intersect_rect` as `effective_page_clip`, so an empty/degenerate
    // intersection returns None with IDENTICAL semantics to the null-clip path
    // (Q-113): the caller consumes z and draws nothing.
    let r = intersect_rect(clip.map(|v| v as f64), [bx, by, bw, bh])?;
    Some(r.map(|v| v as f32))
}

/// Intersect two `[x, y, w, h]` rectangles; degenerate (zero-area)
/// intersections return `None`.
fn intersect_rect(a: [f64; 4], b: [f64; 4]) -> Option<[f64; 4]> {
    let x = a[0].max(b[0]);
    let y = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    if x2 <= x || y2 <= y {
        return None;
    }
    Some([x, y, x2 - x, y2 - y])
}

// ---------------------------------------------------------------------------
// Executor side (wgpu)
// ---------------------------------------------------------------------------

/// WGSL `Globals` byte size (`wgsl/mask-coverage.wgsl`: the mask's placement
/// and source, then the draw's paint, E7.18) and the per-draw slot stride.
const MASK_PROJECTION_OFFSET: usize = 224;
const MASK_PROGRAM_OFFSET: usize = MASK_PROJECTION_OFFSET + 16;
const MASK_GLOBALS_BYTE_SIZE: u64 = (MASK_PROGRAM_OFFSET + 16) as u64;
const MASK_GLOBALS_ALIGNMENT: u64 = 512;

/// Preferred mask coverage sample count, negotiated against the adapter.
pub const MASK_SAMPLE_COUNT: u32 = 4;

/// Where a coverage texture sits in canvas space and how many texels it has.
/// `origin` / `size` are the mask box snapped out to the texel grid (a texel
/// is `1 / scale` canvas units), so at an integer-aligned export the texels
/// line up with output pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoveragePlacement {
    pub origin: [f64; 2],
    pub size: [f64; 2],
    pub tex: [u32; 2],
    /// Texels per canvas unit.
    pub scale: f64,
}

mod budget;
pub(crate) use budget::{device_coverage_budget, CoverageRequest};
mod exact;
use exact::mandatory_coverage_bytes;
use exact::{coverage_attachment, MASK_BATCH_BYTES};

/// Side of a shared mask atlas target (texels): a live frame's small masks share one coverage pass per atlas.
const MASK_ATLAS_DIM: u32 = 2048;
/// Masks larger than this on a side get a pass (and target) of their own.
const MASK_ATLAS_MAX_SIDE: u32 = 1024;

thread_local! {
    static MASK_ATLAS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Shared mask atlas passes for live canvas frames rendered on this thread on (default) or off (every mask renders
/// in a pass of its own; A/Bs and tests, which run in parallel on threads of their own). Exports, thumbnails and
/// readbacks always render each mask on its own, exactly.
pub fn set_mask_atlas_enabled(on: bool) {
    MASK_ATLAS.with(|c| c.set(on));
}

fn mask_atlas_enabled() -> bool {
    MASK_ATLAS.with(std::cell::Cell::get)
}

/// Each mask's nesting level among the masks rendered this frame (`of`, by slot), and the level count: a mask
/// composes its ancestor's coverage, so an ancestor rendered the same frame sits a level below.
struct MaskLevels {
    of: Vec<usize>,
    count: usize,
}

fn mask_levels(masks: &[MaskPlan], to_render: &[usize]) -> MaskLevels {
    let mut slot_of: HashMap<usize, usize> = HashMap::new();
    let mut of = vec![0usize; to_render.len()];
    for (slot, &i) in to_render.iter().enumerate() {
        if let Some(&a_slot) = masks[i].ancestor.and_then(|a| slot_of.get(&a)) {
            of[slot] = of[a_slot] + 1;
        }
        slot_of.insert(i, slot);
    }
    let count = of.iter().max().map_or(0, |m| m + 1);
    MaskLevels { of, count }
}

/// One shared atlas target: its level, used size and the masks (slots) drawn into it.
struct MaskAtlasTarget {
    level: usize,
    size: [u32; 2],
    slots: Vec<usize>,
    layers: u32,
}

/// Where each mask (slot) sits in an atlas (`None`: rendered on its own), and the atlases.
struct MaskAtlasPacking {
    spot: Vec<Option<[u32; 2]>>,
    atlases: Vec<MaskAtlasTarget>,
}

/// Shelf-pack each level's masks into `dim`-sided atlases (in slot order; a mask over `MASK_ATLAS_MAX_SIDE` on a
/// side renders on its own). Rects never overlap, so each mask's texels are its alone. `on: false` packs nothing.
fn pack_mask_atlases(levels: &MaskLevels, sizes: &[[u32; 2]], dim: u32, on: bool) -> MaskAtlasPacking {
    let mut spot = vec![None; sizes.len()];
    let mut atlases: Vec<MaskAtlasTarget> = Vec::new();
    if !on {
        return MaskAtlasPacking { spot, atlases };
    }
    let max_side = MASK_ATLAS_MAX_SIDE.min(dim);
    for level in 0..levels.count {
        let mut current: Option<usize> = None;
        let (mut x, mut y, mut shelf) = (0u32, 0u32, 0u32);
        for slot in (0..sizes.len()).filter(|&s| levels.of[s] == level) {
            let [w, h] = sizes[slot];
            if w > max_side || h > max_side || w == 0 || h == 0 {
                continue;
            }
            if current.is_some() && x + w > dim {
                x = 0;
                y += shelf;
                shelf = 0;
            }
            if current.is_none() || y + h > dim {
                atlases.push(MaskAtlasTarget { level, size: [0, 0], slots: Vec::new(), layers: 1 });
                current = Some(atlases.len() - 1);
                (x, y, shelf) = (0, 0, 0);
            }
            let a = &mut atlases[current.expect("an atlas")];
            spot[slot] = Some([x, y]);
            a.slots.push(slot);
            a.size = [a.size[0].max(x + w), a.size[1].max(y + h)];
            x += w;
            shelf = shelf.max(h);
        }
    }
    // An atlas of one mask saves nothing: that mask renders on its own.
    for a in atlases.iter_mut().filter(|a| a.slots.len() < 2) {
        for &slot in &a.slots {
            spot[slot] = None;
        }
        a.slots.clear();
    }
    atlases.retain(|a| !a.slots.is_empty());
    MaskAtlasPacking { spot, atlases }
}

/// Ancestors precede children. A white texel represents the child's entire
/// box only when its ancestor also supplies white throughout that box.
fn full_rect_masks(masks: &[MaskPlan], projection: [f64; 4]) -> Vec<bool> {
    let mut full = Vec::with_capacity(masks.len());
    for mask in masks {
        full.push(is_full_rect(mask, projection) && mask.ancestor.is_none_or(|a|
            full.get(a) == Some(&true) && box_contains(&masks[a], mask)));
    }
    full
}

/// Shared geometry for coverage allocation and pixel rendering. Ancestors precede their children.
pub(crate) fn coverage_layout(
    masks: &[MaskPlan],
    px_scale: f64,
    projection: [f32; 4],
    coverage_projection: [f64; 4],
    max_dim: u32,
) -> Result<(Vec<bool>, Vec<CoveragePlacement>)> {
    let scale = coverage_scale(px_scale);
    let full_rect = full_rect_masks(masks, coverage_projection);
    let mut placements = Vec::with_capacity(masks.len());
    for (i, m) in masks.iter().enumerate() {
        // A full-rect mask binds the 1×1 white texture over exactly its box.
        let placement = if full_rect[i] {
            CoveragePlacement {
                origin: m.origin,
                size: m.size,
                tex: [1, 1],
                scale: 1.0,
            }
        } else {
            // The source is already rasterized. Its coverage must use the same
            // canvas-to-pixel grid. Recovering scale from the f32 clip-space
            // projection can promote e.g. 48/48 just above one, which rebuilds
            // a 2x mask and filters its edge again on the way back.
            let scale = if m.reads_group_publication() {
                let [sx, sy, ..] = projection;
                coverage_scale(f64::from(sx.abs().max(sy.abs())))
            } else {
                scale
            };
            match m.visible_grid {
                Some(grid) => grid,
                None => coverage_placement(m.origin, m.size, scale, max_dim)
                    .with_context(|| format!("mask {}", m.owner_node_id))?,
            }
        };
        placements.push(placement);
    }
    Ok((full_rect, placements))
}

/// Mask coverage passes per command buffer when a frame renders many masks ([`MaskAtlas`] build).
const MASK_PASSES_PER_SUBMIT: usize = 128;
#[cfg(test)]
thread_local! { static MASK_CHUNK: std::cell::Cell<usize> = const { std::cell::Cell::new(MASK_PASSES_PER_SUBMIT) }; }

#[cfg(test)]
pub(crate) fn with_mask_passes_per_submit<T>(limit: usize, work: impl FnOnce() -> T) -> T {
    struct Restore(usize);
    impl Drop for Restore { fn drop(&mut self) { MASK_CHUNK.set(self.0); } }
    let _restore = Restore(MASK_CHUNK.replace(limit.max(1)));
    work()
}

pub fn coverage_scale(px_scale: f64) -> f64 {
    if !px_scale.is_finite() || px_scale <= 0.0 {
        return 1.0;
    }
    px_scale.log2().ceil().max(-4.0).exp2()
}

/// Snap the requested window outwards while preserving its projected density.
pub fn coverage_placement(
    origin: [f64; 2],
    size: [f64; 2],
    scale: f64,
    max_dim: u32,
) -> Result<CoveragePlacement> {
    anyhow::ensure!(
        scale.is_finite() && scale > 0.,
        "mask coverage scale must be finite and positive"
    );
    let mut grid = CoveragePlacement {
        origin,
        size,
        tex: [1; 2],
        scale,
    };
    for i in 0..2 {
        let lo = (origin[i] * scale).floor();
        let hi = ((origin[i] + size[i]) * scale).ceil();
        anyhow::ensure!(
            lo.is_finite() && hi.is_finite(),
            "mask coordinates exceed the coverage grid's precision"
        );
        let width = (hi - lo).max(1.);
        anyhow::ensure!(
            width <= f64::from(max_dim),
            "mask binding needs {width} texels on axis {i}, device side is {max_dim}"
        );
        grid.origin[i] = lo / scale;
        grid.size[i] = width / scale;
        grid.tex[i] = width as u32;
    }
    Ok(grid)
}

/// Crop only where the complete mask cannot fit a sampled texture. The coverage relative
/// to the original geometry and the rendered source's UVs stay on the same canvas grid.
pub(crate) fn visible_masks(
    masks: &[MaskPlan],
    view: [f64; 4],
    pixel_scale: f64,
    coverage_projection: [f64; 4],
    device_side: u32,
) -> Result<Option<Vec<MaskPlan>>> {
    let scale = coverage_scale(pixel_scale);
    let mut cropped: Option<Vec<MaskPlan>> = None;
    let full = full_rect_masks(masks, coverage_projection);
    for (i, m) in masks.iter().enumerate() {
        if full[i] || m.visible_grid.is_some()
            || coverage_placement(m.origin, m.size, scale, device_side).is_ok()
        {
            continue;
        }
        // A filtered texel can read past the visible window. Keep that surround
        // and a texel for bilinear sampling when the geometry ends beyond it.
        let pad = 1.5 * m.feather + 2. / pixel_scale;
        let mut origin = [0.; 2];
        let mut size = [0.; 2];
        for k in 0..2 {
            let end = m.origin[k] + m.size[k];
            origin[k] = (view[k] - pad).clamp(m.origin[k], end);
            let hi = (view[k] + view[k + 2] + pad).clamp(origin[k], end);
            size[k] = hi - origin[k];
        }
        let grid = coverage_placement(origin,size,scale,device_side)
            .or_else(|_| coverage_placement(origin,size,pixel_scale,device_side))
            .with_context(|| format!("visible mask {} including its feather halo", m.owner_node_id))?;
        let mask = &mut cropped.get_or_insert_with(|| masks.to_vec())[i];
        mask.visible_grid = Some(grid);
        if let Some(image) = mask.image.as_mut().filter(|img| img.rendered.is_some()) {
            for k in 0..2 {
                image.offset[k] += (grid.origin[k] - mask.origin[k]) as f32;
                image.dims[k] = grid.size[k] as f32;
            }
            mask.origin = grid.origin;
            mask.size = grid.size;
        }
    }
    Ok(cropped)
}

/// One output core and the larger input rectangle needed by its separable feather.
#[derive(Clone, Copy)]
struct MaskTile {
    grid: CoveragePlacement,
    source: [u32; 2],
    dest: [u32; 2],
    size: [u32; 2],
}

#[derive(Clone, Copy)]
pub(crate) struct MaskTiles {
    grid: CoveragePlacement,
    halo: u32,
    stride: [u32; 2],
}

pub(crate) fn mask_tiles(
    grid: CoveragePlacement,
    feather: f64,
    side: u32,
    device_side: u32,
) -> MaskTiles {
    let halo = if feather > 0. {
        ((1.5 * feather * grid.scale).ceil() as u32).saturating_add(1)
    } else {
        0
    };
    let side = side
        .max(halo.saturating_mul(4).saturating_add(1))
        .min(device_side);
    let core = side.saturating_sub(2u32.saturating_mul(halo)).max(1);
    MaskTiles {
        grid,
        halo,
        stride: grid.tex.map(|n| if n <= side { n } else { core }),
    }
}

impl MaskTiles {
    fn len(self)->usize {
        self.grid.tex[0].div_ceil(self.stride[0]) as usize * self.grid.tex[1].div_ceil(self.stride[1]) as usize
    }
    fn tile(self, index: usize) -> MaskTile {
        let Self { grid, halo, stride } = self;
        let columns = grid.tex[0].div_ceil(stride[0]) as usize;
        let dest = [(index % columns) as u32 * stride[0], (index / columns) as u32 * stride[1]];
        let end = std::array::from_fn::<_, 2, _>(|i| dest[i].saturating_add(stride[i]).min(grid.tex[i]));
        let lo = dest.map(|v| v.saturating_sub(halo));
        let hi = std::array::from_fn::<_, 2, _>(|i| end[i].saturating_add(halo).min(grid.tex[i]));
        let tex = [hi[0] - lo[0], hi[1] - lo[1]];
        MaskTile {
            grid: CoveragePlacement {
                origin: std::array::from_fn(|i| grid.origin[i] + f64::from(lo[i]) / grid.scale),
                size: tex.map(|n| f64::from(n) / grid.scale), tex, scale: grid.scale,
            },
            source: [dest[0] - lo[0], dest[1] - lo[1]], dest, size: [end[0] - dest[0], end[1] - dest[1]],
        }
    }

    /// Only the outside cores and their neighbours can have clipped halos.
    /// On a split axis the stride is larger than the halo.
    fn attachment_sizes(self) -> impl Iterator<Item = [u32; 2]> {
        let [nx, ny] = std::array::from_fn(|i| self.grid.tex[i].div_ceil(self.stride[i]) as usize);
        let edges = |n: usize| [0, 1.min(n - 1), n.saturating_sub(2), n - 1];
        edges(ny).into_iter().flat_map(move |y| {
            edges(nx).into_iter().map(move |x| self.tile(y * nx + x).grid.tex)
        })
    }

    #[cfg(test)]
    fn iter(self) -> impl Iterator<Item = MaskTile> {
        (0..self.len()).map(move |i| self.tile(i))
    }
}

/// XY pairs packed directly into mapped device buffers. Page boundaries fall
/// between triangles, and the source slices remain borrowed during upload.
struct MaskVertices {
    pages: Vec<wgpu::Buffer>,
    per_page: u64,
}
impl MaskVertices {
    fn upload(device: &wgpu::Device, label: &str, slices: &[&[f32]]) -> Result<Self> {
        let per_page = device.limits().max_buffer_size / 24 * 3;
        let mut total = 0u64;
        for slice in slices {
            anyhow::ensure!(
                slice.len() % 6 == 0,
                "mask triangle stream has a partial triangle"
            );
            total = total
                .checked_add((slice.len() / 2) as u64)
                .context("mask vertex address overflow")?;
        }
        let mut pages = Vec::new();
        let mut input = slices.iter().copied().filter(|s| !s.is_empty());
        let mut current = input.next().unwrap_or(&[]);
        for page in 0..total.div_ceil(per_page) {
            let count = (total - page * per_page).min(per_page);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: count * 8,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: true,
            });
            let mut mapped = buffer.slice(..).get_mapped_range_mut();
            let mut written = 0;
            while written < count as usize * 2 {
                let n = current.len().min(count as usize * 2 - written);
                mapped
                    .slice(written * 4..(written + n) * 4)
                    .copy_from_slice(bytemuck::cast_slice(&current[..n]));
                written += n;
                current = &current[n..];
                if current.is_empty() {
                    current = input.next().unwrap_or(&[]);
                }
            }
            drop(mapped);
            buffer.unmap();
            crate::gpu_profile::count_buffer_write(count as usize * 8);
            pages.push(buffer);
        }
        Ok(Self { pages, per_page })
    }

    fn bind(&self, pass: &mut wgpu::RenderPass<'_>, slot: u32, at: u64, count: u32) -> u32 {
        let page = &self.pages[(at / self.per_page) as usize];
        let offset = (at % self.per_page) * 8;
        let n = ((page.size() - offset) / 8).min(u64::from(count)) as u32;
        pass.set_vertex_buffer(slot, page.slice(offset..offset + u64::from(n) * 8));
        n
    }
}

/// GPU-side mask coverage textures + per-mask consumption bind groups.
pub struct MaskAtlas {
    /// One consumption bind group per `MaskPlan` (engine `mask_bgl` layout:
    /// 0 = linear clamp sampler, 1 = r8unorm view, 2 = MaskUniforms).
    bind_groups: Vec<(wgpu::BindGroup, wgpu::Texture)>,
    // This frame's own resources (not in a [`MaskCache`]), kept alive for the frame.
    _textures: Vec<wgpu::Texture>,
    _buffers: Vec<wgpu::Buffer>,
}

/// Retained mask resources across frames (the editor's camera lane; engine retained
/// mode). A mask's coverage is rendered in canvas space (the texture spans the mask
/// node's canvas AABB at the frame's power-of-two coverage scale, see
/// [`coverage_scale`]), so panning re-renders nothing and zooming re-renders a mask
/// only when the zoom crosses a power of two (the scale is part of the key).
///
/// - The coverage pipeline, samplers and 1×1 fallbacks are created once (a render
///   without a cache creates them per frame).
/// - A geometry mask (mode 0) is keyed by everything its texels depend on: texture
///   placement (scale and size), origin and size, model matrix, coverage vertices, and its ancestor's key.
///   Equal keys render equal textures, so a hit binds the stored texture.
/// - A FULL-RECT mask — an axis-aligned rectangle filling its own AABB, with no
///   ancestor or a full-rect ancestor whose box contains it — covers every texel at
///   1.0, so it needs no texture at all: it binds a shared 1×1 white texture with the
///   same origin / size. Sampling either gives exactly 1.0 inside the box, and the
///   consumer returns 0 outside it for both. This is the common frame clip (a screen,
///   a section, a hero band), and the big one: a 1440×1400 frame is a 2 MB texture.
/// - Text- and image-alpha masks (modes 1, 2) are not cached.
///
/// Entries not used by a frame are evicted, least recently used first, once the
/// cache holds more than [`MASK_CACHE_BUDGET_BYTES`] of textures; a single frame's
/// working set is never evicted during that frame.
pub struct MaskCache {
    layered_pipeline: Option<wgpu::RenderPipeline>,
    stroke_pipelines: Option<[wgpu::RenderPipeline; 3]>,
    samples: crate::device::MaskSampleCounts,
    working: Option<moda_shaders::WorkingColor>,
    pipeline: wgpu::RenderPipeline,
    linear_clamp: wgpu::Sampler,
    white_rgba_view: wgpu::TextureView,
    white_r8_view: wgpu::TextureView,
    _white: [wgpu::Texture; 2],
    entries: HashMap<u64, CachedMask>,
    tex_bytes: u64,
    tick: u64,
    /// The last atlas built for a plan (by identity) at a coverage scale, when every mask came from the cache: a
    /// frame of the same plan at the same scale (a pan) binds it again without keying every mask.
    memo: Option<(std::sync::Weak<crate::seams::CoveragePlan>, (u64, [u64; 4], Vec<Option<u64>>), Vec<(wgpu::BindGroup, wgpu::Texture)>)>,
    /// Counters for benches: masks served from the cache, rendered, and full-rect.
    pub hits: u64,
    pub renders: u64,
    pub full_rect: u64,
    /// Shared atlas passes (a live frame's small masks, several per pass).
    pub atlas_passes: u64,
}

struct CachedMask {
    /// Placement of the retained consumption binding, independent of local texel identity.
    origin: [f64; 2],
    /// `None` for a full-rect mask (binds the shared white texture).
    _texture: Option<wgpu::Texture>,
    view: wgpu::TextureView,
    _uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    bytes: u64,
    tick: u64,
    /// Rendered in a live frame's shared atlas (or composed from such an ancestor): it may differ from a mask
    /// rendered on its own by a few levels at its edge (the atlas viewport's offset changes the rasterizer's float
    /// rounding), so only live frames bind it; an exact frame (an export, a thumbnail, a readback) renders its own.
    approx: bool,
}

/// Retained mask-texture budget (see [`MaskCache`]).
pub const MASK_CACHE_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

impl MaskCache {
    /// `working`: the owning engine's working colour, which a rendered mask's picture is in.
    /// Use sample counts negotiated for this device by [`crate::device::SampleCounts::query`].
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, working: Option<&moda_shaders::WorkingColor>, samples: crate::device::SampleCounts) -> Result<MaskCache> {
        let samples = samples.masks();
        let pipeline = coverage_pipeline(device, working, None, None, samples.color)?;
        // One linear clamp sampler for the coverage source (textSampler), the
        // ancestor coverage (anti-aliased, possibly at another resolution) and
        // consumption (`bindMaskGroup` fallback/clamp sampler).
        let linear_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        // 1x1 white fallbacks (rgba8 text/image slot; r8 ancestor slot and full-rect masks).
        let white_rgba = upload_texture(
            device,
            queue,
            wgpu::TextureFormat::Rgba8Unorm,
            1,
            1,
            &[255, 255, 255, 255],
            4,
            "mask fallback text texture",
        );
        let white_r8 = upload_texture(
            device,
            queue,
            wgpu::TextureFormat::R8Unorm,
            1,
            1,
            &[255],
            1,
            "mask fallback ancestor texture",
        );
        Ok(MaskCache {
            layered_pipeline: None, stroke_pipelines: None, samples, working: working.copied(),
            pipeline,
            linear_clamp,
            white_rgba_view: white_rgba.create_view(&Default::default()),
            white_r8_view: white_r8.create_view(&Default::default()),
            _white: [white_rgba, white_r8],
            entries: HashMap::new(),
            tex_bytes: 0,
            tick: 0,
            memo: None,
            hits: 0,
            renders: 0,
            full_rect: 0,
            atlas_passes: 0,
        })
    }

    /// Resident texture bytes and entries.
    pub fn resident(&self) -> (u64, usize) {
        (self.tex_bytes, self.entries.len())
    }

    fn trim(&mut self) {
        if self.tex_bytes <= MASK_CACHE_BUDGET_BYTES {
            return;
        }
        let mut old: Vec<(u64, u64)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.tick != self.tick)
            .map(|(k, e)| (e.tick, *k))
            .collect();
        old.sort_unstable();
        for (_, k) in old {
            if self.tex_bytes <= MASK_CACHE_BUDGET_BYTES {
                break;
            }
            if let Some(e) = self.entries.remove(&k) {
                self.tex_bytes -= e.bytes;
            }
        }
    }
}

/// Whether `m` is a geometry mask that covers its whole texture: an axis-aligned
/// rectangle (two triangles) exactly spanning its canvas AABB.
fn is_full_rect(m: &MaskPlan, projection: [f64; 4]) -> bool {
    if m.needs_coverage_filter() { return false; }
    if m.mode != 0 || m.positions.len() != 12 || m.image.is_some() || m.text.is_some() {
        return false;
    }
    // One opaque draw over both triangles (E7.18: an alpha mask's paint may be
    // translucent or a gradient; a luminance mask's depends on the colour).
    let opaque = match m.draws.as_slice() {
        [MaskDraw {
            first: 0,
            count: 6,
            paint: MaskPaint::Solid(c),
            ..
        }] => c[3] >= 1.0 && (m.mask_type != MaskType::Luminance || c[..3].iter().all(|v| *v >= 1.0)),
        _ => false,
    };
    if !opaque {
        return false;
    }
    let mm = &m.model_matrix;
    // Column-major 2D affine: a = m[0], b = m[1], c = m[4], d = m[5], e = m[12], f = m[13].
    if mm[1] != 0.0 || mm[4] != 0.0 || mm[0] == 0.0 || mm[5] == 0.0 {
        return false;
    }
    let (a, d, e, f) = (mm[0] as f64, mm[5] as f64, mm[12] as f64, mm[13] as f64);
    let [left, top] = m.origin;
    let right = left + m.size[0];
    let bottom = top + m.size[1];
    let [sx, sy, tx, ty] = projection;
    if !(left < right && top < bottom && sx > 0.0 && sy > 0.0)
        || [(left, sx, tx), (right, sx, tx), (top, sy, ty), (bottom, sy, ty)]
            .into_iter().any(|(edge, scale, offset)| (edge * scale + offset).fract() != 0.0)
    {
        return false;
    }

    // Each triangle must have three distinct corners, with the two triangles
    // meeting on a diagonal. Comparing total area cannot prove that.
    let corners = [[left, top], [right, top], [left, bottom], [right, bottom]];
    let mut triangles = [0u8; 2];
    for (triangle, vertices) in triangles.iter_mut().zip(m.positions.chunks_exact(6)) {
        for v in vertices.chunks_exact(2) {
            let point = [a * f64::from(v[0]) + e, d * f64::from(v[1]) + f];
            let Some(corner) = corners.iter().position(|&p| p == point) else { return false };
            *triangle |= 1 << corner;
        }
    }
    triangles.iter().all(|t| t.count_ones() == 3)
        && matches!(triangles[0] & triangles[1], 0b1001 | 0b0110)
}

/// Whether `outer`'s canvas box contains `inner`'s.
fn box_contains(outer: &MaskPlan, inner: &MaskPlan) -> bool {
    outer.origin[0] <= inner.origin[0]
        && outer.origin[1] <= inner.origin[1]
        && outer.origin[0] + outer.size[0] >= inner.origin[0] + inner.size[0]
        && outer.origin[1] + outer.size[1] >= inner.origin[1] + inner.size[1]
}

/// Local coverage has no canvas-space consumers while it is drawn. Only
/// whole-pixel translations and integral coverage origins are normalized.
fn local_coverage(m: &MaskPlan, p: &CoveragePlacement) -> bool {
    m.mode == 0 && m.ancestor.is_none() && !m.invert && m.feather == 0.0
        && crate::layer_blur::translation::pixel_translation(&m.model_matrix)
        && p.scale >= 1.0
        && p.origin.iter().all(|v| v.is_finite() && v.fract() == 0.0 && v.abs() < 8_388_608.0)
        && m.draws.iter().all(|d| matches!(d.paint, MaskPaint::Solid(_)))
}

fn coverage_model(m: &MaskPlan, p: &CoveragePlacement) -> [f32; 16] {
    let mut model = m.model_matrix;
    if local_coverage(m, p) {
        for axis in 0..2 {
            model[12 + axis] = (model[12 + axis] as f64 - p.origin[axis]) as f32;
        }
    }
    model
}

impl MaskPlan {
    pub(crate) fn paint_bindings(&self) -> impl Iterator<Item = &moda_scene::paint::PathProgram> {
        let draws = self.draws.iter().filter_map(|d| match &d.paint {
            MaskPaint::Program { body, .. } => Some(&body.binding),
            _ => None,
        });
        draws.chain(self.image.iter().filter_map(|i| i.rendered.as_ref())
            .flat_map(|source| &source.paint_bindings))
    }
}

/// Cache key for a geometry mask's texels. Local coverage excludes absolute
/// placement; its consumption uniform is rebound when that placement changes.
/// `ancestor_key` includes ancestor placement (`None` = uncacheable ancestor).
fn content_key(
    m: &MaskPlan,
    full_rect: bool,
    ancestor_key: Option<Option<u64>>,
    placement: &CoveragePlacement, picture_projection: [f32; 4],
) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    if m.mode != 0 {
        return None;
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    if m.draws.iter().any(|d| matches!(d.paint, MaskPaint::Program { .. })) {
        picture_projection.map(f32::to_bits).hash(&mut h);
    }
    full_rect.hash(&mut h);
    if m.needs_coverage_filter() {
        m.invert.hash(&mut h);
        m.feather.to_bits().hash(&mut h);
    }
    let local = !full_rect && local_coverage(m, placement);
    local.hash(&mut h);
    for axis in 0..2 {
        let origin = m.origin[axis] - if local { placement.origin[axis] } else { 0.0 };
        origin.to_bits().hash(&mut h);
    }
    m.size[0].to_bits().hash(&mut h);
    m.size[1].to_bits().hash(&mut h);
    if !full_rect {
        match ancestor_key {
            None => 0u8.hash(&mut h),
            Some(Some(k)) => {
                1u8.hash(&mut h);
                k.hash(&mut h);
            }
            Some(None) => return None,
        }
        placement.tex.hash(&mut h);
        placement.scale.to_bits().hash(&mut h);
        if !local {
            placement.origin[0].to_bits().hash(&mut h);
            placement.origin[1].to_bits().hash(&mut h);
        }
        for v in &coverage_model(m, placement) {
            v.to_bits().hash(&mut h);
        }
        m.positions.len().hash(&mut h);
        for v in m.positions.iter() {
            v.to_bits().hash(&mut h);
        }
        // E7.18: the mask type and each draw's range and paint.
        (m.mask_type as u8).hash(&mut h);
        m.draws.len().hash(&mut h);
        for d in m.draws.iter() {
            d.first.hash(&mut h);
            d.count.hash(&mut h);
            d.stroke_once.hash(&mut h);
            hash_paint(&d.paint, &mut h);
        }
    }
    Some(h.finish())
}

fn hash_paint(p: &MaskPaint, h: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    let floats = |h: &mut dyn std::hash::Hasher, v: &[f32]| {
        for x in v {
            h.write_u32(x.to_bits());
        }
    };
    match p {
        MaskPaint::Program { body, opacity, stroke_uv } => {
            3u8.hash(h);
            body.binding.hash(h);
            floats(h, &body.bounds);
            floats(h, &[*opacity]);
            body.stroke.hash(h);
            floats(h, stroke_uv);
        }
        MaskPaint::Solid(c) => {
            0u8.hash(h);
            floats(h, c);
        }
        MaskPaint::Source { opacity } => {
            1u8.hash(h);
            floats(h, &[*opacity]);
        }
        MaskPaint::Gradient {
            fill_type,
            start,
            end,
            rotation,
            stops,
            bounds,
            opacity,
        } => {
            2u8.hash(h);
            floats(h, &[*fill_type, start[0], start[1], end[0], end[1], *rotation, *opacity]);
            stops.len().hash(h);
            floats(h, bounds);
            for st in stops.iter() {
                floats(h, st);
            }
        }
    }
}

pub(crate) type MaskProgramKey = (u32, bool, Option<StrokeStencil>);

impl MaskPlan {
    pub(crate) fn stroke_stencil(&self) -> bool {
        self.draws.iter().any(|d| d.stroke_once)
    }
}

#[derive(Default)]
pub struct MaskPrograms {
    pub(crate) picture_projection: [f32; 4],
    pub(crate) coverage_projection: [f64; 4],
    pub(crate) revisions: Vec<Option<u64>>,
    pub(crate) pipelines: std::sync::Arc<HashMap<MaskProgramKey, wgpu::RenderPipeline>>,
    pub(crate) inputs: Option<wgpu::BindGroup>,
}

impl MaskAtlas {
    pub fn is_empty(&self) -> bool {
        self.bind_groups.is_empty()
    }

    pub fn bind_group(&self, mask_id: u64) -> Option<&wgpu::BindGroup> {
        self.binding(mask_id).map(|(group, _)| group)
    }

    pub(crate) fn binding(&self, mask_id: u64) -> Option<&(wgpu::BindGroup, wgpu::Texture)> {
        self.bind_groups.get(mask_id as usize)
    }

    /// Build all coverage textures and record their render passes into
    /// `encoder` (the frame's command encoder, BEFORE the main pass —
    /// mirrors the production mask pre-pass). `mask_bgl` is the engine's
    /// path-pipeline mask bind group layout (group index 2). `px_scale` is the
    /// frame's canvas→pixel scale; coverage renders at [`coverage_scale`] of it,
    /// with the selected sample count. Nothing is retained: every mask renders into a fresh texture.
    pub fn build(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mask_bgl: &wgpu::BindGroupLayout,
        masks: &[MaskPlan],
        px_scale: f64,
        surfaces: &SurfaceViews, scratch: &crate::scratch::ScratchPool, programs: &MaskPrograms,
        working: Option<&moda_shaders::WorkingColor>,
        samples: crate::device::SampleCounts,
    ) -> Result<MaskAtlas> {
        if masks.is_empty() {
            return Ok(MaskAtlas::empty());
        }
        let mut local = MaskCache::new(device, queue, working, samples)?;
        Self::build_inner(device, queue, encoder, mask_bgl, masks, px_scale, &mut local, false, false, surfaces, scratch, programs)
    }

    /// [`MaskAtlas::build`] through a retained [`MaskCache`]: masks whose content is
    /// unchanged since an earlier frame bind their stored texture, full-rect masks
    /// bind no texture, and only new masks render. Pixel-identical to `build`, except that a `live` frame (the canvas
    /// present) packs its small masks into shared atlas passes ([`set_mask_atlas_enabled`]), which may differ by a
    /// few levels at a mask's anti-aliased edge.
    #[allow(clippy::too_many_arguments)]
    pub fn build_cached(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mask_bgl: &wgpu::BindGroupLayout,
        masks: &[MaskPlan],
        px_scale: f64,
        cache: &mut MaskCache,
        live: bool,
        surfaces: &SurfaceViews, scratch: &crate::scratch::ScratchPool, programs: &MaskPrograms,
    ) -> Result<MaskAtlas> {
        if masks.is_empty() {
            return Ok(MaskAtlas::empty());
        }
        cache.tick += 1;
        let atlas = Self::build_inner(device, queue, encoder, mask_bgl, masks, px_scale, cache, true, live, surfaces, scratch, programs)?;
        cache.trim();
        Ok(atlas)
    }

    /// [`MaskAtlas::build_cached`] for the masks of `plan`, where `identity` is that plan's `Arc` (the camera lane's
    /// prepared-frame identity): a frame of the same plan at the same coverage scale reuses the atlas the last one
    /// built when all its masks were cached (their textures stay alive through the bind groups).
    #[allow(clippy::too_many_arguments)]
    pub fn build_cached_for(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mask_bgl: &wgpu::BindGroupLayout,
        identity: &std::sync::Arc<crate::seams::CoveragePlan>,
        px_scale: f64,
        cache: &mut MaskCache,
        live: bool,
        surfaces: &SurfaceViews, scratch: &crate::scratch::ScratchPool, programs: &MaskPrograms,
    ) -> Result<MaskAtlas> {
        let masks = &identity.masks;
        if masks.is_empty() {
            return Ok(MaskAtlas::empty());
        }
        let coverage_projection = programs.coverage_projection.map(f64::to_bits);
        if let Some((plan, (scale, projection, revisions), bind_groups)) = &cache.memo {
            if plan.as_ptr() == std::sync::Arc::as_ptr(identity) && *scale == px_scale.to_bits()
                && *projection == coverage_projection && *revisions == programs.revisions && live {
                return Ok(MaskAtlas {
                    bind_groups: bind_groups.clone(),
                    _textures: Vec::new(),
                    _buffers: Vec::new(),
                });
            }
        }
        let atlas = Self::build_cached(device, queue, encoder, mask_bgl, masks, px_scale, cache, live, surfaces, scratch, programs)?;
        cache.memo = (live && atlas._textures.is_empty() && atlas._buffers.is_empty()).then(|| {
            (std::sync::Arc::downgrade(identity), (px_scale.to_bits(), coverage_projection, programs.revisions.clone()), atlas.bind_groups.clone())
        });
        Ok(atlas)
    }

    /// Whether every mask texture this atlas binds is retained by the cache (none is this frame's own, freed
    /// with the atlas): a recorded pass may bind it on later frames.
    pub fn is_retained(&self) -> bool {
        self._textures.is_empty() && self._buffers.is_empty()
    }

    fn empty() -> MaskAtlas {
        MaskAtlas {
            bind_groups: Vec::new(),
            _textures: Vec::new(),
            _buffers: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_inner(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mask_bgl: &wgpu::BindGroupLayout,
        masks: &[MaskPlan],
        px_scale: f64,
        cache: &mut MaskCache,
        retain: bool,
        live: bool,
        surfaces: &SurfaceViews, scratch: &crate::scratch::ScratchPool, programs: &MaskPrograms,
    ) -> Result<MaskAtlas> {
        let n = masks.len();
        let atlas_on = live && cache.samples.color > 1 && mask_atlas_enabled();
        let max_dim = device.limits().max_texture_dimension_2d;
        // Full-rect masks, texture placements and cache keys, ancestors first (an
        // ancestor always has a smaller index).
        let (full_rect, placements) =
            coverage_layout(masks, px_scale, programs.picture_projection, programs.coverage_projection, max_dim)?;
        let mut keys: Vec<Option<u64>> = vec![None; n];
        for (i, m) in masks.iter().enumerate() {
            // Without retention only full-rect masks are keyed (their white-view
            // entry lives in the frame-local cache); everything else renders.
            if retain || full_rect[i] {
                let anc = m.ancestor.map(|a| {
                    if a >= i { return None; }
                    keys[a].map(|key| {
                        // A parent's local texels may stay the same while its
                        // coverage moves relative to this child.
                        use std::hash::Hasher;
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        h.write_u64(key);
                        for v in placements[a].origin { h.write_u64(v.to_bits()); }
                        h.finish()
                    })
                });
                keys[i] = content_key(m, full_rect[i], anc, &placements[i], programs.picture_projection);
            }
            if let Some(Some(revision)) = programs.revisions.get(i) {
                keys[i] = keys[i].map(|key| crate::paint::revised_key(key, *revision));
            }
        }

        // Resolve each mask: cached, full-rect, or rendered this frame.
        enum Source {
            Cached,
            Render(usize),
        }
        let mut sources: Vec<Source> = Vec::with_capacity(n);
        let mut to_render: Vec<usize> = Vec::new();
        for i in 0..n {
            match keys[i].and_then(|k| cache.entries.get_mut(&k)).filter(|e| atlas_on || !e.approx) {
                Some(e) => {
                    e.tick = cache.tick;
                    cache.hits += 1;
                    sources.push(Source::Cached);
                }
                None if full_rect[i] => {
                    // Inserted below with the white view; no pass.
                    sources.push(Source::Cached);
                }
                None => {
                    sources.push(Source::Render(to_render.len()));
                    to_render.push(i);
                }
            }
        }
        let mut textures: Vec<wgpu::Texture> = Vec::new();
        let mut buffers: Vec<wgpu::Buffer> = Vec::new();

        // Full-rect entries not yet cached: the shared white view.
        for i in 0..n {
            if full_rect[i] {
                let k = keys[i].expect("full-rect masks are keyed");
                if !cache.entries.contains_key(&k) {
                    let (uniforms, bind_group) = consumption_group(
                        device,
                        queue,
                        mask_bgl,
                        cache,
                        &masks[i],
                        &placements[i],
                        &cache.white_r8_view,
                    );
                    cache.full_rect += 1;
                    cache.entries.insert(
                        k,
                        CachedMask {
                            origin: placements[i].origin,
                            _texture: None,
                            view: cache.white_r8_view.clone(),
                            _uniforms: uniforms,
                            bind_group,
                            bytes: 0,
                            tick: cache.tick,
                            approx: false,
                        },
                    );
                }
            }
        }

        // r8 coverage targets for the masks rendered this frame, and the transient
        // multisampled targets their coverage draws resolve from.
        let mut render_views: Vec<wgpu::TextureView> = Vec::with_capacity(to_render.len());
        let mut render_textures: Vec<wgpu::Texture> = Vec::with_capacity(to_render.len());
        // A live frame's small masks, by nesting level, packed into shared atlas targets: one pass per atlas
        // instead of one per mask (`pack_mask_atlases`).
        let levels = mask_levels(masks, &to_render);
        let sizes: Vec<_> = to_render.iter().map(|&i| {
            let mask = &masks[i];
            if mask.stroke_stencil() || mask.needs_coverage_filter() || (!atlas_on && mask.draws.iter().any(|d| matches!(d.paint, MaskPaint::Program { .. }))) {
                [0, 0]
            } else { placements[i].tex }
        }).collect();
        let layers = device.limits().max_multiview_view_count.min(device.limits().max_texture_array_layers).min(8);
        #[cfg(test)]
        let layers = layers.min(MASK_CHUNK.get() as u32);
        let headroom = scratch.native_headroom();
        let inputs: Vec<_> = to_render.iter().map(|&i| {
            let mask = &masks[i];
            CoverageRequest::new(placements[i], mask)
        }).collect();
        let price = |[w, h]: [u32; 2], layers, samples, usage| scratch.texture_price(device,
            crate::scratch::TexKey::capture(w, h, layers, samples, wgpu::TextureFormat::R8Unorm, usage));
        let budget = device_coverage_budget(&inputs, device, scratch, headroom, cache.samples)?;
        let mut tiles = budget.tiles;
        let mut packing = if !live && cache.samples.color > 1 && to_render.len() > 1 && layers >= 2
            && device.features().contains(wgpu::Features::MULTIVIEW | wgpu::Features::MULTISAMPLE_ARRAY) {
            let packing = exact::pack(device, queue, scratch, &levels, &sizes, layers, cache.samples.color,
                budget.bytes,
                MASK_CACHE_BUDGET_BYTES.saturating_sub(cache.tex_bytes));
            if !packing.atlases.is_empty() && cache.layered_pipeline.is_none() {
                cache.layered_pipeline = Some(make_coverage_pipeline(device, cache.working.as_ref(), None, std::num::NonZeroU32::new((1 << layers) - 1), None, cache.samples.color)?);
            }
            packing
        } else {
            pack_mask_atlases(&levels, &sizes, MASK_ATLAS_DIM.min(max_dim), atlas_on)
        };
        // A packed pass cannot be split across uniform windows. Live atlases
        // also need room for the extra pair, just like exact layered targets.
        let mut atlas_room = headroom.unwrap_or(u64::MAX).saturating_sub(budget.bytes);
        let mut admitted = std::collections::HashSet::new();
        packing.atlases.retain(|atlas| {
            let draws: usize = atlas.slots.iter().map(|&slot| inputs[slot].draws).sum();
            let extra = if atlas_on && !admitted.contains(&atlas.size) {
                [1, cache.samples.color].into_iter().map(|samples|
                    price(atlas.size, 1, samples, coverage_attachment(atlas.size, 1, samples).usage)).sum()
            } else { 0 };
            if draws > budget.record_capacity || extra > atlas_room {
                for &slot in &atlas.slots { packing.spot[slot] = None; }
                return false;
            }
            admitted.insert(atlas.size);
            atlas_room -= extra;
            true
        });
        // Which rendered masks come out approximate: those in an atlas, and those composing an approximate ancestor
        // (ancestors first: an ancestor has a smaller index).
        let mut approx = vec![false; to_render.len()];
        for (slot, &i) in to_render.iter().enumerate() {
            let ancestor_approx = masks[i].ancestor.is_some_and(|a| match sources[a] {
                Source::Render(r) => approx[r],
                Source::Cached => keys[a].and_then(|k| cache.entries.get(&k)).is_some_and(|e| e.approx),
            });
            approx[slot] = (atlas_on && packing.spot[slot].is_some()) || ancestor_approx;
        }
        // Each admitted attachment covers its entire mask at native resolution.
        for (slot, spot) in packing.spot.iter().enumerate() {
            if spot.is_some() && tiles[slot].len() > 1 {
                let i = to_render[slot];
                tiles[slot] = mask_tiles(placements[i], masks[i].feather, max_dim, max_dim);
            }
        }
        for (slot, &i) in to_render.iter().enumerate() {
            let m = &masks[i];
            let [width, height] = placements[i].tex;
            let in_atlas = packing.spot[slot].is_some();
            let size = wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            };
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("MaskTexture:{}", m.owner_node_id)),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: if in_atlas || tiles[slot].len() > 1 {
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST
                } else {
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
                },
                view_formats: &[],
            });
            render_views.push(tex.create_view(&Default::default()));
            render_textures.push(tex);
        }
        // The coverage view of mask `i` for this frame (an ancestor's, when composing).
        let view_of = |i: usize, cache: &MaskCache| -> wgpu::TextureView {
            match sources[i] {
                Source::Render(r) => render_views[r].clone(),
                Source::Cached => cache.entries[&keys[i].expect("cached masks are keyed")].view.clone(),
            }
        };

        if !to_render.is_empty() {
            cache.renders += to_render.len() as u64;
            // Coverage-source textures: image (mode 2) or Degraded text raster
            // (mode 1 — binding 1 carries the rich-text standalone texture,
            // renderCoverage :1123-1126).
            let mut image_views: Vec<Option<wgpu::TextureView>> = Vec::with_capacity(to_render.len());
            for &i in &to_render {
                let m = &masks[i];
                // Rendered masks and registered captures supply a GPU view.
                if let (None, Some(MaskImage { surface: Some(src), .. })) = (&m.text, &m.image) {
                    let view = match surfaces.get(src) {
                        Some(v) => v.clone(),
                        None => {
                            let tex = upload_texture(device, queue, wgpu::TextureFormat::Rgba8Unorm, 1, 1, &[0, 0, 0, 0], 4, "mask surface placeholder");
                            let v = tex.create_view(&Default::default());
                            textures.push(tex);
                            v
                        }
                    };
                    image_views.push(Some(view));
                    continue;
                }
                let src: Option<(&[u8], u32, u32, &str)> = match (&m.text, &m.image) {
                    (Some(t), _) => Some((
                        t.raster.rgba.as_slice(),
                        t.raster.width,
                        t.raster.height,
                        "mask text source",
                    )),
                    (None, Some(img)) => Some((
                        img.rgba.as_slice(),
                        img.width,
                        img.height,
                        "mask image source",
                    )),
                    (None, None) => None,
                };
                image_views.push(src.map(|(rgba, w, h, label)| {
                    let tex = upload_texture(
                        device,
                        queue,
                        wgpu::TextureFormat::Rgba8Unorm,
                        w,
                        h,
                        rgba,
                        4,
                        label,
                    );
                    let view = tex.create_view(&Default::default());
                    textures.push(tex);
                    view
                }));
            }

            let mut gradient_stops = Vec::new();
            let stop_ranges: Vec<Vec<_>> = to_render.iter().map(|&i| {
                masks[i].draws.iter().map(|draw| match &draw.paint {
                    MaskPaint::Gradient { stops, .. } =>
                        moda_scene::paint::append_gradient_stops(&mut gradient_stops, stops),
                    _ => [0, 0],
                }).collect()
            }).collect();
            let records_per_page = (device.limits().max_buffer_size.min(1 << 32) / MASK_GLOBALS_ALIGNMENT) as usize;
            let write_tile = |records: &mut [wgpu::QueueWriteBufferView], slot: usize, tile: MaskTile, first: usize| {
                let m = &masks[to_render[slot]];
                let mut buf = [0u8; MASK_GLOBALS_BYTE_SIZE as usize];
                let f = |b: &mut [u8], off: usize, v: f32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());
                let u = |b: &mut [u8], off: usize, v: u32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());
                for (j, v) in coverage_model(m, &tile.grid).iter().enumerate() {
                    f(&mut buf, j * 4, *v);
                }
                let pl = &tile.grid;
                let local = local_coverage(m, pl);
                f(&mut buf, 64, if local { 0.0 } else { pl.origin[0] as f32 });
                f(&mut buf, 68, if local { 0.0 } else { pl.origin[1] as f32 });
                f(&mut buf, 72, inv_or_zero(pl.size[0]));
                f(&mut buf, 76, inv_or_zero(pl.size[1]));
                u(&mut buf, 80, m.mode);
                u(&mut buf, 84, (m.ancestor.is_some() && !m.invert && m.feather == 0.0) as u32);
                // M4d: textOrigin @88, textInvSize @96 (renderCoverage
                // :1054-1070) — world-UV against the standalone texture's
                // logical size.
                if let Some(t) = &m.text {
                    f(&mut buf, 88, t.origin_canvas[0] as f32);
                    f(&mut buf, 92, t.origin_canvas[1] as f32);
                    f(&mut buf, 96, inv_or_zero(t.raster.logical_w));
                    f(&mut buf, 100, inv_or_zero(t.raster.logical_h));
                }
                if let Some(anc) = m.ancestor.and_then(|a| placements.get(a)) {
                    f(&mut buf, 104, anc.origin[0] as f32);
                    f(&mut buf, 108, anc.origin[1] as f32);
                    f(&mut buf, 112, inv_or_zero(anc.size[0]));
                    f(&mut buf, 116, inv_or_zero(anc.size[1]));
                }
                // Image placement @120..148; identity defaults when not image.
                let (off, dims, scale, rot) = match &m.image {
                    Some(img) => (img.offset, img.dims, img.scale, img.rotation_rad),
                    None => ([0.0, 0.0], [1.0, 1.0], [1.0, 1.0], 0.0),
                };
                f(&mut buf, 120, off[0]);
                f(&mut buf, 124, off[1]);
                f(&mut buf, 128, dims[0]);
                f(&mut buf, 132, dims[1]);
                f(&mut buf, 136, scale[0]);
                f(&mut buf, 140, scale[1]);
                f(&mut buf, 144, rot);
                u(&mut buf, 148, (m.mask_type == MaskType::Luminance) as u32);
                for (d, draw) in m.draws.iter().enumerate() {
                    let mut buf = buf;
                    write_draw_paint(&mut buf, &draw.paint, m.mode, stop_ranges[slot][d]);
                    if matches!(draw.paint, MaskPaint::Program { .. }) {
                        let spot = packing.spot[slot].unwrap_or([0, 0]);
                        for axis in 0..2 {
                            let scale = f64::from(programs.picture_projection[axis]);
                            let gain = scale / pl.scale;
                            let offset = f64::from(programs.picture_projection[2 + axis])
                                + pl.origin[axis] * scale - f64::from(spot[axis]) * gain;
                            f(&mut buf, MASK_PROJECTION_OFFSET + axis * 4, gain as f32);
                            f(&mut buf, MASK_PROJECTION_OFFSET + 8 + axis * 4, offset as f32);
                        }
                    }
                    let index = first + d;
                    let offset = MASK_GLOBALS_ALIGNMENT as usize * (index % records_per_page);
                    records[index / records_per_page].slice(offset..offset + buf.len()).copy_from_slice(&buf);
                }
            };

            anyhow::ensure!(std::mem::size_of_val(gradient_stops.as_slice()) as u64
                <= u64::from(device.limits().max_storage_buffer_binding_size),
                "mask gradient stops exceed the device storage binding size");
            use wgpu::util::DeviceExt;
            let stop_bytes = bytemuck::cast_slice(&gradient_stops);
            let stop_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Mask gradient stops"),
                contents: if stop_bytes.is_empty() { &[0; 4] } else { stop_bytes },
                usage: wgpu::BufferUsages::STORAGE,
            });

            // Vertex buffers.
            // One vertex buffer for every mask rendered this frame, each at its own range.
            let mut position_slices = Vec::with_capacity(to_render.len());
            let mut position_start = Vec::with_capacity(to_render.len());
            let mut position_count = 0u64;
            let mut uv_slices = Vec::new();
            let mut uv_start = HashMap::new();
            let mut uv_count = 0u64;
            for (slot, &i) in to_render.iter().enumerate() {
                let mask = &masks[i];
                position_start.push(position_count);
                position_slices.push(mask.positions.as_slice());
                position_count += (mask.positions.len() / 2) as u64;
                for draw in mask.draws.iter() {
                    if let MaskPaint::Program { body, stroke_uv, .. } = &draw.paint {
                        if !body.stroke || !body.binding.stroke_uv || draw.count == 0 { continue; }
                        anyhow::ensure!(stroke_uv.len() == 2 * draw.count as usize, "missing stroke coordinates for programmed matte");
                        uv_start.insert((slot, draw.first),uv_count);
                        uv_slices.push(&stroke_uv[..]);
                        uv_count += u64::from(draw.count);
                    }
                }
            }
            let positions = MaskVertices::upload(device, "mask positions", &position_slices)?;
            let uvs = MaskVertices::upload(device, "mask stroke coordinates", &uv_slices)?;

            // Coverage passes, ancestors-first (plan guarantees ancestor index <
            // descendant index; a cached or full-rect ancestor's view is ready).
            let globals_bgl = cache.pipeline.get_bind_group_layout(0);
            #[cfg(test)]
            let per_submit = MASK_CHUNK.get();
            #[cfg(not(test))]
            let per_submit = MASK_PASSES_PER_SUBMIT;
            // The passes in level order (a mask's ancestors render first): each level's atlases, then its masks
            // that render on their own.
            enum CoveragePass {
                Atlas(usize),
                Alone(usize),
            }
            let mut work: Vec<CoveragePass> = Vec::new();
            for level in 0..levels.count {
                work.extend(
                    (0..packing.atlases.len())
                        .filter(|&k| packing.atlases[k].level == level)
                        .map(CoveragePass::Atlas),
                );
                work.extend(
                    (0..to_render.len())
                        .filter(|&s| levels.of[s] == level && packing.spot[s].is_none())
                        .map(CoveragePass::Alone),
                );
            }
            impl CoveragePass {
                fn slots<'a>(&'a self, packing: &'a MaskAtlasPacking) -> &'a [usize] {
                    match self {
                        Self::Alone(slot) => std::slice::from_ref(slot),
                        Self::Atlas(index) => &packing.atlases[*index].slots,
                    }
                }
            }
            let draws = |item: &CoveragePass| -> usize {
                item.slots(&packing).iter().map(|&slot| inputs[slot].draws).sum()
            };
            let record_capacity = budget.record_capacity.min(
                work.iter().map(&draws).max().unwrap_or(0).saturating_mul(per_submit).max(1));
            let globals: Vec<_> = (0..record_capacity).step_by(records_per_page).map(|first| device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mask tile uniforms"),
                size: MASK_GLOBALS_ALIGNMENT * (record_capacity - first).min(records_per_page) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
            })).collect();
            let globals_groups: Vec<_> = globals.iter().map(|buffer| device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mask globals bg"), layout: &globals_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer, offset: 0, size: wgpu::BufferSize::new(MASK_GLOBALS_BYTE_SIZE),
                    }),
                }, wgpu::BindGroupEntry {
                    binding: 1, resource: stop_buffer.as_entire_binding(),
                }],
            })).collect();
            if cache.stroke_pipelines.is_none() && to_render.iter().any(|&i| masks[i].stroke_stencil()) {
                let build = |mode| coverage_pipeline(device, cache.working.as_ref(), None, Some(mode), cache.samples.stencil);
                cache.stroke_pipelines = Some([
                    build(StrokeStencil::Disabled)?, build(StrokeStencil::Paint)?, build(StrokeStencil::Reset)?,
                ]);
            }
            let slot_binds = |slot: usize,
                              shared_bg1: &mut Option<wgpu::BindGroup>,
                              shared_bg2: &mut HashMap<Option<usize>, wgpu::BindGroup>| {
                let m = &masks[to_render[slot]];
                let make_bg1 = |coverage_view: &wgpu::TextureView| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("mask coverage-source bg"),
                        layout: &cache.pipeline.get_bind_group_layout(1),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Sampler(&cache.linear_clamp),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(coverage_view),
                            },
                        ],
                    })
                };
                let bg1 = match image_views[slot].as_ref() {
                    Some(v) => make_bg1(v),
                    None => shared_bg1.get_or_insert_with(|| make_bg1(&cache.white_rgba_view)).clone(),
                };
                let bg2 = shared_bg2
                    .entry(m.ancestor)
                    .or_insert_with(|| {
                        let ancestor_view = m
                            .ancestor
                            .map(|a| view_of(a, cache))
                            .unwrap_or_else(|| cache.white_r8_view.clone());
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("mask ancestor bg"),
                            layout: &cache.pipeline.get_bind_group_layout(2),
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    // Linear: the ancestor's anti-aliased edge composes smoothly.
                                    resource: wgpu::BindingResource::Sampler(&cache.linear_clamp),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(&ancestor_view),
                                },
                            ],
                        })
                    })
                    .clone();
                (bg1, bg2)
            };
            let draw_mask = |pass: &mut wgpu::RenderPass<'_>,
                             slot: usize, first_record: usize, layer: Option<u32>,
                             (bg1, bg2): &(wgpu::BindGroup, wgpu::BindGroup)| {
                let m = &masks[to_render[slot]];

                let vertices = (m.positions.len() / 2) as u32;
                let has_stencil = m.stroke_stencil();
                for (d, draw) in m.draws.iter().enumerate() {
                    let end = (draw.first + draw.count).min(vertices);
                    if draw.first >= end { continue; }
                    let uv = uv_start.get(&(slot, draw.first));
                    let instance = layer.unwrap_or(0);
                    let index = first_record + d;
                    let offset = (index % records_per_page) as u64 * MASK_GLOBALS_ALIGNMENT;
                    let modes: &[StrokeStencil] = if draw.stroke_once {
                        &[StrokeStencil::Paint, StrokeStencil::Reset]
                    } else {
                        &[StrokeStencil::Disabled]
                    };
                    for &mode in modes {
                        if let MaskPaint::Program { body, .. } = &draw.paint {
                            pass.set_pipeline(&programs.pipelines[&(body.binding.unit, uv.is_some(), has_stencil.then_some(mode))]);
                            pass.set_bind_group(3, programs.inputs.as_ref().expect("installed path inputs"), &[]);
                        } else {
                            let pipeline = match (has_stencil, layer, mode) {
                                (true, _, mode) => &cache.stroke_pipelines.as_ref().unwrap()[mode as usize],
                                (false, Some(_), _) => cache.layered_pipeline.as_ref().unwrap(),
                                (false, None, _) => &cache.pipeline,
                            };
                            pass.set_pipeline(pipeline);
                        }
                        pass.set_bind_group(0, &globals_groups[index / records_per_page], &[offset as u32]);
                        pass.set_bind_group(1, bg1, &[]);
                        pass.set_bind_group(2, bg2, &[]);
                        let mut first = draw.first;
                        while first < end {
                            let mut n = positions.bind(pass, 0, position_start[slot] + u64::from(first), end - first);
                            if let Some(start) = uv {
                                n = uvs.bind(pass, 1, *start + u64::from(first - draw.first), n);
                            }
                            pass.draw(0..n, instance..instance + 1);
                            first += n;
                        }
                    }
                }
            };
            let clear = wgpu::Operations {
                // clearValue {r:0, g:0, b:0, a:1} (renderCoverage).
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                }),
                // Only the resolved coverage is read.
                store: wgpu::StoreOp::Discard,
            };
            // Roll over the caller's active encoder. The first chunk includes any mask
            // source draws, and the page continues in the encoder holding the last chunk.
            let mut shared_bg1: Option<wgpu::BindGroup> = None;
            let mut shared_bg2: HashMap<Option<usize>, wgpu::BindGroup> = HashMap::new();
            let mut atlas_targets = HashMap::new();
            let mut tile_msaa = HashMap::new();
            let mut tile_stencil = HashMap::new();
            let mut tile_resolves = HashMap::new();
            let mut filter = None;
            let mut atlas_passes = 0u64;
            let mut physical = work.iter().flat_map(|item| {
                let count = match item {
                    CoveragePass::Alone(slot) => tiles[*slot].len(),
                    CoveragePass::Atlas(_) => 1,
                };
                (0..count).map(move |tile| (item, tile))
            }).peekable();
            let mut batch = Vec::new();
            while physical.peek().is_some() {
                let mut records = 0;
                batch.clear();
                while batch.len() < per_submit {
                    let Some(&(item, tile)) = physical.peek() else { break };
                    let count = draws(item);
                    if count > record_capacity - records { break; }
                    batch.push((item, tile, records));
                    records += count;
                    physical.next();
                }
                if let Some(bytes) = wgpu::BufferSize::new(records as u64 * MASK_GLOBALS_ALIGNMENT) {
                    let mut upload = Vec::with_capacity(records.div_ceil(records_per_page));
                    for (page, first) in (0..records).step_by(records_per_page).enumerate() {
                        let len = (records - first).min(records_per_page) as u64 * MASK_GLOBALS_ALIGNMENT;
                        upload.push(queue.write_buffer_with(&globals[page], 0, wgpu::BufferSize::new(len).unwrap())
                            .context("allocating mask tile uniform staging")?);
                    }
                    for &(item, tile, mut first) in &batch {
                        for &slot in item.slots(&packing) {
                            write_tile(&mut upload, slot, tiles[slot].tile(tile), first);
                            first += inputs[slot].draws;
                        }
                    }
                    crate::gpu_profile::count_buffer_write(bytes.get() as usize);
                }
                let sources = batch.iter().flat_map(|(item, _, _)| item.slots(&packing)).flat_map(|&slot| {
                    let image = image_views[slot].as_ref().map(|v| v.texture().clone());
                    let ancestor = masks[to_render[slot]].ancestor.map(|a| view_of(a, cache).texture().clone());
                    [image, ancestor].into_iter().flatten()
                }).collect();
                scratch.record_storage(encoder, queue, 0, sources);
                for &(item, tile_index, first_record) in &batch {
                    match *item {
                        CoveragePass::Alone(slot) => {
                            let binds = slot_binds(slot, &mut shared_bg1, &mut shared_bg2);
                            let tile = tiles[slot].tile(tile_index);
                            let size = tile.grid.tex;
                            let has_stencil = masks[to_render[slot]].stroke_stencil();
                            let samples = cache.samples.for_pass(has_stencil);
                            let copy = tiles[slot].len() > 1;
                            let target = if copy {
                                &*tile_resolves.entry(size).or_insert_with(|| {
                                    let mut desc = coverage_attachment(size,1,1);
                                    desc.usage |= wgpu::TextureUsages::TEXTURE_BINDING;
                                    scratch.view(&scratch.texture(device,&desc))
                                })
                            } else { &render_views[slot] };
                            let msaa = (samples > 1).then(|| &*tile_msaa.entry((size, samples)).or_insert_with(|| {
                                let desc = coverage_attachment(size, 1, samples);
                                scratch.view(&scratch.texture(device, &desc))
                            }));
                            let stencil = if has_stencil {
                                let view = tile_stencil.entry(size).or_insert_with(|| {
                                    let desc = wgpu::TextureDescriptor {
                                        label: Some("mask stroke stencil"),
                                        format: wgpu::TextureFormat::Stencil8,
                                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                                        ..coverage_attachment(size, 1, samples)
                                    };
                                    scratch.view(&scratch.texture(device, &desc))
                                });
                                Some(wgpu::RenderPassDepthStencilAttachment {
                                    view, depth_ops: None, stencil_ops: Some(StrokeStencil::CLEAR),
                                })
                            } else { None };
                            let profile_ts = crate::gpu_profile::pass_timestamps();
                            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some(&format!("MaskCoveragePass:{}", masks[to_render[slot]].owner_node_id)),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: msaa.unwrap_or(target),
                                    resolve_target: msaa.map(|_| target),
                                    ops: wgpu::Operations {
                                        store: if msaa.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
                                        ..clear
                                    },
                                    depth_slice: None,
                                })],
                                depth_stencil_attachment: stencil,
                                timestamp_writes: crate::gpu_profile::render_writes(&profile_ts),
                                occlusion_query_set: None,
                                multiview_mask: None,
                            });
                            draw_mask(&mut pass, slot, first_record, None, &binds);
                            drop(pass);
                            let index = to_render[slot];
                            let mask = &masks[index];
                            if mask.needs_coverage_filter() {
                                let ancestor_view = mask.ancestor.map(|ancestor| view_of(ancestor, cache));
                                filter.get_or_insert_with(|| super::mask_filter::Filter::new(device)).apply(scratch, device, encoder, target, &tile.grid, mask,
                                    ancestor_view.as_ref(), mask.ancestor.map(|ancestor| &placements[ancestor]));
                            }
                            if copy {
                                let at = |[x,y]: [u32;2]| wgpu::Origin3d { x,y,z:0 };
                                let mut source = target.texture().as_image_copy();
                                source.origin = at(tile.source);
                                let mut dest = render_textures[slot].as_image_copy();
                                dest.origin = at(tile.dest);
                                encoder.copy_texture_to_texture(source,dest,wgpu::Extent3d {
                                    width:tile.size[0],height:tile.size[1],depth_or_array_layers:1,
                                });
                            }
                        }
                        CoveragePass::Atlas(k) => {
                            // The atlas's masks in one pass, each through a viewport and scissor over its own rect (on
                            // whole texels, cleared as a target of its own is), then copied out to its own texture.
                            let atlas = &packing.atlases[k];
                            let (msaa_view, resolve_view) = atlas_targets.entry((atlas.size, atlas.layers)).or_insert_with(|| {
                                let view = |samples| {
                                    let texture = scratch.texture(device, &coverage_attachment(atlas.size, atlas.layers, samples));
                                    scratch.view(&texture)
                                };
                                (view(cache.samples.color), view(1))
                            });
                            let layered = atlas.layers > 1;
                            let binds: Vec<_> = atlas
                                .slots
                                .iter()
                                .map(|&slot| slot_binds(slot, &mut shared_bg1, &mut shared_bg2))
                                .collect();
                            {
                                let profile_ts = crate::gpu_profile::pass_timestamps();
                                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some(if layered { "MaskCoverageLayerPass" } else { "MaskCoverageAtlasPass" }),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: msaa_view,
                                        resolve_target: Some(resolve_view),
                                        ops: clear,
                                        depth_slice: None,
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: crate::gpu_profile::render_writes(&profile_ts),
                                    occlusion_query_set: None,
                                    multiview_mask: layered.then(|| std::num::NonZeroU32::new((1 << atlas.layers) - 1).unwrap()),
                                });
                                let mut first = first_record;
                                for (layer, (&slot, binds)) in atlas.slots.iter().zip(&binds).enumerate() {
                                    let [x, y] = packing.spot[slot].expect("an atlas slot");
                                    let [w, h] = placements[to_render[slot]].tex;
                                    pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
                                    pass.set_scissor_rect(x, y, w, h);
                                    draw_mask(
                                        &mut pass,
                                        slot,
                                        first,
                                        layered.then_some(layer as u32),
                                        binds,
                                    );
                                    first += inputs[slot].draws;
                                }
                            }
                            for (layer, &slot) in atlas.slots.iter().enumerate() {
                                let [x, y] = packing.spot[slot].expect("an atlas slot");
                                let [w, h] = placements[to_render[slot]].tex;
                                encoder.copy_texture_to_texture(
                                    wgpu::TexelCopyTextureInfo {
                                        texture: resolve_view.texture(),
                                        mip_level: 0,
                                        origin: wgpu::Origin3d { x, y, z: if layered { layer as u32 } else { 0 } },
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::TexelCopyTextureInfo {
                                        texture: &render_textures[slot],
                                        mip_level: 0,
                                        origin: wgpu::Origin3d::ZERO,
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::Extent3d {
                                        width: w,
                                        height: h,
                                        depth_or_array_layers: 1,
                                    },
                                );
                            }
                            atlas_passes += 1;
                        }
                    }
                }
                if physical.peek().is_some() {
                    // Held frame commands include producer draws for these masks.
                    // Publish in order and retire the upload before reusing its window.
                    let next = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("mask coverage chunk"),
                    });
                    crate::scratch::submit(queue, [std::mem::replace(encoder, next).finish()]);
                    scratch.submit_capture_prefix(queue);
                    moda_text_draw::device::wait_for_transfer(device, queue, None, None).context("retiring mask coverage chunk")?;
                }
            }
            cache.atlas_passes += atlas_passes;
            buffers.extend(globals);
            buffers.extend(positions.pages);
            buffers.extend(uvs.pages);
        }

        // Consumption bind groups (engine mask_bgl). A rendered mask with a key moves
        // into the cache with its bind group; the rest are this frame's own.
        let mut bind_groups = Vec::with_capacity(n);
        let mut rendered = render_textures.into_iter().map(Some).collect::<Vec<_>>();
        for i in 0..n {
            match sources[i] {
                Source::Cached => {
                    let e = &cache.entries[&keys[i].expect("cached masks are keyed")];
                    if !full_rect[i] && local_coverage(&masks[i], &placements[i]) && e.origin != placements[i].origin {
                        let (uniforms, group) = consumption_group(device, queue, mask_bgl, cache,
                            &masks[i], &placements[i], &e.view);
                        buffers.push(uniforms);
                        bind_groups.push((group, e.view.texture().clone()));
                    } else {
                        bind_groups.push((e.bind_group.clone(), e.view.texture().clone()));
                    }
                }
                Source::Render(r) => {
                    let view = render_views[r].clone();
                    let (uniforms, bind_group) = consumption_group(
                        device,
                        queue,
                        mask_bgl,
                        cache,
                        &masks[i],
                        &placements[i],
                        &view,
                    );
                    bind_groups.push((bind_group.clone(), view.texture().clone()));
                    let texture = rendered[r].take().expect("each render slot once");
                    match keys[i] {
                        Some(k) => {
                            let [w, h] = placements[i].tex;
                            let bytes = u64::from(w) * u64::from(h);
                            cache.tex_bytes += bytes;
                            if let Some(old) = cache.entries.insert(
                                k,
                                CachedMask {
                                    origin: placements[i].origin,
                                    _texture: Some(texture),
                                    view,
                                    _uniforms: uniforms,
                                    bind_group,
                                    bytes,
                                    tick: cache.tick,
                                    approx: approx[r],
                                },
                            ) {
                                cache.tex_bytes -= old.bytes;
                            }
                        }
                        None => {
                            textures.push(texture);
                            buffers.push(uniforms);
                        }
                    }
                }
            }
        }

        Ok(MaskAtlas {
            bind_groups,
            _textures: textures,
            _buffers: buffers,
        })
    }
}

/// The consumption uniform + bind group for mask `m` sampled through `view`, placed
/// at `pl`: MaskUniforms { maskActive: u32 @0, maskOrigin: vec2f @8, maskInvSize:
/// vec2f @16 } — 24 bytes used, 32 allocated (`bindMaskGroup`).
fn consumption_group(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mask_bgl: &wgpu::BindGroupLayout,
    cache: &MaskCache,
    m: &MaskPlan,
    pl: &CoveragePlacement,
    view: &wgpu::TextureView,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("PathMaskUniform"),
        size: 32,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut buf = [0u8; 32];
    buf[0..4].copy_from_slice(&1u32.to_le_bytes());
    buf[8..12].copy_from_slice(&(pl.origin[0] as f32).to_le_bytes());
    buf[12..16].copy_from_slice(&(pl.origin[1] as f32).to_le_bytes());
    buf[16..20].copy_from_slice(&inv_or_zero(pl.size[0]).to_le_bytes());
    buf[20..24].copy_from_slice(&inv_or_zero(pl.size[1]).to_le_bytes());
    crate::gpu_profile::count_buffer_write(buf.len());
    crate::scratch::write_buffer(device, queue, &uniforms, 0, &buf);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("mask bg:{}", m.owner_node_id)),
        layout: mask_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Sampler(&cache.linear_clamp),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniforms,
                    offset: 0,
                    size: wgpu::BufferSize::new(32),
                }),
            },
        ],
    });
    (uniforms, bind_group)
}

impl Drop for MaskAtlas {
    fn drop(&mut self) {
        self.bind_groups.clear();
        for texture in self._textures.drain(..) {
            crate::scratch::destroy(&texture);
        }
        for buffer in self._buffers.drain(..) {
            crate::scratch::destroy(&buffer);
        }
    }
}

/// A coverage draw's paint into its globals slot (offsets per
/// `wgsl/mask-coverage.wgsl`): source @80 (0 paint, 1 text, 2 image),
/// color @160, gradType @176, gradRotation @180, gradStart @184,
/// gradEnd @192, stopRange @200, gradBounds @208.
fn write_draw_paint(
    buf: &mut [u8],
    paint: &MaskPaint,
    mode: u32,
    stop_range: moda_scene::paint::GradientStopRange,
) {
    let f = |b: &mut [u8], off: usize, v: f32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    let u = |b: &mut [u8], off: usize, v: u32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    let color = |b: &mut [u8], c: [f32; 4]| {
        for (k, v) in c.iter().enumerate() {
            f(b, 160 + k * 4, *v);
        }
    };
    match paint {
        MaskPaint::Program { body, opacity, .. } => {
            color(buf, [1., 1., 1., *opacity]);
            for (i, v) in body.bounds.into_iter().enumerate() { f(buf, 208 + i * 4, v); }
            let binding = body.binding;
            for (i, v) in [binding.inputs, binding.clock, binding.site, u32::from(body.stroke)].into_iter().enumerate() {
                u(buf, MASK_PROGRAM_OFFSET + i * 4, v);
            }
        }
        MaskPaint::Solid(c) => {
            u(buf, 80, 0);
            color(buf, *c);
        }
        MaskPaint::Source { opacity } => {
            u(buf, 80, mode);
            color(buf, [1.0, 1.0, 1.0, *opacity]);
        }
        MaskPaint::Gradient {
            fill_type,
            start,
            end,
            rotation,
            stops: _,
            bounds,
            opacity,
        } => {
            u(buf, 80, 0);
            color(buf, [1.0, 1.0, 1.0, *opacity]);
            f(buf, 176, *fill_type);
            f(buf, 180, *rotation);
            f(buf, 184, start[0]);
            f(buf, 188, start[1]);
            f(buf, 192, end[0]);
            f(buf, 196, end[1]);
            let [base, count] = stop_range;
            u(buf, 200, base);
            u(buf, 204, count);
            for (k, v) in bounds.iter().enumerate() {
                f(buf, 208 + k * 4, *v);
            }
        }
    }
}

fn inv_or_zero(v: f64) -> f32 {
    if v > 0.0 {
        (1.0 / v) as f32
    } else {
        0.0
    }
}

/// The unified coverage pipeline from the EXTRACTED `mask-coverage` module
/// (manifest descriptor: r8unorm target, no blend/depth, float32x2 stride-8
/// vertex stream, entry points vs_main/fs_main).
pub(crate) fn coverage_pipeline(
    device: &wgpu::Device, working: Option<&moda_shaders::WorkingColor>,
    program: Option<(&crate::paint::PathProgramSource, bool, &wgpu::BindGroupLayout)>,
    stencil: Option<StrokeStencil>,
    samples: u32,
) -> Result<wgpu::RenderPipeline> {
    make_coverage_pipeline(device, working, program, None, stencil, samples)
}

fn make_coverage_pipeline(
    device: &wgpu::Device, working: Option<&moda_shaders::WorkingColor>,
    program: Option<(&crate::paint::PathProgramSource, bool, &wgpu::BindGroupLayout)>,
    views: Option<std::num::NonZeroU32>,
    stencil: Option<StrokeStencil>,
    samples: u32,
) -> Result<wgpu::RenderPipeline> {
    let src = moda_shaders::module_source("mask-coverage")
        .ok_or_else(|| anyhow!("no extracted WGSL module 'mask-coverage'"))?;
    let manifest = moda_shaders::manifest();
    let meta = manifest
        .modules
        .get("mask-coverage")
        .ok_or_else(|| anyhow!("mask-coverage missing from manifest"))?;
    let desc = meta
        .pipelines
        .first()
        .ok_or_else(|| anyhow!("mask-coverage has no pipeline descriptor"))?;
    let vs_entry = desc
        .vertex
        .as_ref()
        .map(|v| v.entry_point.as_str())
        .unwrap_or("vs_main");
    let fragment = desc
        .fragment
        .as_ref()
        .ok_or_else(|| anyhow!("mask-coverage lacks fragment state"))?;

    let source = match program {
        Some((code, _, _)) => format!("{}\n{}\n{}", src.source, code.mask_library()?, include_str!("../paint/mask-program.wgsl")).into(),
        None if views.is_some() => format!("{}\n{}", src.source, r#"
@vertex fn vs_layer(input: VSIn, @builtin(view_index) view: u32, @builtin(instance_index) layer: u32) -> VSOut {
    var output = maskVertex(input);
    if view != layer { output.position = vec4f(0.0, 0.0, -1.0, 1.0); }
    return output;
}"#).into(),
        None => src.source.into(),
    };
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mask-coverage"),
        source: wgpu::ShaderSource::Wgsl(moda_shaders::working_color::specialize(working, source)),
    });

    let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mask globals bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: None,
            },
            count: None,
        }, wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let tex_bgl = |label: &str| {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        })
    };
    let bgl1 = tex_bgl("mask coverage-source bgl");
    let bgl2 = tex_bgl("mask ancestor bgl");
    let mut groups = vec![Some(&bgl0), Some(&bgl1), Some(&bgl2)];
    let mut streams = vec![wgpu::VertexBufferLayout {
        array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x2],
    }];
    let mut vs_entry = if views.is_some() { "vs_layer" } else { vs_entry };
    let mut fs_entry = fragment.entry_point.as_str();
    if let Some((_, stroke_uv, inputs)) = program {
        groups.push(Some(inputs));
        vs_entry = if stroke_uv { "vs_stroke_paint" } else { "vs_paint" };
        fs_entry = "fs_paint";
        if stroke_uv {
            streams.push(wgpu::VertexBufferLayout {
                array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![1 => Float32x2],
            });
        }
    }
    let reset_stroke = stencil == Some(StrokeStencil::Reset);
    if reset_stroke { fs_entry = "resetStroke"; }
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("mask coverage layout"),
        bind_group_layouts: &groups,
        ..Default::default()
    });

    let target_format = fragment.targets[0]
        .as_ref()
        .map(|t| t.format.as_str())
        .unwrap_or("r8unorm");
    anyhow::ensure!(
        target_format == "r8unorm",
        "mask-coverage target format changed in manifest: {target_format}"
    );

    // M5b (docs/productionization.md): env-gated pipeline-compile stats.
    if std::env::var_os("MODA_PIPELINE_STATS").is_some() {
        let _ = writeln!(std::io::stderr(), "moda-pipeline-stat: mask-coverage desc=0 msaa={samples} blend=-");
    }
    Ok(
        moda_text_draw::device::create_render_pipeline(device, &wgpu::RenderPipelineDescriptor {
            label: Some("Mask Coverage Pipeline (Unified with Ancestor Compositing)"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(vs_entry),
                compilation_options: Default::default(),
                buffers: &streams,
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fs_entry),
                compilation_options: Default::default(),
                // E7.18: a mask's paint layers composite source-over: the
                // shader writes (coverage, 0, 0, layer alpha), so
                // `dst = coverage + dst × (1 − alpha)`.
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R8Unorm,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: if reset_stroke { wgpu::ColorWrites::empty() } else { wgpu::ColorWrites::ALL },
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: stencil.map(|mode| wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Stencil8,
                depth_write_enabled: None, depth_compare: None,
                stencil: mode.state(), bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                ..Default::default()
            },
            multiview_mask: views,
            cache: None,
        }),
    )
}

#[allow(clippy::too_many_arguments)]
fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    data: &[u8],
    bytes_per_pixel: u32,
    label: &str,
) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    crate::gpu_profile::count_texture_write(data.len());
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * bytes_per_pixel),
            rows_per_image: None,
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    tex
}

#[cfg(test)]
mod tests {
    fn full_document(scene: &Scene) -> MaskPageScope {
        let mut membership = MaskMembership::of(scene);
        // An unrelated ambiguous edge forces the complete capture representation.
        membership.ambiguous.insert("outside-the-occurrence".into());
        MaskPageScope { membership: Some(std::sync::Arc::new(membership)) }
    }

    #[test]
    fn fallback_masks_only_price_single_sample_attachments() {
        use crate::device::MaskSampleCounts;
        use wgpu::TextureFormat as F;

        let grid = coverage_placement([0.; 2], [64.; 2], 1., 8192).unwrap();
        let tiles = mask_tiles(grid, 0., 8192, 8192);
        let price = |[w, h]: [u32; 2], samples: u32, format, _| {
            assert!(matches!(format, F::R8Unorm | F::Stencil8));
            assert_eq!(samples, 1, "{format:?} attachment");
            u64::from(w) * u64::from(h)
        };
        let bytes = mandatory_coverage_bytes(
            [(tiles, false, false), (tiles, false, true)].into_iter(),
            MaskSampleCounts { color: 1, stencil: 1 },
            price,
        );
        assert_eq!(bytes, 3 * 64 * 64, "two destinations and one shared stencil");
    }

    #[test]
    fn isolated_source_rows_match_the_full_camera_on_edits() {
        use moda_scene::value::json;
        let path = |id, x, color| json!({"id":id,"type":"path","x":x,"width":24,"height":16,
            "points":[{"type":"move","x":0,"y":0},{"type":"line","x":24,"y":0},{"type":"line","x":0,"y":16}],
            "closed":true,"fills":[{"id":"f","paint":{"type":"solid","color":color}}]});
        let mut scene = scene(json!({"nodes":[
            {"id":"canvas","type":"group","children":["outside","owner"],"x":5,"rotation":7},
            path("outside", 142, "#ff00ff"),
            {"id":"owner","type":"group","children":["source","body"],"clipMaskNodeId":"source","opacity":0.6},
            {"id":"source","type":"group","children":["a","b"],"maskType":"luminance","opacity":0.8},
            path("a", 2, "#88ff88"), path("b", 16, "#221188"), path("body", 6, "#ffff00")
        ],"pages":[{"id":"p","width":240,"height":180,"nodeIds":["canvas"]}]}));
        let mut scope = MaskPageScope::default();
        let capture = |scene: &Scene, scope: MaskPageScope| {
            let mut collector = PlanMasks { scope, ..Default::default() };
            collector.build_rendered_mask(scene, "owner", "source", MaskType::Luminance, None, false).unwrap();
            (collector.masks.pop().unwrap(), collector.scope)
        };
        for x in [16, -9, 28] {
            scene.write_row(scene.row_of("b").unwrap(), |f| f.set("x", json!(x))).unwrap();
            scene.refresh_worlds();
            let (short, next) = capture(&scene, scope);
            scope = next;
            let (full, _) = capture(&scene, full_document(&scene));
            let (a, b) = (short.image.as_ref().unwrap().rendered.as_ref().unwrap(),
                full.image.as_ref().unwrap().rendered.as_ref().unwrap());
            assert!(a.cache_key.is_some(), "the authored viewBox group owns its children");
            assert_eq!(a.document.nodes.len(), 5);
            assert_eq!(b.document.nodes.len(), 7);
            assert_eq!((short.origin, short.size), (full.origin, full.size));
            for scale in [0.5, 2.0] {
                let scoped = a.prepare(&short, scale, None, 0.0, false).unwrap();
                let reference = b.prepare(&full, scale, None, 0.0, false).unwrap();
                assert_eq!(format!("{scoped:?}"), format!("{reference:?}"));
            }
        }
        // An external mask reference suppresses the same node in the ordinary
        // display list, even when the referring group is hidden.
        let mut doc = scene.doc().clone();
        doc.nodes.push(moda_scene::types::RawNode::from_value(json!({
            "id":"external","type":"group","hidden":true,"children":[],"clipMaskNodeId":"a"
        })).unwrap());
        let external = Scene::from_document(doc).unwrap();
        let (mask, _) = capture(&external, MaskPageScope::default());
        let source = mask.image.unwrap().rendered.unwrap();
        assert_eq!(source.document.nodes.len(), 8);
        let (old, _) = capture(&scene, MaskPageScope::default());
        let former = old.image.unwrap().rendered.unwrap();
        assert_eq!(former.source_fingerprint, source.source_fingerprint);
        assert_ne!(former.cache_key, source.cache_key, "external clip binding must invalidate the capture");
    }

    #[test]
    fn isolated_path_keeps_the_sample_count_of_an_unrelated_backdrop() {
        use moda_scene::value::json;
        let shape = |id| json!({"id":id,"type":"path","width":24,"height":24,
            "points":[{"type":"move","x":0,"y":0},{"type":"line","x":24,"y":5},{"type":"line","x":0,"y":16}],
            "closed":true,"fills":[{"id":"f","paint":{"type":"solid","color":"#ffffff"}}]});
        let mut matte = shape("matte");
        matte["maskType"] = json!("luminance");
        let scene = scene(json!({"nodes":[
            {"id":"clip","type":"group","children":["matte","body"],"clipMaskNodeId":"matte"},matte,shape("body"),
            {"id":"other","type":"rectangle","x":48,"width":20,"height":20,
             "effects":[{"id":"blur","type":"background-blur","radius":4}]}
        ],"pages":[{"id":"p","width":90,"height":50,"nodeIds":["clip","other"]}]}));
        let plan = |scope| {
            let mut masks = PlanMasks { scope, ..Default::default() };
            masks.build_rendered_mask(&scene,"clip","matte",MaskType::Luminance,None,false).unwrap();
            let mask = &masks.masks[0];
            let source = mask.image.as_ref().unwrap().rendered.as_ref().unwrap();
            source.prepare(mask, 2., None, 0., false).unwrap()
        };
        let cold = plan(full_document(&scene));
        let scoped = plan(MaskPageScope::default());
        assert_eq!(cold.sample_count, 1);
        assert_eq!(format!("{cold:?}"), format!("{scoped:?}"));
    }

    #[test]
    fn isolated_shape_group_preserves_page_and_canvas_camera_inputs() {
        use moda_scene::value::json;
        for canvas in [false, true] {
            let roots = json!(["owner", "glass", "unrelated"]);
            let mut value = json!({
                "layoutMode":"freeform",
                "nodes":[
                    {"id":"owner","type":"group","children":["mask","body"],"clipMaskNodeId":"mask"},
                    {"id":"mask","type":"container","width":48,"height":36,"children":["ink"],"maskType":"luminance"},
                    {"id":"ink","type":"ellipse","x":5,"y":4,"width":24,"height":16,
                        "fills":[{"id":"f","paint":{"type":"solid","color":"#e8fef0"}}]},
                    {"id":"body","type":"rectangle","width":48,"height":36},
                    {"id":"glass","type":"rectangle","x":160,"width":12,"height":12,
                        "effects":[{"type":"background-blur","radius":3}]},
                    {"id":"unrelated","type":"rectangle","width":24,"height":24}
                ],
                "pages":[{"id":"first","width":36,"height":18,"nodeIds":[]},
                    {"id":"second","width":90,"height":50,"freeformX":12,"freeformY":32,"nodeIds":[]}],
                "canvasRootNodeIds":[]
            });
            if canvas { value["canvasRootNodeIds"] = roots; } else { value["pages"][1]["nodeIds"] = roots; }
            let capture = |scene: &Scene, scope| {
                let mut masks = PlanMasks { scope, ..Default::default() };
                masks.build_rendered_mask(scene, "owner", "mask", MaskType::Luminance, None, false).unwrap();
                masks.masks.pop().unwrap()
            };
            let mut keys = Vec::new();
            let mut scope = MaskPageScope::default();
            for radius in [3, 8, 0] {
                value["nodes"][4]["effects"][0]["radius"] = json!(radius);
                let scene = Scene::load(&value).unwrap();
                if !keys.is_empty() {
                    assert_eq!(scope.raster_stands(&scene, scene.node("glass").unwrap()), radius > 0);
                }
                scope.membership(&scene);
                let short = capture(&scene, MaskPageScope::default());
                let full = capture(&scene, full_document(&scene));
                let picture = |mask: &MaskPlan| mask.image.as_ref().unwrap().rendered.as_ref().unwrap()
                    .prepare(mask, 2., None, 0., false).unwrap();
                let source = short.image.as_ref().unwrap().rendered.as_ref().unwrap();
                assert!(source.document.nodes.iter().all(|row| row.id() != "unrelated"));
                assert_eq!((short.origin, short.size), (full.origin, full.size));
                let reference = picture(&full);
                assert_eq!(reference.sample_count == 1, radius > 0);
                assert_eq!(format!("{reference:?}"), format!("{:?}", picture(&short)));
                keys.push(source.cache_key.unwrap());
            }
            assert_eq!(keys[0], keys[1], "outside blur radius preserves raster mode");
            assert_ne!(keys[1], keys[2], "removing the last blur changes coverage");
        }
    }

    #[test]
    fn rendered_text_capture_key_tracks_its_sources_not_unrelated_glyphs() {
        let document = moda_scene::value::json!({
            "nodes": [
                {"id":"parent", "type":"group", "children":["mask", "other"]},
                {"id":"mask", "type":"group", "children":["text"]},
                {"id":"text", "type":"richtext", "vorkText":[0,0,1], "width":100, "height":30},
                {"id":"other", "type":"richtext", "vorkText":[1,0,1], "width":100, "height":30}
            ],
            "pages":[{"id":"page", "width":300, "height":200, "nodeIds":["parent"]}],
            "config":{}, "canvasRootNodeIds":[], "layoutMode":"vertical"
        });
        let capture = |value: &moda_scene::value::Value| {
            let scene = Scene::load(value).unwrap();
            let mut masks = PlanMasks { scope: MaskPageScope::default(), ..Default::default() };
            masks.build_rendered_mask(&scene, "parent", "mask", MaskType::Luminance, None, false).unwrap();
            masks.masks.pop().unwrap().image.unwrap().rendered.unwrap()
        };
        let key = |value: &_| capture(value).cache_key;
        assert!(key(&document).is_some(), "standalone native text reads its own occurrence");
        crate::text_draw::install_text_builder(Some(std::rc::Rc::new(|_, _, _, _, _|
            Ok(crate::text_draw::TextBuildOutcome::Empty))));
        let original_capture = capture(&document);
        assert!(original_capture.cache_key.is_some());
        assert!(original_capture.document.nodes.iter().all(|node| node.id() != "other"));
        let original = key(&document);
        assert!(original.is_some());
        let mut changed = document.clone();
        changed["nodes"][3]["vorkText"][2] = moda_scene::value::json!(2);
        assert_eq!(key(&changed), original);
        assert_eq!(capture(&changed).cache_key, original_capture.cache_key);
        for (node, field, value) in [
            (2, "vorkText", moda_scene::value::json!([0,0,2])),
            (0, "x", moda_scene::value::json!(10)),
            (1, "opacity", moda_scene::value::json!(0.5)),
            (2, "visible", moda_scene::value::json!(false)),
        ] {
            let mut changed = document.clone();
            changed["nodes"][node][field] = value;
            assert_ne!(key(&changed), original, "{field}");
            assert_ne!(capture(&changed).cache_key, original_capture.cache_key, "{field}");
        }
        let mut page = document.clone();
        page["pages"][0]["width"] = moda_scene::value::json!(400);
        assert_ne!(key(&page), original, "page clipping/layout participates");
        let mut outside = document.clone();
        outside["nodes"][1]["clipMaskNodeId"] = moda_scene::value::json!("other");
        assert!(key(&outside).is_none(), "external mask dependencies are not eligible");
        let mut native_text = document;
        native_text["nodes"][2].as_object_mut().unwrap().remove("vorkText");
        crate::text_draw::install_text_builder(None);
        assert!(key(&native_text).is_some(), "standalone box text");
        native_text["nodes"][3]["wrapsText"] = moda_scene::value::json!({});
        assert!(key(&native_text).is_none(), "a wrap object can change native layout");
    }

    use super::*;

    fn scene(json: moda_scene::value::Value) -> Scene {
        Scene::load(&json).unwrap()
    }

    #[test]
    fn compound_stroke_masks_match_visible_closure_dash_and_trim() {
        use crate::seams::DrawItem;
        use moda_scene::value::json;

        // M0 0H10 M20 0H30V10Z. The probe lies strictly inside the closing stroke.
        let points = json!([
            {"type":"move","x":0,"y":0}, {"type":"line","x":10,"y":0},
            {"type":"move","x":20,"y":0}, {"type":"line","x":30,"y":0},
            {"type":"line","x":30,"y":10}
        ]);
        let covers = |triangles: &[f32], [x, y]: [f32; 2]| {
            triangles.chunks_exact(6).any(|t| {
                let cross = |a: usize, b: usize| {
                    (t[b] - t[a]) * (y - t[a + 1]) - (t[b + 1] - t[a + 1]) * (x - t[a])
                };
                let edges = [cross(0, 2), cross(2, 4), cross(4, 0)];
                edges.iter().all(|&e| e > 0.0) || edges.iter().all(|&e| e < 0.0)
            })
        };

        for variant in ["solid", "dash", "trim"] {
            let mut stroke = json!({"id":"s","width":1,"paint":{"type":"solid","color":"#ffffff"}});
            if variant == "dash" {
                stroke["dash"] = json!([4, 4]);
                stroke["dashOffset"] = json!(3);
            }
            let mut path = json!({
                "id":"visible","type":"path","x":5,"y":5,
                "points":points,"closed":[false,true],"strokes":[stroke]
            });
            if variant == "trim" {
                path["trimPathStart"] = json!(0.75);
                path["trimPathEnd"] = json!(1.0);
            }
            for (mask_type, expected) in [("alpha", MaskType::Alpha), ("luminance", MaskType::Luminance)] {
                let mut mask = path.clone();
                mask["id"] = json!("mask");
                mask["maskType"] = json!(mask_type);
                let s = scene(json!({
                    "nodes":[path, mask,
                        {"id":"g","type":"group","children":["mask","content"],"clipMaskNodeId":"mask"},
                        {"id":"content","type":"rectangle","width":40,"height":20,
                         "fills":[{"id":"f","paint":{"type":"solid","color":"#ffffff"}}]}
                    ],
                    "pages":[{"id":"p","width":40,"height":20,"nodeIds":["visible","g"]}]
                }));
                let (plan, warnings) = crate::frame::build_coverage_plan(&s, 0, &Default::default()).unwrap();
                assert!(warnings.is_empty(), "{warnings:?}");
                let visible = plan.items.iter().find_map(|item| match item {
                    DrawItem::Body { node_id, geometry, .. } if node_id == "visible" => Some(geometry),
                    _ => None,
                }).expect("visible stroke");
                let band: Vec<_> = visible.positions.chunks_exact(6).zip(visible.vertex_types.chunks_exact(3))
                    .filter(|(_, types)| *types == [1.0; 3]).flat_map(|(tri, _)| tri.iter().copied()).collect();
                let m = &plan.masks[0];
                assert_eq!(m.mask_type, expected);
                assert_eq!(m.draws.len(), 1);
                assert!(matches!(m.draws[0].paint, MaskPaint::Solid([1.0, 1.0, 1.0, 1.0])));
                assert_eq!(m.positions.as_slice(), band, "{variant} {mask_type}");
                if variant == "solid" || variant == "trim" {
                    assert!(covers(&m.positions, [25.0, 5.05]));
                    assert!(!covers(&m.positions, [27.0, 4.0]));
                    assert_eq!(covers(&m.positions, [5.0, 0.1]), variant == "solid");
                }
            }
        }
    }

    #[test]
    fn empty_supported_mask_geometry_stays_empty() {
        // Coincident opposite windings have a positive box but no nonzero fill.
        for points in [
            moda_scene::value::json!([
                {"type":"move","x":0,"y":0}, {"type":"line","x":100,"y":0},
                {"type":"line","x":100,"y":100}, {"type":"line","x":0,"y":100}, {"type":"line","x":0,"y":0},
                {"type":"move","x":0,"y":0}, {"type":"line","x":0,"y":100},
                {"type":"line","x":100,"y":100}, {"type":"line","x":100,"y":0}, {"type":"line","x":0,"y":0}
            ]),
            moda_scene::value::json!([]),
        ] {
            let s = scene(moda_scene::value::json!({
                "nodes":[
                    {"id":"g","type":"group","children":["m","c"],"clipMaskNodeId":"m"},
                    {"id":"m","type":"path","width":100,"height":100,"closed":true,"points":points},
                    {"id":"c","type":"rectangle","width":100,"height":100}
                ],
                "pages":[{"id":"p","width":100,"height":100,"nodeIds":["g"]}]
            }));
            let geometry = mask_geometry_positions(s.node("m").unwrap(), Some(&s));
            assert!(geometry.positions.is_empty());
            assert!(geometry.fill_dropped.is_none());
            let mut masks = PlanMasks::default();
            let r = masks.mask_ref_for_node(&s, "c").expect("an empty mask must still clip");
            assert!(masks.masks[r.mask_id as usize].positions.is_empty(), "empty coverage became a box");
        }
    }

    fn group_clip_scene() -> Scene {
        scene(moda_scene::value::json!({
            "nodes": [
                {"id":"g","type":"group","x":240.0,"y":160.0,"children":["m","c"],
                 "clipMaskNodeId":"m"},
                {"id":"m","type":"rectangle","x":0.0,"y":0.0,"width":480.0,"height":360.0,
                 "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000000"}}],"cornerRadius":48.0},
                {"id":"c","type":"ellipse","x":-80.0,"y":-60.0,"width":360.0,"height":360.0,
                 "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#3a86ff"}}]}
            ],
            "pages": [{"id":"p","width":1280.0,"height":800.0,"nodeIds":["g"]}],
            "config": {"renderPageClipping": true}
        }))
    }

    #[test]
    fn clip_contains_ellipse_but_cuts_its_drawn_cubic() {
        let at = |degrees: f64| {
            (1920. * degrees.to_radians().cos(), 1000. + 1920. * degrees.to_radians().sin())
        };
        let (x0, y0) = at(-19.);
        let (x1, y1) = at(70.99);
        let s = scene(moda_scene::value::json!({
            "nodes":[{"id":"clip","type":"container","width":1920.1,"height":3000,
                      "clipContent":true,"children":["p"]},
                     {"id":"p","type":"path","points":[{"type":"move","x":x0,"y":y0},
                      {"type":"arc","x":x1,"y":y1,"rx":1920,"ry":1920,"xAxisRotation":0,"largeArc":false,"sweep":true}]}],
            "pages":[{"id":"page","width":2000,"height":3000,"nodeIds":["clip"]}]
        }));
        assert!(!container_clip_is_redundant(&s, s.node("clip").unwrap(), "p"));
    }

    /// Warped mask bounds must map each warped corner through the
    /// affine THEN take the AABB.
    /// A 30° rotation (NOT 90°, where the two orderings coincide) pins the
    /// ordering: taking the warped quad's local AABB first and mapping THAT
    /// box would include the image of the (edge, 100) box corner, which lies
    /// strictly outside the quad hull — a strictly larger canvas AABB.
    #[test]
    fn warped_mask_aabb_maps_corners_through_affine() {
        // 100x100 rect, rotated 30°, with a pure projective x-lean: matrix
        // [1,0,0, 0,1,0, 0.3,0,1] contracts the right edge to 100/1.3 ≈ 76.923
        // local px. Warped local corners: (0,0), (e,0), (e,e), (0,100) with
        // e = 100/1.3.
        let s = scene(moda_scene::value::json!({
            "nodes": [
                {"id":"m","type":"rectangle","x":0.0,"y":0.0,"width":100.0,"height":100.0,
                 "rotation":30.0,"fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000"}}],
                 "distort":{"type":"matrix","matrix":[1,0,0,0,1,0,0.3,0,1]}}
            ],
            "pages": [{"id":"p","width":800.0,"height":600.0,"nodeIds":["m"]}],
            "config": {"renderPageClipping": true}
        }));
        let node = s.node("m").expect("mask node");
        let (x, y, w, h) = node_canvas_aabb(&s, node).expect("aabb");

        let a = s.node_canvas_affine("m").expect("affine");
        let apply = |px: f64, py: f64| (a.a * px + a.c * py + a.e, a.b * px + a.d * py + a.f);
        let aabb_of = |pts: &[(f64, f64)]| {
            let min_x = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
            let max_x = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
            let min_y = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
            let max_y = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
            (min_x, min_y, max_x - min_x, max_y - min_y)
        };

        // Expected: corners-through-affine, THEN AABB.
        let e = 100.0 / 1.3;
        let quad = [(0.0, 0.0), (e, 0.0), (e, e), (0.0, 100.0)];
        let mapped: Vec<(f64, f64)> = quad.iter().map(|&(px, py)| apply(px, py)).collect();
        let (ex, ey, ew, eh) = aabb_of(&mapped);
        assert!((x - ex).abs() < 1e-9, "x {x} vs {ex}");
        assert!((y - ey).abs() < 1e-9, "y {y} vs {ey}");
        assert!((w - ew).abs() < 1e-9, "w {w} vs {ew}");
        assert!((h - eh).abs() < 1e-9, "h {h} vs {eh}");

        // The wrong ordering (local AABB of the warped quad, then affine)
        // must be STRICTLY larger at 30° — this is what the corner mapping
        // buys us.
        let boxed = [(0.0, 0.0), (e, 0.0), (e, 100.0), (0.0, 100.0)];
        let mapped_box: Vec<(f64, f64)> = boxed.iter().map(|&(px, py)| apply(px, py)).collect();
        let (_, _, ow, oh) = aabb_of(&mapped_box);
        assert!(
            ow * oh > w * h + 1e-6,
            "AABB-then-affine ({ow}x{oh}) must strictly over-approximate corners-then-AABB ({w}x{h})"
        );
    }

    #[test]
    fn mask_budget_accounts_for_the_output_and_work_before_recording_tiles() {
        let grid = coverage_placement([0.; 2], [1920., 1080.], 1., 8192).unwrap();
        let price = |[w, h]: [u32; 2], samples, _, _| u64::from(w) * u64::from(h) * u64::from(samples);
        let plan = |room| budget::coverage_budget(&[CoverageRequest { grid, feather: 0., filtered: false, draws: 1, stroke_draws: 0 }], 8192, Some(room), crate::device::MaskSampleCounts { color: 4, stencil: 4 }, price);
        let destination = 1920 * 1080;
        for room in [0, 1, destination, destination + MASK_GLOBALS_ALIGNMENT] {
            let Err(error) = plan(room) else { panic!("admitted {room} bytes"); };
            assert!(error.to_string().contains("insufficient mask coverage headroom"));
        }
        let room = destination + 2 * 1024 * 1024;
        let budget = plan(room).unwrap();
        let tiles = budget.tiles[0];
        assert!(tiles.len() > 1 && tiles.len() < 128);
        assert!(budget.bytes <= room);
        assert_eq!(tiles.iter().map(|t| u64::from(t.size[0]) * u64::from(t.size[1])).sum::<u64>(), destination);
        let attachments = mandatory_coverage_bytes([(tiles, false, false)].into_iter(), crate::device::MaskSampleCounts { color: 4, stencil: 4 }, price);
        assert!(budget.bytes >= attachments + 2 * budget.record_capacity as u64 * MASK_GLOBALS_ALIGNMENT
            + 3 * tiles.len() as u64 * budget::COMMAND_ALLOWANCE_BYTES);
    }

    #[test]
    fn full_width_rectangle_uses_white_before_sizing_visible_coverage() {
        let scene = scene(moda_scene::value::json!({
            "nodes":[{"id":"g","type":"group","children":["m","c"],"clipMaskNodeId":"m"},
                {"id":"m","type":"rectangle","x":-10,"width":8212,"height":64,
                 "fills":[{"id":"f","paint":{"type":"solid","color":"#fff"}}]},
                {"id":"c","type":"ellipse","width":8192,"height":64}],
            "pages":[{"id":"p","width":8192,"height":64,"nodeIds":["g"]}]
        }));
        let mut plan = PlanMasks::default();
        plan.mask_ref_for_node(&scene, "c").unwrap();
        let mut masks = plan.masks;
        let view = [0., 0., 8192., 64.];
        let mut child = masks[0].clone();
        child.ancestor = Some(0);
        masks.push(child);
        assert!(visible_masks(&masks, view, 1., [1., 1., 0., 0.], 8192).unwrap().is_none());
        let (full, placement) = coverage_layout(&masks, 1., [1., 1., 0., 0.], [1., 1., 0., 0.], 8192).unwrap();
        assert_eq!(full, [true, true]);
        assert!(placement.iter().all(|p| p.tex == [1, 1]));
        masks[0].invert = true;
        assert_eq!(full_rect_masks(&masks, [1., 1., 0., 0.]), [false, false]);
        assert!(visible_masks(&masks, view, 1., [1., 1., 0., 0.], 8192).is_err());
    }

    #[test]
    fn fractional_and_incomplete_rectangles_need_mask_coverage() {
        let scene = scene(moda_scene::value::json!({
            "nodes": [
                {"id":"g","type":"group","children":["m","c"],"clipMaskNodeId":"m"},
                {"id":"m","type":"rectangle","x":8,"y":8,"width":48,"height":48,
                 "fills":[{"id":"f","paint":{"type":"solid","color":"#fff"}}]},
                {"id":"c","type":"rectangle","width":64,"height":64}
            ],
            "pages":[{"id":"p","width":64,"height":64,"nodeIds":["g"]}]
        }));
        let mut plan = PlanMasks::default();
        plan.mask_ref_for_node(&scene, "c").unwrap();
        let mut mask = plan.masks.pop().unwrap();
        let aligned = [1., 1., 0., 0.];
        assert!(is_full_rect(&mask, aligned), "aligned rectangle fixture");
        assert!(!is_full_rect(&mask, [1., 1., 0.25, 0.]), "fractional edges need antialiasing");

        // The triangles share the top edge. Their areas sum to the rectangle's,
        // but they overlap at the top and leave a wedge uncovered at the bottom.
        mask.positions = vec![0., 0., 48., 0., 48., 48., 0., 0., 48., 0., 0., 48.].into();
        assert!(!is_full_rect(&mask, aligned), "the uncovered wedge needs to stay transparent");
    }

    /// A luminance mask is the luminance of the mask's picture as sRGB. In an sRGB plan a lone shape's paints
    /// reduce one by one. In a plan for an engine that blends in another encoding that holds for one layer of
    /// one solid colour; a shape with several layers, or a gradient, is its rendered picture, reduced once.
    /// Masks that read no colour (vector, alpha) keep the direct path.
    #[test]
    fn luminance_masks_beyond_one_solid_layer_are_rendered_in_a_working_colour() {
        let masked = |mask_type: &str, stroked: bool| {
            let strokes = if stroked {
                moda_scene::value::json!([{"id": "stroke-0", "paint": {"type": "solid", "color": "#ffffff"}, "width": 10, "opacity": 0.5}])
            } else {
                moda_scene::value::json!([])
            };
            scene(moda_scene::value::json!({
                "nodes": [
                    {"id":"g","type":"group","x":0.0,"y":0.0,"children":["m","c"],"clipMaskNodeId":"m"},
                    {"id":"m","type":"rectangle","x":0.0,"y":0.0,"width":100.0,"height":100.0,"maskType":mask_type,
                     "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000000"}}], "strokes": strokes},
                    {"id":"c","type":"rectangle","x":0.0,"y":0.0,"width":100.0,"height":100.0,
                     "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#ffffff"}}]}
                ],
                "pages": [{"id":"p","width":200.0,"height":200.0,"nodeIds":["g"]}],
                "config": {"renderPageClipping": true}
            }))
        };
        for (mask_type, stroked, working, rendered) in [
            ("luminance", true, false, false), ("luminance", false, true, false), ("luminance", true, true, true),
            ("alpha", true, true, false), ("vector", true, true, false),
        ] {
            let s = masked(mask_type, stroked);
            let mut pm = PlanMasks::default().in_working_color(working);
            let r = pm.mask_ref_for_node(&s, "c").expect("masked");
            let m = &pm.masks[r.mask_id as usize];
            assert_eq!(m.mode == 3, rendered, "{mask_type}, stroked {stroked}, working colour {working}: mode {}", m.mode);
            assert_eq!(m.image.as_ref().is_some_and(|image| image.rendered.is_some()), rendered, "{mask_type}, stroked {stroked}, working colour {working}");
        }
    }

    #[test]
    fn coverage_placement_preserves_native_density_and_outward_snap() {
        let p = coverage_placement([10.3, 20.6], [100.0, 50.0], 2.0, 16384).unwrap();
        assert_eq!(p.origin, [10., 20.5]);
        assert_eq!(p.tex, [201, 101]);
        let p = coverage_placement([0.; 2], [7680., 4320.], 1., 8192).unwrap();
        assert_eq!(p.tex, [7680, 4320]);
        assert_eq!(p.scale, 1.);
        assert!(coverage_placement([0.; 2], [9000., 100.], 1., 8192).is_err());
        assert!(coverage_placement([0.; 2], [10.; 2], f64::NAN, 8192).is_err());
    }

    #[test]
    fn feather_tiles_cover_every_output_texel_with_its_filter_support() {
        let grid = coverage_placement([0.; 2], [237., 181.], 1., 512).unwrap();
        let tiles = mask_tiles(grid, 4., 64, 512);
        let mut visits = vec![0u8; 237 * 181];
        for t in tiles.iter() {
            for axis in 0..2 {
                let lo = t.dest[axis] - t.source[axis];
                let hi = lo + t.grid.tex[axis];
                assert!(lo == 0 || t.source[axis] >= 6);
                assert!(hi == grid.tex[axis] || hi - t.dest[axis] - t.size[axis] >= 6);
            }
            for y in t.dest[1]..t.dest[1] + t.size[1] {
                for x in t.dest[0]..t.dest[0] + t.size[0] {
                    visits[(237 * y + x) as usize] += 1;
                }
            }
        }
        assert!(visits.into_iter().all(|n| n == 1));
    }

    #[test]
    fn effective_clip_intersects_rect_mask_aabb() {
        let s = group_clip_scene();
        let base = [0.0f32, 0.0, 1280.0, 800.0];
        let clip = effective_page_clip(&s, "c", base);
        assert_eq!(clip, Some([240.0, 160.0, 480.0, 360.0]));
        // Mask source itself is outside the chain walk only if it has no
        // masked ancestors — "m" is a child of g, so it intersects too.
        // Unmasked nodes keep the base clip.
        let clip_g = effective_page_clip(&s, "g", base);
        assert_eq!(clip_g, Some(base));
    }

    #[test]
    fn effective_clip_disjoint_nested_masks_is_none() {
        // Q-113: nested rect masks whose canvas AABBs do NOT intersect →
        // computeEffectivePageClip returns null (intersectRect :147-149).
        // Derived from fuzz s1101-032 (g-…-6 mask x∈[20,178] vs nested
        // g-…-13 mask x∈[216,336]).
        let s = scene(moda_scene::value::json!({
            "nodes": [
                {"id":"outer","type":"group","x":20.0,"y":458.0,
                 "children":["om","inner"],"clipMaskNodeId":"om"},
                {"id":"om","type":"rectangle","x":0.0,"y":0.0,"width":158.0,"height":115.0,
                 "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000"}}]},
                {"id":"inner","type":"group","x":196.0,"y":32.0,
                 "children":["im","t"],"clipMaskNodeId":"im"},
                {"id":"im","type":"rectangle","x":0.0,"y":0.0,"width":120.0,"height":114.0,
                 "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000"}}]},
                {"id":"t","type":"richtext","x":171.0,"y":24.0,"width":220.0,"height":140.0,
                 "htmlContent":"<p>x</p>"}
            ],
            "pages": [{"id":"p","width":700.0,"height":900.0,"nodeIds":["outer"]}],
            "config": {"renderPageClipping": true}
        }));
        let base = [0.0f32, 0.0, 700.0, 900.0];
        assert_eq!(effective_page_clip(&s, "t", base), None);
        // The inner mask's own clip is the outer ∩ page (non-empty).
        assert!(effective_page_clip(&s, "inner", base).is_some());
    }

    // -----------------------------------------------------------------------
    // `clip_to_node_box` (table cell text overflow)
    // -----------------------------------------------------------------------

    /// One richtext node on a page, with whatever extra fields the caller wants
    /// merged onto it (`clipTextToBounds`, `rotation`, …).
    fn richtext_scene(extra: moda_scene::value::Value) -> Scene {
        let mut node = moda_scene::value::json!({
            "id":"t","type":"richtext","x":40.0,"y":30.0,"width":120.0,"height":60.0,
            "htmlContent":"<p>overflowing cell text</p>"
        });
        let obj = node.as_object_mut().expect("node object");
        for (k, v) in extra.as_object().expect("extra object") {
            obj.insert(k.clone(), v.clone());
        }
        scene(moda_scene::value::json!({
            "nodes": [node],
            "pages": [{"id":"p","width":800.0,"height":600.0,"nodeIds":["t"]}],
            "config": {"renderPageClipping": true}
        }))
    }

    /// Without the flag the clip comes back verbatim. A present-but-falsy value
    /// (`false` or `null`) must behave the same — `truthy` is the gate, not
    /// mere presence.
    #[test]
    fn clip_to_node_box_without_flag_is_identity() {
        let base = [0.0f32, 0.0, 800.0, 600.0];
        for extra in [
            moda_scene::value::json!({}),
            moda_scene::value::json!({"clipTextToBounds": false}),
            moda_scene::value::json!({"clipTextToBounds": moda_scene::value::Value::Null}),
        ] {
            let s = richtext_scene(extra);
            let node = s.node("t").expect("richtext node");
            assert_eq!(clip_to_node_box(&s, node, base), Some(base));
        }
    }

    /// Flagged node whose box is strictly inside the incoming clip: the clip
    /// narrows to the node's canvas box exactly (this is what stops a table
    /// cell's text bleeding into its neighbours).
    #[test]
    fn clip_to_node_box_narrows_to_node_box() {
        let s = richtext_scene(moda_scene::value::json!({"clipTextToBounds": true}));
        let node = s.node("t").expect("richtext node");
        let base = [0.0f32, 0.0, 800.0, 600.0];
        assert_eq!(
            clip_to_node_box(&s, node, base),
            Some([40.0, 30.0, 120.0, 60.0])
        );
        // Composed with the page clip the way frame.rs's richtext arm does it.
        let eff = effective_page_clip(&s, "t", base).expect("page clip");
        assert_eq!(
            clip_to_node_box(&s, node, eff),
            Some([40.0, 30.0, 120.0, 60.0])
        );
    }

    /// DOCUMENTED RESIDUAL: the clip is an axis-aligned box, so a ROTATED node
    /// clips to the AABB of its rotated box — deliberately LOOSE, exactly like
    /// container `clipContent` / group rect masks above (all three go through
    /// `node_canvas_aabb`). Tight rotated clipping would need the R8 coverage
    /// path, which the MSDF/vector text pipelines do not bind.
    ///
    /// Analytic expectation for a 100x100 square at (150,150) rotated 45°:
    /// Moda's TRS rotates about the node's LOCAL ORIGIN (its top-left), not its
    /// centre (see `Scene::node_canvas_affine`), so the local corners map to (0,0),
    /// (±70.71, 70.71), (0, 141.42) and the canvas AABB is
    /// x ∈ [150 − 100/√2, 150 + 100/√2], y ∈ [150, 150 + 100·√2] — a 141.42
    /// square, TWICE the node box's area, and not even concentric with it. That
    /// slack is the residual, asserted here so a future tightening has to
    /// update this test deliberately.
    #[test]
    fn clip_to_node_box_rotated_is_a_loose_aabb() {
        let s = scene(moda_scene::value::json!({
            "nodes": [{"id":"t","type":"richtext","x":150.0,"y":150.0,
                       "width":100.0,"height":100.0,"rotation":45.0,
                       "clipTextToBounds":true,"htmlContent":"<p>x</p>"}],
            "pages": [{"id":"p","width":800.0,"height":600.0,"nodeIds":["t"]}],
            "config": {"renderPageClipping": true}
        }));
        let node = s.node("t").expect("richtext node");
        let base = [0.0f32, 0.0, 800.0, 600.0];
        let got = clip_to_node_box(&s, node, base).expect("non-empty");
        let half_diag = 100.0 / std::f32::consts::SQRT_2;
        let side = 100.0 * std::f32::consts::SQRT_2;
        let expected = [150.0 - half_diag, 150.0, side, side];
        for i in 0..4 {
            assert!(
                (got[i] - expected[i]).abs() < 1e-3,
                "component {i}: {got:?} vs {expected:?}"
            );
        }
        // Loose, not tight: strictly larger than the 100x100 node box.
        assert!(
            got[2] * got[3] > 100.0 * 100.0 + 1.0,
            "rotated clip {got:?} must over-approximate the node box"
        );
    }

    /// Flagged node disjoint from the incoming clip → `None`, which the richtext
    /// arm treats identically to a null effective clip (Q-113): consume z, draw
    /// nothing. Same `intersect_rect`, so degenerate (edge-touching) overlaps are
    /// empty too.
    #[test]
    fn clip_to_node_box_disjoint_is_none() {
        let s = richtext_scene(moda_scene::value::json!({"clipTextToBounds": true}));
        let node = s.node("t").expect("richtext node");
        // Node box is [40,30,120,60]; this clip lies entirely to its right.
        assert_eq!(clip_to_node_box(&s, node, [400.0, 30.0, 100.0, 60.0]), None);
        // Zero-area edge contact (clip starts exactly at the box's right edge)
        // is also None — `intersectRect`'s `x2 <= x` semantics.
        assert_eq!(clip_to_node_box(&s, node, [160.0, 30.0, 100.0, 60.0]), None);
    }

    #[test]
    fn nested_masks_compose_via_ancestor_index() {
        let s = scene(moda_scene::value::json!({
            "nodes": [
                {"id":"outer","type":"group","x":160.0,"y":120.0,
                 "children":["om","inner"],"clipMaskNodeId":"om"},
                {"id":"om","type":"rectangle","x":0.0,"y":0.0,"width":640.0,"height":480.0,
                 "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000"}}],"cornerRadius":120.0},
                {"id":"inner","type":"group","x":120.0,"y":80.0,
                 "children":["im","content"],"clipMaskNodeId":"im"},
                {"id":"im","type":"rectangle","x":0.0,"y":0.0,"width":400.0,"height":320.0,
                 "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000"}}]},
                {"id":"content","type":"ellipse","x":-60.0,"y":-60.0,"width":520.0,
                 "height":440.0,"fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#8338ec"}}]}
            ],
            "pages": [{"id":"p","width":1280.0,"height":800.0,"nodeIds":["outer"]}],
            "config": {"renderPageClipping": true}
        }));
        let mut pm = PlanMasks::default();
        let r = pm.mask_ref_for_node(&s, "content").expect("masked");
        let inner = &pm.masks[r.mask_id as usize];
        let anc = inner.ancestor.expect("inner mask composes outer");
        assert!(anc < r.mask_id as usize, "ancestors precede descendants");
        assert_eq!(pm.masks[anc].owner_node_id, "outer");
        assert_eq!(pm.masks[anc].origin, [160.0, 120.0]);
        assert_eq!(inner.origin, [160.0 + 120.0, 120.0 + 80.0]);
    }

    /// A distort-warped GEOMETRY mask clips to the warped
    /// silhouette — the coverage triangles must land inside the warped quad,
    /// not the unwarped box.
    #[test]
    fn warped_mask_coverage_uses_warped_geometry() {
        let warped = RawNode::from_value(moda_scene::value::json!({
            "id":"m","type":"rectangle","width":100.0,"height":100.0,"fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000"}}],
            "distort":{"type":"matrix","matrix":[1,0,0,0,1,0,0.3,0,1]}
        }))
        .unwrap();
        let positions = mask_geometry_positions(&warped, None).positions;
        assert!(!positions.is_empty());
        // The x-lean matrix contracts the right edge to 100/1.3 ≈ 76.92 local
        // px — no warped vertex may reach the unwarped x = 100 edge.
        let max_x = positions
            .chunks(2)
            .map(|p| p[0])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (max_x - 100.0 / 1.3).abs() < 1e-3,
            "warped coverage must end at the contracted edge, got {max_x}"
        );
    }

    fn text_mask_scene() -> Scene {
        scene(moda_scene::value::json!({
            "nodes": [
                {"id":"g","type":"group","x":70.0,"y":74.0,"children":["m","c"],
                 "clipMaskNodeId":"m"},
                {"id":"m","type":"richtext","x":0.0,"y":0.0,"width":1920.0,"height":1080.0,
                 "rotation":0,"scale":1,
                 "htmlContent":"<p style=\"font-size: 800px; font-family: &quot;Season Sans&quot;;\">UGC</p>"},
                {"id":"c","type":"rectangle","x":27.0,"y":162.0,"width":1839.0,"height":621.0,
                 "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#3a86ff"}}]}
            ],
            "pages": [{"id":"p","width":1920.0,"height":1080.0,"nodeIds":["g"]}],
            "config": {"renderPageClipping": true}
        }))
    }

    #[test]
    fn text_mask_builds_on_every_page() {
        // The export path built text-mask coverage on page 0 only (Q-95), so
        // page 2 of a PDF baked the children unclipped; the default builds it.
        let s = text_mask_scene();
        let mut pm = PlanMasks::default();
        let r = pm
            .mask_ref_for_node(&s, "c")
            .expect("text mask builds");
        assert_eq!(pm.masks[r.mask_id as usize].mode, 1, "text coverage mode");
    }

    #[test]
    fn text_mask_override() {
        let s = text_mask_scene();
        let mut pm = PlanMasks::with_text_masks(true);
        let r = pm
            .mask_ref_for_node(&s, "c")
            .expect("the text mask builds");
        assert_eq!(pm.masks[r.mask_id as usize].mode, 1, "text coverage mode");
        // The explicit false override drops it.
        let mut pm_off = PlanMasks::with_text_masks(false);
        assert!(pm_off.mask_ref_for_node(&s, "c").is_none());
    }

    fn inter_text_mask_scene() -> Scene {
        scene(moda_scene::value::json!({
            "nodes": [
                {"id":"g","type":"group","x":180.0,"y":240.0,"children":["m","c"],
                 "clipMaskNodeId":"m"},
                {"id":"m","type":"richtext","x":0.0,"y":0.0,"width":920.0,"height":320.0,
                 "rotation":0,"scale":1,
                 "htmlContent":"<p style=\"font-family: Inter; font-size: 160px; font-weight: 800; color: #000000\">MODA</p>"},
                {"id":"c","type":"rectangle","x":0.0,"y":0.0,"width":920.0,"height":320.0,
                 "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#3a86ff"}}]}
            ],
            "pages": [{"id":"p","width":1280.0,"height":800.0,"nodeIds":["g"]}],
            "config": {"renderPageClipping": true}
        }))
    }

    /// mask:text-alpha better tier: under the vector engine a vector-servable
    /// mask source renders the VECTOR raster (different letterforms), while a
    /// fallback-class source keeps the byte-identical Degraded raster; the
    /// coverage-quad GEOMETRY (logical size / origin) never changes tier.
    #[test]
    fn vector_arm_swaps_raster_pixels_but_never_geometry() {
        // Vector-servable (Inter): pixels differ, geometry identical.
        let s = inter_text_mask_scene();
        let mut degraded_pm = PlanMasks::default();
        let mut vector_pm = PlanMasks::default().with_vector_text_masks(true);
        let d = degraded_pm
            .mask_ref_for_node(&s, "c")
            .expect("degraded arm");
        let v = vector_pm.mask_ref_for_node(&s, "c").expect("vector arm");
        let dt = degraded_pm.masks[d.mask_id as usize]
            .text
            .as_ref()
            .expect("degraded MaskText");
        let vt = vector_pm.masks[v.mask_id as usize]
            .text
            .as_ref()
            .expect("vector MaskText");
        assert_eq!(dt.raster.logical_w, vt.raster.logical_w, "Q-68 geometry");
        assert_eq!(dt.raster.logical_h, vt.raster.logical_h, "Q-68 geometry");
        assert_eq!(dt.origin_canvas, vt.origin_canvas, "Q-68 anchor");
        assert_eq!(
            degraded_pm.masks[d.mask_id as usize].positions,
            vector_pm.masks[v.mask_id as usize].positions,
            "coverage quad must not change tier"
        );
        assert_ne!(
            dt.raster.rgba, vt.raster.rgba,
            "vector arm must swap in the vector letterforms"
        );

        // Fallback-class (a drop shadow — a silhouette gate): the vector arm
        // declines and the raster is byte-identical to the degraded arm.
        let s = scene(moda_scene::value::json!({
            "nodes": [
                {"id":"g","type":"group","x":180.0,"y":240.0,"children":["m","c"],
                 "clipMaskNodeId":"m"},
                {"id":"m","type":"richtext","x":0.0,"y":0.0,"width":920.0,"height":320.0,
                 "rotation":0,"scale":1,
                 "effects":[{"id":"drop-shadow-0","type":"drop-shadow","color":"#000000","blur":4.0,"offset":{"x":0.0,"y":4.0}}],
                 "htmlContent":"<p style=\"font-family: Inter; font-size: 160px; font-weight: 800; color: #000000\">MODA</p>"},
                {"id":"c","type":"rectangle","x":0.0,"y":0.0,"width":920.0,"height":320.0,
                 "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#3a86ff"}}]}
            ],
            "pages": [{"id":"p","width":1280.0,"height":800.0,"nodeIds":["g"]}],
            "config": {"renderPageClipping": true}
        }));
        let mut degraded_pm = PlanMasks::default();
        let mut vector_pm = PlanMasks::default().with_vector_text_masks(true);
        let d = degraded_pm
            .mask_ref_for_node(&s, "c")
            .expect("degraded arm");
        let v = vector_pm.mask_ref_for_node(&s, "c").expect("vector arm");
        assert_eq!(
            degraded_pm.masks[d.mask_id as usize]
                .text
                .as_ref()
                .unwrap()
                .raster,
            vector_pm.masks[v.mask_id as usize]
                .text
                .as_ref()
                .unwrap()
                .raster,
            "fallback-class mask must keep the Degraded raster byte-identical"
        );
    }

    /// Polygon mask must produce the hexagon's tessellated coverage, not the
    /// full-quad fallback (which clipped as a 420x420 square).
    #[test]
    fn polygon_mask_uses_polygon_geometry_not_full_quad() {
        let n = RawNode::from_value(moda_scene::value::json!({
            "id":"m","type":"polygon","width":420.0,"height":420.0,
            "sides":6,"fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000"}}]
        }))
        .unwrap();
        let positions = mask_geometry_positions(&n, None).positions;
        assert!(!positions.is_empty(), "polygon arm must tessellate");
        // A hexagon inscribed in 420x420 has NO vertex at the box corners;
        // the full-quad fallback does. Corner (0,0) must not appear.
        assert!(
            !positions
                .chunks(2)
                .any(|p| p[0].abs() < 1e-3 && p[1].abs() < 1e-3),
            "coverage contains the (0,0) box corner — full-quad fallback leaked"
        );
        // Top vertex (w/2, 0) of the inscribed hexagon must appear.
        assert!(
            positions
                .chunks(2)
                .any(|p| (p[0] - 210.0).abs() < 1e-3 && p[1].abs() < 1e-3),
            "inscribed-hexagon top vertex missing from coverage"
        );
    }

    #[test]
    fn star_mask_uses_star_geometry_not_full_quad() {
        let n = RawNode::from_value(moda_scene::value::json!({
            "id":"m","type":"star","width":200.0,"height":200.0,
            "numPoints":5,"innerRadiusRatio":0.5,"fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000"}}]
        }))
        .unwrap();
        let positions = mask_geometry_positions(&n, None).positions;
        assert!(!positions.is_empty(), "star arm must tessellate");
        assert!(
            !positions
                .chunks(2)
                .any(|p| p[0].abs() < 1e-3 && p[1].abs() < 1e-3),
            "coverage contains the (0,0) box corner — full-quad fallback leaked"
        );
    }

    #[test]
    fn line_mask_tessellates_stroke_geometry() {
        let n = RawNode::from_value(moda_scene::value::json!({
            "id":"m","type":"line","points":[0.0,0.0,100.0,0.0],
            "strokes": [{"id": "stroke-0", "paint": {"type": "solid", "color": "#000"}, "width": 10}]
        }))
        .unwrap();
        let positions = mask_geometry_positions(&n, None).positions;
        assert!(!positions.is_empty(), "line arm must tessellate its stroke");
        // The stroke band straddles the line (y in [-5, 5] for the default
        // center align) — full-quad fallback would sit at y in [0, h].
        assert!(
            positions.chunks(2).any(|p| p[1] < -1.0),
            "expected stroke coverage above the line's y=0 spine"
        );
    }

    #[test]
    fn a_pending_mask_surface_keeps_its_pixel_read() {
        let slot = crate::external_texture::CaptureTexture::pending([48, 32]);
        let node = RawNode::from_value(moda_scene::value::json!({
            "id":"m","type":"rectangle","width":48,"height":32,
            "fills":[{"id":"f","paint":{"type":"image","src":slot.key(),"placement":{"repeat":"no-repeat"}}}]
        })).unwrap();
        let moda_scene::paint::Paint::Image(image) = moda_scene::paint::top_fill(&node).unwrap().paint else { unreachable!() };
        let mask = image_mask_source(&node, &image).unwrap();
        assert_eq!(mask.surface.as_deref(), Some(slot.key()));
        assert_eq!([mask.width, mask.height], [48, 32]);
    }

    #[test]
    fn image_mask_requires_pattern_no_repeat() {
        let top_image_source = |node: &RawNode| match moda_scene::paint::top_fill(node)?.paint {
            moda_scene::paint::Paint::Image(image) => image_mask_source(node, &image),
            _ => None,
        };
        let tiled = RawNode::from_value(moda_scene::value::json!({
            "id":"m","type":"rectangle","width":64.0,"height":64.0,
            "fills": [{"id": "fill-0", "paint": {"type": "image", "src": "data:image/png;base64,xxxx", "placement": {"repeat": "repeat"}}}]
        }))
        .unwrap();
        assert!(
            top_image_source(&tiled).is_none(),
            "Q-21: tiling → geometry"
        );
        let no_pattern = RawNode::from_value(moda_scene::value::json!({
            "id":"m","type":"rectangle","width":64.0,"height":64.0,
            "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#000"}}]
        }))
        .unwrap();
        assert!(top_image_source(&no_pattern).is_none());
        // A valid distort falls back to (warped) geometry coverage —
        // the image-mask placement math cannot represent the warp.
        let warped = RawNode::from_value(moda_scene::value::json!({
            "id":"m","type":"rectangle","width":64.0,"height":64.0,
            "fills": [{"id": "fill-0", "paint": {"type": "image", "src": "data:image/png;base64,xxxx", "placement": {"repeat": "no-repeat"}}}],"distort":{"type":"matrix","matrix":[1,0,0,0,1,0,0.3,0.1,1]}
        }))
        .unwrap();
        assert!(top_image_source(&warped).is_none());
    }

}
