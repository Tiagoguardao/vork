//! The 2D canvas (END-STATE-API §7): a scene with `composition: {space: "2d"}` is a canvas of
//! `render.resolution` pixels (or its `viewBox` placed in them), origin top-left, y down, whose group, text
//! and path nodes paint in tree order. Each frame is drawn by Moda's 2D engine (`canvas_draw`): the canvas's
//! nodes as one Moda document, planned and drawn with Moda's pipelines into a 4x MSAA target. Text is laid
//! out by Moda's text engine (crates `moda-text`, `moda-text-draw`): each text node becomes Moda
//! `TextNodeSpec`s (its styled runs spans of its HTML), its glyph, word and line tracks Moda's per-code-point
//! unit transforms, and its batches are drawn where Moda's frame walk places the text node. Text Moda's
//! vector lane declines (right-to-left and complex scripts) is drawn by its degraded tier, a cosmic-text
//! raster. The canvas blends in encoded sRGB, as CSS and SVG do, or in the encoding its composition names
//! (`composition.color_space`): its authored colours and the pictures it paints are sRGB code values, which
//! Moda's engine converts where they enter it, before it filters or blends them (`canvas_draw::working_color`).
//! Frames are delivered to the destinations a 3D shot writes.
//!
//! Node clocks (§8) are the 3D renderer's: `active`, `time` and a node's own `animation` are evaluated by the
//! same animation plan, so an absent node draws nothing, children included, and a node's tracks run on its
//! local time. A world (`composition: {space: "3d"}`) is drawn by the 3D renderer at its node's local time and
//! placed as one picture (`canvas_world`).
use std::io::Write as _;
use crate::canvas_draw::Picture;
use moda_engine::frame::publication::{PictureGraph, PictureHost, PicturePlans};
use vork_limits::{EXR_FRAME_FIELD, OUTPUT_FRAME_DIGITS};
use vork_scene::v2::canvas::DrawingRead;
use moda_engine::external_texture::CaptureTexture;
use moda_text::vector::VectorFontMiss;
use crate::failure::{FailureKind, device, panicked, scene as scene_error, setup};
use crate::shot::{self, Output, RenderedShot};
use crate::Renderer;
use anyhow::{Context, Result, bail, ensure};
use glam::{DMat2, DVec2, Quat};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use vork_encode::{Backend, EncodeSettings, Encoder, Surface};
use vork_scene::v2::{self, NodeKind, TextUnit, TrackTarget, UnitProperty};
use vork_scene::Scene;
use crate::canvas_draw::{MediaPublication, PaintForm, PaintSource, TextPaintRevisions};

macro_rules! ensure_usage {
    ($condition:expr, $($message:tt)*) => {
        if !$condition { return Err(anyhow::anyhow!($($message)*).context(FailureKind::Usage)); }
    };
}

/// The levels of pieces, innermost first: a glyph's transform applies first, then its word's, then its line's.
const LEVELS: [TextUnit; 3] = [TextUnit::Glyphs, TextUnit::Words, TextUnit::Lines];

/// Columns in glyph, word and line order, shared with LEVELS.
struct TextLevels<T>([T; 3]);

impl<T> std::ops::Index<&TextUnit> for TextLevels<T> {
    type Output = T;
    fn index(&self, unit: &TextUnit) -> &T {
        &self.0[match unit { TextUnit::Glyphs => 0, TextUnit::Words => 1, TextUnit::Lines => 2 }]
    }
}

#[derive(Clone, Default)]
struct TextTracks {
    pieces: bool,
    paint_boxes: bool,
    paint_units: [Option<Arc<std::collections::BTreeSet<(TextUnit, usize)>>>; 2],
    glyphs: bool,
}

/// One node of the canvas tree, flattened in paint order.
struct Item {
    name: String,
    visible: bool,
    /// Dense index into the document's text and evaluated spec columns.
    text: Option<usize>,
    /// How Moda draws the node.
    node: crate::canvas_draw::Node,
}
/// What an item's evaluation starts from, held apart from the item's larger parts (its name, text and node) so
/// evaluating an item that only moves reads this alone: its parent, its placement and opacity at rest, a path's
/// keyed numbers at rest, and whether it is text.
struct Rest {
    parent: Option<usize>,
    transform: v2::Transform,
    opacity: f32,
    path: Option<crate::canvas_draw::PathValues>,
    text: bool,
}
/// Apply one numeric placement track in layer order. Both the initial evaluation and
/// subsequent writes to a placement column use the same blending arithmetic.
fn blend_placement(part: u8, transform: &mut v2::Transform, opacity: &mut f32,
    value: &[f32], weight: f32, additive: bool) {
    use crate::animation::{blend, BlendKind};
    use crate::canvas_draw::change;
    match part {
        change::TRANSLATION => blend(&mut transform.translation, value, weight, additive, BlendKind::Add),
        change::SCALE => blend(&mut transform.scale, value, weight, additive, BlendKind::Multiply),
        change::ROTATION => blend(transform.rotation_mut(), value, weight, additive, BlendKind::Rotation),
        change::OPACITY => blend(std::slice::from_mut(opacity), value, weight, additive, BlendKind::Add),
        _ => unreachable!("a numeric placement column"),
    }
}

/// Every item's children, in paint order, as one array.
struct Children {
    /// Item `i`'s children are `items[first[i]..first[i + 1]]`.
    first: Vec<usize>,
    items: Vec<usize>,
}
impl Children {
    /// From each item's parent. Items are in paint order, a parent before its children, so each item's
    /// children come out ascending.
    fn new(rest: &[Rest]) -> Self {
        let mut first = vec![0; rest.len() + 1];
        for parent in rest.iter().filter_map(|item| item.parent) { first[parent + 1] += 1; }
        for item in 0..rest.len() { first[item + 1] += first[item]; }
        let mut items = vec![0; first[rest.len()]];
        let mut next = first.clone();
        for (item, at_rest) in rest.iter().enumerate() {
            if let Some(parent) = at_rest.parent {
                items[next[parent]] = item;
                next[parent] += 1;
            }
        }
        Self { first, items }
    }
    fn of(&self, item: usize) -> &[usize] {
        &self.items[self.first[item]..self.first[item + 1]]
    }
}
/// A node of the canvas's scene, where the scene holds it, with its parent's item.
struct SceneNode<'a> {
    node: &'a v2::Node,
    parent: Option<usize>,
}
impl crate::animation::ClockNode for SceneNode<'_> {
    fn node(&self) -> &v2::Node { self.node }
    fn parent(&self) -> Option<usize> { self.parent }
    /// The mark is the 3D installer's; the canvas evaluates its items from their tracks.
    fn set_dynamic(&mut self) {}
}
/// A paint: straight-alpha sRGB, or `none`.
type Paint = Option<[f32; 4]>;
#[cfg(test)]
thread_local! {
    static TEXT_PAINT_INTERSECTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn text_paint_intersection(spec: &moda_text::ops::TextNodeSpec, leaf: std::ops::Range<usize>) -> std::ops::Range<usize> {
    #[cfg(test)]
    TEXT_PAINT_INTERSECTIONS.with(|count| count.set(count.get() + 1));
    spec.unit_range.as_ref().map_or(leaf.clone(), |range| range.start.max(leaf.start)..range.end.min(leaf.end))
}

/// A text node laid out once: Moda's spec at rest, and, in the code points of Moda's canonical plain text
/// (the space its unit transforms index), each glyph, word and line, with the ink box it covers at rest.
#[derive(Clone)]
struct TextItem {
    /// The node's HTML (each run a span with its font, naming its paint; the HTML as drawn, colours and all, when
    /// the degraded tier rasters it), its runs' colours, box and wrapping; no stroke, no motion.
    spec: moda_text::ops::TextNodeSpec,
    /// Each code point's run. This and the three tables below are of the text's content and layout, not its
    /// paints: text that takes new paints shares them.
    run_of: Arc<Vec<usize>>,
    code_points: usize,
    clip_source: bool,
    separate_letters: Arc<[bool]>,
    units: Arc<TextLevels<Vec<Vec<usize>>>>,
    /// Per level, the piece each code point belongs to.
    piece_of: Arc<TextLevels<Vec<Option<usize>>>>,
    /// Per level, each piece's ink box at rest (node px: left, top, right, bottom).
    boxes: Arc<TextLevels<Vec<Option<[f64; 4]>>>>,
    /// The centre of all the node's ink at rest: Moda turns every code point about it when all form one unit.
    centre: DVec2,
    /// Each code point's fill and stroke at rest (its run's, else the node's).
    fill: Vec<PaintSource>,
    stroke: Vec<PaintSource>,
    stroke_width: f64,
    tracks: TextTracks,
    /// The text laid out: the one layout its box, lines, ink boxes and draws read.
    layout: Arc<Laid>,
    /// The laid-out box (px): its width and the text's height.
    size: [f64; 2],
}
impl TextItem {
    fn draw_kind(&self, size: [f64; 2]) -> crate::canvas_draw::Kind {
        let programmed = self.fill.iter().chain(&self.stroke).any(|p| matches!(p, PaintSource::Program(_)));
        crate::canvas_draw::Kind::Text { size, programmed }
    }

    /// Boundaries follow authored runs and independently keyed paint units.
    fn paint_ranges(&self, stroke: bool) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        let keyed = self.tracks.paint_units[usize::from(stroke)].as_deref();
        let mut start = 0;
        std::iter::from_fn(move || {
            if start >= self.code_points { return None; }
            let end = (start + 1..self.code_points).find(|&cp| {
                self.run_of[cp] != self.run_of[start] || keyed.is_some_and(|units| LEVELS.iter().any(|level| {
                    let (a, b) = (self.piece_of[level][start], self.piece_of[level][cp]);
                    a != b && [a, b].into_iter().flatten().any(|i| units.contains(&(*level, i)))
                }))
            }).unwrap_or(self.code_points);
            let range = start..end;
            start = end;
            Some(range)
        })
    }
    /// Moda's vector lane declined this text (right-to-left or complex script); its degraded tier draws it.
    fn degraded(&self) -> bool { self.layout.vector.is_none() }
}
/// A text node's accepted layout, made once for its content and shared by every node with the same content: the
/// same HTML without its colours (text, runs, fonts and their axes, size, spacing, alignment, white space), box
/// width and wrapping, on this document's fonts. Where a node draws and in what colours is no part of it.
struct Laid {
    metrics: Vec<[f64; 2]>,
    /// Moda's vector layout; `None` when its vector lane declines the text and its degraded tier draws it.
    vector: Option<moda_text::vector::VectorLayout>,
    /// Retained with the shared fallback layout so every node using it can report its font failure.
    font_miss: Option<Box<VectorFontMiss>>,
    /// The box's width (px): the widest line when the text has no width of its own.
    width: f64,
    /// The text's height (px).
    height: f64,
    /// Per line, the source code points its segments hold, in order.
    lines: Vec<Vec<usize>>,

}
/// What lays text out: its HTML with paints named, not coloured (`TextHtml::layout`), its width and whether it wraps. The line-height policy is CSS for every node.
type LaidKey = (Arc<str>, Option<u64>, bool);
/// One glyph's, word's or line's animated fields, in the text node's space.
#[derive(Clone, PartialEq)]
struct UnitValue {
    translation: [f32; 3],
    rotation: [f32; 4],
    scale: [f32; 3],
    opacity: f32,
    /// Paint layers resolve after the sampled text layout is known.
    fill: Vec<UnitPaint>,
    stroke: Vec<UnitPaint>,
    origin: Option<[(f32, f32); 2]>,
}
#[derive(Clone, Default, PartialEq)]
struct UnitValues(Vec<((TextUnit, usize), UnitValue)>);

impl UnitValues {
    fn position(&self, key: &(TextUnit, usize)) -> Result<usize, usize> {
        self.0.binary_search_by_key(key, |entry| entry.0)
    }

    fn get(&self, key: &(TextUnit, usize)) -> Option<&UnitValue> {
        self.position(key).ok().map(|slot| &self.0[slot].1)
    }

    fn write(&mut self, key: (TextUnit, usize)) -> &mut UnitValue {
        let slot = match self.position(&key) {
            Ok(slot) => slot,
            Err(slot) => {
                self.0.insert(slot, (key, UnitValue::default()));
                slot
            }
        };
        &mut self.0[slot].1
    }
}

#[derive(Clone, PartialEq)]
enum UnitPaint {
    Css(Arc<crate::animation::style::StyleValue>, f32),
    Numeric([f32;4], f32, bool),
}

fn blend_unit_paint(rest: &PaintSource, layers: &[UnitPaint], targets: &[Option<PaintSource>], bounds: [f64; 4]) -> Result<PaintSource> {
    let mut paint = rest.clone();
    for (layer, target) in layers.iter().zip(targets) {
        paint = match layer {
            UnitPaint::Css(_, weight) =>
                crate::canvas_draw::blend_paint(&paint, target.as_ref().unwrap(), *weight, bounds)?,
            UnitPaint::Numeric(value, weight, additive) => {
                let mut color = paint.colour().unwrap_or([0.; 4]);
                crate::animation::blend(&mut color, value, *weight, *additive, crate::animation::BlendKind::Add);
                PaintSource::Color(color.map(|c| c.clamp(0., 1.)))
            }
        };
    }
    Ok(paint)
}

impl Default for UnitValue {
    fn default() -> Self {
        Self { translation: [0.; 3], rotation: [0., 0., 0., 1.], scale: [1.; 3], opacity: 1., fill: Vec::new(), stroke: Vec::new(), origin: None }
    }
}
/// One batch Moda draws, with its spec, model matrix in canvas pixels, and layout.
#[derive(Clone)]
struct Draw {
    spec: Arc<moda_text::ops::TextNodeSpec>,
    bitmap_brush: Option<Arc<BitmapBrushRecipe>>,
    model: [f32; 16],
    layout: Arc<Laid>,
}

struct BitmapBrushRecipe {
    size: [f64; 2],
    paints: Vec<Arc<moda_scene::value::Value>>,
}

type BitmapBrushRecipes = Vec<(Arc<moda_text::ops::BitmapBrushes>, Arc<BitmapBrushRecipe>)>;

/// A plan can outlive the next evaluated frame. It holds one shared directory of text rows.
/// Updating an item detaches its directory page and batch vector while earlier plans keep theirs.
const DRAW_ROWS_PER_PAGE: usize = 64;
type DrawPage = [Option<Arc<Vec<Draw>>>; DRAW_ROWS_PER_PAGE];

#[derive(Clone)]
struct TextDrawRows(Arc<Vec<Option<Arc<DrawPage>>>>);

impl TextDrawRows {
    fn new(items: usize) -> Self {
        Self(Arc::new(vec![None; items.div_ceil(DRAW_ROWS_PER_PAGE)]))
    }

    fn get(&self, item: usize) -> &[Draw] {
        self.0.get(item / DRAW_ROWS_PER_PAGE).and_then(Option::as_ref)
            .and_then(|page| page[item % DRAW_ROWS_PER_PAGE].as_ref())
            .map_or(&[], |row| row.as_slice())
    }

    fn slot(&mut self, item: usize) -> &mut Option<Arc<Vec<Draw>>> {
        let directory = Arc::make_mut(&mut self.0);
        let page = directory[item / DRAW_ROWS_PER_PAGE].get_or_insert_with(|| Arc::new(std::array::from_fn(|_| None)));
        &mut Arc::make_mut(page)[item % DRAW_ROWS_PER_PAGE]
    }

    fn replace(&mut self, item: usize, draws: &mut Vec<Draw>) {
        let next = (!draws.is_empty()).then(|| Arc::new(std::mem::take(draws)));
        if let Some(old) = std::mem::replace(self.slot(item), next).and_then(Arc::into_inner) {
            *draws = old;
        }
    }
}

impl std::ops::Index<usize> for TextDrawRows {
    type Output = [Draw];
    fn index(&self, item: usize) -> &[Draw] { self.get(item) }
}

#[cfg(test)]
impl std::ops::IndexMut<usize> for TextDrawRows {
    fn index_mut(&mut self, item: usize) -> &mut [Draw] {
        Arc::make_mut(self.slot(item).as_mut().expect("snapshot text row")).as_mut_slice()
    }
}

/// A canvas document: its text laid out, its fonts loaded, its tracks compiled.
pub(crate) struct Document {
    prepared: Arc<Prepared>,
    styles: RefCell<Vec<Option<Box<StyledItem>>>>,
    warned_evaluation: RefCell<Option<crate::warnings::Checkpoint>>,
    fonts: Fonts,
    /// The tracks' samples, reused from frame to frame.
    samples: RefCell<crate::animation::Samples>,
    media: RefCell<crate::canvas_draw::Media>,
    retained: RefCell<Option<crate::canvas_draw::Retained>>,
    text_specs: RefCell<Vec<Option<TextSpecs>>>,
    evaluated: RefCell<Option<Evaluated>>,
    /// Whether the installed scene is owed the whole evaluated table. A frame writes the scene as it ends
    /// (`write_rows`), so this is set only before the first install, after a failure part way through a write,
    /// and, for a canvas with worlds, after a frame that needs a whole write: those wait for the plan, which has
    /// the worlds' pictures.
    stale: std::cell::Cell<bool>,
    /// The text builder made of the evaluated table's batches; `None` when a frame changed a batch since.
    text: RefCell<Option<crate::canvas_draw::CanvasTextBuilder>>,
    /// Which document this is, unique in the process, and how many snapshots tests have taken of it.
    #[cfg(test)]
    id: u64,
    #[cfg(test)]
    snapshots: std::cell::Cell<u64>,
    /// Scratch for naming the changed items: per item, 0 or one more than its slot among them.
    item_marks: RefCell<Vec<u32>>,
    /// Frames by what changed since the frame before: unchanged, then each `ChangeKind`.
    changes: std::cell::Cell<[u64; 5]>,
}
/// Visit the sampled paints, including images selected by path, run and glyph tracks.
fn visit_image_paints(node: &crate::canvas_draw::Node, values: &crate::canvas_draw::Values, draws: &[Draw], mut image: impl FnMut(&str)) {
    for draw in draws {
        if let Some(program) = &draw.spec.program {
            for (src, _) in &program.fixed_fills.images { image(src); }
        }
    }
    let mut paint = |value: &moda_scene::value::Value| {
        if value["type"] == "image" && let Some(src) = value["src"].as_str() { image(src); }
    };
    if let (crate::canvas_draw::Kind::Path(path), Some(values)) = (&node.kind, &values.path) {
        for source in path.paints(values) {
            if let PaintSource::Moda(value) = source.as_ref() { paint(value); }
        }
    }
    fn text(parts: &[crate::canvas_draw::TextPart], paint: &mut impl FnMut(&moda_scene::value::Value)) {
        use crate::canvas_draw::TextPart;
        for part in parts {
            match part {
                TextPart::Paint { paint: value, .. } => paint(value),
                TextPart::Group { children, .. } => text(children, paint),
                TextPart::Batch(_) => {}
            }
        }
    }
    text(&values.text_composition, &mut paint);
}

/// The canvas evaluator's resolved movie paints, without frame decoding or GPU work.
pub(crate) struct SoundPaints {
    document: Document,
    items: Vec<usize>,
    names: RefCell<Vec<Option<BTreeSet<String>>>>,
    bindings: Vec<crate::animation::BindingPlan>,
    scratch: RefCell<crate::animation::SoundScratch>,
}

impl SoundPaints {
    pub(crate) fn new(scene: &Scene, base: &Path, wanted: &std::collections::HashSet<&str>, opened: &crate::footage::Opened) -> Result<Self> {
        let document = Document::new_with_paints(scene, base, Some(wanted), opened)?;
        let items: Vec<_> = document.items.iter().enumerate()
            .filter(|(_, item)| wanted.contains(item.name.as_str())).map(|(i, _)| i).collect();
        let names = RefCell::new(vec![None; items.len()]);
        let bindings = items.iter().map(|&item| {
            let tracks = document.tracks_of(item).iter().copied().filter(|&flat|
                document.kinds[flat as usize] == Some(ChangeKind::Content));
            document.plan.binding_plan(item, tracks)
        }).collect();
        let scratch = RefCell::new(document.plan.sound_scratch());
        Ok(Self { document, items, names, bindings, scratch })
    }

    pub(crate) fn items(&self) -> impl Iterator<Item = (&str, usize)> + '_ {
        self.items.iter().enumerate().map(|(slot, &item)| (self.document.items[item].name.as_str(), slot))
    }

    pub(crate) fn animated(&self, slot: usize) -> bool { !self.bindings[slot].is_empty() }

    pub(crate) fn sample(&self, slot: usize, instant: &vork_time::exact::Germ, first: i64, last: i64,
        scope_rate: Option<&vork_time::exact::Rational>) -> Result<i64> {
        let doc = &self.document;
        let binding = &self.bindings[slot];
        let item = self.items[slot];
        let mut names = self.names.borrow_mut();
        if binding.is_empty() && names[slot].is_some() { return Ok(last); }
        let mut samples = doc.samples.borrow_mut();
        let end = doc.plan.sample_binding(binding, instant, first, last, scope_rate,
            &mut self.scratch.borrow_mut(), &mut samples)?;
        if names[slot].is_none() || !samples.changed().is_empty() {
            let mut values = doc.unevaluated(item);
            let mut node = None;
            let mut draws = Vec::new();
            let mut styles = doc.styles.borrow_mut();
            let mut specs = doc.text_specs.borrow_mut();
            let units = doc.evaluate_item(&samples, item, true, &mut styles, &specs, &mut node, &mut values)?;
            if doc.rest[item].text && !values.transform.scale[..2].contains(&0.) {
                let style = styles[item].as_deref().filter(|_| node.is_some());
                doc.prepare_text(&samples, item, units, style, &mut node, &mut specs, &mut values, &mut draws)?;
            }
            let mut movies = BTreeSet::new();
            let node = node.as_deref().unwrap_or(&doc.items[item].node);
            visit_image_paints(node, &values, &draws, |name| { movies.insert(name.to_owned()); });
            names[slot] = Some(movies);
        }
        Ok(end)
    }

    pub(crate) fn shows(&self, item: usize, movie: &str) -> bool {
        self.names.borrow()[item].as_ref().expect("sampled paints").contains(movie)
    }
}

/// Bounds of every authored subtree at the last instant a question measured.
struct MeasuredBounds {
    time: vork_time::Request,
    boxes: Vec<Option<[f64; 4]>>,
    effect: Vec<Option<usize>>,
}
pub(crate) struct BoundsBatch {
    wanted: std::collections::HashSet<usize>,
    measured: Option<MeasuredBounds>,
}
impl MeasuredBounds {
    fn answer(&self, doc: &Document, item: usize, read: &str) -> Result<serde_json::Value> {
        if let Some(effect) = self.effect[item] {
            if doc.worlds.iter().any(|part| part.item == effect && part.is_group()) {
                bail!(anyhow::anyhow!("{read} of node {:?} depends on the compositor on {:?}; its output has no per-node bounds",
                    doc.items[item].name, doc.items[effect].name).context(FailureKind::Usage));
            }
            bail!(anyhow::anyhow!("{read} of node {:?} depends on mask, clip or filter on {:?}; remove it to measure the geometry",
                doc.items[item].name, doc.items[effect].name).context(FailureKind::Usage));
        }
        let Some([x, y, right, bottom]) = self.boxes[item] else {
            return Ok(serde_json::Value::Null);
        };
        if read == "bounds" {
            return Ok(serde_json::json!([[x, y], [right, bottom]]));
        }
        crate::ask::screen_box([x, y, right, bottom], f64::from(doc.page.size[0]), f64::from(doc.page.size[1]))
    }
}

/// Immutable installed inputs shared by concurrently sampled frames. Each document owns
/// its samples, stamped scene, planner and draw caches; no frame copies these inputs.
pub(crate) struct Prepared {
    opened: crate::footage::Opened,
    /// The canvas's scene, kept when its image graph or a view stage is prepared from it: it keeps a float
    /// picture (`float`), or it blends in another encoding than sRGB, which only its view turns into code
    /// values a reader or a display takes.
    view: Option<Scene>,
    /// `float`.
    float: bool,
    /// The encoding the canvas blends in (`composition.color_space`).
    working: v2::WorkingColorSpace,
    /// The image files the canvas's image graph may read, by name, each with its fixed time when it has one
    /// (`images.X.time`): every frame carries their instants (`Frame::images`).
    graph_images: Vec<(String, Option<vork_time::Clock>)>,
    paints: Arc<crate::canvas_program::Paints>,
    paint_spaces: Vec<v2::WorkingColorSpace>,
    images: v2::Table<v2::Image>,
    base: PathBuf,
    font_lists: Vec<Vec<PathBuf>>,
    /// What a restyling track starts from, for each item one names (`restyled_field`); `None` for every other
    /// item. By item.
    authored: Vec<Option<Box<Authored>>>,
    texts: Vec<TextItem>,
    items: Vec<Item>,
    /// Each item's rest values, by item.
    rest: Vec<Rest>,
    children: Children,
    /// Each named node's item.
    by_name: HashMap<String, usize>,
    plan: crate::animation::Plan,
    /// The output page Moda draws on: its size, the viewBox placement and the background.
    page: crate::canvas_draw::Page,
    /// The composited groups and worlds drawn as pictures in this canvas.
    worlds: Vec<PicturePart>,
    /// Each track's kind, by flat track index (every track of a canvas is authored, so that is `Plan::sampled`
    /// order); `None` for a control track (a layer's weight).
    kinds: Vec<Option<ChangeKind>>,
    /// Each track's item, when it targets a node of this canvas or a piece of its text.
    track_items: Vec<Option<usize>>,
    /// What a change of each track changes of its item (`canvas_draw::change`), by flat track index.
    track_parts: Vec<u8>,
    /// Each item's tracks, ascending: item `i`'s are `item_tracks[item_tracks_first[i]..item_tracks_first[i + 1]]`.
    /// An item is evaluated by blending these from its rest values, and visits no other track.
    item_tracks_first: Vec<u32>,
    item_tracks: Vec<u32>,
    /// The tracks of the page's background: the tracks that target no item and still draw.
    page_tracks: Vec<u32>,
}
impl Prepared {
    fn evaluation_text<'a>(&'a self, i: usize, specs: &'a mut [Option<TextSpecs>]) -> Option<(&'a TextItem, &'a mut Option<TextSpecs>)> {
        let slot = self.items[i].text?;
        Some((&self.texts[slot], &mut specs[slot]))
    }

    fn text_item(&self, item: &Item) -> Option<&TextItem> {
        item.text.map(|slot| &self.texts[slot])
    }
}
impl std::ops::Deref for Document {
    type Target = Prepared;
    fn deref(&self) -> &Prepared { &self.prepared }
}
/// A node's child scene and the item that places its picture in the parent.
struct PicturePart {
    item: usize,
    source: PictureSource,
}
enum PictureSource {
    Group(v2::Composition),
    World(Scene),
}
impl PicturePart {
    fn group_working(&self) -> Option<v2::WorkingColorSpace> {
        match &self.source {
            PictureSource::Group(group) => Some(group.working_space()),
            PictureSource::World(_) => None,
        }
    }
    fn is_group(&self) -> bool { matches!(self.source, PictureSource::Group(_)) }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum StyleField {
    Fill,
    Stroke,
    StrokeWidth,
    Property(v2::StyleProperty),
}

impl StyleField {
    fn name(self) -> &'static str {
        match self {
            Self::Fill => "fill",
            Self::Stroke => "stroke",
            Self::StrokeWidth => "stroke-width",
            Self::Property(property) => property.name(),
        }
    }
}

struct ReferenceFields {
    path_data: StyleField,
    dash_array: StyleField,
    filter: StyleField,
    clip_path: StyleField,
    mask: StyleField,
}

static REFERENCE_FIELDS: std::sync::LazyLock<ReferenceFields> = std::sync::LazyLock::new(|| {
    let property = |name| StyleField::Property(v2::StyleProperty::parse(name).expect("registered canvas field"));
    ReferenceFields { path_data: property("d"), dash_array: property("stroke-dasharray"), filter: property("filter"), clip_path: property("clip-path"), mask: property("mask") }
});

#[derive(Default, PartialEq)]
struct StyleFields(Vec<(StyleField, Arc<crate::animation::style::StyleValue>)>);

impl StyleFields {
    fn get(&self, key: StyleField) -> Option<&Arc<crate::animation::style::StyleValue>> {
        self.0.iter().find(|entry| entry.0 == key).map(|entry| &entry.1)
    }

    fn set(&mut self, key: StyleField, value: Arc<crate::animation::style::StyleValue>) {
        if let Some(entry) = self.0.iter_mut().find(|entry| entry.0 == key) {
            entry.1 = value;
        } else {
            // Preserve the authored field-application order when multiple tracks write one node.
            let position = self.0.partition_point(|entry| entry.0.name() < key.name());
            self.0.insert(position, (key, value));
        }
    }

    fn content(&self, include_paint: bool) -> impl Iterator<Item = &(StyleField, Arc<crate::animation::style::StyleValue>)> {
        self.0.iter().filter(move |(field, _)| match field {
            StyleField::Fill | StyleField::Stroke => include_paint,
            _ => *field != REFERENCE_FIELDS.filter && *field != REFERENCE_FIELDS.clip_path && *field != REFERENCE_FIELDS.mask,
        })
    }

}
struct StyledItem {
    fields: StyleFields,
    draw: Arc<crate::canvas_draw::Node>,
    text: Option<Arc<TextItem>>,
    revision: u64,
    text_revision: u64,
}
#[derive(Clone)]
struct TextSpecs {
    layout: Arc<Laid>,
    size: [f64; 2],
    paint_revisions: TextPaintRevisions,
    revision: u64,
    content_revision: u64,
    style_revision: Option<u64>,
    units: UnitValues,
    specs: Vec<Arc<moda_text::ops::TextNodeSpec>>,
    bitmap_brushes: BitmapBrushRecipes,
    composition: Vec<crate::canvas_draw::TextPart>,
    clip: Option<Arc<moda_text::ops::TextNodeSpec>>,
}
/// The scene's fonts as Moda's text lanes read them, shared with the text builder Moda's frame walk calls.
#[derive(Clone)]
struct Fonts {
    host: Arc<moda_text::TextHost>,
    store: std::rc::Rc<moda_text::vector::VectorFontStore>,
    collections: Arc<[Option<vork_std::moda::CollectionFaces>]>,
    /// The layouts in use, by content: an entry lives as long as a text item or draw holds it.
    layouts: std::rc::Rc<RefCell<Layouts>>,
}
#[derive(Default)]
struct Layouts {
    by_content: HashMap<LaidKey, std::sync::Weak<Laid>>,
    /// The entry count at which dropped layouts are next swept out.
    sweep_at: usize,
}
/// One instant of a canvas, as asked for. Its values are the document's evaluated table (`Evaluated`), which
/// stands at this instant until the next frame is evaluated.
struct PublishedGroups {
    captures: Vec<moda_engine::external_texture::SharedCapture>,
    errors: wgpu::Buffer,
    paints: Option<FramePaintErrors>,
}

impl PublishedGroups {
    fn enter(&self) -> Vec<moda_engine::external_texture::CaptureTexture> {
        self.captures.iter().map(|capture| capture.enter()).collect()
    }
}

struct Frame {
    groups: Option<PublishedGroups>,
    opaque_background: bool,
    paint_words: Arc<[u32]>,
    paint_images: Arc<crate::canvas_images::FrameImages>,
    /// The instant asked for, exactly: an authored view's `ctx.time`, and what its animated inputs are sampled
    /// at, so a view's keys fall on the same side of a boundary as the canvas's own.
    request: vork_time::Request,
    /// Each picture reads its node's local clock even when its parent is unchanged.
    worlds: Vec<Option<vork_time::Request>>,
    /// The instant each image of the canvas's image graph shows (`Document::graph_images`): scene time, or the
    /// image's own fixed or keyed time.
    images: Vec<(String, vork_time::exact::Germ)>,
}
/// Every item's values at one instant, and the text batches to draw.
#[derive(Clone)]
struct FrameState {
    background: Paint,
    nodes: Vec<Option<Arc<crate::canvas_draw::Node>>>,
    values: Vec<crate::canvas_draw::Values>,
    /// Each item's text batches in draw order, with an empty row for an item that draws none.
    draws: TextDrawRows,
    /// Which nodes draw at all: visible, present on their clocks, and so is every ancestor.
    shown: Vec<bool>,
    /// Items named as sources, omitted from their storage parent's children.
    referenced: Vec<bool>,
    /// Items with a live painted or referenced occurrence.
    drawing: Vec<bool>,
    /// Painted items that can request their own movie or sequence publication.
    media_reads: Vec<bool>,
    scopes: Arc<[ScopeInputs]>,
}
impl FrameState {
    /// Every text batch, in item order.
    #[cfg(test)]
    fn batches(&self) -> impl Iterator<Item = &Draw> {
        (0..self.values.len()).flat_map(|item| self.draws.get(item))
    }
}
/// The document's evaluated table: every item's values at the last frame evaluated, written in place by each
/// frame. There is one, it is never copied, and it has no revision: the document's samples stand at the same
/// frame, so the tracks the next sampling reports changed are what differs from it.
struct Evaluated {
    /// Presence per compiled clock domain. A domain change affects every bound node.
    present: Vec<bool>,
    state: FrameState,
}
/// What a frame changed of the evaluated table.
enum Changed {
    /// Nothing: the table stands.
    Nothing,
    /// These items, each with what of it changed (`canvas_draw::change`); and whether every changed track draws
    /// through an item of the canvas.
    Items(Vec<(usize, u8)>, bool),
    /// Every item was evaluated.
    Every,
}
/// A test's copy of the evaluated table at one frame: tests keep frames side by side, read their values and edit
/// them by hand, which the document's own table (one, in place) does not allow.
#[cfg(test)]
struct Snapshot {
    state: FrameState,
    /// The document it was taken of (`Document::id`), and which snapshot of that document it is, counted from one.
    document: u64,
    serial: u64,
    edited: bool,
}
#[cfg(test)]
impl std::ops::Deref for Snapshot {
    type Target = FrameState;
    fn deref(&self) -> &FrameState { &self.state }
}
#[cfg(test)]
impl std::ops::DerefMut for Snapshot {
    /// A test edits a frame's values by hand: the result is a state no evaluation made.
    fn deref_mut(&mut self) -> &mut FrameState {
        self.edited = true;
        &mut self.state
    }
}
/// What a track's change asks of a frame, decided once at install. Ordered by how much a frame redoes:
/// a frame's kind is the largest kind among the tracks whose sample or weight changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ChangeKind {
    /// A node's translation, rotation, scale or opacity: its placement, and its descendants'.
    Placement,
    /// A path's colour, the stops and geometry of a gradient of one form, or paint opacity: values of the paint
    /// it already has.
    PaintValue,
    /// Geometry, stroke shape, text, a paint's kind or a filter's parameters: that node is prepared again.
    Content,
    /// Which nodes draw, the page, and clip and mask relations.
    Structure,
}
impl ChangeKind {
    /// A track's kind, or `None` for a control track that draws nothing itself (a layer's weight): its effect
    /// is the changed weight of the tracks it drives, which carry their own kinds.
    /// `form` is the one paint form the track's values keep, if they do; `rest(node, fill)` the form of the
    /// path's paint at rest (a colour over a gradient, an image or `none` changes the paint's kind or presence;
    /// so does a gradient over one of another form). `path(node)` says the node is a path that owns its paints.
    fn of(target: &TrackTarget, numeric: bool, form: Option<PaintForm>, rest: impl Fn(&str, bool) -> Option<PaintForm>,
        path: impl Fn(&str) -> bool) -> Option<Self> {
        use v2::NodeProperty as P;
        Some(match target {
            TrackTarget::LayerWeight { .. } => return None,
            TrackTarget::Node { property: P::Translation | P::Rotation | P::Scale | P::Opacity, .. } if numeric => Self::Placement,
            // The writer drops an invisible node from the generated hierarchy.
            TrackTarget::Node { property: P::Visibility(_), .. } => Self::Structure,
            TrackTarget::Node { node, property: property @ (P::Fill | P::Stroke) } if form.is_some() && rest(node, *property == P::Fill) == form => Self::PaintValue,
            // Opacity scales whatever paint is there: a colour, a gradient or an image.
            TrackTarget::Node { node, property: P::FillOpacity | P::StrokeOpacity } if numeric && path(node) => Self::PaintValue,
            TrackTarget::Node { property: P::Style(p), .. } if matches!(p.name(), "clip-path" | "mask" | "mask-type" | "mix-blend-mode" | "isolation") => Self::Structure,
            TrackTarget::Render(v2::RenderProperty::Background) => Self::Structure,
            _ => Self::Content,
        })
    }
}

/// The node and the authored field a track restyles: a style, paint or stroke-width track's value is mixed from
/// that field as authored, and a changed content field makes the node again with the new value in it. `None`
/// for every other track. (A stroke-width track restyles a text node; a path's stroke width is a number of its
/// own.)
fn restyled_field(target: &TrackTarget) -> Option<(&str, StyleField)> {
    use v2::NodeProperty as P;
    match target {
        TrackTarget::Node { node, property: P::Style(p) } => Some((node.as_str(), StyleField::Property(*p))),
        TrackTarget::Node { node, property: P::Fill } => Some((node.as_str(), StyleField::Fill)),
        TrackTarget::Node { node, property: P::Stroke } => Some((node.as_str(), StyleField::Stroke)),
        TrackTarget::Node { node, property: P::StrokeWidth } => Some((node.as_str(), StyleField::StrokeWidth)),
        _ => None,
    }
}
/// An item some track restyles, as authored: the typed node (no children, no layers of its own), which a
/// restyle copies and writes its changed fields into, and the authored value of each field such a track names,
/// which that track's value is mixed from.
struct Authored {
    node: v2::Node,
    fields: Vec<(StyleField, serde_json::Value)>,
}
impl Authored {
    /// The authored value of a field a track names; null for one the node does not write.
    fn field(&self, name: StyleField) -> &serde_json::Value {
        static NULL: serde_json::Value = serde_json::Value::Null;
        self.fields.iter().find(|(field, _)| *field == name).map_or(&NULL, |(_, value)| value)
    }
}

/// A CSS colour (or `none`) as straight-alpha sRGB.
fn paint(here: &str, value: &str) -> Result<Paint> {
    v2::text::paint(value).with_context(|| here.to_string())
}
/// A paint as the CSS colour Moda reads, quantised to 8 bits a channel.
fn css(paint: [f32; 4]) -> String {
    let [r, g, b, a] = paint.map(|c| (c.clamp(0., 1.) * 255.).round() as u8);
    format!("rgba({r}, {g}, {b}, {})", f64::from(a) / 255.)
}
fn quantised(paint: Paint) -> Option<[u8; 4]> {
    paint.filter(|p| p[3] > 0.).map(|p| p.map(|c| (c.clamp(0., 1.) * 255.).round() as u8))
}

/// Moda reads one paragraph per preserved line and a span for each styled run on it. When tracks
/// address the node's glyphs, every letter is its own glyph: ligatures are off (`liga`, `clig`, `dlig` and
/// `hlig` 0, after the authored features), so a ligature spanning addressed glyphs draws as its letters.
fn html(kind: &NodeKind, family: &dyn Fn(Option<&v2::FontFiles>) -> String, separate_letters: &[bool]) -> Result<String> {
    Ok(text_markup(kind, family, separate_letters, false)?.0)
}
/// What lays a text node out, and its runs' colours.
struct TextHtml {
    /// The node's HTML with each run naming its paint (`--nf-paint`: the run's index; the empty line's is the run
    /// count) where the drawn HTML (`html`) has its `color`. Runs and shaping are those of the drawn HTML, and text
    /// that differs only in its colours has one layout.
    layout: String,
    /// The paints: each run's colour as Moda draws that `color`, then the empty line's (the node's own).
    colors: Vec<[f32; 4]>,
}
fn text_html(kind: &NodeKind, family: &dyn Fn(Option<&v2::FontFiles>) -> String, separate_letters: &[bool]) -> Result<TextHtml> {
    let (layout, colors) = text_markup(kind, family, separate_letters, true)?;
    Ok(TextHtml { layout, colors })
}
/// A run's flat fill as the CSS colour Moda reads: its own or the node's; white under a gradient or an image
/// (the paint is drawn through the glyphs' coverage), transparent for `none`.
fn run_fill(run: &v2::Run, fill: &v2::Paint) -> Result<String> {
    let fill = match run.fill.as_ref().unwrap_or(fill) {
        v2::Paint::None(_) => None,
        v2::Paint::Css(css) if !css.contains("gradient(") => v2::text::paint(css)?,
        _ => Some([1.; 4]),
    };
    Ok(fill.map(css).unwrap_or_else(|| "rgba(0, 0, 0, 0)".into()))
}
/// A text node's paints as a draw supplies them (`TextNodeSpec::run_colors`): each run's colour, then the empty
/// line's. What `text_markup` returns beside the HTML, without making the HTML.
fn text_colors(kind: &NodeKind) -> Result<Vec<[f32; 4]>> {
    let NodeKind::Text { content, fill, .. } = kind else { unreachable!() };
    content.runs().iter().chain([&v2::Run::default()]).map(|run| Ok(moda_text::vector::run_color(&run_fill(run, fill)?))).collect()
}
fn css_font_style(style: v2::FontStyle) -> &'static str {
    match style {
        v2::FontStyle::Normal => "normal",
        v2::FontStyle::Italic => "italic",
        v2::FontStyle::Oblique => "oblique",
    }
}

/// A text node's HTML and its runs' colours. `named`: each run names its paint (the layout's HTML); else each
/// run's `color` is its flat fill (the HTML as drawn, which the degraded tier rasters).
fn text_markup(kind: &NodeKind, family: &dyn Fn(Option<&v2::FontFiles>) -> String, separate_letters: &[bool], named: bool) -> Result<(String, Vec<[f32; 4]>)> {
    let NodeKind::Text { content, font_size, font_weight, font_style, font_variation_settings, font_feature_settings, letter_spacing,
        line_height, text_align, direction, white_space, tab_size, fill, .. } = kind else { unreachable!() };
    let runs = content.runs();
    let style = |index: usize, run: &v2::Run, paint: Option<usize>| -> Result<(String, String)> {
        let mut style = format!("font-family: '{}'; font-size: {}px; font-weight: {}; font-style: {}; letter-spacing: {}px", family(run.font.as_ref()),
            run.font_size.unwrap_or(*font_size), run.font_weight.unwrap_or(*font_weight).value(),
            css_font_style(run.font_style.unwrap_or(*font_style)),
            run.letter_spacing.unwrap_or(*letter_spacing));
        match line_height {
            v2::LineHeight::Normal(_) => style.push_str("; line-height: normal"),
            v2::LineHeight::Multiple(multiple) => style.push_str(&format!("; line-height: {multiple}")),
        }
        let variations = run.font_variation_settings.as_ref().unwrap_or(font_variation_settings);
        let features = run.font_feature_settings.as_ref().unwrap_or(font_feature_settings);
        if variations != "normal" { style.push_str(&format!("; font-variation-settings: {variations}")); }
        const NO_LIGATURES: &str = "\"liga\" 0, \"clig\" 0, \"dlig\" 0, \"hlig\" 0";
        match (features != "normal", separate_letters.get(index) == Some(&true)) {
            (true, true) => style.push_str(&format!("; font-feature-settings: {features}, {NO_LIGATURES}")),
            (true, false) => style.push_str(&format!("; font-feature-settings: {features}")),
            (false, true) => style.push_str(&format!("; font-feature-settings: {NO_LIGATURES}")),
            (false, false) => {}
        }
        let fill = run_fill(run, fill)?;
        match paint {
            Some(paint) => style.push_str(&format!("; {}: {paint}", moda_text::types::PAINT_PROPERTY)),
            None => style.push_str(&format!("; color: {fill}")),
        }
        Ok((vork_std::moda::escape_html(&style).replace('"', "&quot;"), fill))
    };
    // Each run's style and colour as drawn, then the empty line's (the node's own).
    let styled = runs.iter().chain([&v2::Run::default()]).enumerate()
        .map(|(paint, run)| style(paint, run, named.then_some(paint))).collect::<Result<Vec<_>>>()?;
    let colors: Vec<[f32; 4]> = styled.iter().map(|(_, fill)| moda_text::vector::run_color(fill)).collect();
    let styles: Vec<String> = styled.into_iter().map(|(style, _)| style).collect();
    let span = |run: usize, text: &str| format!("<span style=\"{}\">{}</span>", styles[run], vork_std::moda::escape_html(text));
    let mut block = format!("text-align: {}; direction: {}", text_align.css(), match direction { v2::Direction::Ltr => "ltr", v2::Direction::Rtl => "rtl" });
    let preserve = white_space.preserves_spaces();
    if preserve {
        let mode = if *white_space == v2::WhiteSpace::Pre { "pre" } else { "pre-wrap" };
        let size = tab_size.css().expect("validated tab size");
        block.push_str(&format!("; white-space: {mode}; tab-size: {size}; {}", styles[runs.len()]));
    }
    let laid = v2::laid_out_runs(content, *white_space);
    let mut lines = laid.split(|(c, _)| *c == '\n').peekable();
    let mut html = String::new();
    while let Some(line) = lines.next() {
        if preserve && line.is_empty() && !laid.is_empty() && lines.peek().is_none() {
            break; // A terminal line feed ends the last line without starting another.
        }
        if line.is_empty() && !preserve {
            // The paragraph supplies the font metrics when there are no runs.
            html.push_str(&format!("<p style=\"{block}; {}\"></p>", styles[runs.len()]));
        } else {
            let mut spans = String::new();
            let mut start = 0;
            while start < line.len() {
                let run = line[start].1;
                let end = line[start..].iter().position(|(_, r)| *r != run).map_or(line.len(), |n| start + n);
                spans.push_str(&span(run, &line[start..end].iter().map(|(c, _)| *c).collect::<String>()));
                start = end;
            }
            html.push_str(&format!("<p style=\"{block}\">{spans}</p>"));
        }
    }
    Ok((html, colors))
}

/// For each line of a layout (the source code points its segments hold), the code points of `plain` it holds:
/// its characters in order, the white space at its breaks with it.
fn line_code_points(layout: &[Vec<usize>], plain: &[char]) -> Vec<Vec<usize>> {
    let mut lines = Vec::new();
    let mut next = 0;
    for line in layout {
        let mut held = Vec::new();
        for &cp in line {
            if cp >= plain.len() { continue; }
            held.extend((next..=cp).filter(|&i| plain[i] != '\n'));
            next = next.max(cp+1);
        }
        lines.push(held);
    }
    if let Some(last) = lines.last_mut() { last.extend((next..plain.len()).filter(|&i| plain[i] != '\n')); }
    lines
}
fn text_binding(source: &PaintSource, context: &moda_text::ops::TextProgram) -> Option<moda_scene::paint::PathProgram> {
    match source { PaintSource::Program(b) => Some(moda_scene::paint::PathProgram { clock: context.clock, site: context.site, ..*b }), _ => None }
}

pub(super) fn union(a: Option<[f64; 4]>, b: [f64; 4]) -> [f64; 4] {
    match a { None => b, Some(a) => [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])] }
}

fn separate_text_runs(kind: &NodeKind, tracks: &TextTracks, media: &crate::canvas_draw::Media) -> Arc<[bool]> {
    if !tracks.glyphs && media.paints.separate_glyphs.is_empty() { return Arc::default(); }
    let NodeKind::Text { fill, stroke, stroke_width, content, .. } = kind else { return Arc::default() };
    let indexed = |p: &v2::Paint| matches!(p, v2::Paint::Material(m) if media.paints.separate_glyphs.contains(&m.material));
    // Existing glyph tracks address the node in its unligated layout.
    let runs = content.runs();
    let mut separate = vec![tracks.glyphs; runs.len()];
    for (flag, run) in separate.iter_mut().zip(runs.iter()) {
        *flag |= indexed(run.fill.as_ref().unwrap_or(fill))
            || (*stroke_width > 0. && indexed(run.stroke.as_ref().unwrap_or(stroke)));
    }
    separate.into()
}

fn build_text(
    node: &v2::Node, images: &v2::Table<v2::Image>, base: &Path,
    lists: &[Vec<PathBuf>], fonts: &Fonts,
    tracks: TextTracks, shaping: Option<Arc<[bool]>>,
    styles: &StyleFields, media: &crate::canvas_draw::Media,
) -> Result<Option<TextItem>> {
    v2::Scene::validate_text(node, images)?;
    let files = |font: &v2::FontFiles| -> Vec<PathBuf> {font.files().iter().map(|file|base.join(file)).collect()};
    Ok(match &node.kind {
                NodeKind::Text { font, content, font_weight, font_style, width, white_space, stroke_width, .. } => {
                    let separate_letters = shaping.unwrap_or_else(|| separate_text_runs(&node.kind, &tracks, media));
                    let font_list = |run_font: Option<&v2::FontFiles>| {
                        let list = files(run_font.unwrap_or(font));
                        lists.iter().position(|l| *l == list).expect("collected font list")
                    };
                    let family = |run_font: Option<&v2::FontFiles>| vork_std::moda::family(font_list(run_font));
                    for run in content.runs().iter().filter(|run| !run.content.is_empty()) {
                        let Some(collection) = &fonts.collections[font_list(run.font.as_ref())] else { continue };
                        let weight = run.font_weight.unwrap_or(*font_weight).value();
                        let style = css_font_style(run.font_style.unwrap_or(*font_style));
                        if let Some(available) = collection.available_if_missing(weight, style) {
                            crate::warnings::approximated("font_collection_face_unavailable",
                                serde_json::json!({"node": node.name, "font": run.font.as_ref().unwrap_or(font), "weight": weight, "style": style}),
                                format!("node {:?}: font collection list has no {style} face at weight {weight}; using CSS font matching. Available faces: {available}", node.name));
                        }
                    }
                    let TextHtml { layout: layout_html, colors } = text_html(&node.kind, &family, &separate_letters)?;
                    let layout_html: Arc<str> = layout_html.into();
                    let here = format!("node {:?}", node.name);
                    let laid = v2::laid_out_runs(content, *white_space);
                    let plain_text: String = laid.iter().map(|(ch, _)| *ch).collect();
                    let nowrap = width.is_none() || *white_space == v2::WhiteSpace::Nowrap;
                    let mut spec = moda_text::ops::TextNodeSpec {
                        node_id: node.name.clone(), html: layout_html.clone(), width: width.map(f64::from), opacity: 1., auto_width: nowrap, line_height_policy: moda_text::types::LineHeightPolicy::Css, ..Default::default()
                    };
                    // The layout is of the text without its colours: each run names its paint, and the draw has them.
                    // So the spec's HTML is the layout's, and a change of colour leaves it as it is.
                    spec.run_colors = Arc::new(colors);
                    // The degraded tier lays out and rasters the HTML as drawn, colours and all: it is made only for
                    // text that tier draws, and there the spec holds it.
                    let drawn = || self::html(&node.kind, &family, &separate_letters);
                    let accepted = fonts.lay_out(&spec, layout_html.clone(), &here, &drawn)?;
                    if let Some(miss @ (
                        VectorFontMiss::CollectionExtractionFailed { .. } | VectorFontMiss::CollectionParseFailed { .. }
                    )) = accepted.font_miss.as_deref() {
                        crate::warnings::approximated(
                            "font_collection_face_invalid",
                            serde_json::json!({"node": node.name}),
                            format!("{here} is using fallback text layout. {}", miss.detail()),
                        );
                    }
                    let is_degraded = accepted.vector.is_none();
                    if is_degraded { spec.html = drawn()?.into(); }
                    // Without a width the box is the widest line, so text-align places lines within it.
                    if width.is_none() { spec.width = Some(accepted.width); }
                    let plain: Vec<char> = plain_text.chars().collect();
                    let boundaries: Vec<_> = plain_text.char_indices().map(|(i, _)| i).chain([plain_text.len()]).collect();
                    let units = TextLevels(LEVELS.map(|unit| {
                        if unit == TextUnit::Lines { return line_code_points(&accepted.lines, &plain); }
                        v2::unit_ranges(&plain_text, unit).into_iter().map(|range| {
                            let start = boundaries.binary_search(&range.start).expect("unit start");
                            let end = boundaries.binary_search(&range.end).expect("unit end");
                            (start..end).collect::<Vec<_>>()
                        }).collect()
                    }));
                    let piece_of = TextLevels(LEVELS.map(|unit| {
                        let mut of = vec![None; plain.len()];
                        for (index, code_points) in units[&unit].iter().enumerate() {
                            for &cp in code_points { of[cp] = Some(index); }
                        }
                        of
                    }));
                    let run_of: Vec<usize> = laid.iter().map(|(_, run)| *run).collect();
                    let height = accepted.height;
                    // The box Moda's frame walk bounds the node by: its width, and the text's height.
                    let size = [spec.width.unwrap_or(0.), height];
                    let (fills, strokes) = text_paints(node, images, base, styles, media, size, &run_of)?;
                    let pieces_keyed = tracks.pieces;
                    if is_degraded {
                        ensure!(!pieces_keyed, "{here}: glyph, word and line tracks on right-to-left or complex-script text are not built yet");
                        ensure!(strokes.iter().all(|s| matches!(s, PaintSource::None)), "{here}: stroke on right-to-left or complex-script text is not built yet");
                    }
                    let (boxes, centre) = if (pieces_keyed || tracks.paint_boxes || fills.iter().chain(strokes.iter()).any(|p| matches!(p, PaintSource::Program(_)))) && !is_degraded {
                        let cp_boxes = accepted.vector.as_ref().map_or_else(Vec::new, |vector| vector.code_point_boxes(plain.len()));
                        let boxes = TextLevels(LEVELS.map(|unit| units[&unit].iter().map(|cps|
                            cps.iter().filter_map(|&cp| cp_boxes[cp]).fold(None, |a, b| Some(union(a, b)))
                        ).collect()));
                        let all = cp_boxes.iter().flatten().fold(None, |a, b| Some(union(a, *b)));
                        (boxes, all.map_or(DVec2::ZERO, |b| DVec2::new((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)))
                    } else {
                        (TextLevels(Default::default()), DVec2::ZERO)
                    };
                    Some(TextItem {
                        spec, run_of: Arc::new(run_of), code_points: plain.len(), clip_source: false, separate_letters, units: Arc::new(units), piece_of: Arc::new(piece_of), boxes: Arc::new(boxes), centre, fill: fills, stroke: strokes, stroke_width: f64::from(*stroke_width),
                        tracks, layout: accepted, size,
                    })
                }
                NodeKind::Node { .. } | NodeKind::Path { .. } => None,
                _ => bail!("node {:?}: only group, text and path nodes are built in a 2D canvas", node.name),
            })
}

/// Each code point's fill and stroke: its run's, else the node's (a paint track's value, in `styles`, when the run
/// has none of its own), resolved in the text's box. `run_of` is each code point's run.
fn text_paints(node: &v2::Node, images: &v2::Table<v2::Image>, base: &Path,
    styles: &StyleFields, media: &crate::canvas_draw::Media,
    size: [f64; 2], run_of: &[usize]) -> Result<(Vec<PaintSource>, Vec<PaintSource>)> {
    let NodeKind::Text { content, stroke, stroke_width, fill, .. } = &node.kind else { unreachable!() };
    let here = format!("node {:?}", node.name);
    let runs = content.runs();
    let bounds = Some([0., 0., size[0], size[1]]);
    let resolve = |field: StyleField, value:Option<&v2::Paint>, node_value:&v2::Paint| -> Result<PaintSource> {
        if value.is_none() {
            if let Some(crate::animation::style::StyleValue::Paint(paint))=styles.get(field).map(|v|v.as_ref()) {
                return crate::canvas_draw::resolve_animated_paint(images,base,bounds.unwrap(),paint,media);
            }
        }
        crate::canvas_draw::resolve_paint(images,base,value.unwrap_or(node_value),bounds,&format!("{here}: {}", field.name()),media)
    };
    let paints = |field: StyleField, node_value: &v2::Paint,
        run_value: for<'a> fn(&'a v2::Run) -> Option<&'a v2::Paint>| -> Result<Vec<PaintSource>> {
        let default = resolve(field, None, node_value)?;
        let mut css_paints = HashMap::new();
        if let v2::Paint::Css(css) = node_value {
            if styles.get(field).is_none() { css_paints.insert(css, default.clone()); }
        }
        let per_run = runs.iter().map(|run| {
            match run_value(run) {
                None => Ok(default.clone()),
                Some(value @ v2::Paint::Css(css)) => match css_paints.entry(css) {
                    std::collections::hash_map::Entry::Occupied(paint) => Ok(paint.get().clone()),
                    std::collections::hash_map::Entry::Vacant(slot) =>
                        Ok(slot.insert(resolve(field, Some(value), node_value)?).clone()),
                },
                value => resolve(field, value, node_value),
            }
        }).collect::<Result<Vec<_>>>()?;
        Ok(run_of.iter().map(|&run| per_run[run].clone()).collect())
    };
    let fills = paints(StyleField::Fill, fill, |run| run.fill.as_ref())?;
    let strokes = if *stroke_width > 0. {
        paints(StyleField::Stroke, stroke, |run| run.stroke.as_ref())?
    } else { vec![PaintSource::None; run_of.len()] };
    Ok((fills, strokes))
}

/// The text `kept` with the paints `node` has: what `build_text` makes of `node` when only its fill or stroke
/// differs from the node `kept` was made from, for text Moda's vector lane draws. Its layout, box, pieces and HTML
/// do not depend on those, so none is made again or copied (the tables are shared): the runs' colours and each
/// code point's paints are made.
fn repainted_text(node: &v2::Node, kept: &TextItem, images: &v2::Table<v2::Image>, base: &Path,
    styles: &StyleFields, media: &crate::canvas_draw::Media) -> Result<TextItem> {
    v2::Scene::validate_text(node, images)?;
    let (fill, stroke) = text_paints(node, images, base, styles, media, kept.size, &kept.run_of)?;
    let mut spec = kept.spec.clone();
    spec.run_colors = Arc::new(text_colors(&node.kind)?);
    // Every part is named, so a part added to the text is placed here as shared or as made again.
    Ok(TextItem {
        spec, fill, stroke,
        run_of: kept.run_of.clone(), units: kept.units.clone(), piece_of: kept.piece_of.clone(), boxes: kept.boxes.clone(), layout: kept.layout.clone(),
        separate_letters: kept.separate_letters.clone(), code_points: kept.code_points, clip_source: kept.clip_source, centre: kept.centre, stroke_width: kept.stroke_width,
        tracks: kept.tracks.clone(), size: kept.size,
    })
}

/// The files a canvas reads that the scene's other sources do not list: its font files and the files of the
/// images its paints name, authored or keyed. Record a numbered pattern as a dependency on the
/// sequence reader. Its observation supplies the ordered members and their rate.
pub(crate) fn sources(scene: &Scene, base: &Path, inputs: &mut crate::InputSources, opened: &crate::footage::Opened) -> Result<()> {
    let reads = scene.paint_reads();
    let mut result = reads.check().map_err(anyhow::Error::from);
    let mut painted = BTreeSet::new();
    for read in reads.all() {
        match &read.input {
            v2::PaintInput::Font(font) => inputs.paths.extend(font.files().iter().map(|file| base.join(file))),
            v2::PaintInput::Image(name) | v2::PaintInput::MaterialImage { image: name, .. } => { painted.insert(name); }
            _ => {}
        }
    }
    for name in painted {
        // An unknown name is the document's error to report.
        let Some(image) = scene.images.get(name) else { continue };
        if image.render.is_some() && result.is_ok() {
            result = Err(anyhow::anyhow!("cannot enumerate inputs for rendered paint image {name:?}"));
        }
        let Some(file) = image.file.as_deref() else { continue };
        let path = base.join(file);
        if crate::footage::is_sequence(&path) {
            inputs.painted_sequences.insert(path);
        } else {
            if crate::footage::is_media(&path) {
                if let Err(error) = opened.revision(&path) && result.is_ok() {
                    result = Err(error.context(format!("open painted media {}", path.display())));
                }
            } else {
                inputs.optional_stills.insert(path.clone());
            }
            inputs.paths.insert(path);
        }
    }
    result
}

fn world_capture(scene: &Scene, scale: [f64; 2]) -> ([f64; 4], [u32; 2]) {
    let [x, y, w, h] = scene.canvas_view_box().map(f64::from);
    ([x, y, x + w, y + h],
        [(w * scale[0]).round().max(1.) as u32, (h * scale[1]).round().max(1.) as u32])
}

impl Document {
    /// Lay out every text node of a canvas scene and compile its tracks.
    pub(crate) fn new(scene: &Scene, base: &Path) -> Result<Self> {
        Self::new_with_paints(scene, base, None, &Default::default())
    }

    /// With a selection, keep the full clock tree and prepare only the named items' paint and layout.
    pub(crate) fn new_with_paints(scene: &Scene, base: &Path, wanted: Option<&std::collections::HashSet<&str>>, opened: &crate::footage::Opened) -> Result<Self> {
        Self::prepare_document(scene, base, wanted, opened, None)
    }

    fn prepare_document(scene: &Scene, base: &Path, wanted: Option<&std::collections::HashSet<&str>>,
        opened: &crate::footage::Opened, previous: Option<(&Self, &BTreeSet<&Path>)>) -> Result<Self> {
        ensure!(scene.is_canvas(), "not a 2D canvas");
        let includes = |name: &str| wanted.is_none_or(|wanted| wanted.contains(name));
        let [w, h] = scene.render.resolution;
        let composition = scene.composition.as_ref().expect("a canvas has a composition");
        let aspect = v2::AspectRatio::parse(composition.preserve_aspect_ratio.as_deref()).map_err(anyhow::Error::msg)?;
        let (scale, offset) = aspect.placement(scene.canvas_view_box(), [w, h]);
        // The worlds' insides are documents of their own; this one holds their nodes, empty.
        let whole = scene;
        let outer = scene.without_compositions()?;
        let scene: &Scene = &outer;
        let tracks = scene.resolved_tracks()?;
        let reads = scene.paint_reads();
        reads.check()?;
        let mut lists = Vec::new();
        let mut font_references = BTreeMap::new();
        for read in reads.all().iter().filter(|read| includes(&read.node)) {
            let v2::PaintInput::Font(font) = &read.input else { continue };
            let field = match (read.target.is_some(), read.role == v2::PaintRole::RunFont) {
                (false, false) => "font",
                (false, true) => "content.font",
                (true, false) => "animation.font",
                (true, true) => "animation.content.font",
            };
            let list: Vec<_> = font.files().iter().map(|file| {
                let path = base.join(file);
                font_references.entry(path.clone()).or_insert((file, &read.node, field));
                path
            }).collect();
            if !lists.contains(&list) { lists.push(list); }
        }
        let fonts = if let Some((old, _)) = previous.filter(|(old, _)| old.font_lists == lists && old.fonts.host.uses_current_font_inputs()) {
            old.fonts.clone()
        } else {
            let faces = vork_std::moda::read(&lists, |path| {
                let source = opened.files.source(path);
                let fix = "restore a readable .ttf, .otf, .ttc or .otc file or correct its path";
                let bytes = source.read().map_err(|error| crate::source_error(error.into(),
                    || {
                        let (file, node, field) = &font_references[path];
                        let reference = v2::diagnostics::file_reference(&format!("node {node:?}.{field}"), file, &source.name);
                        format!("{reference}: {fix}")
                    },
                    |error| error.context(format!("font {}: {fix}", source.name.display()))));
                (source.name, bytes)
            })?;
            let (host, collections) = vork_std::moda::canvas_host(faces)?;
            let host = Arc::new(host);
            Fonts { store: std::rc::Rc::new(host.vector_font_store_lenient()), host, collections: collections.into(), layouts: Default::default() }
        };
        // Which pieces' fields each text node's tracks key, and CSS colour keys read once.
        let mut keyed = HashMap::<&str, TextTracks>::new();
        for (_, target) in &tracks {
            let TrackTarget::Text { node, unit, index, property } = target else { continue };
            let fields = keyed.entry(node.as_str()).or_default();
            fields.pieces = true;
            if matches!(property, UnitProperty::Fill | UnitProperty::Stroke) {
                let keyed = fields.paint_units[usize::from(*property == UnitProperty::Stroke)].get_or_insert_with(Default::default);
                Arc::make_mut(keyed).insert((*unit, *index));
            }
            if *unit == TextUnit::Glyphs {
                fields.glyphs = true;
            }

        }
        let previous_media = previous.map(|(doc, files)| (doc.media.borrow(), files));
        let (mut media, materials) = crate::canvas_draw::Media::with_readers(scene, base, wanted, opened,
            previous_media.as_ref().map(|(readers, files)| (&**readers, *files)))?;
        // The scene's nodes in paint order, each where the scene holds it, with its parent's item: a walk with
        // its own stack, so the tree's depth costs no call stack.
        let mut flat: Vec<SceneNode> = Vec::new();
        let mut open = vec![(None, scene.nodes.iter())];
        while let Some((parent, siblings)) = open.last_mut() {
            match siblings.next() {
                Some(node) => {
                    let parent = *parent;
                    open.push((Some(flat.len()), node.children.iter()));
                    flat.push(SceneNode { node, parent });
                }
                None => { open.pop(); }
            }
        }
        let mut plan = crate::animation::Plan::compile_in(scene, base, None, opened)?;
        plan.mark_canvas_nodes(&mut flat)?;
        for read in reads.all() {
            if matches!(read.input, v2::PaintInput::Material(_)) && read.target.is_some()
                && matches!(read.role, v2::PaintRole::Fill | v2::PaintRole::Stroke) && includes(&read.node) {
                keyed.entry(&read.node).or_default().paint_boxes = true;
            }
        }
        let paints = Arc::new(crate::canvas_program::Paints::install(scene, base, materials, &mut plan)?);
        media.bind_materials(scene,base,opened,&paints.image_names)?;
        media.paints = paints.clone();
        let mut items = Vec::with_capacity(flat.len());
        let mut texts = Vec::new();
        let mut path_count = 0;
        // The fields each node's tracks restyle.
        let mut restyled: HashMap<&str, Vec<StyleField>> = HashMap::new();
        for (node, field) in tracks.iter().filter_map(|(_, target)| restyled_field(target)) {
            let fields = restyled.entry(node).or_default();
            if !fields.contains(&field) { fields.push(field); }
        }
        let mut authored: Vec<Option<Box<Authored>>> = Vec::with_capacity(flat.len());
        let mut references = Vec::with_capacity(flat.len());
        let mut worlds = Vec::new();
        let mut rest: Vec<Rest> = Vec::with_capacity(flat.len());
        let mut paths = crate::canvas_draw::Paths::default();
        for &SceneNode { node, parent } in &flat {
            let selected = includes(&node.name);
            let text = if selected {
                build_text(node, &scene.images, base, &lists, &fonts, keyed.get(node.name.as_str()).cloned().unwrap_or_default(), None, &StyleFields::default(), &media)?
            } else { None };
            // A stroke-width track restyles a text node only.
            let fields: Vec<StyleField> = restyled.get(node.name.as_str()).into_iter().flatten().copied()
                .filter(|field| *field != StyleField::StrokeWidth || text.is_some()).collect();
            let piece_shaping = !paints.individual_units.is_empty() && text.as_ref().is_some_and(|t| t.tracks.paint_units.iter().any(Option::is_some));
            authored.push(if !selected || (fields.is_empty() && !piece_shaping) { None } else {
                let mut source_node=node.without_children();
                source_node.animation.clear();
                let fields = fields.into_iter().map(|field| {
                    source_node.field_value(field.name()).map(|value| (field, value))
                }).collect::<Result<_, _>>()?;
                Some(Box::new(Authored { node: source_node, fields }))
            });
            let boundary = node.composition.as_ref().filter(|c| c.space == v2::Space::World || !c.compositor.is_empty());
            let kind = match (&node.kind, &text) {
                (_, Some(text)) => text.draw_kind(text.size),
                _ if wanted.is_none() && boundary.is_some_and(|c| c.space == v2::Space::Canvas) => {
                    worlds.push(PicturePart { item: items.len(), source: PictureSource::Group(boundary.unwrap().clone()) });
                    crate::canvas_draw::Kind::World { bounds: [0., 0., f64::from(w), f64::from(h)] }
                }
                _ if boundary.is_some() && wanted.is_none() => {
                    // The world's picture fills the canvas's box, at the output's pixel density.
                    let (bounds, px) = world_capture(whole, scale);
                    worlds.push(PicturePart { item: items.len(), source: PictureSource::World(whole.world_part(&node.name, px)?) });
                    crate::canvas_draw::Kind::World { bounds }
                }
                (NodeKind::Path { .. }, _) if selected => {
                    path_count += 1;
                    let clock = paints.clock_slot(&plan, items.len())?;
                    crate::canvas_draw::Kind::Path(paths.intern(&scene.images, base, node, &media, clock)?)
                }
                _ => crate::canvas_draw::Kind::Group,
            };
            let filter = match &node.filter {
                Some(filter) if selected => crate::canvas_draw::parse_filter(filter).with_context(|| format!("node {:?}", node.name))?,
                _ => Default::default(),
            };
            let draw = crate::canvas_draw::Node { parent, clip_path: None, mask: None, mask_type: node.mask_type, blend: node.mix_blend_mode, isolation: node.isolation, filter, kind };
            rest.push(Rest { parent, transform: node.transform.clone(), opacity: node.opacity, text: text.is_some(),
                path: match &draw.kind { crate::canvas_draw::Kind::Path(path) => Some(path.values), _ => None } });
            items.push(Item { name: node.name.clone(), visible: node.visibility.visible, text: text.map(|text| {
                let slot = texts.len();
                texts.push(text);
                slot
            }), node: draw });
            references.push((node.clip_path.clone(), node.mask.clone()));
        }
        let by_name: HashMap<String, usize> = items.iter().enumerate().filter(|(_, item)| !item.name.is_empty()).map(|(i, item)| (item.name.clone(), i)).collect();
        // clip-path and mask name nodes; the scene checked that they exist.
        for (i, (clip_path, mask)) in references.into_iter().enumerate() {
            items[i].node.clip_path = clip_path.and_then(|name| by_name.get(&name).copied());
            items[i].node.mask = mask.and_then(|name| by_name.get(&name).copied());
        }
        let children = Children::new(&rest);
        let mut clip_sources = vec![false; items.len()];
        let mut pending: Vec<_> = items.iter().filter_map(|item| item.node.clip_path).collect();
        for (track,target) in &tracks {
            if matches!(target,TrackTarget::Node{property:v2::NodeProperty::Style(p),..} if p.name()=="clip-path") {
                if let v2::Values::Inline(values)=&track.values {pending.extend(values.iter().filter_map(|v|v.as_str().and_then(|name|by_name.get(name).copied())));}
            }
        }
        while let Some(source) = pending.pop() {
            if std::mem::replace(&mut clip_sources[source], true) { continue; }
            pending.extend(children.of(source).iter().copied());
        }
        for (source, _) in clip_sources.into_iter().enumerate().filter(|(_,used)| *used) {
            if let Some(slot) = items[source].text { texts[slot].clip_source = true; }
        }
        // Static line counts are authoritative only if no track can change layout.
        // Animated layouts are checked against the sampled pieces in frame().
        let dynamic_lines: BTreeSet<_> = tracks.iter()
            .filter_map(|(_, target)| target.changes_text_pieces(TextUnit::Lines)).collect();
        for (track, target) in &tracks {
            let TrackTarget::Text { node, unit: TextUnit::Lines, index, .. } = target else { continue };
            if dynamic_lines.contains(node.as_str()) { continue; }
            let Some(text) = by_name.get(node).and_then(|&i| items[i].text.map(|slot| &texts[slot])) else { continue };
            let count = text.units[&TextUnit::Lines].len();
            ensure!(*index < count, "track {}: node {node:?} has {count} lines; index {index} is past the end", v2::display_path(&track.path));
        }
        let samples = RefCell::new(plan.samples_naming_changes());
        let mut kinds: Vec<Option<ChangeKind>> = {
            // Paths own their paints; text paints are part of glyph batches.
            let path = |name: &str| by_name.get(name).and_then(|&i| match &items[i].node.kind {
                crate::canvas_draw::Kind::Path(path) if items[i].text.is_none() => Some(path),
                _ => None,
            });
            let samples = samples.borrow();
            plan.sampled(&samples).zip(plan.sampled_paint_forms()).map(|((target, sample, _, _), form)|
                ChangeKind::of(target, matches!(sample, crate::animation::Sample::Numeric(_)), form,
                    |name, fill| path(name).and_then(|path| path.paint_form(fill)), |name| path(name).is_some())).collect()
        };
        // A paint that any track can turn into another form is content for every track on it: layers mix.
        {
            let samples = samples.borrow();
            let paint_of = |target: &TrackTarget| match target {
                TrackTarget::Node { node, property: property @ (v2::NodeProperty::Fill | v2::NodeProperty::Stroke) } =>
                    Some((node.clone(), *property == v2::NodeProperty::Fill)),
                _ => None,
            };
            let unstable: BTreeSet<(String, bool)> = plan.sampled(&samples).zip(&kinds)
                .filter(|(_, kind)| **kind != Some(ChangeKind::PaintValue))
                .filter_map(|((target, ..), _)| paint_of(target)).collect();
            for ((target, ..), kind) in plan.sampled(&samples).zip(&mut kinds) {
                if paint_of(target).is_some_and(|paint| unstable.contains(&paint)) { *kind = Some(ChangeKind::Content); }
            }
        }
        let track_items: Vec<Option<usize>> = plan.sampled(&samples.borrow()).map(|(target, ..)| match target {
            TrackTarget::Node { node, .. } | TrackTarget::Text { node, .. } => by_name.get(node).copied(),
            _ => None,
        }).collect();
        let track_parts: Vec<u8> = plan.sampled(&samples.borrow()).map(|(target, ..)| match target {
            TrackTarget::Node { property: v2::NodeProperty::Translation, .. } => crate::canvas_draw::change::TRANSLATION,
            TrackTarget::Node { property: v2::NodeProperty::Rotation, .. } => crate::canvas_draw::change::ROTATION,
            TrackTarget::Node { property: v2::NodeProperty::Scale, .. } => crate::canvas_draw::change::SCALE,
            TrackTarget::Node { property: v2::NodeProperty::Opacity, .. } => crate::canvas_draw::change::OPACITY,
            TrackTarget::Node { property: v2::NodeProperty::Style(p), .. } if p.name() == "filter" => crate::canvas_draw::change::FILTER,
            _ => crate::canvas_draw::change::REST,
        }).collect();
        // The sampler names tracks by flat index, and these tables are in authored-track order: the same order
        // when every track is authored, as a canvas's are (only an imported clip's channels have no target).
        ensure!(kinds.len() == plan.track_count() && track_items.len() == plan.track_count(),
            "internal: a canvas track without an authored target");
        let mut item_tracks_first = vec![0u32; items.len() + 1];
        for item in track_items.iter().flatten() { item_tracks_first[item + 1] += 1; }
        for item in 0..items.len() { item_tracks_first[item + 1] += item_tracks_first[item]; }
        let mut item_tracks = vec![0u32; item_tracks_first[items.len()] as usize];
        {
            let mut next = item_tracks_first.clone();
            for (track, item) in track_items.iter().enumerate() {
                if let Some(item) = item {
                    item_tracks[next[*item] as usize] = track as u32;
                    next[*item] += 1;
                }
            }
        }
        let page_tracks: Vec<u32> = plan.sampled(&samples.borrow()).enumerate()
            .filter(|(_, (target, ..))| matches!(target, TrackTarget::Render(v2::RenderProperty::Background)))
            .map(|(track, _)| track as u32).collect();
        let item_marks = RefCell::new(vec![0; items.len()]);
        let background = match &scene.render.background {
            v2::Background::Css(color) => Some(vork_std::moda::css_color(color).context("render.background")?),
            _ => None,
        };
        let working = composition.working_space();
        let page = crate::canvas_draw::Page {
            keyed: (path_count >= crate::canvas_draw::MIN_PACKED_PATHS).then(|| Arc::new(
                track_items.iter().flatten().copied().filter(|&i| rest[i].path.is_some()).collect())),
            size: [w, h], scale, offset, background, working: crate::canvas_draw::working_color(working) };
        let text_specs = RefCell::new((0..texts.len()).map(|_| None).collect());
        let styles = RefCell::new((0..items.len()).map(|_| None).collect());
        // The precision rule: the canvas holds a world, it authors a view or an image graph, or it blends in
        // linear light.
        let float = worlds.iter().any(|part| !part.is_group()) || composition.view.is_some() || !composition.compositor.is_empty() || working.is_linear();
        let graph_images = whole.compositor_image_reads(whole.compositor()).into_iter()
            .filter_map(|name| whole.images.get(&name).map(|image| image.time.clone()).map(|time| (name, time))).collect();
        let mut paint_spaces = vec![working];
        for space in worlds.iter().filter_map(PicturePart::group_working) {
            if !paint_spaces.contains(&space) { paint_spaces.push(space); }
        }
        let prepared = Arc::new(Prepared {
            opened: opened.clone(),
            view: (float || !worlds.is_empty() || working != v2::WorkingColorSpace::Srgb).then(|| whole.clone()),
            float, working, graph_images, paints, paint_spaces, images: scene.images.clone(), base: base.into(),
            font_lists: lists, authored, items, texts, rest,
            children, by_name, plan, page, worlds, kinds, track_items, track_parts,
            item_tracks_first, item_tracks, page_tracks,
        });
        Ok(Self { prepared, fonts, samples, styles, media: RefCell::new(media),
            retained: Default::default(), text_specs, evaluated: Default::default(), warned_evaluation: Default::default(),
            stale: std::cell::Cell::new(true), text: Default::default(), changes: Default::default(), item_marks,
            #[cfg(test)]
            id: Self::next_id(),
            #[cfg(test)]
            snapshots: Default::default(),
        })
    }
    #[cfg(test)]
    fn next_id() -> u64 {
        static IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }
    /// Item `i` as authored. Only an item a track restyles is read this way, and `new` kept exactly those.
    fn authored(&self, i: usize) -> Result<&Authored> {
        self.authored[i].as_deref().with_context(|| format!("internal: node {:?} is restyled by a track and was not kept as authored", self.items[i].name))
    }
    /// Publish static images and any direct footage frames this installation holds.
    pub(crate) fn install_images(&self) -> Result<()> {
        let media = self.media.borrow();
        media.restore_frames();
        let nodes: Vec<&crate::canvas_draw::Node> = self.items.iter().map(|item| &item.node).collect();
        let paints: Vec<_> = self.texts.iter()
            .flat_map(|text| text.fill.iter().chain(&text.stroke)).collect();
        crate::canvas_draw::install_images(&media.files, &media.publications, &nodes, &paints)
    }
    /// Whether the canvas keeps a float picture (RGBA16F) instead of the 8-bit one a browser's canvas keeps:
    /// only when something in it needs the precision. It holds a world, whose viewed picture arrives floating
    /// point; it authors a view or an image graph (`composition.compositor`), which read and return float
    /// colour; or it blends in linear light (`Linear Rec.709`, `Linear Rec.2020`, `ACEScg`), whose dark
    /// values eight bits cannot hold. An encoded space (sRGB, Display P3) holds its code values in eight bits.
    /// A float picture is rounded once, where it reaches an 8-bit destination; an 8-bit picture is copied as
    /// it is.
    pub(crate) fn float(&self) -> bool {
        self.float
    }
    /// The encoding the canvas blends in.
    pub(crate) fn working(&self) -> v2::WorkingColorSpace {
        self.working
    }
    /// The canvas's picture at `request` as the world that reads it takes it: associated sRGB code values,
    /// Rgba8Unorm as drawn or, where the picture is not that already (a float canvas, an authored view,
    /// another working encoding), Rgba16Float with its image graph and its view applied
    /// (`Pictures::reader_stage`). `errors`: the shader diagnostics of the frame the picture is drawn for, where its graph and its
    /// view record a result they cannot use; that frame refuses it where it is collected. Without them each
    /// one's own error word is read back here, which waits for the GPU.
    #[cfg(test)]
    pub(crate) fn draw(&self, engine: &crate::canvas_draw::Engine, worlds: &Pictures, renderer: &Renderer, request: &vork_time::Request,
        errors: Option<&wgpu::Buffer>) -> Result<wgpu::Texture> {
        let (picture, receipt) = self.draw_for_world(engine, worlds, renderer, request, errors)?;
        if let Some(receipt) = receipt {
            let (tx, rx) = std::sync::mpsc::channel();
            receipt.readback.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
            renderer.wait(None)?;
            rx.recv()??;
            receipt.collect()?;
        }
        Ok(picture)
    }

    pub(crate) fn draw_for_world(&self, engine: &crate::canvas_draw::Engine, worlds: &Pictures, renderer: &Renderer,
        request: &vork_time::Request, errors: Option<&wgpu::Buffer>) -> Result<(wgpu::Texture, Option<FramePaintErrors>)> {
        let mut reads = Vec::new();
        let picture = self.draw_picture(engine, worlds, renderer, request, errors, &mut reads)?;
        // A later shutter sample can overwrite these words before the world's
        // encoder submits. Snapshot on the producer queue; collect on its frame.
        let receipt = FramePaintErrors::snapshot(renderer, reads);
        Ok((picture, receipt))
    }

    fn draw_picture(&self, engine: &crate::canvas_draw::Engine, worlds: &Pictures, renderer: &Renderer,
        request: &vork_time::Request, errors: Option<&wgpu::Buffer>, paints: &mut Vec<PaintRead>) -> Result<wgpu::Texture> {
        let frame = self.frame(request)?;
        let (drawn, _) = worlds.draw(renderer, self, &frame, None, engine, errors, Some(paints), None, None, || {})?;
        if let Some(e) = &worlds.paint_errors { paints.push(e.read.clone()); }
        if errors.is_none() {
            if let Some(word) = &worlds.group_errors { word.check(renderer)?; }
            else if let Some(graph) = &worlds.graph { graph.check(renderer)?; }
        }
        let Some(view) = &worlds.view else { return Ok(drawn) };
        view_picture(renderer, view, &drawn, &frame.request, &frame.request, errors)
    }

    /// Frames evaluated so far, by what changed since the frame before.
    pub(crate) fn change_counters(&self) -> serde_json::Value {
        let [unchanged, placement, paint_value, content, structure] = self.changes.get();
        serde_json::json!({"unchanged": unchanged, "placement": placement, "paint_value": paint_value,
            "content": content, "structure": structure})
    }

    pub(crate) fn measure_image_time(
        &self,
        name: &str,
        image: &v2::Image,
        request: &vork_time::Request,
    ) -> Result<vork_time::exact::Germ> {
        let mut samples = self.plan.samples();
        self.plan.sample_request_into(request.numeric()?, request, &mut samples)?;
        let scene_time = self.plan.sampled_scene(&samples, request)?;
        self.plan.footage_time(&samples, scene_time, name, image.time.as_ref())?
            .with_context(|| format!("ask: image {name:?} is absent at this time"))
    }

    pub(crate) fn bounds_batch<'a>(&self, names: impl Iterator<Item = &'a str>) -> BoundsBatch {
        BoundsBatch { wanted: names.filter_map(|name| self.by_name.get(name).copied()).collect(), measured: None }
    }

    pub(crate) fn has_node(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    pub(crate) fn worlds(&self) -> impl Iterator<Item = (usize, &Scene)> {
        self.worlds.iter().enumerate().filter_map(|(index, part)| match &part.source {
            PictureSource::World(scene) => Some((index, scene)),
            PictureSource::Group(_) => None,
        })
    }

    pub(crate) fn capture_size(&self, scene: &Scene) -> [u32; 2] {
        world_capture(scene, self.page.scale).1
    }

    pub(crate) fn node_instant(&self, name: &str, request: &vork_time::Request) -> Result<Option<vork_time::Request>> {
        Ok(self.plan.node_instant(request, self.by_name[name])?.map(vork_time::Request::Exact))
    }

    pub(crate) fn world_read_at(
        &self,
        index: usize,
        request: &vork_time::Request,
        screen: bool,
    ) -> Result<Option<(vork_time::Request, Option<crate::ask::ScreenPlacement>)>> {
        let part = &self.worlds[index];
        if !screen {
            let time = self.plan.node_instant(request, part.item)?;
            return Ok(time.map(|t| (vork_time::Request::Exact(t), None)));
        }
        let frame = self.frame(request)?;
        let Some(time) = frame.worlds[index].clone() else { return Ok(None) };

        let PictureSource::World(world) = &part.source else { unreachable!() };
        let item = part.item;
        let evaluated = self.evaluated.borrow();
        let state = &evaluated.as_ref().unwrap().state;
        if !state.shown[item] { return Ok(None) }
        ensure!(self.view.as_ref().is_none_or(|scene| scene.compositor().is_empty()),
            anyhow::anyhow!("the root composition.compositor has no per-node bounds").context(FailureKind::Usage));
        let parents = std::iter::successors(Some(item), |&i| self.rest[i].parent);
        let mut chain = Vec::new();
        for i in parents {
            let node = state.nodes[i].as_deref().unwrap_or(&self.items[i].node);
            ensure!(node.clip_path.is_none() && node.mask.is_none() && node.filter.0.is_empty(),
                anyhow::anyhow!("bounds depend on mask, clip or filter on {:?}; remove it to measure the geometry",
                    self.items[i].name).context(FailureKind::Usage));
            ensure!(!self.worlds.iter().any(|part| part.item == i && part.is_group()),
                anyhow::anyhow!("the compositor on {:?} has no per-node bounds",
                    self.items[i].name).context(FailureKind::Usage));
            chain.push(&state.values[i].transform);
        }
        ensure!(world.composition.as_ref().is_none_or(|c| c.compositor.is_empty()),
            anyhow::anyhow!("the compositor on {:?} has no per-node bounds",
                self.items[item].name).context(FailureKind::Usage));
        let crate::canvas_draw::Kind::World { bounds: [x, y, right, bottom] } =
            self.items[item].node.kind else { unreachable!() };
        // The canvas stretches the capture over this rectangle before applying
        // the node's placement and the page's viewBox.
        let [width, height] = world.render.resolution.map(f64::from);
        let picture = glam::DMat4::from_scale_rotation_translation(
            glam::DVec3::new((right - x) / width, (bottom - y) / height, 1.),
            glam::DQuat::IDENTITY,
            glam::DVec3::new(x, y, 0.),
        );
        let placement = glam::DMat4::from_cols_array(&crate::canvas_draw::placed_matrix(&self.page, &chain)?);
        Ok(Some((time, Some(crate::ask::ScreenPlacement {
            matrix: placement * picture,
            size: self.page.size,
            capture: world.render.resolution,
        }))))
    }

    pub(crate) fn measure(
        &self,
        name: &str,
        kind: &str,
        read: &str,
        request: &vork_time::Request,
        bounds: &mut BoundsBatch,
    ) -> Result<serde_json::Value> {
        use serde_json::{Value, json};
        ensure!(
            matches!(kind, "node" | "path" | "text"),
            anyhow::anyhow!("ask: {kind} is unavailable on a canvas")
                .context(FailureKind::Requires3dScene)
        );
        let &i = self.by_name.get(name)
            .with_context(|| format!("ask: unknown canvas node {name:?}"))?;
        if kind == "node" && read != "transform"
            && let Some(cached) = bounds.measured.as_ref().filter(|b| b.time == *request) {
            return cached.answer(self, i, read);
        }
        let effect;
        let frame = self.frame(request)?;
        {
            let evaluated = self.evaluated.borrow();
            let state = &evaluated.as_ref().unwrap().state;
            let node = state.nodes[i].as_deref().unwrap_or(&self.items[i].node);
            match kind {
                "path" => {
                    let crate::canvas_draw::Kind::Path(path) = &node.kind else {
                        bail!("ask: {name:?} must be a path")
                    };
                    return Ok(if state.shown[i] {
                        json!(path.measured_length())
                    } else {
                        Value::Null
                    });
                }
                "text" => {
                    let styles = self.styles.borrow();
                    let text = state.nodes[i]
                        .as_ref()
                        .and(styles[i].as_ref())
                        .and_then(|style| style.text.as_deref())
                        .or(self.text_item(&self.items[i]))
                        .with_context(|| format!("ask: {name:?} must be text"))?;
                    if !state.shown[i] {
                        return Ok(Value::Null);
                    }
                    let laid = &text.layout;
                    let lines: Vec<_> = laid
                        .metrics
                        .iter()
                        .map(
                            |[advance, baseline]| json!({ "advance":advance, "baseline":baseline }),
                        )
                        .collect();
                    return Ok(
                        json!({"box":[[0.,0.],[laid.width,laid.height]], "line_count":lines.len(), "lines":lines}),
                    );
                }
                "node" if read == "transform" => {
                    if !state.shown[i] {
                        return Ok(Value::Null);
                    }
                    let chain: Vec<_> = std::iter::successors(Some(i), |&n| self.rest[n].parent)
                        .map(|n| &state.values[n].transform)
                        .collect();
                    return Ok(json!(crate::canvas_draw::placed_matrix(
                        &self.page, &chain
                    )?));
                }
                "node" => {
                    // These operations determine their silhouette from pixels. A plan's
                    // capture allocation or mask box cannot answer geometric bounds.
                    let mut ancestors = vec![None; self.items.len()];
                    let mut subtree = vec![None; self.items.len()];
                    for part in &self.worlds {
                        if part.is_group() && state.drawing[part.item] { subtree[part.item] = Some(part.item); }
                    }
                    for (j, item) in self.items.iter().enumerate() {
                        let node = state.nodes[j].as_deref().unwrap_or(&item.node);
                        if state.drawing[j] && (node.clip_path.is_some() || node.mask.is_some()
                            || !node.filter.0.is_empty()) {
                            subtree[j] = Some(j);
                        }
                        ancestors[j] = self.rest[j].parent.filter(|_| !state.referenced[j]).and_then(|p| ancestors[p]).or(subtree[j]);
                    }
                    // Preorder indices preserve the first offending node in the original walk.
                    for j in (0..subtree.len()).rev() {
                        if let (Some(p), Some(child)) = (self.rest[j].parent.filter(|_| !state.referenced[j]), subtree[j]) {
                            subtree[p] = Some(subtree[p].map_or(child, |v| v.min(child)));
                        }
                    }
                    for ((first, ancestor), drawing) in subtree.iter_mut().zip(ancestors).zip(&state.drawing) {
                        *first = if *drawing { ancestor.or(*first) } else { None };
                    }
                    effect = subtree;
                }
                _ => return Err(anyhow::anyhow!("ask: {kind} is unavailable on a canvas")
                    .context(FailureKind::Requires3dScene)),
            }
        }
        // The world image is a placed rectangle. Planning its geometry only requires
        // the dimensions the renderer would register for the completed picture.
        let mut captures = Vec::new();
        let pictures = self
            .worlds
            .iter()
            .zip(&frame.worlds)
            .enumerate()
            .map(|(i, (world, time))| {
                time.as_ref()?;
                let src = format!("{}gpu/ask/{i}", moda_engine::effects::PIXEL_SINK_SRC_PREFIX);
                let size = match &world.source { PictureSource::Group(_) => self.page.size, PictureSource::World(scene) => scene.render.resolution };
                captures.push(CaptureTexture::pending_as(&src, size));
                Some(Picture { src, size })
            })
            .collect::<Vec<_>>();
        let plan = self.plan(&pictures)?;
        let retained = self.retained.borrow();
        let boxes = retained.as_ref().unwrap().measured_boxes(&plan, self.items.len(), &bounds.wanted);
        drop(captures);
        bounds.measured.insert(MeasuredBounds { time: request.clone(), boxes, effect }).answer(self, i, read)
    }

    /// One instant: every node's animated values (transform, visibility, opacity, a path's keyed fields), and the
    /// batches of each text node in paint order: its Moda specs with its pieces' motion and paint.
    ///
    /// The document's samples and its evaluated table move together: the sampler reports the tracks that changed
    /// since its last call, and that is what differs from the table. A frame that fails after sampling leaves no
    /// table, so the next one is evaluated whole. The values are written into the table; the frame returned is the
    /// instant and its worlds' clocks.
    fn frame(&self, request: &vork_time::Request) -> Result<Frame> {
        let _profile = moda_engine::prof::span("canvas.evaluation");
        let frame = self.evaluate(request).and_then(|(frame, changed)| {
            let bindings_changed = self.publish_frame_media(request, MediaPublication::Frame)?;
            // A shared paint can appear or disappear on a matte whose own tracks stood still.
            self.write_rows(if bindings_changed { &Changed::Every } else { &changed })?;
            Ok(frame)
        });
        if frame.is_err() { self.evaluated.borrow_mut().take(); }
        frame
    }

    /// Publish the media read by the evaluated rows before planning their picture.
    fn publish_frame_media(&self, request: &vork_time::Request, publication: MediaPublication) -> Result<bool> {
        let mut media = self.media.borrow_mut();
        if media.is_empty() { return Ok(false); }
        let evaluated = self.evaluated.borrow();
        let state = &evaluated.as_ref().expect("the frame's table").state;
        let collect = |items: &[usize], drawing_only: bool| {
            let mut paints = std::collections::HashSet::new();
            for &i in items {
                if state.shown[i] && (!drawing_only || state.media_reads[i]) {
                    let node = state.nodes[i].as_deref().unwrap_or(&self.items[i].node);
                    visit_image_paints(node, &state.values[i], state.draws.get(i), |src| { paints.insert(src.to_owned()); });
                }
            }
            paints
        };
        let mut paints = collect(media.reader_items(), true);
        if publication == MediaPublication::Missing {
            // Only a painted mask needs its entry at open. A collapsed mask may share
            // the image of a drawing row elsewhere in the document.
            let retained = self.retained.borrow();
            let masks = collect(retained.as_ref().expect("accepted rows").mask_paint_items(), false);
            paints.retain(|src| masks.contains(src));
        }
        let appeared = media.update(&self.plan, &self.samples.borrow(), &request.exact()?, publication, |src| paints.contains(src))?;
        // Resolving a media slot moves its bitmap's input to a new ordinal.
        // Only rows which captured that slot need their source texels again.
        let refreshed: Vec<_> = media.reader_items().iter().copied().filter(|&i| {
            state.draws.get(i).iter().filter_map(|d| d.spec.program.as_ref()).any(|p|
                p.fixed_fills.images.iter().any(|(src, ordinal)| media.frame_for_src(src) != *ordinal))
        }).collect();
        drop(evaluated);
        drop(media);
        if refreshed.is_empty() { return Ok(appeared); }
        let mut evaluated = self.evaluated.borrow_mut();
        let state = &mut evaluated.as_mut().unwrap().state;
        let mut specs = self.text_specs.borrow_mut();
        let mut styles = self.styles.borrow_mut();
        let samples = self.samples.borrow();
        for i in refreshed {
            let mut text = self.evaluation_text(i, &mut specs);
            if let Some(spec) = text.as_mut().and_then(|(_, slot)| slot.as_mut()) { spec.style_revision = None; }
            let mut draws = Vec::new();
            let units = self.evaluate_item(&samples, i, state.shown[i], &mut styles, &specs,
                &mut state.nodes[i], &mut state.values[i])?;
            if state.drawing[i] {
                let style = styles[i].as_deref().filter(|_| state.nodes[i].is_some());
                self.prepare_text(&samples, i, units, style, &mut state.nodes[i], &mut specs, &mut state.values[i], &mut draws)?;
            }
            state.draws.replace(i, &mut draws);
        }
        self.text.borrow_mut().take();
        Ok(true)
    }

    /// Write what a frame evaluated into the installed scene, from the evaluated table: the frame's values are in
    /// the scene when it returns, and the scene's stamps are the account of what changed. A frame that evaluated
    /// some items writes their rows; one that evaluated every item, or changed something no item names, or an
    /// item's form, brings the scene whole (`Retained::update`).
    ///
    /// Two cases wait for the plan, and leave `stale` set for it: there is no scene yet (the first install), and a
    /// whole write of a canvas with worlds. A world's picture is drawn after the frame is evaluated and is part of
    /// how its item is lowered, so lowering before the plan has it would lower the canvas twice.
    fn write_rows(&self, changed: &Changed) -> Result<()> {
        let items = match changed {
            Changed::Nothing => return Ok(()),
            Changed::Items(items, true) => Some(&items[..]),
            Changed::Items(_, false) | Changed::Every => None,
        };
        let mut retained = self.retained.borrow_mut();
        // Until the scene is written it is owed everything: a failure below, or a wait for the plan, leaves it so.
        let stale = self.stale.replace(true);
        let Some(scene) = retained.as_mut() else { return Ok(()) };
        let items = items.filter(|_| !stale);
        if items.is_none() && !self.worlds.is_empty() { return Ok(()); }
        let _profile = moda_engine::prof::span("canvas.rows");
        let evaluated = self.evaluated.borrow();
        let state = &evaluated.as_ref().expect("the frame's table").state;
        let mut page = self.page.clone();
        page.background = state.background;
        let node = |i: usize| state.nodes[i].as_deref().unwrap_or(&self.items[i].node);
        let written = match items {
            Some(items) => scene.write(&page, node, &state.values, items)?,
            None => false,
        };
        if !written {
            if !self.worlds.is_empty() { return Ok(()); }
            let nodes: Vec<&crate::canvas_draw::Node> = (0..self.items.len()).map(node).collect();
            scene.update(&page, &nodes, &state.values)?;
        }
        self.stale.set(false);
        Ok(())
    }

    /// Evaluate into the table. Returns the frame and what of the table it changed.
    fn evaluate(&self, request: &vork_time::Request) -> Result<(Frame, Changed)> {
        let checkpoint = crate::warnings::Checkpoint::current();
        let mut warned = self.warned_evaluation.borrow_mut();
        if warned.as_ref().is_some_and(|old| checkpoint.as_ref().is_none_or(|now| !old.same_request(now))) {
            // A warning from evaluating a keyed paint belongs to that sample.
            // Evaluate again for a new request if the cached state could hide it.
            warned.take();
            self.evaluated.borrow_mut().take();
            self.styles.borrow_mut().fill_with(|| None);
            self.text_specs.borrow_mut().fill_with(|| None);
            self.text.borrow_mut().take();
            self.stale.set(true);
        }
        let result = self.evaluate_sample(request);
        if let Some(checkpoint) = checkpoint.filter(|checkpoint| checkpoint.emitted()) {
            *warned = Some(checkpoint);
        }
        result
    }

    fn evaluate_sample(&self, request: &vork_time::Request) -> Result<(Frame, Changed)> {
        let _frame_profile = moda_engine::prof::span("canvas.evaluate");
        let time = request.numeric()?;
        let mut samples = self.samples.borrow_mut();
        {
            let _sample = moda_engine::prof::span("canvas.evaluate.sample");
            self.plan.sample_request_into(time, request, &mut samples)?;
        }
        let samples = &*samples;
        // The tracks whose sample or weight changed, control tracks included, are the frame's account of what
        // changed: none means the evaluated state stands (the reuse test), and the frame's kind is the largest
        // kind among those that draw; `None` when none does. Continuously advancing clocks are not among them.
        let changed_tracks = samples.changed();
        let (same, change) = match self.evaluated.borrow().as_ref() {
            None => (false, Some(ChangeKind::Structure)),
            Some(old) => {
                let kind = changed_tracks.iter().map(|&track| self.kinds[track as usize]).max().flatten();
                // A node arriving or leaving on its clock changes which nodes draw.
                let same_presence = !self.plan.has_clocks() || (old.present.len() == samples.clocks.len()
                    && old.present.iter().zip(&samples.clocks).all(|(a,b)| *a == b.is_some()));
                if !same_presence || kind >= Some(ChangeKind::Content) {
                    crate::canvas_host_memory::require_serial_growth()?;
                }
                if same_presence { (changed_tracks.is_empty(), kind) } else { (false, Some(ChangeKind::Structure)) }
            }
        };
        let mut counts = self.changes.get();
        counts[change.map_or(0, |kind| kind as usize + 1)] += 1;
        self.changes.set(counts);
        let scene_instant = self.plan.sampled_scene(samples, request)?;
        let paint_images = self.media.borrow_mut().material_slots(&self.plan, samples, scene_instant, &self.paint_spaces)?;
        let paint_words = self.paints.sample(&self.plan, samples, scene_instant)?;
        // The image graph's images follow scene time (a movie shown under a node's clock is not also one of
        // them: `validate_media_clocks`), as a world's compositor images do.
        let images = self.graph_images.iter().map(|(name, time)| {
            let base = time.as_ref().map(|time| vork_time::exact::Germ::point(time.exact())).unwrap_or_else(|| scene_instant.clone());
            Ok((name.clone(), self.plan.image_time_exact(samples, scene_instant, name, base)?))
        }).collect::<Result<Vec<_>>>()?;
        // World clocks advance even when the canvas around them stands.
        let frame = |background: Paint| Frame {
            groups: None, opaque_background: background.is_some_and(|color| color[3] >= 1.),
            paint_words, paint_images, request: request.clone(), images,
            worlds: self.worlds.iter().map(|part| {
                self.plan.local_instant(samples, part.item, scene_instant).map(vork_time::Request::Exact)
            }).collect(),
        };
        if same {
            // The table stands, and the scene is owed nothing new.
            let evaluated = self.evaluated.borrow();
            return Ok((frame(evaluated.as_ref().expect("evaluated frame").state.background), Changed::Nothing));
        }
        // Do not publish a partially evaluated state after an error.
        let previous = self.evaluated.borrow_mut().take();
        let mut styled = self.styles.borrow_mut();
        let mut specs = self.text_specs.borrow_mut();
        // Which nodes draw, and the page, stand until a track of that kind changes.
        let (background, shown, present) = match previous {
            Some(mut old) if change < Some(ChangeKind::Structure) => {
                let _profile = moda_engine::prof::span("canvas.evaluate.changed");
                // What changed, named by the tracks that changed: each one's item, evaluated again in place.
                let (mut items, bound) = self.changed_items(samples);
                if let Some(same_draws) = self.evaluate_changed(samples, &mut old.state, &mut items, &mut styled, &mut specs)? {
                    #[cfg(debug_assertions)]
                    self.assert_whole(samples, &old.state, &old.present, &mut styled, &mut specs)?;
                    let frame = frame(old.state.background);
                    if !same_draws { self.text.borrow_mut().take(); }
                    *self.evaluated.borrow_mut() = Some(old);
                    return Ok((frame, Changed::Items(items, bound)));
                }
                // A scale reached or left zero: which nodes draw changed after all, and every item is evaluated.
                crate::canvas_host_memory::require_serial_growth()?;
                (old.state.background, std::mem::take(&mut old.state.shown), old.present)
            }
            previous => {
                let mut present = previous.map(|old| old.present).unwrap_or_default();
                present.clear();
                if self.plan.has_clocks() { present.extend(samples.clocks.iter().map(Option::is_some)); }
                let shown = self.shown(samples);
                (self.background(samples), shown, present)
            }
        };
        let _nodes_profile = moda_engine::prof::span("canvas.evaluate.nodes");
        let count = self.items.len();
        let mut state = FrameState { background, nodes: Vec::with_capacity(count), values: Vec::with_capacity(count), draws: TextDrawRows::new(count),
            shown, drawing: Vec::new(), media_reads: Vec::new(), scopes: Default::default(), referenced: vec![false; count] };
        let mut text_items = Vec::new();
        for i in 0..count {
            state.nodes.push(None);
            state.values.push(self.unevaluated(i));
            let units = self.evaluate_item(samples, i, state.shown[i], &mut styled, &specs,
                &mut state.nodes[i], &mut state.values[i])?;
            if self.rest[i].text && state.shown[i] { text_items.push((i, units)); }
        }
        for (i, item) in self.items.iter().enumerate() {
            let node = state.nodes[i].as_deref().unwrap_or(&item.node);
            for source in [node.clip_path, node.mask].into_iter().flatten() { state.referenced[source] = true; }
        }
        self.check_references(&state)?;
        self.drawing_occurrences(&mut state)?;
        for (i, units) in text_items {
            if !state.drawing[i] { continue; }
            let mut draws = Vec::new();
            let style = styled[i].as_deref().filter(|_| state.nodes[i].is_some());
            self.prepare_text(samples, i, units, style, &mut state.nodes[i], &mut specs, &mut state.values[i], &mut draws)?;
            state.draws.replace(i, &mut draws);
        }
        // Every item was evaluated: the text builder is owed its batches.
        self.text.borrow_mut().take();
        *self.evaluated.borrow_mut() = Some(Evaluated { present, state });
        Ok((frame(background), Changed::Every))
    }

    /// The values an item's slot holds before its first evaluation writes them.
    fn unevaluated(&self, i: usize) -> crate::canvas_draw::Values {
        crate::canvas_draw::Values { style_revision: 0, transform: self.rest[i].transform.clone(), visible: false, opacity: 0., path: None, texts: 0,
            text_composition: Vec::new(), text_revision: 0, text_paint_revisions: Default::default(), world: None }
    }

    /// Item `i`'s tracks, ascending: the order they blend in.
    fn tracks_of(&self, i: usize) -> &[u32] {
        &self.item_tracks[self.item_tracks_first[i] as usize..self.item_tracks_first[i + 1] as usize]
    }

    /// The page's background at this sample.
    fn background(&self, samples: &crate::animation::Samples) -> Paint {
        let mut background = self.page.background;
        for &track in &self.page_tracks {
            let Some((_, crate::animation::Sample::Style(value), weight, _)) = self.plan.sampled_at(samples, track as usize) else { continue };
            if weight == 0. { continue; }
            let crate::animation::style::StyleValue::Paint(crate::animation::style::Paint::Color(color)) = value.as_ref() else { unreachable!("canvas backgrounds key CSS colours") };
            background = Some(crate::animation::style::color_mix(background.unwrap_or([0.; 4]), *color, weight));
        }
        background
    }

    /// Which nodes draw at this sample: each item's visibility through its visibility tracks, false when the node
    /// is absent on its clock (§8 rule 1) or its parent does not draw. Items are parents first.
    fn shown(&self, samples: &crate::animation::Samples) -> Vec<bool> {
        let mut shown: Vec<bool> = Vec::with_capacity(self.items.len());
        for (i, item) in self.items.iter().enumerate() {
            let mut visible = item.visible;
            for &track in self.tracks_of(i) {
                if self.kinds[track as usize] != Some(ChangeKind::Structure) { continue; }
                if let Some((TrackTarget::Node { property: v2::NodeProperty::Visibility(v2::Ray::All), .. }, crate::animation::Sample::Bool(value), weight, additive)) = self.plan.sampled_at(samples, track as usize) {
                    if weight >= 0.5 && !additive { visible = *value; }
                }
            }
            let draws = visible && !self.plan.absent(samples, i) && self.rest[i].parent.is_none_or(|p| shown[p]);
            shown.push(draws);
        }
        shown
    }

    /// The items the tracks the sampler reports changed target, each once, parents before children, with what of
    /// it those tracks change (`track_parts`); and whether every one of those tracks draws through an item of
    /// this canvas.
    fn changed_items(&self, samples: &crate::animation::Samples) -> (Vec<(usize, u8)>, bool) {
        let tracks = samples.changed();
        let mut marks = self.item_marks.borrow_mut();
        let mut items: Vec<(usize, u8)> = Vec::with_capacity(tracks.len());
        let mut bound = true;
        // Items are parents first, so ascending is parents first; tracks authored in node order name them so.
        let mut ascending = true;
        for &track in tracks {
            let i = track as usize;
            // A control track draws nothing itself: the tracks it drives changed weight, and are named themselves.
            if self.kinds.get(i).copied().flatten().is_none() { continue; }
            let Some(item) = self.track_items.get(i).copied().flatten() else { bound = false; continue };
            let what = self.track_parts[i];
            if marks[item] == 0 {
                ascending &= items.last().is_none_or(|&(last, _)| last < item);
                items.push((item, what));
                marks[item] = items.len() as u32;
            } else {
                items[marks[item] as usize - 1].1 |= what;
            }
        }
        for (item, _) in &items { marks[*item] = 0; }
        if !ascending { items.sort_unstable_by_key(|&(item, _)| item); }
        (items, bound)
    }

    /// Bring `state` to this sample by evaluating `items` alone, parents before children: each one's node and values
    /// are written in place, its text batches replace the ones the state held when they differ, and no other item
    /// is visited. The occurrence set stands while placement stays nonsingular.
    /// Check every scale change before preparing content, since a matte and its
    /// reader can occur in either order in the sampled table.
    fn evaluate_changed(&self, samples: &crate::animation::Samples, state: &mut FrameState, items: &mut [(usize, u8)],
        styled: &mut [Option<Box<StyledItem>>], specs: &mut [Option<TextSpecs>]) -> Result<Option<bool>> {
        let zero = |t: &v2::Transform| t.scale[0] == 0. || t.scale[1] == 0.;
        let mut draws: Vec<Draw> = Vec::new();
        let mut same_draws = true;
        use crate::canvas_draw::change;
        // Placement tracks only affect these local columns. A zero-scale transition is the
        // exception: it changes descendant drawing and requires a full evaluation.
        // Ranges are disjoint because changed_items sorts and coalesces row indices.
        let plan = &self.plan;
        let (first, tracks, parts, rest) = (&self.item_tracks_first, &self.item_tracks, &self.track_parts, &self.rest);
        let shown = &state.shown;
        let holds = moda_scene::rows::visit_changed(&mut state.values, items, |edit| edit.0, |v, edit| {
            let (i, what) = *edit;
            // A combined style/scale edit still needs its scale classified here.
            // The whole-row writer below will sample the remaining fields.
            let what = if what & (change::REST | change::FILTER) != 0 { what & change::SCALE } else { what };
            if what == 0 || !shown[i] { return true; }
            let was_zero = zero(&v.transform);
            let mut transform = rest[i].transform.clone();
            let mut opacity = rest[i].opacity;
            for &track in &tracks[first[i] as usize..first[i + 1] as usize] {
                let part = parts[track as usize];
                if part & what == 0 { continue; }
                if let Some((_, crate::animation::Sample::Numeric(value), weight, additive)) = plan.sampled_at(samples, track as usize) {
                    if weight != 0. { blend_placement(part, &mut transform, &mut opacity, value, weight, additive); }
                }
            }
            if what & change::TRANSLATION != 0 { v.transform.translation = transform.translation; }
            if what & change::SCALE != 0 { v.transform.scale = transform.scale; }
            if what & change::ROTATION != 0 { v.transform.rotation = transform.rotation; }
            if what & change::OPACITY != 0 { v.opacity = opacity; }
            if v.transform.translation[2] != 0. || v.transform.scale[2] != 1. ||
                (what & change::ROTATION != 0 && {
                    let q = Quat::from_array(v.transform.resolved_rotation()).normalize();
                    !(q.x.abs() < 1e-5 && q.y.abs() < 1e-5)
                }) {
                // The full evaluator reports the authored node and invalid coordinate.
                return false;
            }
            if zero(&v.transform) != was_zero { return false; }
            true
        });
        if !holds { return Ok(None); }
        for &(i, what) in items.iter() {
            if what & (change::REST | change::FILTER) == 0 { continue; }
            draws.clear();
            let old_node = state.nodes[i].as_deref().unwrap_or(&self.items[i].node);
            let references = (old_node.clip_path, old_node.mask);
            let was_zero = zero(&state.values[i].transform);
            #[cfg(debug_assertions)]
            let (old_node, old) = (state.nodes[i].clone(), state.values[i].clone());
            let units = self.evaluate_item(samples, i, state.shown[i], styled, specs,
                &mut state.nodes[i], &mut state.values[i])?;
            let node = state.nodes[i].as_deref().unwrap_or(&self.items[i].node);
            if zero(&state.values[i].transform) != was_zero || references != (node.clip_path, node.mask) { return Ok(None); }
            if self.rest[i].text && state.drawing[i] {
                let style = styled[i].as_deref().filter(|_| state.nodes[i].is_some());
                self.prepare_text(samples, i, units, style, &mut state.nodes[i], specs, &mut state.values[i], &mut draws)?;
            }
            // The tracks' account names what of the item changed: the scene writes the named parts alone.
            #[cfg(debug_assertions)]
            {
                use crate::canvas_draw::change;
                let values = &state.values[i];
                let same_node = match (&old_node, &state.nodes[i]) {
                    (None, None) => true,
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    _ => false,
                };
                let rest = !same_node || old.style_revision != values.style_revision || old.visible != values.visible || old.path != values.path
                    || old.texts != values.texts || old.text_revision != values.text_revision || old.text_paint_revisions != values.text_paint_revisions || old.text_composition != values.text_composition;
                debug_assert!((old.transform == values.transform || what & change::TRANSFORM != 0)
                    && (old.opacity == values.opacity || what & change::OPACITY != 0) && (!rest || what & (change::REST | change::FILTER) != 0),
                    "item {:?} changed in a way its changed tracks do not name (named {what:#b})", self.items[i].name);
            }
            let _ = what;
            // Only a text node has batches.
            let same = !self.rest[i].text || (state.draws[i].len() == draws.len() && state.draws[i].iter().zip(&draws)
                .all(|(a, b)| Arc::ptr_eq(&a.spec, &b.spec) && Arc::ptr_eq(&a.layout, &b.layout)));
            if !same {
                // The item owns its batches: replacing them moves no other item's.
                state.draws.replace(i, &mut draws);
                same_draws = false;
            }
        }
        Ok(Some(same_draws))
    }

    /// The test of a state evaluated in place: it equals a state evaluated whole at this sample. Nothing of the
    /// state is taken on trust: which nodes draw, the background and the clocks' presence are made again from the
    /// samples, and every item is evaluated from those. The style and text caches are shared with the evaluation
    /// under test, and cannot hide a stale item: they are keyed by the item's sampled fields, so an item whose
    /// samples differ from the ones its kept node or batches were made from is made again, as a new node or new
    /// batches, and differs here.
    #[cfg(debug_assertions)]
    fn assert_whole(&self, samples: &crate::animation::Samples, state: &FrameState, present: &[bool],
        styled: &mut [Option<Box<StyledItem>>], specs: &mut [Option<TextSpecs>]) -> Result<()> {
        debug_assert!(!self.plan.has_clocks() || (present.len() == samples.clocks.len()
            && present.iter().zip(&samples.clocks).all(|(a, b)| *a == b.is_some())), "a node arrived or left on its clock");
        debug_assert!(state.background == self.background(samples), "the background changed");
        let shown = self.shown(samples);
        debug_assert!(shown == state.shown, "which nodes draw changed");
        let mut draws: Vec<Draw> = Vec::new();
        for i in 0..self.items.len() {
            draws.clear();
            let (mut node, mut values) = (None, self.unevaluated(i));
            // A world's picture is given by a plan and kept in the table; no evaluation makes or changes it.
            values.world = state.values[i].world.clone();
            let units = self.evaluate_item(samples, i, shown[i], styled, specs, &mut node, &mut values)?;
            if self.rest[i].text && state.drawing[i] {
                let style = styled[i].as_deref().filter(|_| node.is_some());
                self.prepare_text(samples, i, units, style, &mut node, specs, &mut values, &mut draws)?;
            }
            let same_node = match (&state.nodes[i], &node) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            };
            let same_draws = draws.len() == state.draws[i].len() && draws.iter().zip(&state.draws[i])
                .all(|(a, b)| Arc::ptr_eq(&a.spec, &b.spec) && Arc::ptr_eq(&a.layout, &b.layout));
            debug_assert!(same_node && same_draws && values == state.values[i],
                "item {:?} differs from its evaluation at this sample: no changed track names it", self.items[i].name);
        }
        Ok(())
    }

    /// Sample local fields before deciding which drawing occurrences need content.
    fn evaluate_item(&self, samples: &crate::animation::Samples, i: usize, shown: bool,
        styled: &mut [Option<Box<StyledItem>>], specs: &[Option<TextSpecs>],
        node: &mut Option<Arc<crate::canvas_draw::Node>>, values: &mut crate::canvas_draw::Values) -> Result<Option<UnitValues>> {
        let item = &self.items[i];
        let at_rest = &self.rest[i];
        let cached = item.text.and_then(|slot| specs[slot].as_ref());
        let rest_text = self.text_item(item);
        let mut transform = at_rest.transform.clone();
        let mut opacity = at_rest.opacity;
        let mut path = at_rest.path;
        // Made when a track writes one.
        let mut fields: Option<StyleFields> = None;
        let mut units: Option<UnitValues> = None;
        for &track in self.tracks_of(i) {
            let Some((target, sample, weight, additive)) = self.plan.sampled_at(samples, track as usize) else { continue };
            if weight == 0. { continue; }
            match (target, sample) {
                (TrackTarget::Node { property, .. }, crate::animation::Sample::Style(value)) => {
                    let key = match property { v2::NodeProperty::Style(p) => StyleField::Property(*p), v2::NodeProperty::Fill => StyleField::Fill, v2::NodeProperty::Stroke => StyleField::Stroke, _ => unreachable!() };
                    if key == REFERENCE_FIELDS.filter && weight >= 1. {
                        fields.get_or_insert_with(StyleFields::default).set(key, value.clone());
                        continue;
                    }
                    let kind=target.style_interpolation().unwrap();
                    let rest=fields.as_ref().and_then(|f|f.get(key)).cloned().map(Ok).unwrap_or_else(|| {
                        crate::animation::style::StyleValue::parse(kind, self.authored(i)?.field(key)).map(Arc::new)
                    })?;
                    fields.get_or_insert_with(StyleFields::default).set(key,Arc::new(rest.mix(value,weight,kind)));
                }
                (TrackTarget::Text { unit, index, property, .. }, crate::animation::Sample::Style(value)) => {
                    let piece=units.get_or_insert_with(UnitValues::default).write((*unit, *index));
                    if let crate::animation::style::StyleValue::Origin(origin)=value.as_ref() {
                        let rest=piece.origin.unwrap_or([(0.5,0.);2]);
                        piece.origin=Some(std::array::from_fn(|i|(rest[i].0+(origin[i].0-rest[i].0)*weight,rest[i].1+(origin[i].1-rest[i].1)*weight)));
                        continue;
                    }
                    let slot=match property {UnitProperty::Fill=>&mut piece.fill,UnitProperty::Stroke=>&mut piece.stroke,_=>unreachable!()};
                    slot.push(UnitPaint::Css(value.clone(),weight));
                }
                (TrackTarget::Node { property: property @ (v2::NodeProperty::Fill | v2::NodeProperty::Stroke), .. }, crate::animation::Sample::Numeric(value)) => {
                    let key = if *property == v2::NodeProperty::Fill { StyleField::Fill } else { StyleField::Stroke };
                    let field = key.name();
                    let rest=match fields.as_ref().and_then(|f|f.get(key)) {Some(v)=>v.json(),None=>self.authored(i)?.field(key).clone()};
                    let mut color=rest.as_str().and_then(|v|paint(field,v).ok().flatten()).unwrap_or([0.;4]);
                    crate::animation::blend(&mut color,value,weight,additive,crate::animation::BlendKind::Add);
                    fields.get_or_insert_with(StyleFields::default).set(key,Arc::new(crate::animation::style::StyleValue::Paint(crate::animation::style::Paint::Color(color.map(|v|v.clamp(0.,1.))))));
                }
                (TrackTarget::Node { node, property }, crate::animation::Sample::Numeric(value)) => {
                    let t = &mut transform;
                    let add = crate::animation::BlendKind::Add;
                    match property {
                        v2::NodeProperty::Style(p) => {
                            use crate::animation::style::StyleValue;
                            let key = StyleField::Property(*p);
                            let field = key.name();
                            let rest=fields.as_ref().and_then(|f|f.get(key)).cloned().map(Ok).unwrap_or_else(||StyleValue::parse(p.interpolation(),self.authored(i)?.field(key)).map(Arc::new))?;
                            let mut number=value[0];
                            let sample=if additive {
                                let base=rest.json().as_f64().with_context(||format!("node {node:?}: {field} cannot combine from a keyword"))? as f32;
                                number=base+number*weight;StyleValue::Json(serde_json::json!(number))
                            } else {rest.mix(&StyleValue::Json(serde_json::json!(number)),weight,p.interpolation())};
                            fields.get_or_insert_with(StyleFields::default).set(key,Arc::new(sample));
                        }
                        v2::NodeProperty::Translation | v2::NodeProperty::Scale | v2::NodeProperty::Rotation | v2::NodeProperty::Opacity =>
                            blend_placement(self.track_parts[track as usize], t, &mut opacity, value, weight, additive),
                        v2::NodeProperty::StrokeWidth if at_rest.text => {
                            let authored_width=self.authored(i)?.field(StyleField::StrokeWidth).as_f64().unwrap();
                            let mut width=fields.as_ref().and_then(|f|f.get(StyleField::StrokeWidth)).and_then(|s|s.json().as_f64()).unwrap_or(authored_width) as f32;
                            crate::animation::blend(std::slice::from_mut(&mut width),value,weight,additive,add);
                            fields.get_or_insert_with(StyleFields::default).set(StyleField::StrokeWidth,Arc::new(crate::animation::style::StyleValue::Json(serde_json::json!(width))));
                        }
                        property => {
                            let Some(path) = &mut path else { continue };
                            match property {
                                v2::NodeProperty::StrokeWidth => crate::animation::blend(std::slice::from_mut(&mut path.stroke_width), value, weight, additive, add),
                                v2::NodeProperty::StrokeDashoffset => crate::animation::blend(std::slice::from_mut(&mut path.stroke_dashoffset), value, weight, additive, add),
                                v2::NodeProperty::FillOpacity => crate::animation::blend(std::slice::from_mut(&mut path.fill_opacity), value, weight, additive, add),
                                v2::NodeProperty::StrokeOpacity => crate::animation::blend(std::slice::from_mut(&mut path.stroke_opacity), value, weight, additive, add),
                                _ => {}
                            }
                        }
                    }
                }
                (TrackTarget::Text { unit, index, property, .. }, crate::animation::Sample::Numeric(value)) => {
                    if !at_rest.text { continue; }
                    let piece = units.get_or_insert_with(UnitValues::default).write((*unit, *index));
                    match property {
                        UnitProperty::Translation => crate::animation::blend(&mut piece.translation, value, weight, additive, crate::animation::BlendKind::Add),
                        UnitProperty::Scale => crate::animation::blend(&mut piece.scale, value, weight, additive, crate::animation::BlendKind::Multiply),
                        UnitProperty::Rotation => crate::animation::blend(&mut piece.rotation, value, weight, additive, crate::animation::BlendKind::Rotation),
                        UnitProperty::Opacity => crate::animation::blend(std::slice::from_mut(&mut piece.opacity), value, weight, additive, crate::animation::BlendKind::Add),
                        UnitProperty::Fill | UnitProperty::Stroke => {
                            let slot=if *property==UnitProperty::Fill {&mut piece.fill}else{&mut piece.stroke};
                            slot.push(UnitPaint::Numeric(value.as_slice().try_into().expect("validated RGBA"),weight,additive));
                        }
                        UnitProperty::TransformOrigin => {}
                    }
                }
                // Visibility is which nodes draw (`shown`).
                _ => {}
            }
        }
        // A node that does not draw (hidden, or absent on its clock: §8 rule 1) has no picture.
        if !shown {
            if node.is_some() { *node = None; }
            values.style_revision = 0;
            values.transform = at_rest.transform.clone();
            values.visible = false;
            values.opacity = 0.;
            values.path = None;
            values.texts = 0;
            values.text_composition.clear();
            values.text_revision = cached.map_or(0, |c| c.content_revision);
            values.text_paint_revisions = cached.map_or_else(Default::default, |c| c.paint_revisions.clone());
            return Ok(None);
        }
        // Style tracks restyle the node: it is parsed again when a content field differs from the one kept.
        let restyled = fields.is_some();
        if let Some(fields) = fields {
            if styled[i].as_ref().is_none_or(|cached|cached.fields!=fields) {
                let content_changed = styled[i].as_ref().map_or_else(
                    || fields.content(true).next().is_some(),
                    |old| old.fields.content(true).ne(fields.content(true)),
                );
                let node=if content_changed {
                    // The node as authored, with each field a track wrote in it: written into the typed node, field by field.
                    let mut node=self.authored(i)?.node.clone();
                    for (field, value) in &fields.0 {
                        if *field != REFERENCE_FIELDS.path_data && *field != REFERENCE_FIELDS.dash_array {
                            node.set_field(field.name(), &value.json())?;
                        }
                    }
                    Some(node)
                } else {None};
                // The kept text when only its paints differ: the fields other than fill and stroke are the ones it
                // was made from, and Moda's vector lane draws it (the degraded tier rasters its colours).
                let kept=styled[i].as_ref().filter(|_|node.is_some()).and_then(|old| {
                    old.text.clone().filter(|text| !text.degraded()
                        && text.separate_letters == separate_text_runs(&node.as_ref().unwrap().kind, &text.tracks, &self.media.borrow())
                        && old.fields.content(false).eq(fields.content(false)))
                });
                let mut text=match (&node,kept) {
                    (Some(node),Some(kept))=>Some(Arc::new(repainted_text(node,&kept,&self.images,&self.base,&fields,&self.media.borrow())?)),
                    (Some(node),None)=>build_text(node,&self.images,&self.base,&self.font_lists,&self.fonts,rest_text.map_or_else(TextTracks::default, |text| text.tracks.clone()),None,&fields,&self.media.borrow())?.map(Arc::new),
                    (None,_)=>styled[i].as_ref().and_then(|old|old.text.clone()),
                };
                if let Some(text)=&mut text {Arc::make_mut(text).clip_source=rest_text.is_some_and(|t|t.clip_source);}
                let mut draw=styled[i].as_ref().filter(|_|!content_changed).map_or_else(||item.node.clone(),|old|(*old.draw).clone());
                if let Some(sample) = &node {
                    draw.mask_type = sample.mask_type;
                    draw.blend = sample.mix_blend_mode;
                    draw.isolation = sample.isolation;
                }
                if let Some(node)=node.as_ref().filter(|node|matches!(node.kind,NodeKind::Path{..})) {
                    let mut path=crate::canvas_draw::sampled_path_item(&self.images,&self.base,node,fields.get(REFERENCE_FIELDS.path_data).map(|v|v.as_ref()),&self.media.borrow())?;
                    path.paint_clock = self.paints.clock_slot(&self.plan, i)?;
                    for (field,value) in &fields.0 {if let crate::animation::style::StyleValue::Paint(p)=value.as_ref(){path.set_paint(&self.images,&self.base,field.name(),p,&self.media.borrow())?;}}
                    if let Some(crate::animation::style::StyleValue::Dash(dash)) = fields.get(REFERENCE_FIELDS.dash_array).map(Arc::as_ref)
                    {
                        path.set_dash(dash);
                    }
                    draw.kind=crate::canvas_draw::Kind::Path(Arc::new(path));
                }
                let reference=|field:StyleField,rest:Option<usize>| fields.get(field).map_or(rest,|value|value.json().as_str().and_then(|name|self.by_name.get(name).copied()));
                draw.clip_path=reference(REFERENCE_FIELDS.clip_path,item.node.clip_path);
                draw.mask=reference(REFERENCE_FIELDS.mask,item.node.mask);
                if let Some(text)=&text {draw.kind=text.draw_kind(text.size);}
                draw.filter=if let Some(crate::animation::style::StyleValue::Filter(filter))=fields.get(REFERENCE_FIELDS.filter).map(|v|v.as_ref()) {filter.clone()} else {item.node.filter.clone()};
                let revision=styled[i].as_ref().map_or(1,|c|c.revision+1);
                if content_changed && self.media.borrow().publish_assets {
                    let text_paints: Vec<_> = text.iter().flat_map(|t| t.fill.iter().chain(&t.stroke)).collect();
                    crate::canvas_draw::install_images(&self.media.borrow().files, &self.media.borrow().publications, &[&draw], &text_paints)?;
                }
                let text_revision=styled[i].as_ref().map_or(0,|old|old.text_revision)+u64::from(content_changed && text.is_some());
                styled[i]=Some(Box::new(StyledItem{fields,draw:Arc::new(draw),text,revision,text_revision}));
            }
            // The restyled path's values, with the four keyed numbers the tracks blended.
            if let crate::canvas_draw::Kind::Path(p)=&styled[i].as_ref().unwrap().draw.kind {
                let old=path;
                path=Some(p.values);
                if let (Some(old),Some(p))=(old,&mut path) {
                    p.stroke_width=old.stroke_width;p.stroke_dashoffset=old.stroke_dashoffset;p.fill_opacity=old.fill_opacity;p.stroke_opacity=old.stroke_opacity;
                }
            }
        }
        let style = if restyled { styled[i].as_deref() } else { None };
        let q = Quat::from_array(transform.resolved_rotation()).normalize();
        ensure!(transform.translation[2] == 0. && transform.scale[2] == 1., "node {:?}: translation z and scale z are not built in a 2D canvas; key x and y", item.name);
        ensure!(q.x.abs() < 1e-5 && q.y.abs() < 1e-5, "node {:?}: a rotation off the canvas's Z axis is not built in a 2D canvas", item.name);
        if node.is_some() || style.is_some() { *node = style.map(|s| s.draw.clone()); }
        values.style_revision = style.map_or(0, |s| s.revision);
        values.transform = transform;
        values.visible = true;
        values.opacity = opacity;
        values.path = path;
        values.texts = 0;
        values.text_revision = cached.map_or(0, |c| c.content_revision);
        values.text_composition.clear();
        values.text_paint_revisions.clear();
        Ok(units)
    }

    fn prepare_text(&self, samples: &crate::animation::Samples, i: usize, units: Option<UnitValues>, style: Option<&StyledItem>, node: &mut Option<Arc<crate::canvas_draw::Node>>,
        specs: &mut [Option<TextSpecs>], values: &mut crate::canvas_draw::Values, draws: &mut Vec<Draw>) -> Result<()> {
        let item = &self.items[i];
        let (original, slot) = self.evaluation_text(i, specs).context("missing text layout")?;
        let text = style.and_then(|s| s.text.as_deref()).unwrap_or(original);
        let mut texts = 0;
        // The text node consumes its own samples, cached-spec hits included.
        let keyed = units.unwrap_or_default();
        let style_revision = style.map_or(0, |s| s.text_revision);
        if slot.as_ref().is_none_or(|c| c.units != keyed || c.style_revision != Some(style_revision)) {
            let shaped = self.keyed_text_shape(i, text, &keyed, style)?;
            let text = shaped.as_ref().unwrap_or(text);
            for &((unit, index), _) in &keyed.0 {
                let count = text.units[&unit].len();
                if index >= count {
                    let track = self.tracks_of(i).iter()
                        .filter_map(|&flat| self.plan.sampled_at(samples, flat as usize))
                        .find_map(|(target, _, weight, _)| match target {
                            TrackTarget::Text { unit: tracked_unit, index: tracked_index, .. }
                                if weight != 0. && (*tracked_unit, *tracked_index) == (unit, index) => Some(target),
                            _ => None,
                        }).expect("sampled unit values come from active text tracks");
                    bail!("track {track}: node {:?} has {count} {}; index {index} is past the end", item.name, unit.segment());
                }
            }
            let mut bitmap_brushes = Vec::new();
            let (text_specs, mut composition) = if text.degraded() {
                let mut spec = text.spec.clone();
                spec.program = self.text_program(i, text, &text.fill, &text.stroke, &mut bitmap_brushes)?.map(Arc::new);
                (vec![spec], Vec::new())
            } else { self.batches(i, &item.name, text, &keyed, &mut bitmap_brushes)? };
            fn coverage_bounds(parts: &mut [crate::canvas_draw::TextPart], specs: &[moda_text::ops::TextNodeSpec],
                fonts: &Fonts, layout: &Arc<Laid>) -> Result<()> {
                for part in parts {
                    match part {
                        crate::canvas_draw::TextPart::Paint { sub, bounds, .. } => {
                            let draw = Draw { spec: Arc::new(specs[*sub].clone()), bitmap_brush: None,
                                model: glam::Mat4::IDENTITY.to_cols_array(), layout: layout.clone() };
                            if let Some(batch) = fonts.build(&draw, 0., [f32::MIN, f32::MIN, f32::MAX, f32::MAX], 1., None)? {
                                if let Some(b) = batch.local_bounds() { *bounds = b; }
                            }
                        }
                        crate::canvas_draw::TextPart::Group { children, .. } => coverage_bounds(children, specs, fonts, layout)?,
                        _ => {}
                    }
                }
                Ok(())
            }
            coverage_bounds(&mut composition, &text_specs, &self.fonts, &text.layout)?;
            let revision = slot.as_ref().map_or(1, |cached| cached.revision + 1);
            let clip = if text.clip_source {
                let mut geometry = text.clone();
                geometry.fill = vec![PaintSource::Color([1.; 4]); text.code_points];
                geometry.stroke = vec![PaintSource::None; text.code_points];
                geometry.tracks.paint_units = Default::default();
                geometry.spec.fill_override = Some("white".into());
                let clip_units = UnitValues(keyed.0.iter().map(|(key, value)| {
                    let mut value = value.clone();
                    value.opacity = 1.; value.fill.clear(); value.stroke.clear();
                    (*key, value)
                }).collect());
                Some(Arc::new(self.batches(i, &item.name, &geometry, &clip_units, &mut bitmap_brushes)?.0.remove(0)))
            } else { None };
            let same_geometry = !text.degraded() && slot.as_ref().is_some_and(|old|
                old.specs.len() == text_specs.len()
                && old.specs.iter().zip(&text_specs).all(|(a,b)| a.same_paint_geometry(b))
                && match (&old.clip, &clip) { (None,None) => true, (Some(a),Some(b)) => a == b, _ => false });
            let content_revision = slot.as_ref().map_or(1, |old| old.content_revision + u64::from(!same_geometry));
            let paint_revisions = text_specs.iter().chain(clip.as_deref()).enumerate().map(|(sub, spec)| {
                let Some(old) = slot.as_ref() else { return revision; };
                let previous = old.specs.get(sub).or_else(|| (sub == old.specs.len()).then_some(old.clip.as_ref()).flatten());
                if previous.is_some_and(|p| p.as_ref() == spec) { old.paint_revisions[sub] } else { revision }
            }).collect();
            *slot = Some(TextSpecs { layout: text.layout.clone(), size: text.size, paint_revisions, revision, content_revision, style_revision: Some(style_revision), units: keyed, composition, clip, bitmap_brushes, specs: text_specs.into_iter().map(Arc::new).collect() });
        }
        let cached = slot.as_ref().unwrap();
        for spec in &cached.specs {
            let bitmap_brush = spec.program.as_ref().and_then(|program| cached.bitmap_brushes.iter()
                .find(|(brushes, _)| Arc::ptr_eq(brushes, &program.fixed_fills)).map(|(_, recipe)| recipe.clone()));
            draws.push(Draw { spec: spec.clone(), bitmap_brush,
                model: glam::Mat4::IDENTITY.to_cols_array(), layout: cached.layout.clone() });
            texts += 1;
        }
        if let Some(clip) = &cached.clip {
            draws.push(Draw { spec: clip.clone(), bitmap_brush: None,
                model: glam::Mat4::IDENTITY.to_cols_array(), layout: cached.layout.clone() });
        }
        let drawn = crate::canvas_draw::Kind::Text { size: cached.size, programmed: cached.specs.iter().any(|s| s.program.is_some()) };
        if node.as_deref().unwrap_or(&item.node).kind != drawn {
            let mut placed = node.as_deref().unwrap_or(&item.node).clone();
            placed.kind = drawn;
            *node = Some(Arc::new(placed));
        }
        values.texts = texts;
        values.text_revision = cached.content_revision;
        values.text_paint_revisions.clone_from(&cached.paint_revisions);
        values.text_composition.clone_from(&cached.composition);
        Ok(())
    }

    /// Follow placement children and named source occurrences on the sampled
    /// canvas. A named source begins in its reader's coordinates. A picture
    /// scope can stop at a publication while still following its clip and mask.
    fn walk_paint(&self, state: &FrameState, roots: impl Iterator<Item=usize>,
        visited: &mut [[usize; 2]], scope: usize, mut visit: impl FnMut(usize, bool, DrawingRead) -> bool) {
        let mut pending: Vec<_> = roots.filter(|&i| !state.referenced[i]).map(|i| (i, DrawingRead::Pixels)).collect();
        while let Some((i, read)) = pending.pop() {
            let mark = &mut visited[i][usize::from(read == DrawingRead::Pixels)];
            if *mark == scope { continue; }
            *mark = scope;
            let v = &state.values[i];
            let draws = v.visible && !v.transform.scale[..2].contains(&0.);
            let children = visit(i, draws, read);
            if !draws { continue; }
            let node = state.nodes[i].as_deref().unwrap_or(&self.items[i].node);
            pending.extend(read.edges(self.children.of(i).iter().copied().filter(|&j| children && !state.referenced[j]), node.clip_path, node.mask));
        }
    }

    /// A clip-path or mask a style track names must not lead back to its own node.
    fn check_references(&self, state: &FrameState) -> Result<()> {
        if !state.referenced.iter().any(|&used| used) { return Ok(()); }
        if let Some(i) = v2::canvas::drawing_cycle(0..self.items.len(), std::convert::identity, |i, read, edges| {
            let node = state.nodes[i].as_deref().unwrap_or(&self.items[i].node);
            edges.extend(read.edges(self.children.of(i).iter().copied().filter(|&child| !state.referenced[child]), node.clip_path, node.mask));
        }) {
            bail!("clip-path/mask dependency cycle at node {:?}", self.items[i].name);
        }
        Ok(())
    }

    fn unit_paints<'a>(&self, text: &'a TextItem, units: &UnitValues) -> Result<(std::borrow::Cow<'a, [PaintSource]>, std::borrow::Cow<'a, [PaintSource]>)> {
        use std::borrow::Cow;
        #[derive(PartialEq, Eq, Hash)]
        enum RestPaint {
            Color([u32; 4]),
            Other,
            Moda(*const moda_scene::value::Value),
        }

        let bounds = [0., 0., text.size[0], text.size[1]];
        let column = |rest: &'a [PaintSource], layers: fn(&UnitValue) -> &[UnitPaint]| -> Result<Cow<'a, [PaintSource]>> {
            let mut sampled = Cow::Borrowed(rest);
            // Inner overrides win. Each override starts from the authored run paint.
            for level in LEVELS.into_iter().rev() {
                for ((_, index), unit) in units.0.iter().filter(|((unit, _), _)| *unit == level) {
                    let Some(code_points) = text.units[&level].get(*index) else { continue };
                    let layers = layers(unit);
                    if layers.is_empty() { continue; }
                    let media = self.media.borrow();
                    let targets = layers.iter().map(|layer| match layer {
                        UnitPaint::Css(value, _) => {
                            let crate::animation::style::StyleValue::Paint(value) = value.as_ref() else { unreachable!() };
                            crate::canvas_draw::resolve_animated_paint(&self.images, &self.base, bounds, value, &media).map(Some)
                        }
                        UnitPaint::Numeric(..) => Ok(None),
                    }).collect::<Result<Vec<_>>>()?;
                    let mut mixed = HashMap::new();
                    for &cp in code_points {
                        let original = &rest[cp];
                        let key = match original {
                            PaintSource::Color(color) => RestPaint::Color(color.map(f32::to_bits)),
                            PaintSource::Moda(paint) => RestPaint::Moda(Arc::as_ptr(paint)),
                            PaintSource::None => RestPaint::Other,
                            // Discrete paint blending can preserve the specific program.
                            PaintSource::Program(_) => {
                                sampled.to_mut()[cp] = blend_unit_paint(original, layers, &targets, bounds)?;
                                continue;
                            }
                        };
                        let paint = match mixed.entry(key) {
                            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                            std::collections::hash_map::Entry::Vacant(entry) =>
                                entry.insert(blend_unit_paint(original, layers, &targets, bounds)?),
                        };
                        sampled.to_mut()[cp] = paint.clone();
                    }
                }
            }
            Ok(sampled)
        };
        let fills = column(&text.fill, |unit| &unit.fill)?;
        let strokes = if text.stroke_width > 0. {
            column(&text.stroke, |unit| &unit.stroke)?
        } else { Cow::Borrowed(text.stroke.as_slice()) };
        Ok((fills, strokes))
    }

    /// Shape only runs whose effective paint at this sample addresses a grapheme.
    fn keyed_text_shape(&self, i: usize, text: &TextItem, units: &UnitValues, style: Option<&StyledItem>) -> Result<Option<TextItem>> {
        if self.paints.individual_units.is_empty() || text.tracks.paint_units.iter().all(Option::is_none) {
            return Ok(None);
        }
        let mut node = self.authored(i)?.node.clone();
        let defaults = StyleFields::default();
        let fields = style.map_or(&defaults, |s| &s.fields);
        for (field, value) in fields.content(true) {
            node.set_field(field.name(), &value.json())?;
        }
        let (fills, strokes) = self.unit_paints(text, units)?;
        let indexed = |p: &PaintSource| matches!(p, PaintSource::Program(p) if self.paints.individual_units.contains(&p.unit));
        let NodeKind::Text { content, white_space, .. } = &node.kind else { unreachable!() };
        let mut split = vec![text.tracks.glyphs; content.runs().len()];
        let laid = v2::laid_out_runs(content, *white_space);
        for (((ch, run), fill), stroke) in laid.into_iter().zip(fills.iter()).zip(strokes.iter()) {
            if ch.is_whitespace() { continue; }
            split[run] |= indexed(fill) || indexed(stroke);
        }
        if split.as_slice() == &*text.separate_letters { return Ok(None); }
        let mut shaped = build_text(&node, &self.images, &self.base, &self.font_lists, &self.fonts,
            text.tracks.clone(), Some(split.into()), fields, &self.media.borrow())?;
        if let Some(shaped) = &mut shaped { shaped.clip_source = text.clip_source; }
        Ok(shaped)
    }

    /// One text node's Moda specs at an instant. Every code point's transform is its glyph's, then its word's,
    /// then its line's, each about its own origin; its fill and stroke the innermost
    /// piece's that keys them, else its own. Text in one fill (its runs' colours) and one stroke on every code point (or none) is one
    /// spec; otherwise each stroke colour is a spec drawing only the outlines of its code points, and each fill
    /// colour a spec drawing only the fill of its code points, fills first.
    fn batches(&self, i: usize, name: &str, text: &TextItem, units: &UnitValues, bitmap_brushes: &mut BitmapBrushRecipes) -> Result<(Vec<moda_text::ops::TextNodeSpec>, Vec<crate::canvas_draw::TextPart>)> {
        let n = text.code_points;
        let mut base = text.spec.clone();
        let (fills, strokes) = self.unit_paints(text, units)?;
        if text.tracks.pieces {
            let mut xforms = Vec::with_capacity(n);
            for cp in 0..n {
                let (mut m, mut b, mut opacity) = (DMat2::IDENTITY, DVec2::ZERO, 1f32);
                for level in LEVELS {
                    let Some(index) = text.piece_of[&level][cp] else { continue };
                    let Some(value) = units.get(&(level, index)) else { continue };
                    let l = linear(value).with_context(|| format!("node {name:?}: {} {index}", level.segment()))?;
                    let pivot = text.boxes[&level].get(index).copied().flatten().map_or(text.centre, |b| {
                        let [(fx, px), (fy, py)] = value.origin.unwrap_or([(0.5, 0.), (0.5, 0.)]);
                        DVec2::new(b[0] + f64::from(fx) * (b[2] - b[0]) + f64::from(px), b[1] + f64::from(fy) * (b[3] - b[1]) + f64::from(py))
                    });
                    // This level's map, l·(p − P) + P + t, after the inner levels' m·p + b.
                    m = l * m;
                    b = l * (b - pivot) + pivot + DVec2::new(f64::from(value.translation[0]), f64::from(value.translation[1]));
                    opacity *= value.opacity.clamp(0., 1.);
                }
                // Moda maps each glyph p to lin·(p − W) + W + off, W the centre of all the node's ink.
                let off = b + (m - DMat2::IDENTITY) * text.centre;
                xforms.push(moda_text::vector::ops::GlyphXform {
                    lin: [m.x_axis.x as f32, m.y_axis.x as f32, m.x_axis.y as f32, m.y_axis.y as f32],
                    off: [off.x as f32, off.y as f32],
                    opacity,
                });
            }
            base.unit_transforms = (xforms).into();
            if n > 0 { base.unit_groups = (vec![0; n]).into(); }
        }

        if self.media.borrow().publish_assets && fills.iter().chain(strokes.iter()).any(|p| matches!(p, PaintSource::Moda(_))) {
            crate::canvas_draw::install_images(&self.media.borrow().files, &self.media.borrow().publications, &[], &fills.iter().chain(strokes.iter()).collect::<Vec<_>>())?;
        }
        let program = self.text_program(i, text, &fills, &strokes, bitmap_brushes)?;
        if fills.iter().chain(strokes.iter()).any(|p| matches!(p, PaintSource::Moda(_))) {
            return self.painted_batches(text, units, base, &fills, &strokes, program.as_ref(), bitmap_brushes);
        }
        let shape_colour = |p: &PaintSource| if matches!(p, PaintSource::Program(_)) { Some([1.; 4]) } else { p.colour() };
        // A word or line's glyphs can overlap after spacing, shaping or animation.
        // Its shared fade applies to their picture after they have composed.
        let shared_fade = units.0.iter().any(|((level, index), value)| {
            *level != TextUnit::Glyphs && value.opacity > 0. && value.opacity < 1.
                && text.units[level][*index].len() > 1
        });
        let compose = shared_fade || base.unit_transforms.iter().enumerate().any(|(cp, xform)| {
            xform.opacity == 0. && program.is_some() || xform.opacity > 0. && xform.opacity < 1.
                && quantised(shape_colour(&fills[cp])).is_some() && quantised(shape_colour(&strokes[cp])).is_some()
        });
        let finish = |mut specs: Vec<moda_text::ops::TextNodeSpec>, fill_count| {
            if let Some(program) = &program {
                for spec in &mut specs {
                    let first = spec.unit_range.as_ref().map_or(0, |r| r.start);
                    let mut p = program.clone();
                    if spec.fill_override.is_some() { p.default_fill = text_binding(&fills[first], program); }
                    if spec.stroke_color.is_some() { p.stroke = text_binding(&strokes[first], program); }
                    spec.program = Some(Arc::new(p));
                }
            }
            if compose { self.compose_units(text, units, specs, fill_count, &[]) } else { (specs, Vec::new()) }
        };
        let rgba = |q: [u8; 4]| q.map(|c| f32::from(c) / 255.);
        let stroke_keyed = text.tracks.paint_units[1].is_some() && text.stroke_width > 0.;
        if text.tracks.paint_units[0].is_none() && !stroke_keyed && (strokes.iter().all(|p| shape_colour(p).is_none()) || text.paint_ranges(true).nth(1).is_none()) {
            if let Some(colour) = strokes.first().and_then(|p| quantised(shape_colour(p))) {
                base.stroke_color = Some(css(rgba(colour)));
                base.stroke_width = Some(text.stroke_width);
            }
            return Ok(finish(vec![base], 1));
        }
        if base.unit_transforms.is_empty() {
            base.unit_transforms = Arc::new(vec![moda_text::vector::ops::GlyphXform::IDENTITY; n]);
        }
        let mut specs = Vec::new();
        if text.tracks.paint_units[0].is_some() {
            for range in text.paint_ranges(false) {
                let mut spec = base.clone();
                spec.fill_override = Some(css(rgba(quantised(shape_colour(&fills[range.start])).unwrap_or([0; 4]))));
                spec.unit_range = Some(range);
                specs.push(spec);
            }
        } else {
            specs.push(base.clone());
        }
        let fill_count = specs.len();
        let no_fill = Arc::new(vec![0.; n]);
        for range in text.paint_ranges(true) {
            let colour = quantised(shape_colour(&strokes[range.start]));
            if colour.is_none() && !stroke_keyed { continue; }
            let mut spec = base.clone();
            spec.stroke_color = Some(css(rgba(colour.unwrap_or([0; 4]))));
            spec.stroke_width = Some(text.stroke_width);
            spec.unit_fill = no_fill.clone();
            spec.unit_range = Some(range);
            specs.push(spec);
        }
        Ok(finish(specs, fill_count))
    }

    fn text_program(&self, i: usize, text: &TextItem, fills: &[PaintSource], strokes: &[PaintSource],
        bitmap_brushes: &mut BitmapBrushRecipes) -> Result<Option<moda_text::ops::TextProgram>> {
        let fixed = text.degraded() && fills.iter().any(|p| matches!(p, PaintSource::Moda(_)));
        let fixed_emoji = text.layout.vector.as_ref().is_some_and(|v| v.has_emojis())
            && fills.iter().any(|p| matches!(p, PaintSource::Moda(_)));
        if !fixed && !fixed_emoji && !fills.iter().chain(strokes).any(|p| matches!(p, PaintSource::Program(_))) { return Ok(None); }
        let mut fixed_fills = moda_text::ops::BitmapBrushes::default();
        let mut fixed_paints = Vec::new();
        if fixed {
            let media = self.media.borrow();
            let images = media.bitmap_images(self.working());
            let mut by_paint = HashMap::new();
            fixed_fills.by_run.resize(text.spec.run_colors.len(), None);
            for range in text.paint_ranges(false) {
                if let PaintSource::Moda(paint) = &fills[range.start] {
                    let key = serde_json::to_vec(paint.as_ref())?;
                    let slot = match by_paint.entry(key) {
                        std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            if let Some(src) = paint["src"].as_str() {
                                fixed_fills.images.push((src.to_owned(), media.frame_for_src(src)));
                            }
                            let slot = fixed_fills.descriptors.len();
                            if media.publish_assets {
                                crate::canvas_draw::bitmap_brush(&mut fixed_fills, paint, text.size, &images)?;
                                fixed_paints.push(paint.clone());
                            }
                            *entry.insert(slot)
                        }
                    };
                    if media.publish_assets { fixed_fills.by_run[text.run_of[range.start]] = Some(slot); }
                }
            }
        }
        let site = u32::try_from(i)?;
        let clock = self.paints.clock_slot(&self.plan, i)?;
        let binding = |p: &PaintSource| match p { PaintSource::Program(p) => Some(moda_scene::paint::PathProgram {site, clock, ..*p}), _ => None };
        let mut runs = vec![None; text.spec.run_colors.len()];
        let glyph_pieces = &text.units[&TextUnit::Glyphs];
        let mut glyphs = vec![moda_text::ops::GlyphPaintContext::default(); text.code_points];
        let mut in_line = vec![0; text.units[&TextUnit::Lines].len()];
        let fallback = text.layout.vector.as_ref().filter(|_| text.boxes[&TextUnit::Glyphs].is_empty())
            .map(|v| v.code_point_boxes(text.code_points));
        for (glyph, cps) in glyph_pieces.iter().enumerate() {
            let Some(&first) = cps.first() else { continue };
            let line = text.piece_of[&TextUnit::Lines][first];
            let ordinal = line.map_or(0, |line| { let n = in_line[line]; in_line[line] += 1; n });
            let ink = text.boxes[&TextUnit::Glyphs].get(glyph).copied().flatten().or_else(||
                fallback.as_ref().and_then(|b| cps.iter().filter_map(|&cp| b[cp]).fold(None, |a,b| Some(union(a,b))))).unwrap_or_default();
            for &cp in cps {
                let run = text.run_of[cp];
                runs[run] = binding(&fills[cp]);
                glyphs[cp] = moda_text::ops::GlyphPaintContext { ink: ink.map(|x| x as f32),
                    indices: [glyph as u32, glyph_pieces.len() as u32, line.unwrap_or(0) as u32, ordinal], run: run as u32 };
            }
        }
        let fixed_fills = Arc::new(fixed_fills);
        if !fixed_fills.images.is_empty() && !fixed_paints.is_empty() {
            bitmap_brushes.push((fixed_fills.clone(), Arc::new(BitmapBrushRecipe { size: text.size, paints: fixed_paints })));
        }
        Ok(Some(moda_text::ops::TextProgram { fills: runs, fixed_fills, default_fill: None, stroke: None,
            site, clock, line_units: self.paints.line_units.clone(), spatial_units: self.paints.spatial_units.clone(), individual_units: self.paints.individual_units.clone(), size: text.size.map(|x| x as f32), glyphs: Arc::new(glyphs) }))
    }

    /// Paint each distinct run/glyph coverage with the same paint the path renderer consumes.
    fn painted_batches(&self, text: &TextItem, units: &UnitValues,
        mut base: moda_text::ops::TextNodeSpec, fills: &[PaintSource], strokes: &[PaintSource], program: Option<&moda_text::ops::TextProgram>,
        bitmap_brushes: &mut BitmapBrushRecipes)
        -> Result<(Vec<moda_text::ops::TextNodeSpec>, Vec<crate::canvas_draw::TextPart>)> {
        let n = text.code_points;
        if base.unit_transforms.is_empty() {
            base.unit_transforms = Arc::new(vec![moda_text::vector::ops::GlyphXform::IDENTITY; n]);
        }
        let mut specs = Vec::new();
        let mut paints = Vec::new();
        let mut emoji_brushes = HashMap::new();
        let mut intrinsic_fill = vec![false; n];
        if let Some(layout) = &text.layout.vector {
            for range in layout.intrinsic_ranges() { intrinsic_fill[range.start..range.end.min(n)].fill(true); }
        }
        let mut fill_count = 0;
        for (stroke, sources) in [(false, fills), (true, strokes)] {
            if stroke { fill_count = specs.len(); }
            let keyed = text.tracks.paint_units[usize::from(stroke)].is_some() && (!stroke || text.stroke_width > 0.);
            let coverage = Arc::new(vec![if stroke { 0. } else { 1. }; n]);
            for painted in text.paint_ranges(stroke) {
              let split = !stroke && matches!(sources[painted.start], PaintSource::Moda(_));
              let mut start = painted.start;
              while start < painted.end {
                let intrinsic = split && intrinsic_fill[start];
                let end = if split { (start+1..painted.end).find(|&cp| intrinsic_fill[cp]!=intrinsic).unwrap_or(painted.end) } else { painted.end };
                let range = start..end;
                start = end;
                let source = &sources[range.start];
                if matches!(source, PaintSource::None) && !keyed { continue; }
                let mut spec = base.clone();
                spec.fill_override = Some("white".into());
                spec.unit_fill = coverage.clone();
                spec.stroke_color = stroke.then(|| "white".into());
                spec.stroke_width = stroke.then_some(text.stroke_width);
                spec.unit_range = Some(range);
                if let Some(p) = program.filter(|_| matches!(source, PaintSource::Program(_))) {
                    let mut p = p.clone();
                    let binding = text_binding(source, &p);
                    p.fills.clear();
                    if stroke { p.stroke = binding; } else { p.default_fill = binding; }
                    spec.program = Some(Arc::new(p));
                    paints.push(None);
                } else if intrinsic {
                    let PaintSource::Moda(value) = source else { unreachable!() };
                    let mut p = program.context("missing intrinsic glyph paint context")?.clone();
                    let media = self.media.borrow();
                    let entry = emoji_brushes.entry(serde_json::to_vec(value.as_ref())?);
                    p.fixed_fills = match entry {
                        std::collections::hash_map::Entry::Occupied(e) => Arc::clone(e.get()),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            let mut brush = moda_text::ops::BitmapBrushes::default();
                            if let Some(src) = value["src"].as_str() {
                                brush.images.push((src.to_owned(),media.frame_for_src(src)));
                            }
                            if media.publish_assets {
                                let images = media.bitmap_images(self.working());
                                crate::canvas_draw::bitmap_brush(&mut brush, value, text.size, &images)?;
                            }
                            let brush = Arc::new(brush);
                            if media.publish_assets && !brush.images.is_empty() {
                                let recipe = BitmapBrushRecipe { size: text.size, paints: vec![value.clone()] };
                                bitmap_brushes.push((brush.clone(), Arc::new(recipe)));
                            }
                            e.insert(brush).clone()
                        }
                    };
                    spec.program = Some(Arc::new(p));
                    paints.push(None);
                } else if let PaintSource::Color(color) = source {
                    // A neighbouring image or gradient does not change how a solid glyph is sampled.
                    if stroke { spec.stroke_color = Some(css(*color)); }
                    else { spec.fill_override = Some(css(*color)); }
                    paints.push(None);
                } else {
                    paints.push(source.json().or_else(|| PaintSource::Color([0.; 4]).json()));
                }
                specs.push(spec);
              }
            }
        }
        Ok(self.compose_units(text, units, specs, fill_count, &paints))
    }

    /// Keep independently faded unit pictures separate; range batches share their full layout.
    /// A word/line contains its glyph pictures; its opacity applies after those children compose.
    /// Paint order inside each picture remains all fills followed by all strokes.
    fn compose_units(&self, text: &TextItem, units: &UnitValues,
        mut specs: Vec<moda_text::ops::TextNodeSpec>, fill_count: usize, paints: &[Option<moda_scene::value::Value>]) -> (Vec<moda_text::ops::TextNodeSpec>, Vec<crate::canvas_draw::TextPart>) {
        // All paint ranges share the same transforms. Lift fractional opacity
        // into the groups once. A programmed glyph at zero opacity still evaluates
        // over its ink before the transparent group is composited.
        let programmed = specs.iter().any(|s| s.program.is_some());
        let grouped = |opacity: f32| opacity < 1. && (opacity > 0. || programmed);
        if let Some(first) = specs.first() {
            let mut transforms = first.unit_transforms.clone();
            if transforms.iter().any(|x| grouped(x.opacity)) {
                for x in Arc::make_mut(&mut transforms) { if grouped(x.opacity) { x.opacity = 1.; } }
                for spec in &mut specs { spec.unit_transforms = transforms.clone(); }
            }
        }
        let paths: Vec<Vec<_>> = (0..text.code_points).map(|cp| LEVELS.into_iter().rev().filter_map(|level| {
            let index = text.piece_of[&level][cp]?;
            let opacity = units.get(&(level, index))?.opacity.clamp(0., 1.);
            grouped(opacity).then_some((level, index, opacity))
        }).collect()).collect();
        let mut out = Vec::new();
        let composition = Self::compose_text_parts(&paths, 0..paths.len(), 0, &specs, &mut [0..fill_count, fill_count..specs.len()], paints, text.size, &mut out);
        (out, composition)
    }

    fn compose_text_parts(paths: &[Vec<(TextUnit, usize, f32)>], range: std::ops::Range<usize>, depth: usize,
        specs: &[moda_text::ops::TextNodeSpec], passes: &mut [std::ops::Range<usize>; 2],
        paints: &[Option<moda_scene::value::Value>], size: [f64; 2], out: &mut Vec<moda_text::ops::TextNodeSpec>) -> Vec<crate::canvas_draw::TextPart> {
        use crate::canvas_draw::TextPart;

        let mut parts = Vec::new();
        let mut start = range.start;
        while start < range.end {
            let key = paths[start].get(depth);
            let end = (start + 1..range.end).find(|&cp| paths[cp].get(depth) != key).unwrap_or(range.end);
            if let Some(&(_, _, opacity)) = key {
                parts.push(TextPart::Group { opacity, children: Self::compose_text_parts(paths, start..end, depth + 1, specs, passes, paints, size, out) });
            } else {
                // Leaves arrive in code-point order. In each pass the ranges are
                // ordered and disjoint, so only the current range can reach the next leaf.
                for pass in &mut *passes {
                    while pass.start < pass.end {
                        let index = pass.start;
                        let spec = &specs[index];
                        let range = text_paint_intersection(spec, start..end);
                        if !range.is_empty() && spec.unit_transforms[range.clone()].iter().any(|x| x.opacity > 0.) {
                            let mut spec = spec.clone();
                            spec.unit_range = Some(range);
                            parts.push(TextPart::from_paint(out.len(), paints.get(index).cloned().flatten(), size));
                            out.push(spec);
                        }
                        if spec.unit_range.as_ref().is_some_and(|range| range.end <= end) {
                            pass.start += 1;
                        } else {
                            break;
                        }
                    }
                }
            }
            start = end;
        }
        parts
    }

    /// Bring the installed scene to the evaluated table and plan it through Moda's retained geometry caches. Text
    /// batches keep their geometry until their content or AA/raster scale changes; Moda places them anew.
    /// `worlds` are the pictures of the canvas's worlds at the frame the table stands at.
    fn plan(&self, worlds: &[Option<Picture>]) -> Result<crate::canvas_draw::Plan> {
        let mut plan = self.plan_for_draw(worlds, crate::canvas_draw::PlanUse::Snapshot)?;
        plan.materialize(self.retained.borrow_mut().as_mut().context("canvas scene")?)?;
        Ok(plan)
    }

    fn plan_for_draw(&self, worlds: &[Option<Picture>], usage: crate::canvas_draw::PlanUse) -> Result<crate::canvas_draw::Plan> {
        let mut evaluated = self.evaluated.borrow_mut();
        let evaluated = evaluated.as_mut().context("internal: a canvas planned before a frame was evaluated")?;
        self.bring(&mut evaluated.state, worlds, usage)
    }

    /// Publish the evaluated frame to GPU workers. Release the producer's old
    /// reference before patching so a finished consumer costs no snapshot copy.
    fn shared_plan(&self, engine: &crate::canvas_draw::Engine) -> Result<crate::canvas_draw::SharedPlan> {
        let scene = self.retained.borrow().as_ref().expect("parallel frames follow a serial draw").picture_scene();
        if !self.stale.get() && let Some(plan) = engine.published(scene) { return Ok(plan); }
        engine.forget_published();
        let plan = self.plan(&[])?;
        engine.publish(&plan).context("materialized canvas snapshot could not be shared")
    }

    /// Give the scene its worlds' pictures, bring it whole to `state` if it is owed that, and plan it.
    fn bring(&self, state: &mut FrameState, worlds: &[Option<Picture>], usage: crate::canvas_draw::PlanUse) -> Result<crate::canvas_draw::Plan> {
        let _profile = moda_engine::prof::span("canvas.plan");
        let update_profile = moda_engine::prof::span("canvas.plan.update");
        let mut page=self.page.clone();page.background=state.background;
        // Until the plan is made the scene is owed everything, and the text builder is not kept: a failure below
        // leaves it so.
        let stale = self.stale.replace(true);
        let text = self.text.borrow_mut().take();
        let mut retained = self.retained.borrow_mut();
        // A world's picture is a new one each frame, so its item's row is written here. The table keeps the
        // picture: a later frame that moves the world's item writes its row from the table, and lowering the
        // canvas again reads it there.
        let mut pictures: Vec<(usize, u8)> = Vec::new();
        for (i, world) in self.worlds.iter().enumerate() {
            let picture = worlds.get(i).cloned().flatten();
            if state.values[world.item].world != picture {
                state.values[world.item].world = picture;
                pictures.push((world.item, crate::canvas_draw::change::REST));
            }
        }
        let state = &*state;
        let node = |i: usize| state.nodes[i].as_deref().unwrap_or(&self.items[i].node);
        let written = match retained.as_mut() {
            Some(scene) if !stale => pictures.is_empty() || scene.write(&page, node, &state.values, &pictures)?,
            _ => false,
        };
        if !written {
            let nodes: Vec<&crate::canvas_draw::Node> = (0..self.items.len()).map(node).collect();
            match retained.as_mut() {
                Some(scene) => scene.update(&page, &nodes, &state.values)?,
                None => *retained = Some(crate::canvas_draw::Retained::new(&page, &nodes, &state.values)?),
            }
        }
        drop(update_profile);
        // A frame that changed no text batch draws the ones planned: their models come from the plan.
        let text = text.unwrap_or_else(|| self.frame_text(state, &page, self.working()));
        let result = crate::canvas_draw::plan_for_draw(retained.as_mut().unwrap(), &page, text.clone(), usage)?;
        *self.text.borrow_mut() = Some(text);
        self.stale.set(false);
        Ok(result)
    }

    /// Record the group's children on the local grid, resolving reference edges
    /// in the complete sampled item table. Placement belongs to the enclosing scope.
    fn capture_plan(&self, item: usize, group: &mut Group, rows: &[usize], pictures: &BTreeMap<usize, Picture>) -> Result<crate::canvas_draw::Plan> {
        let mut evaluated = self.evaluated.borrow_mut();
        let state = &mut evaluated.as_mut().context("group capture before evaluation")?.state;
        let node = |i: usize| state.nodes[i].as_deref().unwrap_or(&self.items[i].node);
        // A nested picture is the only sampled column with a scope-local value.
        let old: Vec<_> = pictures.iter().map(|(&p, picture)| {
            let i = self.worlds[p].item;
            (i, state.values[i].world.replace(picture.clone()))
        }).collect();
        let updated = crate::canvas_draw::Retained::update_scope(&mut group.retained, &group.page, node,
            &state.values, rows, self.children.of(item), |i| self.children.of(i), &state.referenced);
        for (i, previous) in old { state.values[i].world = previous; }
        updated?;
        let retained = group.retained.as_mut().unwrap();
        let text = self.frame_text(state, &group.page, group.working);
        crate::canvas_draw::plan_for_draw(retained, &group.page, text, crate::canvas_draw::PlanUse::Snapshot)
    }

    /// One sampled occurrence graph supplies content demand and the rows and
    /// input slots of each drawing scope. A named source enters at its reader.
    /// Sparse edits reuse the graph until an occurrence or reference changes.
    fn drawing_occurrences(&self, state: &mut FrameState) -> Result<()> {
        let count = self.items.len();
        let root = self.worlds.len();
        let mut parts = vec![None; count];
        for (p, part) in self.worlds.iter().enumerate() { parts[part.item] = Some(p); }
        let roots = (0..count).filter(|&i| self.rest[i].parent.is_none()).collect::<Vec<_>>();
        let mut scopes: Vec<ScopeInputs> = (0..=root).map(|_| Default::default()).collect();
        let mut drawing = vec![false; count];
        let has_media = !self.media.borrow().is_empty();
        let mut media_reads = if has_media { vec![false; count] } else { Vec::new() };
        let mut visited = vec![[usize::MAX; 2]; count];
        let mut pending = vec![root];
        while let Some(scope) = pending.pop() {
            let inputs = &mut scopes[scope];
            if std::mem::replace(&mut inputs.live, true) { continue; }
            let part = self.worlds.get(scope);
            let children = part.map_or(roots.as_slice(), |p| self.children.of(p.item));
            let other_preparation = part.is_some_and(|part| matches!(&part.source, PictureSource::Group(group)
                if (group.working_space() == v2::WorkingColorSpace::Srgb) != self.page.working.is_none()));
            let mut clip_picture = None;
            self.walk_paint(state, children.iter().copied(), &mut visited, scope, |i, draws, read| {
                if part.is_some() { inputs.rows.push(i); }
                if !draws { return false; }
                drawing[i] = true;
                if read == DrawingRead::Geometry {
                    if parts[i].is_some_and(|p| self.worlds[p].is_group()) { clip_picture = Some(i); }
                    return true;
                }
                if has_media { media_reads[i] = true; }
                if other_preparation { inputs.raster_rows.push(i); }
                if let Some(p) = parts[i] {
                    inputs.pictures.push(p);
                    pending.push(p);
                    return false;
                }
                true
            });
            if let Some(i) = clip_picture {
                bail!("clip-path reads group compositor {:?}; use a vector shape or an alpha mask", self.items[i].name);
            }
            inputs.rows.sort_unstable();
            inputs.rows.dedup();
            inputs.pictures.sort_unstable();
        }
        if has_media {
            // A named matte can draw in the consumer's coordinates even when its
            // authored placement is collapsed. In that case it can use another
            // reader's publication, but it cannot request one on its own.
            let mut collapsed = vec![false; count];
            for (i, reads) in media_reads.iter_mut().enumerate() {
                let scale = state.values[i].transform.scale;
                collapsed[i] = scale[..2].contains(&0.)
                    || self.rest[i].parent.is_some_and(|parent| collapsed[parent]);
                *reads &= !collapsed[i];
            }
        }
        state.drawing = drawing;
        state.media_reads = media_reads;
        state.scopes = scopes.into();
        Ok(())
    }

    fn frame_text(&self, state: &FrameState, page: &crate::canvas_draw::Page, space: v2::WorkingColorSpace) -> crate::canvas_draw::CanvasTextBuilder {
        let working = page.working.map(|color| color.from_srgb);
        let fonts = self.fonts.clone();
        let draws = state.draws.clone();
        let images = (space != self.working()).then(|| self.media.borrow().bitmap_images(space));
        let bitmaps = RefCell::new(BitmapBrushRecipes::new());
        let text = std::rc::Rc::new(move |item: usize, sub: usize, model: [f32; 16], z: f64, clip: [f32; 4], scale: f64, opacity: f64, kept: Option<&moda_text_draw::TextQuadBatch>| {
            let mut placed = draws.get(item).get(sub).context("a text batch the frame did not plan")?.clone();
            placed.model = model;
            let spec = Arc::make_mut(&mut placed.spec);
            spec.opacity = opacity;
            if let (Some(images), Some(recipe), Some(program)) = (&images, &placed.bitmap_brush, spec.program.as_mut()) {
                let program = Arc::make_mut(program);
                let mut bitmaps = bitmaps.borrow_mut();
                program.fixed_fills = if let Some((brushes, _)) = bitmaps.iter().find(|(_, old)| Arc::ptr_eq(old, recipe)) {
                    brushes.clone()
                } else {
                    let mut brushes = moda_text::ops::BitmapBrushes {
                        images: program.fixed_fills.images.clone(),
                        by_run: program.fixed_fills.by_run.clone(),
                        ..Default::default()
                    };
                    for paint in &recipe.paints {
                        crate::canvas_draw::bitmap_brush(&mut brushes, paint, recipe.size, images)?;
                    }
                    let brushes = Arc::new(brushes);
                    bitmaps.push((brushes.clone(), recipe.clone()));
                    brushes
                };
            }
            match kept {
                Some(kept) => fonts.repaint(&placed, kept),
                None => fonts.build(&placed, z, clip, scale, working),
            }
        });
        text
    }

    /// A test's copy of the evaluated table at `request`.
    #[cfg(test)]
    fn snapshot(&self, request: &vork_time::Request) -> Result<Snapshot> {
        self.frame(request)?;
        let serial = self.snapshots.get() + 1;
        self.snapshots.set(serial);
        Ok(Snapshot { state: self.evaluated.borrow().as_ref().expect("a frame was evaluated").state.clone(), document: self.id, serial, edited: false })
    }

    /// Plan a test's snapshot. The document's own table when the snapshot is this document's latest and unedited; else the
    /// scene is brought whole to the snapshot's state, and is then owed the whole table again.
    #[cfg(test)]
    fn plan_snapshot(&self, snapshot: &Snapshot, worlds: &[Option<Picture>]) -> Result<crate::canvas_draw::Plan> {
        if !snapshot.edited && snapshot.document == self.id && snapshot.serial == self.snapshots.get() { return self.plan(worlds); }
        let mut state = snapshot.state.clone();
        self.stale.set(true);
        self.text.borrow_mut().take();
        let plan = self.bring(&mut state, worlds, crate::canvas_draw::PlanUse::Snapshot);
        self.stale.set(true);
        self.text.borrow_mut().take();
        plan
    }
}

impl Fonts {
    /// The accepted layout of `spec`'s text, made once for its content (`LaidKey`, with `layout_html` the text
    /// without its colours) on these fonts: Moda's vector
    /// layout, or, for text its vector lane declines, its degraded tier's lines and box.
    fn lay_out(&self, spec: &moda_text::ops::TextNodeSpec, layout_html: Arc<str>, here: &str, drawn: &dyn Fn() -> Result<String>) -> Result<Arc<Laid>> {
        let key: LaidKey = (layout_html, spec.width.map(f64::to_bits), spec.auto_width);
        {
            let layouts = self.layouts.borrow();
            if let Some(laid) = layouts.by_content.get(&key).and_then(std::sync::Weak::upgrade) { return Ok(laid); }
        }
        let _profile = moda_engine::prof::span("canvas.text.layout");
        // Without a width the box is the widest line, so text-align places lines within it.
        let fit = spec.width.is_none();
        let outlines = moda_text::vector::layout_counts()[1];
        let uncoloured = moda_text::ops::TextNodeSpec { html: key.0.clone(), ..spec.clone() };
        let laid = match moda_text::vector::accept_vector_layout(&uncoloured, &self.store, &self.host.catalog, moda_text::vector::VectorPlacement::VectorParity, fit, Some(&self.host)) {
            Ok(vector) => Laid {
                metrics: vector.lines().iter().map(|l| [l.advance, l.baseline]).collect(),
                width: vector.box_width(), height: vector.height(),
                lines: vector.lines().iter().map(|line| line.source.iter().flat_map(|source| source.values()).flatten().collect()).collect(),
                vector: Some(vector),
                font_miss: None,
            },
            Err(moda_text::vector::VectorDecline { reason, cause, families, outlines: true, .. }) =>
                bail!("{here}: Moda's vector text lane declined this text ({reason} ({cause}; families {families:?}))"),
            Err(decline) => {
                let engine = self.host.canvas_engine();
                let mut spec = spec.clone();
                spec.html = drawn()?.into();
                let mut layout = engine.layout_json(&spec).map_err(|error| anyhow::anyhow!("{here}: {error}"))?;
                if fit {
                    spec.width = Some(vork_std::moda::widest_line(&layout));
                    layout = engine.layout_json(&spec).map_err(|error| anyhow::anyhow!("{here}: {error}"))?;
                }
                let lines = || layout["paragraphs"].as_array().into_iter().flatten().flat_map(|p| p["lines"].as_array().into_iter().flatten());
                Laid {
                    metrics: lines().map(|l| Ok([l["segments"].as_array().context("missing line segments")?.iter().map(|s| s["width"].as_f64().context("missing segment advance")).sum::<Result<f64>>()?, l["baselineY"].as_f64().context("missing baseline")?])).collect::<Result<_>>()?,
                    vector: None, font_miss: decline.font_miss, width: spec.width.unwrap_or(0.),
                    height: layout["totalHeightPx"].as_f64().unwrap_or_else(|| lines()
                        .map(|line| line["lineTopY"].as_f64().unwrap_or(0.) + line["lineHeightPx"].as_f64().unwrap_or(0.)).fold(0., f64::max)),
                    lines: lines().map(|line| line["segments"].as_array().into_iter().flatten()
                        .flat_map(|segment| segment["sourceIndices"].as_array().into_iter().flatten())
                        .filter_map(|v| v.as_u64().map(|i| i as usize)).collect()).collect(),
                }
            }
        };
        if moda_engine::prof::on() {
            moda_engine::prof::add_work("canvas.text.outlines", 0, moda_text::vector::layout_counts()[1] - outlines);
        }
        let laid = Arc::new(laid);
        let mut layouts = self.layouts.borrow_mut();
        if layouts.by_content.len() >= layouts.sweep_at {
            layouts.by_content.retain(|_, laid| laid.strong_count() > 0);
            layouts.sweep_at = 2 * layouts.by_content.len() + 1;
        }
        layouts.by_content.insert(key, Arc::downgrade(&laid));
        Ok(laid)
    }

    /// Recolour an unchanged vector op stream. Effects/emoji keep their ordinary preparation path.
    fn repaint(&self, draw: &Draw, kept: &moda_text_draw::TextQuadBatch) -> Result<Option<Arc<moda_text_draw::TextQuadBatch>>> {
        // A paint edit can reveal an image that emitted no op in the previous batch.
        if draw.layout.vector.as_ref().is_none_or(|layout| layout.has_emojis()) || kept.degraded.is_some() || !kept.ops.is_empty()
            || !draw.spec.effects.is_empty() || draw.spec.gradient.is_some() { return Ok(None); }
        let Some(vector) = &kept.vector else { return Ok(None) };
        // Static solid records omit the source-cluster lookup. Build those records
        // when the first programmable paint is installed on this layout.
        if !vector.emojis.is_empty() || (draw.spec.program.is_some() && vector.program.is_none()) {
            return Ok(None);
        }
        let stroke = draw.spec.stroke_color.as_deref().map(|css|
            moda_text::color::css_color_to_normalized_rgba(css).unwrap_or([0., 0., 0., 1.]).map(|c| c as f32));
        let fill = draw.spec.fill_override.as_deref().filter(|s| !s.is_empty()).map(|css|
            moda_text::color::css_color_to_normalized_rgba(css).unwrap_or([0., 0., 0., 1.]).map(|c| c as f32));
        // Unnamed analytic fills use the node override. Unnamed primitives may instead carry their
        // own decoration colour, so they retain ordinary preparation.
        if vector.ops.iter().any(|op| op.stroke_px == 0. && op.paint.is_none()
            && (fill.is_none() || op.pipeline != moda_text::vector::VectorOpPipeline::Analytic)) { return Ok(None); }
        let mut batch = kept.clone();
        let vector = batch.vector.as_mut().unwrap();
        vector.program = draw.spec.program.clone();
        for op in &mut vector.ops {
            if op.stroke_px > 0. {
                let Some(color) = stroke else { return Ok(None) };
                op.color = color;
            } else {
                let Some(color) = op.paint.and_then(|p| draw.spec.run_colors.get(p as usize)).copied().or(fill)
                    else { return Ok(None) };
                op.color = color;
            }
            op.opacity = draw.spec.opacity as f32;
        }
        // This replacement has a new picture identity; it was not built through the content cache.
        batch.content_key = None;
        Ok(Some(Arc::new(batch)))
    }

    /// Moda's batch for one draw of its layout: its vector lane's, or, for text its degraded tier draws, its raster.
    fn build(&self, draw: &Draw, z: f64, clip: [f32; 4], scale: f64,
        working: Option<moda_engine::working_color::Conversion>) -> Result<Option<Arc<moda_text_draw::TextQuadBatch>>> {
        let outcome = match &draw.layout.vector {
            None => {
                let engine = self.host.canvas_engine();
                moda_text_draw::build_degraded_batch(engine, &draw.spec, draw.model, z, clip, scale, working)
                    .with_context(|| format!("node {:?}: Moda's degraded text lane", draw.spec.node_id))?
            }
            Some(layout) => match moda_text_draw::build_vector_batch(layout, &self.store, &self.host, &draw.spec, draw.model, z, clip, scale)? {
                Ok(outcome) => outcome,
                Err(reason) => bail!("node {:?}: Moda's vector text lane declined this text ({reason})", draw.spec.node_id),
            },
        };
        match outcome {
            moda_text_draw::TextBuildOutcome::Item(batch) => Ok(Some(batch)),
            moda_text_draw::TextBuildOutcome::Empty => Ok(None),
            moda_text_draw::TextBuildOutcome::Degraded { reason } => bail!("node {:?}: {reason}", draw.spec.node_id),
        }
    }
}

/// A piece's rotation and scale as a 2×2 map (rotation about the canvas's Z axis after a scale).
fn linear(value: &UnitValue) -> Result<DMat2> {
    let [_, _, tz] = value.translation;
    let [sx, sy, sz] = value.scale;
    let q = Quat::from_array(value.rotation).normalize();
    ensure!(tz == 0. && sz == 1., "translation z and scale z are not built in a 2D canvas; key x and y");
    ensure!(q.x.abs() < 1e-5 && q.y.abs() < 1e-5, "a rotation off the canvas's Z axis is not built in a 2D canvas");
    let angle = 2. * f64::from(q.z).atan2(f64::from(q.w));
    let (sin, cos) = angle.sin_cos();
    let (sx, sy) = (f64::from(sx), f64::from(sy));
    Ok(DMat2::from_cols(DVec2::new(sx * cos, sx * sin), DVec2::new(-sy * sin, sy * cos)))
}

struct OutputCommand {
    encoder: wgpu::CommandEncoder,
    prefix: Option<moda_engine::scratch::FramePrefix>,
}
impl std::ops::Deref for OutputCommand {
    type Target = wgpu::CommandEncoder;
    fn deref(&self) -> &Self::Target { &self.encoder }
}
impl std::ops::DerefMut for OutputCommand {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.encoder }
}
impl OutputCommand {
    fn submit(self, renderer: &Renderer) -> Result<wgpu::SubmissionIndex> {
        let output = self.encoder.finish();
        let _profile = moda_engine::prof::span("canvas.output.submit");
        renderer.errors.check()?;
        Ok(match self.prefix {
            Some(prefix) => prefix.submit(output),
            None => renderer.queue.submit([output]),
        })
    }
}

/// The GPU side: Moda's engine, which draws each frame's plan into its own 4x MSAA target and resolve, and the
/// straight-alpha frame the outputs read: video encoders on the GPU, the exposure report reduced on the GPU
/// (`display_stats`), PNG files through a readback.
struct Target {
    engine: std::rc::Rc<crate::canvas_draw::Engine>,
    device: wgpu::Device,
    size: [u32; 2],
    /// The last frame Moda drew: associated (premultiplied) colour, Rgba8Unorm or (`Document::float`) Rgba16Float.
    drawn: RefCell<Option<wgpu::Texture>>,
    frame_format: wgpu::TextureFormat,
    /// `finish` pipelines by destination format and by how the destination is written.
    finish: std::cell::RefCell<HashMap<(wgpu::TextureFormat, Finish), wgpu::ComputePipeline>>,
    /// Creates `finish` pipelines through the persistent pipeline cache.
    compiler: crate::pipelines::Compiler,
    stride: u32,
    /// One host allocation for PNG packing, also available to later renders of this target.
    png_pixels: RefCell<Option<Arc<crate::png_output::CanvasPixels>>>,
    pictures: Pictures,
    /// The view stages this canvas's renders have asked for, and the one that finishes this render's frames
    /// (`set_display`).
    display: RefCell<Stages>,
    /// Whether the drawn picture is float (`Document::float`).
    float: bool,
    /// The stage that writes the canvas's picture as a reader takes it (`Pictures::reader_stage`), built when a
    /// render first writes that picture to EXR (`set_raw`).
    picture: RefCell<Option<InstalledStage>>,
}
/// A root canvas's view stages, each built when a render first encodes for its display and kept with the
/// canvas: a float canvas has one for any display, an 8-bit canvas for a display other than the one its
/// encoding is the code values of (sRGB's for an sRGB canvas, Display P3's for a Display P3 canvas). A render
/// to Display P3 builds no sRGB stage beside it, and a session that goes back and forth between displays
/// builds each once.
#[derive(Default)]
struct Stages {
    built: Vec<(crate::output_device::Target, InstalledStage)>,
    /// The stage for the display in use; `None` when the picture needs none.
    current: Option<usize>,
}
impl Stages {
    fn stage(&self) -> Option<&crate::display_program::PictureStage> {
        self.current.map(|index| &self.built[index].1.stage)
    }
}
struct InstalledStage {
    stage: crate::display_program::PictureStage,
    warnings: crate::warnings::Notices,
}

/// How `Target::finish` writes a destination.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Finish {
    /// An 8-bit picture: its associated bytes as straight alpha, with the rounding of an 8-bit divide.
    Unassociate,
    /// A frame the view stage already finished: its code values as they are.
    Copy,
}
/// Installed world pictures shared by standalone canvases and material pictures, and the canvas's image graph
/// and view stage.
struct PaintErrors {
    word: crate::display_program::ErrorWord<2>,
    read: PaintRead,
}

#[derive(Clone)]
struct PaintRead {
    document: Arc<Prepared>,
    buffer: wgpu::Buffer,
}

/// Copy the drawn children's words before the producer can start its next frame.
/// The output slot maps them together with the frame's other results.
#[derive(Clone)]
pub(crate) struct FramePaintErrors {
    pub(crate) readback: wgpu::Buffer,
    reads: Vec<PaintRead>,
}

impl FramePaintErrors {
    fn snapshot(renderer: &Renderer, reads: Vec<PaintRead>) -> Option<Self> {
        if reads.is_empty() { return None; }
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        let receipt = Self::record(renderer, &mut encoder, reads);
        renderer.queue.submit([encoder.finish()]);
        receipt
    }
    fn record(renderer: &Renderer, encoder: &mut wgpu::CommandEncoder, reads: Vec<PaintRead>) -> Option<Self> {
        if reads.is_empty() { return None; }
        let readback = crate::gpu_memory::buffer(&renderer.device, &wgpu::BufferDescriptor {
            label: Some("canvas group paint diagnostics"), size: 8 * reads.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
        });
        for (index, read) in reads.iter().enumerate() {
            encoder.copy_buffer_to_buffer(&read.buffer, 0, &readback, 8 * index as u64, 8);
        }
        Some(Self { readback, reads })
    }

    pub(crate) fn collect(&self) -> Result<()> {
        let bytes = self.readback.get_mapped_range(..);
        let result = self.reads.iter().zip(bytes.chunks_exact(8))
            .try_for_each(|(read, word)| read.check([u32::from_le_bytes(word[..4].try_into().unwrap()), u32::from_le_bytes(word[4..].try_into().unwrap())]));
        drop(bytes);
        self.readback.unmap();
        result
    }
}

impl PaintErrors {
    fn new(r: &Renderer, document: &Arc<Prepared>) -> Option<Self> {
        (!document.paints.sources.is_empty()).then(|| {
            let word = crate::display_program::ErrorWord::new(r, "canvas path paint errors");
            let read = PaintRead { buffer: word.buffer().clone(), document: document.clone() };
            Self { word, read }
        })
    }
}

impl PaintRead {

    fn check(&self, [code, inputs]: [u32; 2]) -> Result<()> {
        if code != 0 {
            let site = (code - 1) / 2;
            let field = if code % 2 == 1 { "fill" } else { "stroke" };
            let mut chain = Vec::new();
            let mut parent = self.document.rest[site as usize].parent;
            while let Some(i) = parent {
                if self.document.worlds.iter().any(|part| part.item == i && part.is_group()) {
                    chain.push(format!("node {:?} / ", self.document.items[i].name));
                }
                parent = self.document.rest[i].parent;
            }
            chain.reverse();
            let owner = chain.concat();
            let name = &self.document.items[site as usize].name;
            let kind = if self.document.items[site as usize].text.is_some() { "text" } else { "path" };
            let program = self.document.paints.program_at_inputs.get(&inputs).context("unknown paint input offset in frame diagnostic")?;
            bail!("{owner}{kind} {name:?} (item {site}).{field}: paint program {program:?} returned a non-finite colour");
        }
        Ok(())
    }
}

/// A same-space boundary owns a coverage plan and graph, sharing the canvas's
/// item indices, sampled values, source names and text batches.
#[derive(Default)]
struct ScopeInputs {
    live: bool,
    rows: Vec<usize>,
    pictures: Vec<usize>,
    /// File paints needing the other preparation (browser sRGB or natural texels).
    raster_rows: Vec<usize>,
}

struct Group {
    working: v2::WorkingColorSpace,
    engine: std::rc::Rc<crate::canvas_draw::Engine>,
    page: crate::canvas_draw::Page,
    convert: crate::canvas_world::Convert,
    retained: Option<crate::canvas_draw::Retained>,
    graph: std::rc::Rc<crate::compositor::CanvasGraph>,
    view: Option<crate::display_program::PictureStage>,
    paints: Option<PaintErrors>,
}

enum EmbeddedPicture {
    World(Box<crate::canvas_world::World>),
    Group(Box<Group>),
}

#[derive(Clone)]
struct InstalledPicture {
    picture: std::rc::Rc<RefCell<EmbeddedPicture>>,
    notices: crate::warnings::Notices,
}

impl InstalledPicture {
    fn borrow(&self) -> std::cell::Ref<'_, EmbeddedPicture> { self.picture.borrow() }
    fn borrow_mut(&self) -> std::cell::RefMut<'_, EmbeddedPicture> { self.picture.borrow_mut() }
}

pub(crate) struct Pictures {
    sample_window: Option<crate::shot::SampleWindow>,
    stop_still: Option<Arc<dyn crate::shot::StopSignal>>,
    plans: RefCell<PicturePlans>,
    /// Count from the producer plan whose publications a replica can borrow.
    snapshot_readers: std::cell::Cell<usize>,
    paint_errors: Option<PaintErrors>,
    /// The canvas's image graph (`composition.compositor`), run over each drawn picture before any view.
    graph: Option<crate::compositor::CanvasGraph>,
    /// The view stage of a canvas a world reads (`floating`, `reader_stage`): it writes that world's float
    /// picture. A root canvas's stage belongs to its `Target`, which builds it for the display a render
    /// encodes for.
    view: Option<crate::display_program::PictureStage>,
    worlds: Vec<InstalledPicture>,
    pending_world_edits: Vec<(usize, crate::shot::worker::Updates)>,
    group_errors: Option<crate::display_program::ErrorWord>,
    convert: crate::canvas_world::Convert,
}
struct FramePictures<'a> {
    installed: &'a Pictures,
    renderer: &'a Renderer,
    document: &'a Document,
    frame: &'a Frame,
    index: Option<u32>,
    errors: Option<&'a wgpu::Buffer>,
    paints: RefCell<Option<&'a mut Vec<PaintRead>>>,
    world_samples: RefCell<Option<&'a mut Vec<serde_json::Value>>>,
    root_engine: &'a crate::canvas_draw::Engine,
    engines: Vec<Option<std::rc::Rc<crate::canvas_draw::Engine>>>,
    scopes: Arc<[ScopeInputs]>,
    slots: Vec<Option<CaptureTexture>>,
    pending: HashMap<String, usize>,
    text: Vec<Option<moda_engine::text_draw::TextBuilder>>,
    started: Vec<std::cell::Cell<bool>>,
    paint_reported: Vec<std::cell::Cell<bool>>,
}

impl<'a> FramePictures<'a> {
    fn new(installed: &'a Pictures, renderer: &'a Renderer, document: &'a Document, frame: &'a Frame,
        root_engine: &'a crate::canvas_draw::Engine, index: Option<u32>, errors: Option<&'a wgpu::Buffer>,
        paints: Option<&'a mut Vec<PaintRead>>, world_samples: Option<&'a mut Vec<serde_json::Value>>, previous: &[Option<Picture>]) -> Self {
        let count = installed.worlds.len();
        let scopes = document.evaluated.borrow().as_ref().expect("evaluated frame").state.scopes.clone();
        let mut engines = Vec::with_capacity(count);
        let mut slots = Vec::with_capacity(count);
        let mut pending = HashMap::new();
        for (p, part) in installed.worlds.iter().enumerate() {
            let (engine, size) = match &mut *part.borrow_mut() {
                EmbeddedPicture::Group(group) => (Some(group.engine.clone()), document.page.size),
                EmbeddedPicture::World(world) => {
                    if !scopes[p].live { world.hide(); }
                    (None, world.size)
                }
            };
            engines.push(engine);
            slots.push(scopes[p].live.then(|| {
                let slot = previous.get(p).and_then(Option::as_ref).map_or_else(
                    || CaptureTexture::pending(size), |slot| CaptureTexture::pending_as(&slot.src, size));
                pending.insert(slot.key().to_owned(), p);
                slot
            }));
        }
        Self { installed, renderer, document, frame, index, errors, paints: RefCell::new(paints), world_samples: RefCell::new(world_samples), root_engine,
            engines, scopes, slots, pending, text: vec![None; count + 1], started: vec![Default::default(); count + 1],
            paint_reported: vec![Default::default(); count] }
    }

    fn picture(&self, p: usize) -> Picture {
        let size = match &self.document.worlds[p].source {
            PictureSource::Group(_) => self.document.page.size,
            PictureSource::World(scene) => scene.render.resolution,
        };
        Picture { src: self.slots[p].as_ref().expect("drawn picture").key().to_owned(), size }
    }

    fn prepare(&mut self) -> Result<PictureGraph> {
        let mut graph = PictureGraph::new(self.slots.len() + 1);
        for (p, slot) in self.slots.iter().enumerate() {
            if slot.is_none() { continue; }
            let mut part = self.installed.worlds[p].borrow_mut();
            let EmbeddedPicture::Group(group) = &mut *part else { continue };
            let scope = &self.scopes[p];
            if !scope.raster_rows.is_empty() {
                let evaluated = self.document.evaluated.borrow();
                let state = &evaluated.as_ref().expect("evaluated frame").state;
                let mut rasters = BTreeSet::new();
                for &i in &scope.raster_rows {
                    let node = state.nodes[i].as_deref().unwrap_or(&self.document.items[i].node);
                    visit_image_paints(node, &state.values[i], state.draws.get(i), |src| { rasters.insert(src.to_owned()); });
                }
                self.document.media.borrow_mut().capture_rasters(&rasters, group.page.working.is_some())?;
            }
            let pictures = scope.pictures.iter().map(|&i| (i, self.picture(i))).collect();
            let mut plan = self.document.capture_plan(self.document.worlds[p].item, group, &scope.rows, &pictures)?;
            plan.materialize(group.retained.as_mut().expect("planned group"))?;
            self.text[p] = Some(plan.text.clone());
            moda_engine::text_draw::install_text_builder(Some(plan.text));
            let added = graph.add_scope(p, group.engine.publication_engine(), &plan.coverage, true, &self.pending);
            moda_engine::text_draw::install_text_builder(None);
            added?;
        }
        Ok(graph)
    }

    fn root(&self) -> usize { self.slots.len() }

    fn snapshot_fits(&self, readers: usize) -> bool {
        let stages = self.installed.graph.as_ref().map_or(&[][..], |g| g.stage_bytes());
        let mut room = moda_engine::pixel::pool::TexturePool::budget_from_env();
        if wgpu::hal::worker_memory::limit().is_some() {
            room = room.min(crate::residency::gpu_headroom(&self.renderer.device).unwrap_or(0));
        }
        PicturePlans::root_bytes(self.root_engine.publication_engine(), self.document.page.size, stages, readers) <= room
    }

    fn root_slots(&self) -> Vec<Option<Picture>> {
        let mut slots = vec![None; self.root()];
        for &p in &self.scopes[self.root()].pictures { slots[p] = Some(self.picture(p)); }
        slots
    }

    fn add_root(&mut self, graph: &mut PictureGraph, plan: &crate::canvas_draw::Plan) -> Result<()> {
        let root = self.root();
        self.text[root] = Some(plan.text.clone());
        moda_engine::text_draw::install_text_builder(Some(plan.text.clone()));
        let added = graph.add_scope(root, self.root_engine.publication_engine(), &plan.coverage, false, &self.pending);
        moda_engine::text_draw::install_text_builder(None);
        added
    }

    fn snapshot(&self, graph: &mut PictureGraph, readers: &[usize]) -> Result<Vec<moda_engine::external_texture::SharedCapture>> {
        readers.iter().zip(self.installed.plans.borrow_mut().draw(graph, self, readers)?).map(|(&p, output)| {
            let capture = self.binding(p, output, &self.installed.convert, self.document.page.working.is_none())?;
            capture.share_as(self.slots[p].as_ref().unwrap().key()).context("picture has no immutable publication")
        }).collect()
    }

    fn binding(&self, p: usize, output: wgpu::Texture, convert: &crate::canvas_world::Convert, srgb: bool) -> Result<CaptureTexture> {
        use crate::canvas_world::Crossing;
        let crossing = if self.document.worlds[p].is_group() { (!srgb).then_some(Crossing::AssociatedToCanvas) } else { Some(Crossing::ToCanvas) };
        let Some(crossing) = crossing else { return Ok(CaptureTexture::published(output)); };
        let texture = crate::gpu_memory::texture(&self.renderer.device, &wgpu::TextureDescriptor {
            label: Some("picture in reader encoding"), size: output.size(), mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        });
        let mut encoder = self.renderer.device.create_command_encoder(&Default::default());
        convert.encode(self.renderer, &mut encoder, &output, &texture.create_view(&Default::default()), texture.format(), crossing);
        let command = encoder.finish();
        self.renderer.errors.check()?;
        self.renderer.queue.submit([command]);
        Ok(CaptureTexture::published(texture))
    }

}

impl PictureHost for FramePictures<'_> {
    type Bindings = Vec<CaptureTexture>;

    fn engine(&self, scope: usize) -> &moda_engine::Engine {
        self.engines.get(scope).and_then(Option::as_deref).unwrap_or(self.root_engine).publication_engine()
    }

    fn output(&self, scope: usize) -> ([u32; 2], wgpu::TextureFormat, Option<wgpu::TextureFormat>) {
        let size = self.document.page.size;
        let float = wgpu::TextureFormat::Rgba16Float;
        match self.installed.worlds.get(scope).map(|part| part.borrow()).as_deref() {
            Some(EmbeddedPicture::World(world)) => (world.size, float, None),
            Some(EmbeddedPicture::Group(group)) => match &group.view {
                Some(view) => (size, view.format(self.renderer), Some(float)),
                None => (size, float, None),
            },
            None if self.installed.graph.is_some() => (size, float, None),
            None => (size, self.root_engine.publication_engine().frame_format(), None),
        }
    }

    fn world_storage(&self, worlds: &[usize]) -> Result<(u64, u64)> {
        for &id in worlds {
            if let EmbeddedPicture::World(world) = &mut *self.installed.worlds[id].borrow_mut() {
                world.prepare_recording(self.renderer)?;
            }
        }
        let mut total = (0, 0);
        for (id, installed) in self.installed.worlds.iter().enumerate() {
            if let EmbeddedPicture::World(world) = &*installed.borrow() {
                let (resident, pending) = world.storage(worlds.binary_search(&id).is_ok());
                total.0 += resident;
                total.1 += pending;
            }
        }
        Ok(total)
    }
    fn stage_bytes(&self, scope: usize) -> Vec<u64> {
        match self.installed.worlds.get(scope).map(|part| part.borrow()).as_deref() {
            Some(EmbeddedPicture::Group(group)) => group.graph.stage_bytes().to_vec(),
            None => self.installed.graph.as_ref().map_or_else(Vec::new, |g| g.stage_bytes().to_vec()),
            _ => Vec::new(),
        }
    }
    fn allocate_stage(&self, bytes: u64) -> wgpu::Buffer {
        crate::compositor::CanvasGraph::allocate_stage(self.renderer, bytes)
    }

    fn converts_binding(&self, scope: usize, child: usize) -> bool {
        let linear = match self.installed.worlds.get(scope).map(|part| part.borrow()).as_deref() {
            Some(EmbeddedPicture::Group(group)) => group.page.working.is_some(),
            _ => self.document.page.working.is_some(),
        };
        linear || !self.document.worlds[child].is_group()
    }

    fn bind(&self, scope: usize, pictures: &[(usize, wgpu::Texture)]) -> Result<Self::Bindings> {
        let group = self.installed.worlds.get(scope).map(|part| part.borrow());
        let (engine, convert, working, paint) = match group.as_deref() {
            Some(EmbeddedPicture::Group(group)) => (group.engine.as_ref(), &group.convert, group.working, &group.paints),
            _ => (self.root_engine, &self.installed.convert, self.document.working(), &self.installed.paint_errors),
        };
        let mut bindings = Vec::with_capacity(pictures.len());
        for (p, output) in pictures {
            let capture = self.binding(*p, output.clone(), convert, working == v2::WorkingColorSpace::Srgb)?;
            let slot = self.slots[*p].as_ref().expect("publication slot");
            bindings.push(capture.share_as(slot.key()).expect("immutable picture").enter());
        }
        engine.path_programs(&self.document.paints.sources, &self.frame.paint_words, self.frame.paint_images.slots(working), paint.as_ref().map(|e| e.word.buffer()))?;
        if !self.started[scope].replace(true) { engine.clear_path_errors(); }
        moda_engine::text_draw::install_text_builder(self.text[scope].clone());
        Ok(bindings)
    }

    fn finish(&self, p: usize, capture: Option<wgpu::Texture>, stages: &[wgpu::Buffer]) -> Result<wgpu::Texture> {
        if p == self.root() {
            let capture = capture.context("canvas has no page")?;
            return match &self.installed.graph {
                Some(graph) => graph.draw_in(self.renderer, stages, &capture, &self.frame.request, &self.frame.request,
                    self.index, &self.frame.images, self.errors, None),
                None => Ok(capture),
            };
        }
        let request = self.frame.worlds[p].as_ref().context("picture input has no local instant")?;
        match &mut *self.installed.worlds[p].borrow_mut() {
            EmbeddedPicture::World(world) => {
                let (picture, timing) = world.draw(
                    self.renderer, request, self.installed.stop_still.as_ref(), self.installed.sample_window,
                ).map_err(device)?;
                if let Some(samples) = self.world_samples.borrow_mut().as_deref_mut() {
                    samples.push(serde_json::json!({
                        "composition_index": p,
                        "time": request.numeric()?,
                        "sample_count": timing.sample_count,
                        "timing_source": timing.timing_source,
                        "gpu_ms": timing.gpu_work_ms(),
                        "gpu_elapsed_ms": timing.gpu_elapsed_ms,
                        "gpu_spans_ms": (!timing.gpu_spans_ms.is_empty()).then_some(&timing.gpu_spans_ms),
                    }));
                }
                Ok(picture)
            },
            EmbeddedPicture::Group(group) => {
                let capture = capture.context("group has no capture")?;
                let local = request.exact()?;
                let scene = self.frame.request.exact()?;
                let samples = self.document.samples.borrow();
                let images = group.graph.image_names().map(|name| {
                    let base = self.document.images[name].time.as_ref().map_or_else(|| local.clone(), |t| vork_time::exact::Germ::point(t.exact()));
                    Ok((name.to_owned(), self.document.plan.image_time_exact(&samples, &scene, name, base)?))
                }).collect::<Result<Vec<_>>>()?;
                let output = group.graph.draw_in(self.renderer, stages, &capture, request, &self.frame.request, self.index, &images, self.errors, None)?;
                if !self.paint_reported[p].replace(true)
                    && let (Some(reads), Some(paint)) = (self.paints.borrow_mut().as_deref_mut(), &group.paints) {
                    reads.push(paint.read.clone());
                }
                if let Some(view) = &group.view { view_picture(self.renderer, view, &output, request, &self.frame.request, self.errors) } else { Ok(output) }
            }
        }
    }
}

impl Drop for FramePictures<'_> {
    fn drop(&mut self) { moda_engine::text_draw::install_text_builder(None); }
}

impl Pictures {
    /// `floating`: the picture is read by a world, so an authored view delivers it floating point.
    pub(crate) fn new(renderer: &Renderer, document: &Document, base: &Path, floating: bool) -> Result<Self> {
        Self::with_previous(renderer, document, base, floating, None)
    }

    fn with_previous(renderer: &Renderer, document: &Document, base: &Path, floating: bool,
        previous: Option<(&Kept, bool)>) -> Result<Self> {
        document.media.borrow_mut().prepare_gpu(renderer)?;
        let mut engines = Vec::new();
        let mut graphs = HashMap::new();
        let mut worlds = Vec::new();
        let mut pending_world_edits = Vec::new();
        for (index, part) in document.worlds.iter().enumerate() {
            // A parent revision may change the text or paint around a placed world.
            // Compare its resolved child scene, including inherited resources and
            // pixel dimensions, after the worker has proved the external inputs.
            if let Some((before, delivery)) = previous
                && let Some(prior) = before.document.worlds.get(index)
                && let (PictureSource::World(old), PictureSource::World(new)) = (&prior.source, &part.source)
                // Placement keys can change the resolved loop span without changing
                // the child's serialized tracks. Both reuse and value edits need a fresh plan then.
                && old.animation.iter().map(|layer| &layer.partition_span)
                    .eq(new.animation.iter().map(|layer| &layer.partition_span))
            {
                let handle = &before.target.pictures.worlds[index];
                if delivery {
                    // The session proved the same authored document and source files.
                    // Render takes ownership of its previous target. A revision candidate
                    // must leave that target drawable if preparing the revision fails.
                    if handle.notices.is_empty() && same_delivery_settings(&old.render.settings, &new.render.settings) && let EmbeddedPicture::World(world) = &mut *handle.borrow_mut()
                        && world.resize_view(renderer, new)? && world.set_request_denoise(renderer, &new.render.settings)? {
                        world.set_sample_budget(renderer, new.render.settings.samples)?;
                        world.include_inputs()?;
                        worlds.push(handle.clone());
                        continue;
                    }
                } else if old.render.settings == new.render.settings && Kept::identity(old, base)? == Kept::identity(new, base)? {
                    if let EmbeddedPicture::World(world) = &*handle.borrow() { world.include_inputs()?; }
                    handle.notices.replay();
                    worlds.push(handle.clone());
                    continue;
                } else if old.render.settings == new.render.settings
                    && let EmbeddedPicture::World(world) = &*handle.borrow()
                {
                    match world.plan_edit(old, new)? {
                        crate::shot::worker::ValueEdit::Write(plan) => {
                            world.include_inputs()?;
                            let mut candidate = handle.clone();
                            crate::InstalledScene::edit_notices(
                                &plan, new, new.render.settings.integrator.is_path(), &mut candidate.notices,
                            );
                            candidate.notices.replay();
                            pending_world_edits.push((index, plan));
                            worlds.push(candidate);
                            continue;
                        }
                        crate::shot::worker::ValueEdit::Reinstall(reason) => {
                            if std::env::var_os("VORK_TRACE_OPEN").is_some() { let _ = writeln!(std::io::stderr(), "embedded world reinstall: {reason}"); }
                        }
                    }
                }
            }
            let (installed, notices) = crate::warnings::Notices::capture(|| -> Result<_> {
                let group = match &part.source {
                    PictureSource::World(scene) => return Ok(EmbeddedPicture::World(Box::new(
                        crate::canvas_world::World::install(renderer, scene, base, &document.opened)?))),
                    PictureSource::Group(group) => group,
                };
                let scene = document.view.as_ref().expect("group graph resources");
                let working = group.working_space();
                let engine = match engines.iter().find(|(space, _)| *space == working) {
                    Some((_, engine)) => std::rc::Rc::clone(engine),
                    None => {
                        let engine = std::rc::Rc::new(crate::canvas_draw::Engine::for_group(renderer, working)?);
                        engines.push((working, engine.clone()));
                        engine
                    }
                };
                let page = crate::canvas_draw::Page { keyed: None, size: document.page.size, scale: [1.; 2], offset: [0.; 2],
                    background: None, working: crate::canvas_draw::working_color(working) };
                // A graph's mutable uploads and scratch are consumed in queue order.
                // Identical entry bindings in this document can share that installation
                // across occurrences, each of which still publishes its own picture.
                let key = serde_json::to_vec(&(working, &group.compositor))?;
                let graph = match graphs.entry(key) {
                    std::collections::hash_map::Entry::Occupied(hit) => std::rc::Rc::clone(hit.get()),
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        let graph = crate::compositor::CanvasGraph::for_composition(renderer, scene, Some(group), base, &document.opened)?
                            .context("group compositor is empty")?;
                        slot.insert(std::rc::Rc::new(graph)).clone()
                    }
                };
                let reader = crate::output_device::Target::default();
                let view = (!crate::display_program::Prepared::identity_composition(Some(group), reader)).then(||
                    crate::display_program::PictureStage::for_composition(renderer, scene, Some(group), base, reader, true, &document.opened)).transpose()?;
                Ok(EmbeddedPicture::Group(Box::new(Group { working, engine, page, graph, view, retained: None, convert: crate::canvas_world::Convert::into_canvas(working),
                    paints: PaintErrors::new(renderer, &document.prepared) })))
            }).with_context(|| format!("node {:?}", document.items[part.item].name))?;
            worlds.push(InstalledPicture { picture: std::rc::Rc::new(RefCell::new(installed)), notices });
        }
        let group_errors = worlds.iter().any(|p| matches!(&*p.borrow(), EmbeddedPicture::Group(_)))
            .then(|| crate::display_program::ErrorWord::new(renderer, "group compositor errors"));
        let view = if floating { Self::reader_stage(renderer, document, base)? } else { None };
        let graph = document.view.as_ref().map(|scene| crate::compositor::CanvasGraph::new(renderer, scene, base, &document.opened)).transpose()?.flatten();
        Ok(Self { sample_window: None, stop_still: None, plans: Default::default(), snapshot_readers: Default::default(), paint_errors: PaintErrors::new(renderer, &document.prepared), graph, view, group_errors, worlds, pending_world_edits,
            convert: crate::canvas_world::Convert::into_canvas(document.working) })
    }
    pub(crate) fn set_sample_budget(&self, renderer: &Renderer, samples: u32) -> Result<()> {
        for part in &self.worlds {
            if let EmbeddedPicture::World(world) = &mut *part.borrow_mut() {
                world.set_sample_budget(renderer, samples)?;
            }
        }
        Ok(())
    }

    fn stage_graph_edit(&self, document: &Document, name: &str, material: &v2::Material, writes: &mut Vec<(wgpu::Buffer, Vec<u32>)>) -> Result<bool> {
        if document.paints.bindings.contains_key(name) || document.view.as_ref().is_some_and(|s| matches!(s.view(), v2::NameOr::Name(n) if n == name)) {
            return Ok(false);
        }
        if let Some(graph) = &self.graph && !graph.stage_edit(name, material, writes)? { return Ok(false); }
        for (installed, part) in self.worlds.iter().zip(&document.worlds) {
            match (&*installed.borrow(), &part.source) {
                (EmbeddedPicture::Group(group), PictureSource::Group(spec)) if !matches!(spec.view.as_ref(), Some(v2::NameOr::Name(n)) if n == name)
                    && group.graph.stage_edit(name, material, writes)? => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    fn worker(renderer: &Renderer, document: &Arc<Prepared>,
        programs: Option<Arc<crate::compositor::CanvasGraphPrograms>>) -> Result<Self> {
        let graph = programs.map(|programs| crate::compositor::CanvasGraph::from_programs(renderer,
            document.view.as_ref().expect("a graph has an installed scene"), programs)).transpose()?;
        Ok(Self { sample_window: None, stop_still: None, plans: Default::default(), snapshot_readers: Default::default(), paint_errors: PaintErrors::new(renderer, document), graph, view: None, group_errors: None, worlds: Default::default(), pending_world_edits: Vec::new(),
            convert: crate::canvas_world::Convert::into_canvas(document.working) })
    }

    /// The stage that writes the canvas's picture as a reader takes it: its view's code values for sRGB,
    /// floating point, neither clamped nor rounded. Every picture that leaves a canvas has passed its view; a
    /// world reads the canvas so, and an EXR stores it so, whatever encoding the canvas blends in. A canvas
    /// whose view is the identity for sRGB (the default view of an sRGB canvas) has no stage: its drawn
    /// picture is that picture.
    fn reader_stage(renderer: &Renderer, document: &Prepared, base: &Path) -> Result<Option<crate::display_program::PictureStage>> {
        let reader = crate::output_device::Target::default();
        document.view.as_ref().filter(|scene| !crate::display_program::Prepared::identity(scene, reader))
            .map(|scene| crate::display_program::PictureStage::new(renderer, scene, base, reader, true, &document.opened)).transpose()
    }
    /// The canvas's picture at `frame` before its view: what Moda drew, then the canvas's image graph over it.
    /// `errors`: the shader diagnostics of the frame the picture is drawn for, where the graph records a result
    /// that is not finite; without them the graph's own word (`CanvasGraph::errors`).
    fn draw(&self, renderer: &Renderer, document: &Document, frame: &Frame, output_index: Option<u32>, engine: &crate::canvas_draw::Engine, errors: Option<&wgpu::Buffer>,
        paints: Option<&mut Vec<PaintRead>>, recording: Option<moda_engine::scratch::OutputRecording<'_>>, world_samples: Option<&mut Vec<serde_json::Value>>, planned: impl FnOnce()) -> Result<(wgpu::Texture, Option<moda_engine::scratch::FramePrefix>)> {
        let _gpu = moda_engine::prof::capturing().then(moda_engine::gpu_profile::resume);
        // All descendant graph and view diagnostics share this frame's word.
        let errors = errors.or_else(|| self.group_errors.as_ref().map(|word| {
            renderer.queue.write_buffer(word.buffer(), 0, &[0; 4]);
            word.buffer()
        }));
        self.snapshot_readers.set(0);
        let mut parts = FramePictures::new(self, renderer, document, frame, engine, output_index, errors, paints, world_samples, &[]);
        let root = parts.root();
        let pictures = parts.root_slots();
        let has_inputs = !parts.scopes[root].pictures.is_empty();
        let mut graph = parts.prepare()?;
        // Child pictures and parent continuations submit in dependency order.
        let recording = if has_inputs { drop(recording); None } else { recording };
        // Evaluation has already written changed rows. A world capture is a further
        // scene input installed by plan(), so it must go through that step first.
        engine.path_programs(&document.paints.sources, &frame.paint_words, frame.paint_images.slots(document.working), self.paint_errors.as_ref().map(|e| e.word.buffer()))?;
        let held = if pictures.is_empty() && !document.stale.get() {
            document.retained.borrow().as_ref().zip(document.text.borrow().as_ref())
                .and_then(|(scene, text)| engine.picture(scene.picture_scene(), &std::rc::Rc::downgrade(text)))
        } else { None };
        let drawn = if let Some(texture) = held { planned(); texture } else {
            engine.forget_published();
            let mut plan = if engine.publishing() {
                document.plan(&pictures)
            } else {
                document.plan_for_draw(&pictures, crate::canvas_draw::PlanUse::Packet)
            }.map_err(scene_error)?;
            planned();
            let _profile = moda_engine::prof::span("canvas.draw");
            let mut retained = document.retained.borrow_mut();
            let retained = retained.as_mut().expect("planned scene");
            if has_inputs {
                plan.materialize(retained)?;
                parts.add_root(&mut graph, &plan)?;
            }
            let snapshot = engine.publishing().then(|| graph.snapshot_inputs(root)).flatten()
                .filter(|ids| parts.snapshot_fits(ids.len()));
            if !has_inputs {
                engine.render_resident(&mut plan, retained).map_err(device)?
            } else if let Some(readers) = snapshot {
                self.snapshot_readers.set(readers.len());
                let captures = parts.snapshot(&mut graph, &readers)?;
                let _bindings: Vec<_> = captures.iter().map(|capture| capture.enter()).collect();
                let output = engine.render_resident(&mut plan, retained).map_err(device)?;
                engine.release_group_publications();
                output
            } else {
                let output = self.plans.borrow_mut().draw(&mut graph, &parts, &[root])?.pop().expect("canvas output");
                return Ok((output, None));
            }
        };
        drop(parts);
        self.composite(renderer, engine, drawn, frame, output_index, errors, recording.and_then(|r| r.finish()))
    }

    /// Prepare immutable group publications with the parent coverage plan. The worker only
    /// samples these textures. Graph working storage remains on the producer, reusable as
    /// soon as its publication commands have been submitted.
    fn share_frame(&self, renderer: &Renderer, document: &Document, frame: &mut Frame, index: u32, engine: &crate::canvas_draw::Engine)
        -> Result<crate::canvas_draw::SharedPlan> {
        if frame.worlds.is_empty() { return document.shared_plan(engine); }
        let errors = crate::gpu_memory::buffer(&renderer.device, &wgpu::BufferDescriptor {
            label: Some("group publication errors"), size: 4, mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        // Keep the image slots from the admitted serial plan. Each worker binds its
        // immutable publications under those slots while it consumes this snapshot.
        let previous: Vec<_> = {
            let evaluated = document.evaluated.borrow();
            let state = &evaluated.as_ref().context("group frame was not evaluated")?.state;
            document.worlds.iter().map(|part| state.values[part.item].world.clone()).collect()
        };
        let mut reads = Vec::new();
        let mut parts = FramePictures::new(self, renderer, document, frame, engine, Some(index), Some(&errors), Some(&mut reads), None, &previous);
        let slots = parts.root_slots();
        if slots.iter().zip(&previous).any(|(now, old)| now.is_some() != old.is_some()) {
            return Err(crate::canvas_host_memory::SerialGrowth.into());
        }
        let mut graph = parts.prepare()?;
        let plan = document.plan(&slots)?;
        parts.add_root(&mut graph, &plan)?;
        let readers = graph.snapshot_inputs(parts.root()).filter(|ids| ids.len() <= self.snapshot_readers.get() && parts.snapshot_fits(ids.len()))
            .ok_or(crate::canvas_host_memory::SerialGrowth)?;
        let captures = parts.snapshot(&mut graph, &readers)?;
        drop(parts);
        let shared = engine.publish(&plan).context("group picture coverage plan could not be shared")?;
        let paints = FramePaintErrors::snapshot(renderer, reads);
        frame.groups = Some(PublishedGroups { errors, captures, paints });
        Ok(shared)
    }

    fn composite(&self, renderer: &Renderer, engine: &crate::canvas_draw::Engine, drawn: wgpu::Texture, frame: &Frame, output_index: Option<u32>, errors: Option<&wgpu::Buffer>,
        mut prefix: Option<moda_engine::scratch::FramePrefix>) -> Result<(wgpu::Texture, Option<moda_engine::scratch::FramePrefix>)> {
        let picture = if let Some(graph) = &self.graph {
            let _profile = moda_engine::prof::span("canvas.compositor");
            let readers = frame.groups.as_ref().map_or(self.snapshot_readers.get(), |groups| groups.captures.len());
            let stages = self.plans.borrow_mut().root_stages(engine.publication_engine(), [drawn.width(), drawn.height()],
                graph.stage_bytes(), readers, |bytes| crate::compositor::CanvasGraph::allocate_stage(renderer, bytes));
            graph.draw_in(renderer, &stages, &drawn, &frame.request, &frame.request, output_index, &frame.images, errors, prefix.as_mut())?
        } else {
            drawn
        };
        Ok((picture, prefix))
    }
}

fn view_picture(renderer: &Renderer, view: &crate::display_program::PictureStage, drawn: &wgpu::Texture,
    request: &vork_time::Request, scene_request: &vork_time::Request, errors: Option<&wgpu::Buffer>) -> Result<wgpu::Texture> {
    // Each draw's viewed picture is a texture of its own: its readers are recorded in commands submitted
    // later (a world's shutter samples, a frame's finish), after further draws.
    let viewed = crate::gpu_memory::texture(&renderer.device, &wgpu::TextureDescriptor {
        label: Some("canvas viewed picture"), size: drawn.size(), mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: view.format(renderer),
        // COPY_SRC: tests read the picture back.
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
    });
    let mut encoder = renderer.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("canvas view") });
    view.encode_in(renderer, &mut encoder, drawn, &viewed, request, scene_request, errors)?;
    #[cfg(feature = "frame-profile")]
    crate::frame_profile::count("queue_submissions", 1);
    let command = encoder.finish();
    renderer.errors.check()?;
    renderer.queue.submit([command]);
    if errors.is_none() { view.check(renderer)?; }
    Ok(viewed)
}

/// One frame in flight: its finished pixels stay on the GPU until acceptance and encoder release.
struct Slot {
    work: crate::canvas_parallel::FrameWork,
    expect_full_coverage: bool,
    frame: wgpu::Texture,
    stats: crate::display_stats::Stats,
    /// The slot's entry in the submission ring, as a 3D frame slot has: the encoders' surfaces, the frame they
    /// still hold, the PNG staging and the credit that bounds its consumers.
    ring: crate::ring::Entry,
    /// Whether this render reads pixels back into the entry's staging (PNG files).
    readback: bool,
    /// This frame's copies of the error words of the picture's steps: the image graph's, the frame's view
    /// stage's, then the EXR picture's view stage's (four bytes each; a step the frame has not leaves its word
    /// zero), read with the frame's other results.
    picture_errors: Option<wgpu::Buffer>,
    group_paints: Option<FramePaintErrors>,
    /// This render's read of the canvas's picture after its view, for EXR.
    raw: Option<RawRead>,
    diagnostic_gpu: Option<moda_engine::gpu_profile::PendingFrame>,
    diagnostic_time: Option<moda_engine::gpu_profile::GpuTime>,
    diagnostic_host: moda_engine::prof::HostTimings,
    world_samples: Vec<serde_json::Value>,
}
/// A slot's read of the canvas's picture after its view, as a reader takes it: associated sRGB code values,
/// RGBA16F or (an 8-bit sRGB canvas, whose drawn picture it is) RGBA8.
struct RawRead {
    /// Where the reader's floating stage writes the picture; without one the drawn picture is read.
    picture: Option<wgpu::Texture>,
    format: wgpu::TextureFormat,
    stride: u32,
    readback: wgpu::Buffer,
}
struct NativeCanvasFrame {
    diagnostic_gpu: Option<moda_engine::gpu_profile::PendingFrame>,
    surfaces: Vec<Surface>,
    frame: Option<usize>,
}
type CanvasJob = (u32, f32, Frame, crate::canvas_draw::SharedPlan, Slot);
type CanvasCompletion = Result<(usize, Slot, std::result::Result<wgpu::SubmissionIndex, RetryCanvas>)>;

#[derive(Clone, Copy)]
enum RetryCanvas { Memory, SerialCapture }

impl RetryCanvas {
    fn from_error(error: &anyhow::Error) -> Option<Self> {
        if crate::failure::cause::<wgpu::optional_allocations::Refused>(error).is_some() { return Some(Self::Memory); }
        crate::failure::cause::<moda_engine::frame::MissingSharedCapture>(error).map(|_| Self::SerialCapture)
    }

    fn error(self) -> anyhow::Error {
        match self {
            Self::Memory => wgpu::optional_allocations::Refused.into(),
            Self::SerialCapture => moda_engine::frame::MissingSharedCapture.into(),
        }
    }
}
type CanvasWorkers = Vec<(std::sync::mpsc::SyncSender<CanvasJob>, std::sync::mpsc::Receiver<CanvasCompletion>)>;

fn stop_canvas_workers(pool: CanvasWorkers, joins: Vec<std::thread::ScopedJoinHandle<'_, Option<RetryCanvas>>>,
    slots: &mut [Option<Slot>], renderer: &Renderer, memory_refused: &mut bool) -> Result<()> {
    if pool.is_empty() { return Ok(()); }
    let (senders, receivers): (Vec<_>, Vec<_>) = pool.into_iter().unzip();
    drop(senders);
    // A worker stops drawing on its first refusal and returns that reason for
    // every outstanding slot. Join also observes an initialization refusal on
    // a worker which never received a frame.
    for join in joins {
        let reason = join.join().map_err(|panic| panicked("canvas frame worker", panic))?;
        *memory_refused |= matches!(reason, Some(RetryCanvas::Memory));
    }
    for receiver in receivers {
        for result in receiver.try_iter() {
            let (frame, slot, _) = result?;
            let entry = frame % slots.len();
            slots[entry] = Some(slot);
        }
    }
    // Retire GPU consumers before crediting any removed worker's memory.
    crate::gpu_memory::wait(&renderer.device, &renderer.queue, &renderer.errors, None)
}

impl Target {
    fn new(renderer: &Renderer, document: &Document, base: &Path) -> Result<Self> {
        Self::with_previous(renderer, document, base, None)
    }

    fn with_previous(renderer: &Renderer, document: &Document, base: &Path,
        previous: Option<(&Kept, bool)>) -> Result<Self> {
        let size = document.page.size;
        let limit = renderer.device.limits().max_texture_dimension_2d;
        ensure!(size[0] <= limit && size[1] <= limit,
            crate::gpu_memory::device_limit("render resolution", format_args!("{}x{} pixels", size[0], size[1]), format_args!("max_texture_dimension_2d={limit} pixels per axis"), "reduce render.resolution"));
        // Filter captures on the engine are keyed by document-local revisions.
        // A new authored document starts those revisions over. Only an unchanged
        // document at a different delivery can share this engine.
        let engine = match previous {
            Some((kept, true)) if kept.document.float == document.float && kept.document.working == document.working => kept.target.engine.clone(),
            _ => std::rc::Rc::new(crate::canvas_draw::Engine::new(renderer, document.float, document.working).map_err(device)?),
        };
        Ok(Self::with_pictures(renderer, size, document.float, Pictures::with_previous(renderer, document, base, false, previous)?, engine))
    }

    /// Rebind the delivery extent on an unchanged canvas. A fresh Document
    /// supplies layout at the new density. The target keeps its GPU pipelines
    /// and installed children, and releases only the old size's backing.
    fn rebind_delivery(&mut self, renderer: &Renderer, document: &Document) -> Result<bool> {
        let size = document.page.size;
        if self.float != document.float || self.pictures.graph.is_some() || self.pictures.paint_errors.is_some()
            || self.pictures.worlds.len() != document.worlds.len()
            || self.pictures.worlds.iter().any(|part| !part.notices.is_empty())
            || document.worlds.iter().any(PicturePart::is_group) {
            return Ok(false);
        }
        if size.iter().any(|&side| side > renderer.device.limits().max_texture_dimension_2d) { return Ok(false); }
        for (installed, part) in self.pictures.worlds.iter().zip(&document.worlds) {
            let PictureSource::World(scene) = &part.source else { return Ok(false) };
            let mut picture = installed.borrow_mut();
            let EmbeddedPicture::World(world) = &mut *picture else { return Ok(false) };
            if !world.resize_view(renderer, scene)? || !world.set_request_denoise(renderer, &scene.render.settings)? {
                return Ok(false);
            }
            world.set_sample_budget(renderer, scene.render.settings.samples)?;
        }
        document.media.borrow_mut().prepare_gpu(renderer).map_err(scene_error)?;
        self.pictures.plans = Default::default();
        self.pictures.snapshot_readers.set(0);
        if self.size != size {
            self.drawn.get_mut().take();
            self.png_pixels.get_mut().take();
            self.stride = (size[0] * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            self.size = size;
        }
        Ok(true)
    }

    fn with_pictures(renderer: &Renderer, size: [u32; 2], float: bool, pictures: Pictures, engine: std::rc::Rc<crate::canvas_draw::Engine>) -> Self {
        let stride = (size[0] * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        Self { engine, device: renderer.device.clone(), size, drawn: RefCell::new(None), frame_format: renderer.output_format(), finish: Default::default(), compiler: renderer.compiler.clone(), stride,
            png_pixels: Default::default(), pictures, display: Default::default(), float, picture: Default::default() }
    }

    /// Prepare this render's EXR picture: the canvas's picture after its view, as a reader takes it
    /// (`Pictures::reader_stage`). Its floating stage is built once and kept with the canvas; a canvas with
    /// none (the default view of an sRGB canvas) has its drawn picture read as it is, 8-bit or float.
    fn set_raw(&self, renderer: &Renderer, document: &Prepared, base: &Path) -> Result<()> {
        let mut picture = self.picture.borrow_mut();
        if let Some(picture) = picture.as_ref() {
            picture.warnings.replay();
        } else {
            let (stage, warnings) = crate::warnings::Notices::capture(|| Pictures::reader_stage(renderer, document, base))?;
            *picture = stage.map(|stage| InstalledStage { stage, warnings });
        }
        Ok(())
    }

    /// Encode this render's frames for `display`. An 8-bit canvas's picture is the code values of the display
    /// its encoding names (sRGB, Display P3): for that display its default view is the identity and it needs
    /// no stage. A float canvas is finished by its view stage for any display, and an 8-bit canvas for any
    /// other display than its own: the canvas's view runs in the display stage with that display as its
    /// target, over the drawn picture, as a world's view does. `scene` is the canvas's root scene.
    fn set_display(&self, renderer: &Renderer, document: &Prepared, scene: &Scene, base: &Path, display: crate::output_device::Target) -> Result<()> {
        let mut stages = self.display.borrow_mut();
        let scene = document.view.as_ref().unwrap_or(scene);
        let current = if !document.float && crate::display_program::Prepared::identity(scene, display) {
            None
        } else if let Some(index) = stages.built.iter().position(|(built, _)| *built == display) {
            stages.built[index].1.warnings.replay();
            Some(index)
        } else {
            let (stage, warnings) = crate::warnings::Notices::capture(||
                crate::display_program::PictureStage::new(renderer, scene, base, display, false, &document.opened))?;
            stages.built.push((display, InstalledStage { stage, warnings }));
            Some(stages.built.len() - 1)
        };
        stages.current = current;
        Ok(())
    }

    /// `readback`: this render reads the 8-bit frame back (PNG files). `raw`: it reads the picture after its
    /// view back (EXR files; `set_raw` came first).
    fn slot(&self, renderer: &Renderer, readback: bool, raw: bool, surfaces: Vec<Surface>) -> Slot {
        let size = wgpu::Extent3d { width: self.size[0], height: self.size[1], depth_or_array_layers: 1 };
        let viewed = self.picture.borrow().is_some();
        let raw = raw.then(|| {
            let format = if viewed || self.float { wgpu::TextureFormat::Rgba16Float } else { wgpu::TextureFormat::Rgba8Unorm };
            let texel = if format == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 };
            let stride = (self.size[0] * texel).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            RawRead {
                picture: viewed.then(|| crate::gpu_memory::texture(&renderer.device, &wgpu::TextureDescriptor {
                    label: Some("canvas viewed picture"), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
                })),
                format, stride,
                readback: crate::gpu_memory::buffer(&renderer.device, &wgpu::BufferDescriptor {
                    label: Some("canvas picture readback"), size: u64::from(stride) * u64::from(self.size[1]),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
                }),
            }
        });
        let staging = if readback { u64::from(self.stride) * u64::from(self.size[1]) } else { 0 };
        let mut ring = crate::ring::Entry::staging(&renderer.device, staging);
        ring.encoder_surfaces = surfaces;
        Slot {
            work: Default::default(),
            expect_full_coverage: false,
            frame: renderer.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("canvas frame"),
                size: wgpu::Extent3d { width: self.size[0], height: self.size[1], depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: self.frame_format,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }),
            stats: crate::display_stats::Stats::new(&renderer.device),
            ring,
            readback,
            group_paints: None,
            picture_errors: (self.pictures.group_errors.is_some() || self.pictures.paint_errors.is_some() || self.pictures.graph.is_some() || self.display.borrow().stage().is_some() || raw.as_ref().is_some_and(|raw| raw.picture.is_some()))
                .then(|| crate::gpu_memory::buffer(&renderer.device, &wgpu::BufferDescriptor {
                    label: Some("canvas picture errors"), size: 20,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
                })),
            raw,
            diagnostic_gpu: None, diagnostic_time: None, diagnostic_host: Default::default(), world_samples: Vec::new(),
        }
    }

    /// Draw one frame and record the straight-alpha output, its
    /// exposure reduction and, with a readback, the copy of its pixels.
    fn encode(&self, renderer: &Renderer, document: &Document, frame: &Frame, index: u32, slot: &mut Slot, planned: impl FnOnce()) -> Result<OutputCommand> {
        let recording = self.engine.record_for_output();
        let mut reads = Vec::new();
        let (picture, prefix) = self.pictures.draw(renderer, document, frame, Some(index), &self.engine, None, Some(&mut reads), Some(recording), Some(&mut slot.world_samples), planned)?;
        let mut command = self.encode_drawn(renderer, picture, frame, slot, prefix)?;
        slot.group_paints = FramePaintErrors::record(renderer, &mut command, reads);
        Ok(command)
    }

    fn encode_drawn(&self, renderer: &Renderer, drawn: wgpu::Texture, frame: &Frame, slot: &mut Slot,
        prefix: Option<moda_engine::scratch::FramePrefix>) -> Result<OutputCommand> {
        ensure!(drawn.size() == slot.frame.size(), "canvas picture and delivery extents differ");
        slot.expect_full_coverage = frame.opaque_background && self.pictures.graph.is_none();
        slot.group_paints = frame.groups.as_ref().and_then(|group| group.paints.clone());
        *self.drawn.borrow_mut() = Some(drawn);
        let _profile = moda_engine::prof::span("canvas.output.convert_record");
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("canvas frame") });
        self.finish(renderer, &mut encoder, &slot.frame, &frame.request, None)?;
        // Each step's error word travels with this frame, before the next frame's graph and view clear them.
        let display = self.display.borrow();
        if let Some(errors) = &slot.picture_errors {
            if let Some(paint) = &self.pictures.paint_errors { encoder.copy_buffer_to_buffer(paint.word.buffer(), 0, errors, 12, 8); }
            if let Some(word) = frame.groups.as_ref().map(|g| &g.errors).or_else(|| self.pictures.group_errors.as_ref().map(|w| w.buffer())).or_else(|| self.pictures.graph.as_ref().map(|g| g.errors())) {
                encoder.copy_buffer_to_buffer(word, 0, errors, 0, 4);
            }
            if let Some(view) = display.stage() { encoder.copy_buffer_to_buffer(view.errors(), 0, errors, 4, 4); }
        }
        // The picture after its view, for EXR: the reader's floating stage writes it; without one it is the
        // drawn picture. It is read before the next draw reuses the drawn picture.
        if let Some(raw) = &slot.raw {
            let drawn = self.drawn.borrow();
            let drawn = drawn.as_ref().context("no frame drawn")?;
            let stage = self.picture.borrow();
            let picture = match (stage.as_ref(), &raw.picture) {
                (Some(stage), Some(picture)) => {
                    let stage = &stage.stage;
                    stage.encode(renderer, &mut encoder, drawn, picture, &frame.request, None)?;
                    if let Some(errors) = &slot.picture_errors { encoder.copy_buffer_to_buffer(stage.errors(), 0, errors, 8, 4); }
                    picture
                }
                _ => drawn,
            };
            ensure!(picture.format() == raw.format, "the canvas's picture changed its format after the render began");
            encoder.copy_texture_to_buffer(picture.as_image_copy(), wgpu::TexelCopyBufferInfo {
                buffer: &raw.readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(raw.stride), rows_per_image: None },
            }, picture.size());
        }
        slot.stats.encode(renderer, &mut encoder, crate::display_stats::Display::Texture(&slot.frame), None);
        if slot.readback {
            encoder.copy_texture_to_buffer(slot.frame.as_image_copy(), wgpu::TexelCopyBufferInfo {
                buffer: &slot.ring.readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.stride), rows_per_image: None },
            }, slot.frame.size());
        }
        Ok(OutputCommand { encoder, prefix })
    }

    /// Write the resolved frame into `destination` (storage-bindable) as straight alpha: the blend leaves associated
    /// colour (src-alpha colour, one alpha), and every output is straight alpha. A native encoder surface takes
    /// storage writes, not copies, so it is written this way too. An 8-bit picture for the canvas's own display is
    /// unassociated with the rounding of an 8-bit divide, for every destination. A float picture, and any
    /// picture for another display (`set_display`), is finished once, into the frame
    /// (`frame` is `None`), at the frame's `request`, by its view stage, where every view's result is clamped
    /// and rounded; an encoder surface then takes that finished `frame`'s code values.
    fn finish(&self, renderer: &Renderer, encoder: &mut wgpu::CommandEncoder, destination: &wgpu::Texture, request: &vork_time::Request, frame: Option<&wgpu::Texture>) -> Result<()> {
        ensure!(destination.usage().contains(wgpu::TextureUsages::STORAGE_BINDING), "the video encoder's surface cannot be written on this device");
        let drawn = self.drawn.borrow();
        let drawn = drawn.as_ref().context("no frame drawn")?;
        let display = self.display.borrow();
        let (kind, source) = match (display.stage(), frame) {
            (None, _) => (Finish::Unassociate, drawn),
            (Some(view), None) => return view.encode(renderer, encoder, drawn, destination, request, None),
            (Some(_), Some(frame)) => (Finish::Copy, frame),
        };
        self.finish_from(encoder, source, destination, kind)
    }

    fn finish_from(&self, encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture, destination: &wgpu::Texture, kind: Finish) -> Result<()> {
        let device = &self.device;
        let source = source.create_view(&Default::default());
        let mut pipelines = self.finish.borrow_mut();
        let pipeline = pipelines.entry((destination.format(), kind)).or_insert_with(|| {
            let format = match destination.format() { wgpu::TextureFormat::Bgra8Unorm => "bgra8unorm", _ => "rgba8unorm" };
            let texel = match kind {
                Finish::Unassociate => "let c = vec4<u32>(round(textureLoad(source, id.xy, 0) * 255.0)); var rgb = c.rgb;\n\
                    if (c.a > 0u && c.a < 255u) { rgb = min((c.rgb * 255u + c.a / 2u) / c.a, vec3<u32>(255u)); }\n\
                    textureStore(destination, id.xy, vec4<f32>(vec3<f32>(rgb), f32(c.a)) / 255.0);",
                Finish::Copy => "textureStore(destination, id.xy, textureLoad(source, id.xy, 0));",
            };
            let module = crate::timing::shader_module(device, wgpu::ShaderModuleDescriptor {
                label: Some("canvas finish"),
                source: wgpu::ShaderSource::Wgsl(format!("@group(0) @binding(0) var source: texture_2d<f32>;\n\
                    @group(0) @binding(1) var destination: texture_storage_2d<{format}, write>;\n\
                    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
                    let size = textureDimensions(source); if (id.x >= size.x || id.y >= size.y) {{ return; }}\n\
                    {texel} }}").into()),
            });
            self.compiler.compute_cached(&wgpu::ComputePipelineDescriptor {
                label: Some("canvas finish"), layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None,
            })
        });
        let destination_view = destination.create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("canvas finish"), layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&source) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&destination_view) }],
        });
        let timestamps = moda_engine::gpu_profile::pass_timestamps();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("canvas finish"), timestamp_writes: moda_engine::gpu_profile::compute_writes(&timestamps) });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
        Ok(())
    }

    /// A slot's frame once its submission is done: its exposure, with a readback its RGBA8 pixels, and with a
    /// raw read the picture after its view as associated float RGBA.
    fn collect(&self, renderer: &Renderer, slot: &mut Slot, submission: wgpu::SubmissionIndex) -> Result<(crate::display_stats::Reduction, Option<Arc<crate::png_output::CanvasPixels>>, Option<Vec<[f32; 4]>>)> {
        let (sender, receiver) = std::sync::mpsc::channel();
        let mapped = [slot.stats.pending().context("canvas exposure was not recorded")?].into_iter().chain(slot.readback.then_some(&slot.ring.readback)).chain(&slot.picture_errors).chain(slot.group_paints.iter().map(|p| &p.readback)).chain(slot.raw.as_ref().map(|raw| &raw.readback)).chain(slot.diagnostic_gpu.iter().flat_map(|gpu| gpu.readbacks())).collect::<Vec<_>>();
        for buffer in &mapped {
            let sender = sender.clone();
            buffer.map_async(wgpu::MapMode::Read, .., move |result| { let _ = sender.send(result); });
        }
        renderer.wait(Some(submission))?;
        for _ in &mapped { receiver.recv().context("canvas readback").map_err(device)?.context("canvas readback").map_err(device)?; }
        slot.diagnostic_time = slot.diagnostic_gpu.as_ref().map(|gpu| gpu.time());
        let picture_errors = slot.picture_errors.as_ref().map(|errors| {
            let codes = { let mapped = errors.get_mapped_range(..); [0, 4, 8, 12, 16].map(|at| u32::from_le_bytes(mapped[at..at + 4].try_into().expect("four bytes"))) };
            errors.unmap();
            codes
        });
        // The frame's completion is proved before its results are read as the scene's: every pixel
        // counted, and nothing recorded by the device. Only then are the picture's error words the scene's.
        let exposure = renderer.errors.frame_complete(slot.stats.read(u64::from(self.size[0]) * u64::from(self.size[1])))?.context("canvas exposure was not recorded")?;
        renderer.errors.check()?;
        // Every step's word is read before the frame's error is chosen. A view written for another display
        // is wrong at every frame, so it outranks a non-finite result, which is this frame's refusal, as a
        // world's is: a sequence of per-frame files skips that.
        let child_paints = slot.group_paints.take().map_or(Ok(()), |p| p.collect());
        let paint_code = picture_errors.map_or([0; 2], |codes| [codes[3], codes[4]]);
        let codes = picture_errors.into_iter().flat_map(|[graph, display, raw, _, _]| [graph, display, raw]).filter(|&code| code != 0).collect::<Vec<_>>();
        let wrong_display = codes.contains(&vork_slang::registry::VIEW_DESTINATION);
        let code = if wrong_display { vork_slang::registry::VIEW_DESTINATION } else { codes.first().copied().unwrap_or(0) };
        if let Err(error) = crate::display_program::refuse(code).and_then(|_| match &self.pictures.paint_errors { Some(p) => p.read.check(paint_code), None => Ok(()) }).and(child_paints) {
            // The frame delivers nothing: let go of its pixels, so its slot can take another frame.
            if slot.readback { slot.ring.readback.unmap(); }
            if let Some(raw) = &slot.raw { raw.readback.unmap(); }
            return Err(scene_error(if wrong_display { error } else { anyhow::Error::new(crate::FrameRefused(error.to_string())) }));
        }
        let _conversion = moda_engine::prof::span("canvas.output.convert_record");
        let pixels = slot.readback.then_some(&slot.ring.readback).map(|readback| {
            let mapped = readback.get_mapped_range(..);
            let pixels = crate::png_output::CanvasPixels::pack(
                &mut self.png_pixels.borrow_mut(), &mapped, self.size[0] as usize * 4,
                self.stride as usize, self.size[1] as usize, slot.frame.format(),
            );
            drop(mapped);
            readback.unmap();
            pixels
        });
        let raw = slot.raw.as_ref().map(|raw| {
            let mut rgba = Vec::with_capacity((self.size[0] * self.size[1]) as usize);
            {
                let mapped = raw.readback.get_mapped_range(..);
                for row in mapped.chunks(raw.stride as usize).take(self.size[1] as usize) {
                    if raw.format == wgpu::TextureFormat::Rgba16Float {
                        rgba.extend(row[..(self.size[0] * 8) as usize].chunks_exact(8).map(|texel|
                            std::array::from_fn(|c| half::f16::from_bits(u16::from_le_bytes([texel[2 * c], texel[2 * c + 1]])).to_f32())));
                    } else {
                        rgba.extend(row[..(self.size[0] * 4) as usize].chunks_exact(4).map(|texel| std::array::from_fn(|c| f32::from(texel[c]) / 255.)));
                    }
                }
            }
            raw.readback.unmap();
            rgba
        });
        Ok((exposure, pixels, raw))
    }
}

/// `vork check` on a canvas: fonts load, images decode, and the first frame lays out and plans with Moda's engine
/// (no GPU).
pub(crate) fn check(scene: &Scene, base: &Path, renderer: &Renderer, opened: &crate::footage::Opened) -> Result<()> {
    // Everything here reads, lays out and installs the document: its refusals are the scene's,
    // except what the device hands back, which keeps its own category.
    check_document(scene, base, renderer, opened).map_err(scene_error)
}
fn check_document(scene: &Scene, base: &Path, renderer: &Renderer, opened: &crate::footage::Opened) -> Result<()> {
    let document = Document::new_with_paints(scene, base, None, opened)?;
    document.install_images()?;
    document.media.borrow_mut().prepare_gpu(renderer)?;
    document.frame(&vork_time::Request::Numeric(0.))?;
    document.plan(&[])?;
    // A float canvas's image graph and view stage: their programs, inputs and images, as a render prepares them.
    if let Some(scene) = &document.view {
        crate::compositor::CanvasGraph::new(renderer, scene, base, &document.opened)?;
        crate::display_program::PictureStage::new(renderer, scene, base, Default::default(), false, &document.opened)?;
    }
    if !document.worlds.is_empty() {
        let pictures = Pictures::new(renderer, &document, base, true)?;
        for part in &pictures.worlds {
            if let EmbeddedPicture::World(world) = &*part.borrow() {
                world.warn_view_enclosures(&vork_time::Request::Numeric(0.));
            }
        }
    }
    Ok(())
}

/// Draw one frame of `scene` as a render to `display` does, and keep nothing of it: the document, Moda's
/// drawing, the frame's finish and view stage, its exposure reduction, and the picture after its view that an
/// EXR destination reads (`set_raw`: an authored view's floating stage, a different shader from the frame's).
/// `vork setup` runs it over its canvas catalogue, so the driver pipelines a canvas render creates at its
/// first draw, to PNG, video or EXR, are already in the pipeline cache. It is the render path itself
/// (`Target::encode`), not a list of pipelines kept beside it. Nothing is read back: a pipeline exists once its
/// pass is encoded, and setup has no use for the frame's statistics or pixels, so only what the device itself
/// reports can fail it.
///
/// Release shader preparation has no device that executes anything. What it keeps of a canvas is what was
/// compiled before any drawing, the view's program and its stages for this display and for the EXR picture,
/// so it stops there.
pub(crate) fn warm(scene: &Scene, base: &Path, renderer: &Renderer, display: crate::output_device::Target) -> Result<()> {
    let document = Document::new(scene, base)?;
    let target = Target::new(renderer, &document, base)?;
    target.set_display(renderer, &document, scene, base, display)?;
    target.set_raw(renderer, &document, base)?;
    if renderer.noop() && renderer.recipe_capture.is_none() { return Ok(()); }
    document.install_images()?;
    let mut slot = target.slot(renderer, true, true, Vec::new());
    let frame = document.frame(&vork_time::Request::Numeric(0.))?;
    let mut command = target.encode(renderer, &document, &frame, 0, &mut slot, || {})?;
    // A clip's native encoder takes the finished frame through `finish` as well, into its own surface: a
    // storage texture in the frame's format. Finishing into one here creates that pipeline (the copy of a
    // frame its view stage finished, or the same unassociate the frame took).
    let surface = crate::gpu_memory::texture(&renderer.device, &wgpu::TextureDescriptor {
        label: Some("setup encoder surface"), size: slot.frame.size(), mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: slot.frame.format(),
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
    });
    target.finish(renderer, &mut command, &surface, &frame.request, Some(&slot.frame))?;
    #[cfg(feature = "frame-profile")]
    crate::frame_profile::count("queue_submissions", 1);
    let submission = command.submit(renderer)?;
    renderer.wait(Some(submission))?;
    renderer.errors.check()
}

// Test-only observation of the real scheduler, without timing thresholds or encoder substitutes.
#[cfg(test)]
std::thread_local! {
    static FRAME_EVENTS: RefCell<Option<Vec<(&'static str, usize)>>> = const { RefCell::new(None) };
}
#[cfg(test)]
fn frame_event(event: &'static str, frame: usize) {
    FRAME_EVENTS.with_borrow_mut(|events| {
        if let Some(events) = events { events.push((event, frame)); }
    });
}

/// Preserve the order of call and delivery overrides. A call resolution is
/// validated before the delivery resolution is applied.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct LookOverrides {
    resolution: Option<[u32; 2]>,
    fps: Option<vork_scene::Time>,
    delivery_resolution: Option<[u32; 2]>,
    defaults: vork_scene::v2::DeliveryDefaults,
}
fn same_delivery_settings(old: &vork_scene::Settings, new: &vork_scene::Settings) -> bool {
    let mut comparable = old.clone();
    comparable.samples = new.samples;
    match (&mut comparable.integrator, &new.integrator) {
        (vork_scene::Integrator::Path(before), vork_scene::Integrator::Path(after)) => before.denoiser.clone_from(&after.denoiser),
        (vork_scene::Integrator::Raster(before), vork_scene::Integrator::Raster(after)) => before.denoiser.clone_from(&after.denoiser),
        _ => return false,
    }
    comparable.reconstruct = new.reconstruct;
    comparable.explicit_denoise = new.explicit_denoise;
    comparable.fallback = new.fallback;
    comparable == *new
}

impl LookOverrides {
    pub(crate) fn new(call: &vork_scene::CallOverrides, defaults: vork_scene::v2::DeliveryDefaults, delivery_resolution: Option<[u32; 2]>) -> Self {
        Self { resolution: call.resolution, fps: call.fps, delivery_resolution, defaults }
    }
}

/// What a session keeps of a canvas between renders: the document (its text laid out, its fonts loaded, its tracks
/// compiled) and the GPU side (Moda's engine with its pipelines and caches, the installed worlds). It belongs to the
/// renderer that made it and its resolved scene. The session proves the scene's files.
pub(crate) struct Kept {
    scene: Arc<Scene>,
    base: PathBuf,
    call: LookOverrides,
    document: Document,
    target: Target,
    pub(crate) admission_warnings: crate::warnings::Notices,
    document_warnings: crate::warnings::Notices,
    target_warnings: crate::warnings::Notices,
    image_warnings: crate::warnings::Notices,
}
impl Kept {
    pub(crate) fn admitted(&self, base: &Path, settings: &vork_scene::Settings, call: LookOverrides) -> Option<(Arc<Scene>, crate::warnings::Notices)> {
        (self.base == base && self.scene.render.settings == *settings && self.call == call).then(|| {
            self.admission_warnings.replay();
            (self.scene.clone(), self.admission_warnings.clone())
        })
    }
    #[cfg(test)]
    pub(crate) fn assert_movie_prepared(&self, renderer: &Renderer) -> Result<()> {
        self.document.media.borrow().assert_movie_prepared(renderer)
    }

    /// The resolved scene and the directory its files resolve against: everything the document and the target are
    /// built from. Outputs, frame ranges and destinations are each render's own. The scene's content is hashed
    /// as the typed scene is walked, once (`crate::identity`).
    fn identity(scene: &Scene, base: &Path) -> Result<blake3::Hash> {
        let mut hash = blake3::Hasher::new();
        hash.update(base.as_os_str().as_encoded_bytes());
        hash.update(&[0]);
        crate::identity::write::<_, vork_scene::v2::SceneFields>(&mut hash, scene)?;
        Ok(hash.finalize())
    }

    /// Stage the new CPU inputs while the published document still owns its installation. The
    /// first evaluated sample supplies the same row writes as a seek during an export.
    pub(crate) fn revise(&mut self, renderer: &Renderer, scene: Arc<Scene>, base: &Path, call: LookOverrides,
        opened: &crate::footage::Opened, unchanged: &BTreeSet<&Path>, changes: &[serde_json::Value],
        previous_compiler: Option<&crate::programs::session_inputs::Capture>) -> Result<bool> {
        let old = &self.document;
        if self.target.pictures.group_errors.is_some() && !changes.is_empty() {
            let mut names = BTreeSet::new();
            let mut writes = Vec::new();
            let numeric = |value: Option<&v2::Input>| matches!(value, Some(v2::Input::Number(_) | v2::Input::Vector(_)));
            let graph_inputs = changes.iter().all(|path| {
                let Some([table, name, inputs, field, ..]) = path.as_array().map(Vec::as_slice) else { return false };
                let (Some(name), Some(field)) = (name.as_str(), field.as_str()) else { return false };
                if table != "materials" || inputs != "inputs" || ![&*self.scene, &*scene].iter()
                    .all(|s| numeric(s.materials.get(name).and_then(|m| m.inputs.get(field)))) { return false; }
                names.insert(name);
                true
            });
            if graph_inputs {
                let mut covered = true;
                for name in names {
                    let start = writes.len();
                    covered &= self.target.pictures.stage_graph_edit(old, name, &scene.materials[name], &mut writes)
                        .with_context(|| format!("materials.{name}.inputs"))? && writes.len() != start;
                }
                if covered {
                    // Only the input words change. Publish the observations of the
                    // retained programs into this candidate before changing any buffer.
                    let Some(prior) = previous_compiler else { return Ok(false) };
                    let Some(current) = crate::programs::session_inputs::current() else { return Ok(false) };
                    current.lock().unwrap().include(&prior.lock().unwrap())?;
                    for (buffer, words) in writes { renderer.uploads.write_buffer(&buffer, 0, bytemuck::cast_slice(&words)); }
                    self.scene = scene;
                    self.call = call;
                    return Ok(true);
                }
            }
        }
        let paint_inputs_only = !changes.is_empty()
            && scene.compositor().is_empty() && scene.composition.as_ref().is_none_or(|c| c.view.is_none())
            && old.images.values().all(|image| image.render.is_none() && image.compositor().is_empty()) && changes.iter().all(|path| {
            matches!(path.as_array().map(Vec::as_slice), Some([table, name, inputs, ..])
                if table == "materials" && inputs == "inputs" && name.as_str().is_some_and(|n| old.paints.bindings.contains_key(n)))
        });
        // A row update keeps the target and can keep media readers and decoded
        // images. A warned producer must run for the changed document.
        // A non-native display can already have compiled a view.
        if (!paint_inputs_only && (old.view.is_some() || !self.target.display.borrow().built.is_empty()))
            || self.target.picture.borrow().is_some() || !old.worlds.is_empty() || !scene.composition_parts().is_empty()
            || !self.document_warnings.is_empty() || !self.target_warnings.is_empty() || !self.image_warnings.is_empty()
        {
            return Ok(false);
        }
        let (next, document_warnings) = crate::warnings::Notices::capture(||
            Document::prepare_document(&scene, base, None, opened, Some((old, unchanged))))?;
        if (!paint_inputs_only && next.view.is_some()) || !next.page.same_output(&old.page) || next.items.len() != old.items.len()
            || !Arc::ptr_eq(&next.fonts.host, &old.fonts.host) || old.stale.get() {
            return Ok(false);
        }
        // The replacement has proved and packed the edited inputs. Keep the evaluated rows at the
        // displayed instant, including any group translation still represented by the resident packet.
        // The proof of unchanged source files and authored paths comes from the session's open diff.
        if paint_inputs_only && old.paints.bindings == next.paints.bindings
            && old.paints.sources == next.paints.sources
        {
            if let Some(errors) = &mut self.target.pictures.paint_errors {
                errors.read.document = next.prepared.clone();
            }
            self.document.media.borrow_mut().adopt_materials(&mut next.media.borrow_mut(), renderer);
            self.document.prepared = next.prepared;
            self.document_warnings = document_warnings;
            self.scene = scene;
            self.call = call;
            return Ok(true);
        }
        if next.view.is_some() || !self.target.display.borrow().built.is_empty() { return Ok(false); }
        next.media.borrow_mut().prepare_gpu(renderer)?;
        let ((), image_warnings) = crate::warnings::Notices::capture(|| next.install_images())?;
        // Text stamps are local to a bound row. Compare the new specs against that row's
        // previous specs, even when neither document has an animated text style.
        {
            let old_specs = old.text_specs.borrow();
            let mut next_specs = next.text_specs.borrow_mut();
            for (before, after) in old.items.iter().zip(&next.items) {
                if let (Some(src), Some(dst)) = (before.text, after.text) {
                    next_specs[dst].clone_from(&old_specs[src]);
                }
            }
        }
        for cached in next.text_specs.borrow_mut().iter_mut().flatten() { cached.style_revision = None; }
        let request = vork_time::Request::Numeric(0.);
        next.evaluate(&request)?;
        let written = {
            let before = old.evaluated.borrow();
            let Some(before) = before.as_ref() else { return Ok(false) };
            let after = next.evaluated.borrow();
            let after = &after.as_ref().expect("evaluated candidate").state;
            let node = |i: usize| after.nodes[i].as_deref().unwrap_or(&next.items[i].node);
            let changes: Vec<_> = before.state.values.iter().zip(&after.values).enumerate().filter_map(|(i, (a, b))| {
                use crate::canvas_draw::change;
                let old_node = before.state.nodes[i].as_deref().unwrap_or(&old.items[i].node);
                if old_node != node(i) { return Some((i, change::ALL)); }
                if a == b { return None; }
                let mut placed = a.clone();
                placed.transform.clone_from(&b.transform);
                placed.opacity = b.opacity;
                Some((i, if placed == *b { change::TRANSFORM | change::OPACITY } else { change::ALL }))
            }).collect();
            let mut page = next.page.clone();
            page.background = after.background;
            let mut rows = old.retained.borrow_mut();
            let Some(rows) = rows.as_mut() else { return Ok(false) };
            rows.write(&page, node, &after.values, &changes)
        };
        // A form change declines before writing a row. On a partial write or plan failure the
        // published table can lower fresh rows under a fresh scene identity on its next look.
        if matches!(written, Ok(false)) { return Ok(false); }
        *next.retained.borrow_mut() = old.retained.borrow_mut().take();
        next.stale.set(false);
        // A matte needs a store entry to plan. The next look chooses the displayed movie frame.
        if let Err(error) = written.and_then(|_| next.publish_frame_media(&request, MediaPublication::Missing))
            .and_then(|bindings_changed| {
                if bindings_changed { next.write_rows(&Changed::Every)?; }
                next.plan(&[])
            }) {
            old.stale.set(true);
            return Err(error);
        }
        if let Some(e) = &mut self.target.pictures.paint_errors && !next.paints.sources.is_empty() {
            e.read.document = next.prepared.clone();
        } else {
            self.target.pictures.paint_errors = PaintErrors::new(renderer, &next.prepared);
        }
        self.document = next;
        self.document_warnings = document_warnings;
        self.image_warnings = image_warnings;
        self.scene = scene;
        self.base = base.to_owned();
        self.call = call;
        Ok(true)
    }
    /// Build what a render of `scene` builds before its first frame, with a render's errors, then evaluate and
    /// plan the first frame as `check` does: a session proves a candidate document this way before it publishes
    /// it. A canvas with worlds is planned by its first render instead, when the worlds' pictures exist; their
    /// scenes are installed here, in the target.
    #[cfg(test)]
    pub(crate) fn prepare(renderer: &Renderer, scene: Arc<Scene>, base: &Path, call: LookOverrides, display: crate::output_device::Target, opened: &crate::footage::Opened) -> Result<Self> {
        Self::prepare_revision(renderer, scene, base, call, display, opened, None)
    }

    pub(crate) fn retains_worlds_of(&self, previous: &Self) -> bool {
        let worlds = &self.target.pictures.worlds;
        !worlds.is_empty() && worlds.len() == previous.target.pictures.worlds.len()
            && worlds.iter().zip(&previous.target.pictures.worlds)
                .all(|(after, before)| std::rc::Rc::ptr_eq(&after.picture, &before.picture))
    }

    pub(crate) fn prepare_revision(renderer: &Renderer, scene: Arc<Scene>, base: &Path, call: LookOverrides,
        display: crate::output_device::Target, opened: &crate::footage::Opened, previous: Option<&Kept>) -> Result<Self> {
        let previous = previous.filter(|kept| !kept.document.worlds.is_empty())
            .map(|kept| (kept, false));
        let (document, document_warnings) = crate::warnings::Notices::capture(||
            Document::new_with_paints(&scene, base, None, opened)).map_err(scene_error)?;
        let (mut target, target_warnings) = crate::warnings::Notices::capture(||
            Target::with_previous(renderer, &document, base, previous)).map_err(scene_error)?;
        // The view stage for the display the session's renders encode for: an authored view's program, inputs
        // and images are proved here, and the render finds the stage built.
        target.set_display(renderer, &document, &scene, base, display).map_err(scene_error)?;
        let ((), image_warnings) = crate::warnings::Notices::capture(|| document.install_images()).map_err(scene_error)?;
        document.frame(&vork_time::Request::Numeric(0.)).map_err(scene_error)?;
        if document.worlds.is_empty() {
            document.plan(&[]).map_err(scene_error)?;
        }
        // All fallible candidate work is complete. Publish the planned writes together.
        for (index, plan) in target.pictures.pending_world_edits.drain(..) {
            let PictureSource::World(next) = &document.worlds[index].source else { unreachable!() };
            let mut picture = target.pictures.worlds[index].borrow_mut();
            let EmbeddedPicture::World(world) = &mut *picture else { unreachable!() };
            world.publish_edit(renderer, plan, next);
        }
        Ok(Self { scene, base: base.to_owned(), call, document, target, document_warnings, target_warnings,
            image_warnings, admission_warnings: Default::default() })
    }
}

/// What the shot entry hands over for a canvas.
pub(crate) struct Request {
    pub sample_window: Option<crate::shot::SampleWindow>,
    pub reply_pixels: Option<Arc<std::sync::OnceLock<Vec<u8>>>>,
    pub sound: Option<crate::audio::MovieSound>,
    pub opened: crate::footage::Opened,
    pub scene: Arc<Scene>,
    pub call: LookOverrides,
    pub base: PathBuf,
    pub out: Vec<PathBuf>,
    pub outputs: Vec<Output>,
    pub still: Option<shot::Still>,
    pub first_frame: usize,
    pub last_frame: usize,
    pub selected: Option<std::ops::RangeInclusive<u32>>,
    pub chunk: Option<std::ops::RangeInclusive<u32>>,
    pub output_start: usize,
    pub cancellable_still: bool,
    pub pipeline_timings_before: BTreeMap<String, f64>,
    pub png_depth: crate::PngDepth,
    pub exr_codec: crate::ExrCodec,
    /// Each destination's EXR storage (`output.color_space`), by path.
    pub raw_colors: BTreeMap<PathBuf, crate::output_device::RawColor>,
    /// The display the render call's destinations share.
    pub display: crate::output_device::Target,
    pub no_write: bool,
    pub gpu_only: bool,
    pub diagnostics: bool,
    pub stop: Option<Arc<dyn crate::shot::StopSignal>>,
    pub profile_record: serde_json::Value,
    pub export_identity: Option<shot::export_identity::Identity>,
    pub device_reused: bool,
    /// A session's document and GPU side from an earlier render on the same renderer, reused when this render
    /// resolves to the same scene.
    pub kept: Option<Box<Kept>>,
    pub published_canvas: bool,
    pub admission_warnings: crate::warnings::Notices,
    /// The files the scene reads, which no output may replace.
    pub inputs: crate::output_run::Inputs,
}

/// Render a canvas to the destinations a 3D shot writes: a PNG still, a directory of frames, EXR frames, MP4 or MOV.
pub(crate) fn render(request: Request, device_worker: std::thread::ScopedJoinHandle<'_, Result<Arc<crate::shot::SessionRenderer>>>, warnings: &crate::warnings::Collector, wall: Instant) -> Result<RenderedShot> {
    let Request { reply_pixels, sample_window, scene, call, base, out, outputs, still, first_frame, last_frame, selected, chunk, output_start, cancellable_still, pipeline_timings_before, png_depth, exr_codec, raw_colors, display, no_write, gpu_only, diagnostics, stop, profile_record, export_identity, device_reused, sound, kept, published_canvas, opened, admission_warnings, inputs } = request;
    let _capture = diagnostics.then(|| moda_engine::prof::capture(crate::canvas_timing::category));
    let parse_start = Instant::now();
    let [w, h] = scene.render.resolution;
    let fps = scene.render.fps;
    ensure_usage!(!out.is_empty() || reply_pixels.is_some(), "at least one output destination is required");
    ensure_usage!(outputs.iter().all(|o| *o == Output::Color), "a 2D canvas has one channel, color; depth, motion, object IDs and AOVs are 3D outputs");
    ensure_usage!(png_depth == crate::PngDepth::Eight, "--png-depth 16: a 2D canvas is 8-bit");
    let is_video = |path: &PathBuf| shot::video_destination(path);
    let is_still_image = |path: &PathBuf| shot::still_image_destination(path);
    let is_exr = |path: &PathBuf| shot::exr_destination(path);
    for path in &out {
        ensure_usage!(shot::recognized_destination(path),
            "--out {}: unrecognized extension; use .png, .jpg or .jpeg (one still), .exr (with {EXR_FRAME_FIELD}), .mp4, .mov, or a directory (no extension, or end the path with /)", path.display());
        ensure_usage!(!is_exr(path) || path.file_name().is_some_and(|name| name.to_string_lossy().contains(EXR_FRAME_FIELD)), "EXR destination requires a {EXR_FRAME_FIELD} frame placeholder");
        ensure_usage!(!is_still_image(path) || !shot::has_frame_pattern(path), "--out {}: PNG and JPEG file destinations require a single filename; use a directory (every frame as {}.png)", path.display(), "N".repeat(OUTPUT_FRAME_DIGITS));
    }
    shot::validate_unique_destinations(&out)?;
    let video_paths: Vec<PathBuf> = out.iter().filter(|p| is_video(p)).cloned().collect();
    let directory_paths: Vec<PathBuf> = out.iter().filter(|p| !is_video(p)).cloned().collect();
    let video = !video_paths.is_empty();
    if directory_paths.iter().any(|path| is_exr(path)) {
        i32::try_from(fps.numerator()).context("EXR rate numerator exceeds i32")?;
        u32::try_from(fps.denominator()).context("EXR rate denominator exceeds u32")?;
    }
    let at = still.as_ref().map(|still| still.time);
    ensure_usage!(at.is_none() || !video, "--at selects one still; a video renders every frame");
    let frames = if at.is_some() { 1 } else { last_frame + 1 - first_frame };
    let forced_workers = std::env::var("VORK_CANVAS_WORKERS").ok().and_then(|v| v.parse::<usize>().ok());
    let limit = forced_workers.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from).min(crate::constants::CANVAS_DEFAULT_MAX_WORKERS))
        .clamp(1, crate::constants::CANVAS_MAX_WORKERS).min(frames);
    let may_replicate = limit > 1 && (forced_workers.is_some() || frames >= crate::constants::CANVAS_PARALLEL_MIN_FRAMES);
    let mut host_memory = may_replicate.then(|| crate::canvas_host_memory::Guard::new(diagnostics)).flatten();
    let output_index = |frame: usize| (output_start + frame) as u32;
    if video {
        ensure_usage!(!no_write && !gpu_only, "video output cannot be combined with --no-write or --gpu-only");
        ensure_usage!(w % 2 == 0 && h % 2 == 0, "video output requires even dimensions");
    }
    for path in &video_paths {
        ensure_usage!(!path.is_dir(), "video output path is a directory: {}", path.display());
        std::fs::create_dir_all(path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")))?;
    }
    for path in &directory_paths {
        ensure_usage!(!is_still_image(path) || frames == 1, "--out {}: a PNG or JPEG file is one still; add --at SECONDS, or use a directory for every frame", path.display());
        if is_still_image(path) || is_exr(path) {
            std::fs::create_dir_all(path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")))?;
        } else {
            std::fs::create_dir_all(path)?;
        }
    }
    // The worker can hand us the very scene this device installed. A public
    // retained shot with independently supplied input still proves equivalence.
    let mut previous_delivery = None;
    let kept = match kept {
        Some(kept) if kept.base == base && (Arc::ptr_eq(&kept.scene, &scene)
            || (kept.scene.render.settings == scene.render.settings
                && Kept::identity(&kept.scene, &base)? == Kept::identity(&scene, &base)?)) => Some(kept),
        Some(kept) if published_canvas && kept.base == base
            && kept.scene.render.fps == scene.render.fps && same_delivery_settings(&kept.scene.render.settings, &scene.render.settings) => { previous_delivery = Some(kept); None }
        _ => None,
    };
    let mut install_reused = kept.is_some();
    let (kept_document, kept_target, kept_images) = kept.map_or((None, None, None), |kept| (
        Some((kept.document, kept.document_warnings)), Some((kept.target, kept.target_warnings)), Some(kept.image_warnings),
    ));
    // Prepare the encoders while the text is laid out.
    let (document, document_install_ms, prepared) = std::thread::scope(|scope| {
        let prepared = vork_scene::scene_thread().spawn_scoped(scope, || {
            let start = diagnostics.then(Instant::now);
            let prepared = video_paths.iter().map(|path| {
                Encoder::prepare(Backend::Auto, w, h, fps, EncodeSettings { diagnostics, primaries: display.video_primaries(), ..EncodeSettings::default() }, path).map_err(device)
            }).collect::<Result<Vec<_>>>();
            let encoder_prepare_ms = start.map_or(0., |s| s.elapsed().as_secs_f64() * 1000.);
            (prepared, encoder_prepare_ms)
        }).expect("start the encoder preparation worker");
        let document_start = Instant::now();
        let document_is_new = kept_document.is_none();
        let document = match kept_document {
            Some((document, notices)) => {
                notices.replay();
                Ok((document, notices))
            }
            None => crate::warnings::Notices::capture(|| Document::new_with_paints(&scene, &base, None, &opened)).map_err(scene_error),
        };
        let document_install_ms = if document_is_new { document_start.elapsed().as_secs_f64() * 1000. } else { 0. };
        (document, document_install_ms, prepared.join().map_err(|panic| panicked("encoder preparation worker", panic)))
    });
    let (document, document_warnings) = document?;
    let scene_parse_ms = parse_start.elapsed().as_secs_f64() * 1000.;
    let (prepared, encoder_prepare_ms) = prepared?;
    let prepared = prepared?;
    let renderer = device_worker.join().map_err(|panic| panicked("device creation worker", panic))??;
    if diagnostics {
        shot::report_adapter(&renderer.adapter_info);
    }
    let _gpu_capture = diagnostics.then(moda_engine::gpu_profile::capture_state);
    let gpu_profile = moda_engine::prof::gpu() && !diagnostics;
    if gpu_profile {
        let available = moda_engine::gpu_profile::enable(&renderer.device, &renderer.queue);
        let _ = writeln!(std::io::stderr(), "canvas GPU timestamps available: {available}; query resolution serializes frames");
    }
    for prepared in &prepared { prepared.validate_fallback_with_health(frames as u64, Some(&renderer.device), renderer.errors.health()).map_err(device)?; }
    let install_start = Instant::now();
    let retained_delivery = if let Some(prior) = previous_delivery.as_mut()
        && prior.target_warnings.is_empty() && prior.target.rebind_delivery(&renderer, &document)? {
        let prior = previous_delivery.take().expect("rebound canvas");
        install_reused = true;
        Some((prior.target, prior.target_warnings))
    } else { None };
    let (mut target, target_warnings) = match kept_target.or(retained_delivery) {
        Some((target, notices)) => {
            notices.replay();
            (target, notices)
        }
        None => crate::warnings::Notices::capture(||
            Target::with_previous(&renderer, &document, &base,
                previous_delivery.as_deref().map(|kept| (kept, true)))).map_err(scene_error)?,
    };
    drop(previous_delivery);
    target.set_display(&renderer, &document, &scene, &base, display).map_err(scene_error)?;
    // An 8-bit canvas shows its authored display colours as they are, or (sRGB code values on a wider display)
    // re-expressed with nothing lost. Display P3 code values shown as sRGB are not: the view clips the colours
    // sRGB cannot show.
    let as_authored = !document.float() && (document.working() == v2::WorkingColorSpace::Srgb || document.working().display() == Some(display.display));
    // Images already in Moda's store are not read again. They can be
    // republished if another render has replaced the store.
    let image_warnings = if let Some(notices) = kept_images {
        notices.replay();
        document.install_images().map_err(scene_error)?;
        notices
    } else {
        crate::warnings::Notices::capture(|| document.install_images()).map_err(scene_error)?.1
    };
    // Sharing belongs only to optional replicas. Serial and nested-world
    // histories retain their ordinary image-cache eviction/destruction path.
    let shared_images = std::sync::Arc::new(moda_engine::paint::draw::SharedImages::default());
    // PNG files read the 8-bit frame back; EXR files read the picture after its view.
    let pngs = !no_write && !gpu_only && directory_paths.iter().any(|path| !is_exr(path));
    let raws = !no_write && !gpu_only && directory_paths.iter().any(|path| is_exr(path));
    if raws { target.set_raw(&renderer, &document, &base)?; }
    let install_ms = if install_reused { 0. } else {
        document_install_ms + install_start.elapsed().as_secs_f64() * 1000.
    };
    // Frames in flight: the CPU builds the next frames while the GPU draws and the encoders take the earlier ones.
    // A frame lends immutable group publications to the workers,
    // including their colour conversions. World cameras and footage paint readers
    // retain mutable resources on the serial lane.
    let shareable = document.worlds.iter().all(PicturePart::is_group);
    let independent = shareable && document.media.borrow().is_empty();
    let frame_bytes = (u64::from(w) * 4).div_ceil(256) * 256 * u64::from(h);
    // Native device/local/unified headroom decides whether replication is
    // optional. The encoder validates its fixed serial buffer independently.
    let can_replicate = independent && may_replicate;
    let free = can_replicate.then(|| crate::canvas_parallel::headroom(&renderer.device)).flatten().map(|(_, free)| free);
    let serial_capacity = crate::constants::FRAMES_IN_FLIGHT.min(frames);
    // Each destination may retain conversion textures and a native shared ring;
    // readback/output slots include both the 8-bit and float pictures.
    // The serial producer supplies the publication count before any optional slot opens.
    let publication_bytes = u64::from(w) * u64::from(h) * 8;
    let output_slot_bytes = frame_bytes.saturating_mul(8 + 3 * video_paths.len() as u64);
    let ring_workers = (renderer.device.limits().max_buffer_size / frame_bytes.max(1) / 2).max(1) as usize;
    let limit = limit.min(ring_workers);
    let full_capacity = serial_capacity.max(limit * 2).min(frames);
    let capacity = crate::canvas_parallel::ring_limit(free, output_slot_bytes, serial_capacity, full_capacity);
    let worker_limit = if free.is_some() { crate::canvas_parallel::replicas_for_ring(limit, capacity, full_capacity) } else { 1 };
    if diagnostics && can_replicate && worker_limit == 1 {
        let _ = writeln!(std::io::stderr(), "canvas concurrency: optional output ring unavailable; keep serial");
    }
    let mut workers = 1;
    // Native encoders keep the serial ring. Optional output slots and histories
    // are reserved only when main's existing policy admits parallel rendering.
    let mut in_flight = serial_capacity;
    // Replace the previous export only once the new picture and encoder settings are admitted.
    let output_run = if no_write || gpu_only { None } else {
        Some(crate::output_run::OutputRun::begin(&out, &[Output::Color], selected.clone().unwrap_or(first_frame as u32..=last_frame as u32),
            crate::output_run::Selection::of(still.is_some(), chunk.is_some()), &inputs)?)
    };
    let before_encoder = host_memory.as_ref().filter(|_| video).and_then(|host| host.sample(None));
    let encoder_open_start = diagnostics.then(Instant::now);
    let mut encoders = prepared.into_iter().map(|prepared| prepared.open_with_health(renderer.errors.health().clone(), renderer.device.clone(), renderer.queue.clone(), frames as u64, serial_capacity).map_err(device)).collect::<Result<Vec<_>>>()?;
    if let (Some(host), Some(before)) = (&mut host_memory, before_encoder) { host.output_opened(before); }
    let completion_handoff = !encoders.is_empty() && encoders.iter().all(Encoder::uses_completion_handoff);
    // Each slot's ring entry on every encoder, installed in frame order so entry indices match the slots.
    let surfaces = (0..in_flight).map(|_| encoders.iter_mut().map(|encoder| encoder.create_surface().map_err(setup)).collect::<Result<Vec<_>>>()).collect::<Result<Vec<_>>>()?;
    let encoder_start_ms = if video { encoder_prepare_ms + encoder_open_start.map_or(0., |s| s.elapsed().as_secs_f64() * 1000.) } else { 0. };
    let native_frames = RefCell::new(surfaces.into_iter().map(|surfaces| NativeCanvasFrame { surfaces, frame: None, diagnostic_gpu: None }).collect::<Vec<_>>());
    target.pictures.sample_window = sample_window;
    target.pictures.stop_still = stop.clone().filter(|_| cancellable_still);
    let mut slots: Vec<Option<Slot>> = (0..in_flight).map(|_| Some(target.slot(&renderer, pngs || reply_pixels.is_some(), raws, Vec::new()))).collect();
    let png_writers: Vec<_> = directory_paths.iter().filter(|path| pngs && !is_exr(path)).map(|path|
        crate::png_output::FrameOutputWriter::canvas(path.clone(), output_run.as_ref().expect("canvas output run").sink(path), w, h, in_flight, output_index(0) as usize, display.display)).collect();
    let raw_writers: Vec<_> = directory_paths.iter().filter(|path| raws && is_exr(path)).map(|path|
        crate::png_output::FrameOutputWriter::canvas_exr(path.clone(), output_run.as_ref().expect("canvas output run").sink(path), w, h, exr_codec, in_flight, output_index(0) as usize,
            (fps.numerator() as i32, fps.denominator() as u32), raw_colors[path])).collect();
    let groups = document.worlds.iter().filter(|part| part.is_group()).count();
    let group_count = if groups > 0 { format!(", {groups} group compositor(s)") } else { String::new() };
    let _ = writeln!(std::io::stderr(), "render: canvas {w}x{h}; {frames} frames; {} text and {} path node(s), {} world(s){group_count}", document.texts.len(),
        document.items.iter().filter(|item| matches!(item.node.kind, crate::canvas_draw::Kind::Path(_))).count(), document.worlds.len() - groups);
    let world_settings: Vec<_> = target.pictures.worlds.iter().enumerate().filter_map(|(index, picture)| {
        let mut settings = match &*picture.borrow() {
            EmbeddedPicture::World(world) => {
                world.warn_delivery_denoise(&renderer, sample_window);
                world.render_settings(&profile_record, frames, sample_window)
            }
            EmbeddedPicture::Group(_) => return None,
        };
        let name = document.items[document.worlds[index].item].name.as_str();
        let _ = writeln!(std::io::stderr(), "render: canvas world {index} {name:?}; {}; {}",
            profile_record["name"].as_str().unwrap_or_default(), shot::world_settings_summary(&settings));
        settings["composition_index"] = index.into();
        settings["composition"] = (!name.is_empty()).then_some(name).into();
        Some(settings)
    }).collect();
    vork_slang::progress::phase(vork_slang::progress::Phase::Render("Rendering frames"), frames);
    let setup_host = diagnostics.then(moda_engine::prof::take_capture);
    let loop_start = Instant::now();
    let mut metadata_frames = Vec::new();
    let mut frame_exposures = Vec::new();
    let mut samples = Vec::new();
    let mut memory_frames = Vec::new();
    let mut rendered_frames = 0;
    let mut first_frame_ms = 0.;
    let mut interrupted = false;
    let mp4 = video_paths.iter().any(|path| shot::mp4_destination(path));
    let mut refused = shot::Refusals::default();
    let host_memory = host_memory.filter(|_| worker_limit > 1).map(Arc::new);
    let optional_budget = host_memory.as_ref().and_then(|host| crate::canvas_parallel::budget(&renderer.device,
        cfg!(not(target_os = "macos")) && renderer.adapter_info.device_type == wgpu::DeviceType::DiscreteGpu, host.clone()));
    if diagnostics && worker_limit > 1 && optional_budget.is_none() {
        let _ = writeln!(std::io::stderr(), "canvas concurrency: memory counters unavailable; keep serial");
    }
    let worker_limit = if optional_budget.is_some() { worker_limit } else { 1 };
    let result = std::thread::scope(|scope| -> Result<()> {
        use crate::canvas_parallel::{Resize, Schedule};
        let automatic = worker_limit > 1 && forced_workers.is_none();
        let shared_masks = target.engine.publish_masks(worker_limit > 1 && forced_workers.is_some());
        let spawn_worker = || {
            let (send, receive) = std::sync::mpsc::sync_channel::<CanvasJob>(0);
            let (done, completed) = std::sync::mpsc::channel();
            let renderer = &renderer;
            let prepared = document.prepared.clone();
            let shared_masks = shared_masks.clone();
            let shared_images = shared_images.clone();
            let budget = optional_budget.as_ref().expect("native headroom admits workers").clone();
            let host_memory = host_memory.as_ref().expect("host headroom admits workers");
            let programs = target.pictures.graph.as_ref().map(|graph| graph.programs());
            // A stage shares every installed resource except its mutable error word.
            let (display_stage, raw_stage) = budget.run(|| (
                target.display.borrow().stage().map(|stage| stage.replica(renderer)),
                target.picture.borrow().as_ref().map(|stage| stage.stage.replica(renderer)),
            ))?;
            let finish = target.finish.borrow().clone();
            let draw = target.engine.draw_resources();
            let join = vork_scene::scene_thread().spawn_scoped(scope, move || {
                let _warnings = warnings.enter();
                // A job's output lease survives cancellation of disposable
                // target/planner state. Retrying it never skips an output frame.
                let current = RefCell::new(None::<(usize, Slot)>);
                let run = || -> Result<()> {
                    let pictures = Pictures::worker(renderer, &prepared, programs).map_err(scene_error)?;
                    let engine = moda_engine::Engine::from_draw_resources(draw).map_err(device)?;
                    let mut engine = crate::canvas_draw::Engine::with_engine(renderer, engine);
                    engine.share_images(shared_images);
                    let mut target = Target::with_pictures(renderer, prepared.page.size, prepared.float, pictures, std::rc::Rc::new(engine));
                    *target.finish.get_mut() = finish;
                    *target.picture.get_mut() = raw_stage.map(|stage| InstalledStage { stage, warnings: Default::default() });
                    if let Some(stage) = display_stage {
                        *target.display.get_mut() = Stages { built: vec![(display, InstalledStage { stage, warnings: Default::default() })], current: Some(0) };
                    }
                    if gpu_profile { moda_engine::gpu_profile::enable(&renderer.device, &renderer.queue); }
                    let _capture = diagnostics.then(|| moda_engine::prof::capture(crate::canvas_timing::category));
                    let _gpu_capture = diagnostics.then(moda_engine::gpu_profile::capture_state);
                    while let Ok((_frame, _time, instant, plan, slot)) = receive.recv() {
                        current.replace(Some((_frame as usize, slot)));
                        renderer.errors.check()?;
                        let mut job = current.borrow_mut();
                        let slot = &mut job.as_mut().unwrap().1;
                        #[cfg(feature = "frame-profile")]
                        let _profile_event = crate::frame_profile::event("canvas_submit",
                            output_index(_frame as usize), _time);
                        let draw_start = automatic.then(Instant::now);
                        host_memory.check(_frame as usize)?;
                        budget.refresh()?;
                        let frame_profile = moda_engine::prof::span("canvas.frame");
                        if diagnostics { moda_engine::gpu_profile::begin_frame(&renderer.device, &renderer.queue, slot.diagnostic_gpu.take()); }
                        let recording = target.engine.record_for_output();
                        target.engine.path_programs(&prepared.paints.sources, &instant.paint_words, instant.paint_images.slots(prepared.working), target.pictures.paint_errors.as_ref().map(|e| e.word.buffer())).map_err(device)?;
                        let _captures = instant.groups.as_ref().map(PublishedGroups::enter);
                        let drawn = target.engine.draw_shared(&plan, &shared_masks, instant.groups.is_some()).map_err(device)?;
                        drop(plan);
                        let (drawn, prefix) = target.pictures.composite(renderer, &target.engine, drawn, &instant, Some(output_index(_frame as usize)), instant.groups.as_ref().map(|g| &g.errors), recording.finish())?;
                        let mut command = target.encode_drawn(renderer, drawn, &instant, slot, prefix)?;
                        host_memory.check(_frame as usize)?;
                        let output_profile = moda_engine::prof::span("canvas.output.release_convert_submit");
                        let convert_profile = moda_engine::prof::span("canvas.output.encoder_convert");
                        for surface in &slot.ring.encoder_surfaces {
                            match &surface.texture {
                                Some(destination) => target.finish(renderer, &mut command, destination, &instant.request, Some(&slot.frame)).map_err(device)?,
                                None => surface.record_copy(&mut command, &slot.frame),
                            }
                        }
                        drop(convert_profile);
                        if diagnostics { slot.diagnostic_gpu = moda_engine::gpu_profile::end_frame(&mut command); }
                        // All consumers of this worker's resolve texture are queued before its next draw.
                        #[cfg(feature = "frame-profile")]
                        crate::frame_profile::count("queue_submissions", 1);
                        let submission = command.submit(renderer)?;
                        if let Some(start) = draw_start { slot.work.draw_ms = start.elapsed().as_secs_f64() * 1000.; }
                        drop(output_profile);
                        drop(frame_profile);
                        if diagnostics {
                            for (name, ms) in moda_engine::prof::take_capture() { *slot.diagnostic_host.entry(name).or_default() += ms; }
                        }
                        if gpu_profile { moda_engine::gpu_profile::resolve_into_prof(&renderer.device, &renderer.queue); }
                        drop(job);
                        let (frame, slot) = current.take().unwrap();
                        if done.send(Ok((frame, slot, Ok(submission)))).is_err() { break; }
                    }
                    Ok(())
                };
                let result = match budget.run(run) { Ok(result) => result, Err(refused) => Err(refused.into()) };
                if let Err(error) = result {
                    if let Some(retry) = RetryCanvas::from_error(&error) {
                        moda_engine::scratch::discard_pending();
                        if let Some((frame, slot)) = current.take() {
                            let _ = done.send(Ok((frame, slot, Err(retry))));
                        }
                        // Return every queued lease, then exit after the
                        // export thread disconnects and joins this worker.
                        while let Ok((frame, _, _, _, slot)) = receive.recv() {
                            if done.send(Ok((frame as usize, slot, Err(retry)))).is_err() { break; }
                        }
                        return Some(retry);
                    } else { let _ = done.send(Err(error)); }
                }
                None
            }).map_err(|error| match error.kind() {
                std::io::ErrorKind::OutOfMemory => anyhow::Error::new(wgpu::optional_allocations::Refused),
                _ => anyhow::Error::new(error).context("start canvas frame worker"),
            })?;
            Ok::<_, anyhow::Error>(((send, completed), join))
        };
        let mut pool = CanvasWorkers::new();
        let mut joins = Vec::new();

        let mut retry_from = 0;
        let accepted = std::cell::Cell::new(0usize);
        let mut memory_refused = false;
        // After a structural cut, observe the new serial workload before paying
        // for another pool. A stream of fresh plans gets one serial traversal.
        let mut stable_after_refresh: Option<(usize, u64)> = None;
        let mut schedule = Schedule::default();
        let mut admission_limit = worker_limit;
        let mut awaiting_publication = false;
        let mut lane_claims = Vec::new();
        loop {
        let result = (|| -> Result<()> {
        let mut pending: std::collections::VecDeque<(usize, f32, Instant, Option<wgpu::SubmissionIndex>)> = std::collections::VecDeque::new();
        // How many submitted frames wait for acceptance. A ring entry is busy from its frame's submission until
        // every consumer lets go of it. PNG writers take a copy at acceptance, so the whole ring can be on the
        // GPU. A video encoder retains an entry until reuse. Completion-driven native video fills the
        // bounded ring too: neither GPU completion nor VT handoff waits for host acceptance.
        // Every native entry is released before its next conversion can overwrite it.
        let handoff = |frame: usize, slot: &Slot, encoders: &mut [Encoder], parallel: bool, submission: &wgpu::SubmissionIndex| -> Result<Option<moda_engine::gpu_profile::GpuTime>> {
            let handoff_profile = moda_engine::prof::span("canvas.output.handoff");
            let started = Instant::now();
            let mut native = native_frames.borrow_mut();
            let native = &mut native[frame % serial_capacity];
            if let Some(previous) = native.frame.take() {
                #[cfg(test)]
                frame_event("release", previous);
                for (encoder, surface) in encoders.iter_mut().zip(&mut native.surfaces) {
                    encoder.release(previous as u64, surface).map_err(device)?;
                }
            }
            // NVENC reads the completed worker texture directly on the GPU.
            let copy_pixels = parallel && (native.surfaces.iter().any(|surface| surface.texture.is_some())
                || encoders.iter().any(Encoder::uses_pixel_readback));
            let submission = if copy_pixels {
                let convert_profile = moda_engine::prof::span("canvas.output.encoder_convert");
                // Only the export thread writes the encoder's ordered ring.
                // Optional worker pixels never reserve native encoder entries.
                if diagnostics { moda_engine::gpu_profile::begin_frame(&renderer.device, &renderer.queue, native.diagnostic_gpu.take()); }
                let mut copy = renderer.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("canvas encoder handoff") });
                for surface in &native.surfaces {
                    match &surface.texture {
                        Some(destination) => target.finish_from(&mut copy, &slot.frame, destination, Finish::Copy)?,
                        None => surface.record_copy(&mut copy, &slot.frame),
                    }
                }
                if diagnostics { native.diagnostic_gpu = moda_engine::gpu_profile::end_frame(&mut copy); }
                #[cfg(feature = "frame-profile")]
                crate::frame_profile::count("queue_submissions", 1);
                let copy = copy.finish();
                let _submit = moda_engine::prof::span("canvas.output.native_submit");
                renderer.errors.check()?;
                let submission = renderer.queue.submit([copy]);
                drop(convert_profile);
                submission
            } else { submission.clone() };
            for (encoder, surface) in encoders.iter_mut().zip(&mut native.surfaces) {
                let source = surface.texture.clone().unwrap_or_else(|| slot.frame.clone());
                encoder.push(frame as u64, source, surface, &submission).map_err(device)?;
            }
            crate::timing::encoded(started);
            drop(handoff_profile);
            native.frame = Some(frame);
            #[cfg(test)]
            frame_event("push", frame);
            if copy_pixels && gpu_profile { moda_engine::gpu_profile::resolve_into_prof(&renderer.device, &renderer.queue); }
            let mut gpu_time = None;
            if let Some(gpu) = native.diagnostic_gpu.as_ref().filter(|_| copy_pixels && diagnostics) {
                let _wait = moda_engine::prof::span("canvas.output.wait_readback");
                let (send, receive) = std::sync::mpsc::channel();
                let buffers = gpu.readbacks().collect::<Vec<_>>();
                for buffer in &buffers {
                    let send = send.clone();
                    buffer.map_async(wgpu::MapMode::Read, .., move |result| { let _ = send.send(result); });
                }
                renderer.wait(Some(submission.clone()))?;
                for _ in buffers { receive.recv().context("canvas handoff timestamps")??; }
                gpu_time = Some(gpu.time());
            }
            Ok(gpu_time)
        };
        let mut reported_worker_frame = false;
        let mut collect = |(frame, time, frame_start, submission): (usize, f32, Instant, Option<wgpu::SubmissionIndex>), slots: &mut [Option<Slot>], encoders: &mut [Encoder], pool: &CanvasWorkers, workers: usize, in_flight: usize, schedule: &mut Schedule| -> Result<()> {
            let parallel = !pool.is_empty();
            let submission = match submission {
                Some(submission) => submission,
                None => {
                    let _wait = moda_engine::prof::span("canvas.output.wait_readback");
                    let (completed, slot, submission) = pool[frame % workers - 1].1.recv().context("canvas frame worker stopped")??;
                    ensure!(completed == frame, "canvas worker completion order");
                    slots[frame % in_flight] = Some(slot);
                    let submission = submission.map_err(RetryCanvas::error)?;
                    if diagnostics && !reported_worker_frame {
                        let _ = writeln!(std::io::stderr(), "canvas concurrency: worker completed frame {}", output_index(frame));
                        reported_worker_frame = true;
                    }
                    submission
                }
            };
            let delivery_start = automatic.then(Instant::now);
            // Everything done to accept one frame; `canvas.output.wait_readback` and `canvas.output.deliver` are
            // inside it, so what they leave is this span's own.
            #[cfg(feature = "frame-profile")]
            let _profile_event = crate::frame_profile::event("canvas_collect", output_index(frame), time);
            let _accept_profile = moda_engine::prof::span("canvas.accept");
            let slot = slots[frame % in_flight].as_mut().expect("frame owns its ring entry");
            // A credit bounds raw pixels and compressed output until every destination finishes writing.
            let credit_profile = moda_engine::prof::span("canvas.output.wait_readback");
            let png_lease = (pngs || raws).then(|| std::sync::Arc::new(slot.ring.credit.acquire()));
            drop(credit_profile);
            // Worker submissions arrive in frame order. Arm native completion before
            // any exposure/pixel/timestamp readback can wait for this frame's GPU work.
            let encoder_gpu = if parallel && completion_handoff {
                handoff(frame, slot, encoders, true, &submission)?
            } else { None };
            #[cfg(test)]
            frame_event("collect", frame);
            let collected = {
                let _profile = moda_engine::prof::span("canvas.output.wait_readback");
                target.collect(&renderer, slot, submission.clone())
            };
            let (reduction, rgba, raw) = match collected {
                Ok(collected) => collected,
                // A video cannot skip a frame; per-frame files can, so the rest of the range renders.
                Err(error) if encoders.is_empty() && refused.skip(output_index(frame), &error) => {
                    slot.world_samples.clear();
                    for writer in png_writers.iter().chain(&raw_writers) { writer.skip(output_index(frame) as usize)?; }
                    vork_slang::progress::completed(rendered_frames + refused.count());
                    accepted.set(frame + 1);
                    return Ok(());
                }
                Err(error) => return Err(error),
            };
            if let Some(gpu) = encoder_gpu { slot.diagnostic_time.get_or_insert_default().append(gpu); }
            // A canvas shown as authored (`as_authored`) has no view that clips between its colours and the
            // display: a full channel is the colour asked for. A float canvas (a world, an authored view, an
            // image graph, linear light) and Display P3 code values shown as sRGB pass a view whose result can
            // run out of display range.
            let mut e = reduction.exposure;
            if as_authored { e.clipped = None; }
            shot::warn_incomplete_coverage(Some(e), reduction.uncovered_pixels, slot.expect_full_coverage, output_index(frame));
            let _profile = moda_engine::prof::span("canvas.output.deliver");
            if let Some(path) = video_paths.iter().find(|path| mp4 && shot::mp4_destination(path)) {
                ensure_usage!(e.coverage == 1.,
                    "--out {}: MP4 needs an opaque picture and this canvas leaves pixels transparent at {time} s; set render.background to an opaque color for MP4, or write .mov (ProRes 4444 keeps transparency) or PNG frames",
                    path.display());
            }
            if !encoders.is_empty() && !completion_handoff {
                if let Some(gpu) = handoff(frame, slot, encoders, parallel, &submission)? {
                    slot.diagnostic_time.get_or_insert_default().append(gpu);
                }
            }
            let handoff_profile = moda_engine::prof::span("canvas.output.handoff");
            if let Some(rgba) = rgba {
                if let Some(sink) = &reply_pixels {
                    sink.set(rgba.rgba().to_vec()).map_err(|_| anyhow::anyhow!("pixel destination received multiple stills"))?;
                }
                for writer in &png_writers {
                    let lease = png_lease.as_ref().expect("PNG readback has a writer credit");
                    writer.push_canvas(output_index(frame) as usize, rgba.clone(), lease.clone())?;
                }
            }
            if let Some(raw) = raw {
                let raw = std::sync::Arc::new(raw);
                let lease = png_lease.as_ref().expect("picture readback has a writer credit");
                for writer in &raw_writers {
                    writer.push_canvas_float(output_index(frame) as usize, raw.clone(), lease.clone())?;
                }
            }
            drop(handoff_profile);
            drop(_profile);
            drop(_accept_profile);
            if diagnostics && (frame == 0 || frame + 1 == frames) {
                if let Some(memory) = renderer.device.generate_allocator_report() {
                    memory_frames.push(serde_json::json!({"frame": output_index(frame),
                        "allocated_bytes": memory.total_allocated_bytes,
                        "reserved_bytes": memory.total_reserved_bytes}));
                }
            }
            if rendered_frames == 0 { first_frame_ms = loop_start.elapsed().as_secs_f64() * 1000.; }
            metadata_frames.push(serde_json::json!({"index": output_index(frame), "time": time, "camera": null, "exposure": e.json()}));
            frame_exposures.push((output_index(frame) as usize, e));
            let mut sample = serde_json::json!({"frame": output_index(frame), "time": time, "frame_wall_ms": frame_start.elapsed().as_secs_f64() * 1000.});
            if diagnostics {
                for (name, ms) in moda_engine::prof::take_capture() { *slot.diagnostic_host.entry(name).or_default() += ms; }
                sample["breakdown"] = crate::canvas_timing::frame(&mut slot.diagnostic_host, slot.diagnostic_time);
                sample["host_spans_inclusive_ms"] = serde_json::to_value(&slot.diagnostic_host)?;
                slot.diagnostic_host.clear();
            }
            if !world_settings.is_empty() {
                sample["worlds"] = serde_json::Value::Array(std::mem::take(&mut slot.world_samples));
            }
            samples.push(sample);
            rendered_frames += 1;
            accepted.set(frame + 1);
            vork_slang::progress::completed(rendered_frames + refused.count());
            if let Some(start) = delivery_start {
                let now = Instant::now();
                slot.work.output_ms += (now - start).as_secs_f64() * 1000.;
                schedule.observe(frame, slot.work, now);
            }
            Ok(())
        };
        // Producer barriers leave every earlier dispatch in this FIFO. Finish
        // its valid prefix before retrying. A failed collection exits at once.
        let mut producer_result = Ok(());
        for frame in retry_from..frames {
            if (frame > 0 || cancellable_still) && stop.as_ref().is_some_and(|stop| stop.requested()) { interrupted = true; break; }
            let mut wanted = workers;
            let host = host_memory.as_deref();
            if let Some((stable, captures)) = &mut stable_after_refresh {
                // A changing deferred mask can need the serial executor without
                // invalidating the producer's CPU coverage plan.
                let current = target.engine.serial_mask_captures();
                if crate::canvas_host_memory::take_serial_growth() || current != *captures {
                    *stable = 0;
                    *captures = current;
                } else if frame > retry_from {
                    *stable += 1;
                }
                if *stable >= crate::constants::CANVAS_PARALLEL_PROBE_FRAMES {
                    stable_after_refresh = None;
                    if forced_workers.is_some() { target.engine.publish_masks(true); }
                }
            }
            let may_admit = !memory_refused && stable_after_refresh.is_none();
            if may_admit && frame > 0 && workers == 1 && (awaiting_publication || forced_workers.is_some() && admission_limit > 1 && frames > 2) {
                if document.retained.borrow().as_ref().and_then(|scene| target.engine.published(scene.picture_scene()))
                    .is_some() {
                    wanted = if automatic { 2 } else { admission_limit };
                } else if awaiting_publication {
                    target.engine.publish_masks(false);
                    schedule.cancel_trial(2);
                }
                awaiting_publication = false;
            } else if automatic && may_admit {
                match schedule.decide(workers, admission_limit, frames - frame, install_ms, diagnostics) {
                    Resize::Grow if workers == 1 => {
                        // Capture just the next serial draw. A direct placement replay
                        // may have no CPU plan for a replica to consume.
                        target.engine.publish_masks(true);
                        awaiting_publication = true;
                    }
                    Resize::Grow => wanted += 1,
                    Resize::Retire => wanted -= 1,
                    Resize::Keep => {}
                }
            }

            if wanted != workers {
                // Frame/slot/lane indices depend on the current moduli. Accept
                // every old frame before changing either mapping.
                while let Some(old) = pending.pop_front() { collect(old, &mut slots, &mut encoders, &pool, workers, in_flight, &mut schedule)?; }
                let previous = workers;
                let host = host.expect("optional workers have a memory guard");
                if wanted < workers {
                    // Shrink only after every output consumer has released its
                    // entry. Growth keeps the native encoder ring intact; the
                    // normal handoff can release those readers on next reuse.
                    let native_ring = &mut *native_frames.borrow_mut();
                    for previous in frame.saturating_sub(serial_capacity)..frame {
                        let native = &mut native_ring[previous % serial_capacity];
                        if let Some(index) = native.frame.take() {
                            for (encoder, surface) in encoders.iter_mut().zip(&mut native.surfaces) { encoder.release(index as u64, surface).map_err(device)?; }
                        }
                    }
                    stop_canvas_workers(pool.split_off(wanted - 1), joins.split_off(wanted - 1), &mut slots, &renderer, &mut memory_refused)?;
                    if memory_refused { return Err(wgpu::optional_allocations::Refused.into()); }
                    workers = wanted;
                    let retained_slots = serial_capacity + crate::canvas_parallel::extra_slots(serial_capacity, capacity, workers);
                    // PNG/EXR writers own independent pixel copies until the
                    // slot credit returns. Keep that memory charged meanwhile.
                    for slot in slots[retained_slots..].iter().flatten() { slot.ring.credit.wait(); }
                    slots.truncate(retained_slots);
                    host.release_workers(lane_claims.pop().expect("one claim per replica"));
                    if workers == 1 { target.engine.publish_masks(false); }
                } else {
                    let (used, free) = crate::canvas_parallel::headroom(&renderer.device).unwrap_or((u64::MAX, 0));
                    let slot_bytes = output_slot_bytes.saturating_add(publication_bytes.saturating_mul(target.pictures.snapshot_readers.get() as u64));
                    let budgeted = crate::canvas_parallel::ring_limit(Some(free), slot_bytes, serial_capacity, full_capacity);
                    wanted = wanted.min(crate::canvas_parallel::replicas_for_ring(limit, budgeted, full_capacity))
                        .min((free / used.max(frame_bytes).max(1)) as usize);
                    let sample = host.sample(None).ok_or(wgpu::optional_allocations::Refused)?;
                    let reserve = crate::canvas_host_memory::reserve(sample);
                    let bytes = host.replica_residency().saturating_add(vork_scene::LOAD_STACK_BYTES as u64);
                    let admitted = (workers + 1..=wanted).rev().find(|&count| {
                        let extra = crate::canvas_parallel::extra_slots(in_flight, capacity, count);
                        host.claim_workers(sample, reserve, bytes.saturating_mul((count - workers) as u64),
                            slot_bytes.saturating_mul(extra as u64))
                    });
                    if diagnostics {
                        let _ = writeln!(std::io::stderr(), "canvas concurrency: host admission at frame {frame}; worker_bytes={bytes}, available={}, source={}, reserve={reserve}, wanted={wanted}, admitted={}",
                            sample.available, sample.source, admitted.unwrap_or(workers));
                    }
                    if let Some(count) = admitted {
                        lane_claims.resize(count - 1, bytes);
                        host.watch(sample, reserve);
                        if workers == 1 { target.engine.publish_images(&shared_images); }
                        let extra = crate::canvas_parallel::extra_slots(in_flight, capacity, count);
                        slots.extend(optional_budget.as_ref().unwrap().run(|| (0..extra)
                            .map(|_| Some(target.slot(&renderer, pngs || reply_pixels.is_some(), raws, Vec::new()))).collect::<Vec<_>>())?);
                        for _ in workers..count {
                            let (worker, join) = match spawn_worker() {
                                Ok(started) => started,
                                Err(error) if error.downcast_ref::<std::io::Error>()
                                    .is_some_and(|e| e.kind() == std::io::ErrorKind::WouldBlock) => {
                                    // The OS thread limit can be lower than the memory budget.
                                    // No frames are pending during resize. Keep the lanes that
                                    // started and return only the unused reservations and slots.
                                    admission_limit = workers;
                                    schedule.cancel_trial(workers + 1);
                                    host.release_workers(lane_claims.drain(workers - 1..).sum());
                                    slots.truncate(in_flight + crate::canvas_parallel::extra_slots(in_flight, capacity, workers));
                                    if workers == 1 { target.engine.publish_masks(false); }
                                    if diagnostics { let _ = writeln!(std::io::stderr(), "canvas concurrency: thread unavailable at frame {frame}; keep {workers} workers"); }
                                    break;
                                }
                                Err(error) => return Err(error),
                            };
                            pool.push(worker);
                            joins.push(join);
                            workers += 1;
                        }
                    } else {
                        admission_limit = workers;
                        schedule.cancel_trial(workers + 1);
                        if workers == 1 { target.engine.publish_masks(false); }
                    }
                }
                in_flight = slots.len();
                schedule.resized(in_flight);
                if diagnostics && previous != workers {
                    let reason = if previous < workers { "host memory admitted" } else { "throughput retired lane" };
                    let _ = writeln!(std::io::stderr(), "canvas concurrency: {previous} -> {workers} at frame {frame}; {reason}; slots={in_flight}");
                }
            }
            let window = if !pool.is_empty() || encoders.is_empty() || completion_handoff { in_flight } else { crate::constants::FRAMES_IN_FLIGHT.div_ceil(2).min(in_flight) };
            // Frames stay in flight: the oldest is accepted only when the window is full, so the GPU draws it while
            // the next ones are built.
            if pending.len() == window { collect(pending.pop_front().expect("a frame in flight"), &mut slots, &mut encoders, &pool, workers, in_flight, &mut schedule)?; }
            let frame_start = Instant::now();
            // Everything done to build and submit one frame: `canvas.evaluate`, `canvas.worlds`, `canvas.plan`,
            // `canvas.draw`, `canvas.output.convert_record` and `canvas.output.release_convert_submit` are inside
            // it, so a changing frame's time that none of them covers shows as this span's remainder.
            let frame_profile = moda_engine::prof::span("canvas.frame");
            let request = still.as_ref().map_or_else(|| vork_time::Request::Frame(output_index(frame), fps), |still| still.request.clone());
            let time = request.numeric().map_err(scene_error)?;
            let prepared_frame = if !pool.is_empty() {
                host_memory.as_ref().unwrap().check(frame)?;
                let prepared = crate::canvas_host_memory::with_workers(|| -> Result<_> {
                    let mut instant = document.frame(&request).map_err(scene_error)?;
                    let plan = target.pictures.share_frame(&renderer, &document, &mut instant, output_index(frame), &target.engine)?;
                    Ok((instant, plan))
                });
                match prepared {
                    Ok(prepared) => Some(prepared),
                    Err(error) if crate::failure::cause::<crate::canvas_host_memory::SerialGrowth>(&error).is_some() => {
                        producer_result = Err(error);
                        break;
                    }
                    Err(error) => return Err(error),
                }
            } else { None };
            let mut draw_start = (automatic && prepared_frame.is_some()).then(Instant::now);
            if frame % workers != 0 {
                let (instant, plan) = prepared_frame.expect("worker receives a prepared frame");
                let mut slot = slots[frame % in_flight].take().expect("frame owns its ring entry");
                if let Some(start) = draw_start {
                    slot.work.plan_ms = (start - frame_start).as_secs_f64() * 1000.;
                    slot.work.output_ms = 0.;
                }
                drop(frame_profile);
                if diagnostics { slot.diagnostic_host = moda_engine::prof::take_capture(); }
                if pool[frame % workers - 1].0.send((frame as u32, time, instant, plan, slot)).is_err() {
                    // Initialization can fail before a worker accepts its first slot.
                    // Preserve that error rather than replacing it with channel closure.
                    return match pool[frame % workers - 1].1.recv() {
                        Ok(Err(error)) => Err(error),
                        _ => Err(anyhow::anyhow!("canvas frame worker stopped")),
                    };
                }
                pending.push_back((frame, time, frame_start, None));
                continue;
            }
            #[cfg(feature = "frame-profile")]
            let _profile_event = crate::frame_profile::event("canvas_submit", output_index(frame), time);
            let (instant, plan) = match prepared_frame {
                Some((instant, plan)) => (instant, Some(plan)),
                None => (document.frame(&request).map_err(scene_error)?, None),
            };
            // Evaluation can take long enough for the still to be superseded. No
            // canvas draw commands have been recorded for this frame yet.
            if cancellable_still && stop.as_ref().is_some_and(|flag| flag.requested()) {
                interrupted = true;
                break;
            }
            let slot = slots[frame % in_flight].as_mut().expect("frame owns its ring entry");
            // Record the draw before waiting for the previous encoder payload in this ring entry.
            #[cfg(test)]
            frame_event("draw", frame);
            if diagnostics { moda_engine::gpu_profile::begin_frame(&renderer.device, &renderer.queue, slot.diagnostic_gpu.take()); }
            let mut command = if let Some(plan) = plan {
                let recording = target.engine.record_for_output();
                target.engine.path_programs(&document.paints.sources, &instant.paint_words, instant.paint_images.slots(document.working), target.pictures.paint_errors.as_ref().map(|e| e.word.buffer())).map_err(device)?;
                let _captures = instant.groups.as_ref().map(PublishedGroups::enter);
                let drawn = match target.engine.draw_shared(&plan, &shared_masks, instant.groups.is_some()) {
                    Ok(drawn) => drawn,
                    Err(error) if crate::failure::cause::<moda_engine::frame::MissingSharedCapture>(&error).is_some() => {
                        producer_result = Err(error);
                        break;
                    }
                    Err(error) => return Err(device(error)),
                };
                let (drawn, prefix) = target.pictures.composite(&renderer, &target.engine, drawn, &instant, Some(output_index(frame)), instant.groups.as_ref().map(|g| &g.errors), recording.finish())?;
                target.encode_drawn(&renderer, drawn, &instant, slot, prefix)?
            } else { target.encode(&renderer, &document, &instant, output_index(frame), slot, || {
                if automatic { draw_start = Some(Instant::now()); }
            })? };
            let output_start = automatic.then(Instant::now);
            let output_profile = moda_engine::prof::span("canvas.output.release_convert_submit");
            let release_profile = moda_engine::prof::span("canvas.output.encoder_release");
            let mut native_guard = native_frames.borrow_mut();
            let native = &mut native_guard[frame % serial_capacity];
            if pool.is_empty() && let Some(previous) = native.frame.take() {
                #[cfg(test)]
                frame_event("release", previous);
                for (encoder, surface) in encoders.iter_mut().zip(&mut native.surfaces) { encoder.release(previous as u64, surface).map_err(device)?; }
            }
            drop(release_profile);
            let convert_profile = moda_engine::prof::span("canvas.output.encoder_convert");
            for surface in native.surfaces.iter().filter(|_| pool.is_empty()) {
                match &surface.texture {
                    Some(destination) => target.finish(&renderer, &mut command, destination, &instant.request, Some(&slot.frame)).map_err(device)?,
                    None => surface.record_copy(&mut command, &slot.frame),
                }
            }
            drop(convert_profile);
            drop(native_guard);
            let submit_start = automatic.then(Instant::now);
            if diagnostics { slot.diagnostic_gpu = moda_engine::gpu_profile::end_frame(&mut command); }
            #[cfg(feature = "frame-profile")]
            crate::frame_profile::count("queue_submissions", 1);
            let submission = command.submit(&renderer)?;
            let submitted = automatic.then(Instant::now);
            // Native completion owns synchronization with VT. Queue it immediately,
            // then build later frames while GPU/codec/writer retain these bounded slots.
            // Readback still validates every exposure before the output can finish.
            if pool.is_empty() && completion_handoff { handoff(frame, slot, &mut encoders, false, &submission)?; }
            drop(output_profile);
            drop(frame_profile);
            if let (Some(draw), Some(output), Some(submit), Some(end)) = (draw_start, output_start, submit_start, submitted) {
                // Serial conversion writes the native ring; with replicas that
                // conversion and ordered handoff both run during collection.
                slot.work.plan_ms = (draw - frame_start).as_secs_f64() * 1000.;
                slot.work.draw_ms = ((output - draw) + (end - submit)).as_secs_f64() * 1000.;
                slot.work.output_ms = ((submit - output) + end.elapsed()).as_secs_f64() * 1000.;
            }
            if diagnostics { slot.diagnostic_host = moda_engine::prof::take_capture(); }
            if gpu_profile && !diagnostics {
                moda_engine::gpu_profile::resolve_into_prof(&renderer.device, &renderer.queue);
            }
            if moda_engine::prof::on() {
                let _ = writeln!(std::io::stderr(), "canvas profile frame {frame} cumulative: {}", moda_engine::prof::report_json());
                let _ = writeln!(std::io::stderr(), "canvas residency frame {frame} cumulative: {}", target.engine.profile_counters());
                let _ = writeln!(std::io::stderr(), "canvas change kinds frame {frame} cumulative: {}", document.change_counters());
                if let Some(retained) = document.retained.borrow().as_ref() {
                    let _ = writeln!(std::io::stderr(), "canvas plan cache frame {frame} cumulative: {}", retained.profile_counters());
                }
            }
            pending.push_back((frame, time, frame_start, Some(submission)));
        }
        while let Some(frame) = pending.pop_front() { collect(frame, &mut slots, &mut encoders, &pool, workers, in_flight, &mut schedule)?; }
        producer_result
        })();
        let serial_work = result.as_ref().err().and_then(|error| {
            if crate::failure::cause::<crate::canvas_host_memory::SerialGrowth>(error).is_some() { Some("plan construction") }
            else { crate::failure::cause::<moda_engine::frame::MissingSharedCapture>(error).map(|_| "unpublished mask") }
        });
        if serial_work.is_some() || result.as_ref().is_err_and(|error| crate::failure::cause::<wgpu::optional_allocations::Refused>(error).is_some()) {
            stop_canvas_workers(std::mem::take(&mut pool), std::mem::take(&mut joins), &mut slots, &renderer, &mut memory_refused)?;
            retry_from = accepted.get();
            target.engine.publish_masks(false);
            workers = 1;
            for slot in slots[serial_capacity..].iter().flatten() { slot.ring.credit.wait(); }
            slots.truncate(serial_capacity);
            in_flight = slots.len();
            crate::gpu_memory::wait(&renderer.device, &renderer.queue, &renderer.errors, None)?;
            if let Some(host) = &host_memory { host.release_workers(lane_claims.drain(..).sum()); }
            if let Some(reason) = serial_work.filter(|_| !memory_refused) {
                // Reconsider automatic throughput on the new workload. A forced
                // pool can consume the fresh publication after this serial draw.
                schedule.plan_refreshed(in_flight);
                stable_after_refresh = Some((0, target.engine.serial_mask_captures()));
                crate::canvas_host_memory::take_serial_growth();
                if diagnostics { let _ = writeln!(std::io::stderr(), "canvas concurrency: plan refresh at frame {retry_from}; {reason}; resume serial publication"); }
            } else {
                memory_refused = true;
                if diagnostics { let _ = writeln!(std::io::stderr(), "canvas concurrency: memory reservation refused; retry serial at frame {retry_from}"); }
            }
            continue;
        }
        stop_canvas_workers(std::mem::take(&mut pool), std::mem::take(&mut joins), &mut slots, &renderer, &mut memory_refused)?;
        return result;
        }
    });
    target.engine.publish_masks(false);
    // Join all output workers even when a render or another destination failed.
    let png_finished: Vec<_> = png_writers.into_iter().chain(raw_writers).map(|writer| writer.finish()).collect();
    match result {
        Err(error) if crate::failure::cause::<crate::canvas_world::InterruptedWorld>(&error).is_some() => {
            interrupted = true;
        }
        other => other?,
    }
    target.pictures.sample_window = None;
    target.pictures.stop_still = None;
    png_finished.into_iter().collect::<Result<()>>()?;
    let finish_profile = moda_engine::prof::span("canvas.output.finish");
    let finish_start = Instant::now();
    // Finish every accepted stream before reporting an encoder error.
    let frames = if interrupted { rendered_frames } else { frames };
    let finished: Vec<_> = encoders.iter_mut().map(|encoder| {
        encoder.finish_with(|path| match &sound {
            Some(sound) => sound.mux(path, frames as u64),
            None => Ok(()),
        }).map(|_| ()).map_err(device)
    }).collect();
    if !encoders.is_empty() { crate::timing::encoded(finish_start); }
    let encoder_finish_ms = finish_start.elapsed().as_secs_f64() * 1000.;
    finished.into_iter().collect::<Result<()>>()?;
    drop(finish_profile);
    renderer.errors.check().map_err(device)?;
    // Every frame is drawn, so the pipelines this canvas needed all exist (a later frame can be the
    // first to use one): save what it compiled, once (`Renderer::save_pipelines_soon`). A kept-alive
    // worker saves while it waits for the next request, and a one-shot's exit finishes the save
    // after delivery; optional scene specialization never delays completion.
    renderer.save_pipelines_soon();
    // The other frames are written; withholding meta.json leaves the output marked incomplete, and the
    // exit status reports the refusals.
    // An interrupted render's count is the frames it delivered; the refused ones were rendered too.
    refused.finish(if interrupted { frames + refused.count() } else { frames })?;
    if gpu_profile {
        let _ = writeln!(std::io::stderr(), "canvas counted GPU work: {}", serde_json::to_string(&moda_engine::gpu_profile::take_counters())?);
    }
    if moda_engine::prof::on() {
        let _ = writeln!(std::io::stderr(), "canvas host profile (inclusive process totals): {}", moda_engine::prof::report_json());
    }
    let mut publication = shot::Publication::default();
    let mut render_settings = serde_json::json!({
        "profile": profile_record, "resolution": [w, h], "frames": frames, "canvas": true,
    });
    if world_settings.is_empty() {
        render_settings["samples"] = serde_json::Value::Null;
        render_settings["adaptive"] = false.into();
        render_settings["denoise"] = false.into();
        render_settings["seed"] = serde_json::Value::Null;
    } else {
        render_settings["worlds"] = world_settings.into();
    }
    for path in out.iter().filter(|_| output_run.is_some()) {
        // The exposure report and the display's name describe the frame encoded for the display: PNG and video.
        // An EXR holds the picture a reader takes, unclamped, and names its colour itself.
        let viewed = !is_exr(path);
        let frame_rows: Vec<serde_json::Value> = metadata_frames.iter().cloned().map(|mut frame| {
            if !viewed { frame["exposure"] = serde_json::Value::Null; }
            frame
        }).collect();
        let meta = serde_json::json!({"object_ids": {}, "canvas": {"size": [w, h]}});
        publication.picture_meta(path, chunk.as_ref(), fps, frame_rows, warnings, &render_settings, meta,
            export_identity.as_ref(), display, png_depth, viewed, if viewed { &frame_exposures } else { &[] })?;
    }
    let stages_end = Instant::now();
    let mut report = shot::Publication::report_header(&renderer, &pipeline_timings_before, wall, stages_end, crate::timing::StageTotals {
        setup_ms: (loop_start - wall).as_secs_f64() * 1000., first_frame_ms, frames_ms: (stages_end - loop_start).as_secs_f64() * 1000.,
        gpu_spans_ms: Vec::new(), gpu_pass_complete: false, denoise_busy_ms: 0., denoise_wait_ms: 0.,
    }, device_reused,
        frames, first_frame, at, [w, h], &out, serde_json::json!({
            "canvas": true,
            "png_write": pngs,
            "exr_write": raws,
            "video_write": video,
            "encoder_backend": shot::common_encoder_backend(&encoders),
            "encoder_finish_ms": encoder_finish_ms,
            "scene_parse_ms": scene_parse_ms,
            "install_ms": install_ms
        }))?;
    report["samples"] = serde_json::Value::Array(samples);

    if diagnostics {
        report["breakdown"] = crate::canvas_timing::total(report["samples"].as_array().unwrap(), setup_host.as_ref().unwrap(), encoder_start_ms, encoder_finish_ms);
        report["stages"]["gpu_ms"] = report["breakdown"]["gpu_busy_ms"].clone();
        report["memory_frames"] = memory_frames.into();
        report["retained_gpu_bytes"] = renderer.residency.retained_bytes().into();
    }
    report["render_settings"] = render_settings;
    report["install_reused"] = install_reused.into();
    if diagnostics { let _ = writeln!(std::io::stderr(), "render: {workers} canvas frame worker(s)"); }
    if !interrupted && let Some(export) = &opened.files.export {
        export.verify_pinned().map_err(|error| crate::failure::scene(error.into()))?;
    }
    publication.finish(&mut report, interrupted, warnings, &out, chunk.as_ref(), output_run.as_ref())?;
    Ok(RenderedShot::canvas(report, install_reused, encoders, renderer, Kept { scene, base, call, document, target,
        admission_warnings, document_warnings, target_warnings, image_warnings }))
}

#[cfg(test)]
#[path = "canvas_kept_identity_tests.rs"]
mod kept_identity_tests;

#[cfg(test)]
#[path = "canvas_text_qa_tests.rs"]
mod text_qa_tests;

#[cfg(test)]
#[path = "canvas_paint_tests.rs"]
mod paint_tests;

#[cfg(test)]
mod canvas_regressions {
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn faded_text_visits_paint_ranges_linearly() {
        use crate::canvas_draw::TextPart;
        use moda_text::{ops::TextNodeSpec, vector::ops::GlyphXform};

        const N: usize = 512;
        let paths: Vec<_> = (0..N).map(|cp| vec![(TextUnit::Words, cp / 2, 0.75), (TextUnit::Glyphs, cp, 0.5)]).collect();
        let transforms = Arc::new(vec![GlyphXform::IDENTITY; N]);
        let mut specs: Vec<_> = (0..N).map(|cp| TextNodeSpec {
            node_id: "fill".into(),
            unit_range: Some(cp..cp + 1),
            unit_transforms: transforms.clone(),
            ..Default::default()
        }).collect();
        specs.extend((0..N).step_by(4).map(|cp| TextNodeSpec {
            node_id: "stroke".into(),
            unit_range: Some(cp..cp + 2),
            unit_transforms: transforms.clone(),
            ..Default::default()
        }));

        let paints: Vec<_> = (0..N).map(|cp| Some(moda_scene::value::Value::String(cp.to_string()))).collect();
        TEXT_PAINT_INTERSECTIONS.with(|count| count.set(0));
        let mut out = Vec::new();
        let parts = Document::compose_text_parts(&paths, 0..N, 0, &specs, &mut [0..N, N..specs.len()], &paints, [1., 1.], &mut out);
        let mut next = 0;
        assert_eq!(parts.len(), N / 2);
        for (word, part) in parts.iter().enumerate() {
            let TextPart::Group { opacity, children } = part else { panic!("expected word group") };
            assert_eq!(*opacity, 0.75);
            assert_eq!(children.len(), 2);
            for (offset, part) in children.iter().enumerate() {
                let cp = word * 2 + offset;
                let TextPart::Group { opacity, children } = part else { panic!("expected glyph group") };
                assert_eq!(*opacity, 0.5);
                assert_eq!(children.len(), if word % 2 == 0 { 2 } else { 1 });
                for (part, name) in children.iter().zip(["fill", "stroke"]) {
                    match part {
                        TextPart::Paint { sub, paint, .. } if name == "fill" => {
                            assert_eq!(*sub, next);
                            assert_eq!(Some(paint), paints[cp].as_ref());
                        }
                        TextPart::Batch(index) if name == "stroke" => assert_eq!(*index, next),
                        _ => panic!("unexpected text part {part:?}"),
                    }
                    assert_eq!(out[next].node_id, name);
                    assert_eq!(out[next].unit_range, Some(cp..cp + 1));
                    next += 1;
                }
            }
        }
        assert_eq!(out.len(), N + N / 2);
        let intersections = TEXT_PAINT_INTERSECTIONS.with(|count| count.get());
        assert!(intersections <= 4 * N, "visited {intersections} paint ranges");
    }

    #[test]
    #[ignore = "requires case-sensitive storage, supported GPU and pinned Slang"]
    #[cfg(target_os = "linux")]
    fn uppercase_exr_replaces_the_requested_frame() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        let scene = root.join("scene.json");
        let requested = root.join("Take-%06d.EXR");
        let frame = root.join("Take-000000.EXR");
        let render = |background| -> Result<()> {
            std::fs::write(&scene, serde_json::to_vec(&json!({
                "version":2, "composition":{"space":"2d"},
                "render":{"resolution":[16,16],"background":background},
                "nodes":[]
            }))?)?;
            crate::shot::Shot { scene: scene.clone(), out: vec![requested.clone().into()],
                at: Some("0".parse()?), ..Default::default() }.render()?;
            Ok(())
        };
        let read = || -> Result<Vec<[f32; 4]>> {
            let picture = exr::prelude::read_first_rgba_layer_from_file(&frame,
                |size, _| (size, vec![[0.; 4]; size.area()]),
                |(size, pixels), at, (r,g,b,a): (f32,f32,f32,f32)| {
                    pixels[at.flat_index_for_size(*size)] = [r,g,b,a];
                })?;
            Ok(picture.layer_data.channel_data.pixels.1)
        };
        render("red")?;
        assert!(read()?.iter().all(|p| *p == [1., 0., 0., 1.]));
        render("blue")?;
        assert!(read()?.iter().all(|p| *p == [0., 0., 1., 1.]));
        assert!(!frame.with_extension("exr").exists());
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn canvas_png_sequences_finish_with_selected_frames() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-canvas-png-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let scene = root.join("scene.json");
        std::fs::write(&scene, serde_json::to_vec(&json!({
            "version": 2, "composition": {"space": "2d"},
            "render": {"resolution": [32, 32], "fps": 30, "duration": 1, "background": "red"},
            "nodes": [], "animation":[{"tracks":[{"path":["render","background"], "keys":[[0,"red"],[1,"blue"]]}]}]
        }))?)?;
        let pixels = |path: PathBuf| -> Result<Vec<u8>> {
            let mut decoder = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path)?)).read_info()?;
            assert_eq!(decoder.info().srgb, Some(png::SrgbRenderingIntent::Perceptual));
            let mut bytes = vec![0; decoder.output_buffer_size().unwrap()];
            let info = decoder.next_frame(&mut bytes)?;
            bytes.truncate(info.buffer_size());
            Ok(bytes)
        };
        let rendered = crate::shot::Shot { scene: scene.clone(), out: vec![root.join("a").into(), root.join("b").into()],
            frame_start: Some(3), frame_end: Some(10), diagnostics: true, ..Default::default() }.render()?;
        assert_eq!(rendered.report["frames"], 8);
        let rows = rendered.report["samples"].as_array().unwrap();
        assert_eq!(rows[0]["frame"], 3);
        for row in rows {
            assert!(row["breakdown"]["evaluation_ms"].as_f64().unwrap() > 0.);
            assert!(row["breakdown"]["gpu_busy_ms"].as_f64().unwrap() > 0.);
            assert_eq!(row["breakdown"]["gpu_untimed_passes"], 0);
        }
        let gpu_sum: f64 = rows.iter().map(|row| row["breakdown"]["gpu_busy_ms"].as_f64().unwrap()).sum();
        assert!((rendered.report["breakdown"]["gpu_busy_ms"].as_f64().unwrap() - gpu_sum).abs() < 1e-6);
        for frame in 3..=10 {
            let name = format!("{frame:06}.png");
            assert_eq!(pixels(root.join("a").join(&name))?, pixels(root.join("b").join(&name))?);
        }
        assert_ne!(pixels(root.join("a/000003.png"))?, pixels(root.join("a/000010.png"))?);
        assert!(!root.join("a/000002.png").exists());
        drop(rendered);
        let still = crate::shot::Shot { scene, out: vec![root.join("still.png").into(), root.join("at").into()],
            at: Some("0.2".parse()?), ..Default::default() }.render()?;
        assert!(still.report.get("breakdown").is_none());
        assert!(!moda_engine::prof::capturing());
        assert!(!moda_engine::gpu_profile::enabled());
        let expected = pixels(root.join("a/000006.png"))?;
        assert_eq!(pixels(root.join("still.png"))?, expected);
        assert_eq!(pixels(root.join("at/000006.png"))?, expected);
        drop(still);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    /// The precision rule (`Document::float`): only a world, an authored view, an image graph or a linear
    /// working space makes a canvas float.
    #[test]
    fn a_canvas_is_float_only_when_a_world_or_a_view_needs_it() -> Result<()> {
        let float = |scene: Value| -> Result<bool> {
            Ok(Document::new(&Scene::from_json(&serde_json::to_vec(&scene)?)?, Path::new("."))?.float())
        };
        let shape = json!([{"type": "path", "d": "M0 0H16V32H0Z", "fill": "red"}]);
        assert!(!float(json!({"version": 2, "composition": {"space": "2d"}, "render": {"resolution": [32, 32]}, "nodes": shape}))?,
            "a plain canvas keeps the 8-bit picture");
        assert!(float(json!({"version": 2, "composition": {"space": "2d", "view": {"program": "std/standard", "inputs": {}}},
            "render": {"resolution": [32, 32]}, "nodes": shape}))?, "an authored view reads float colour");
        assert!(float(json!({"version": 2, "composition": {"space": "2d", "compositor": ["grade"]}, "render": {"resolution": [32, 32]}, "nodes": shape,
            "materials": {"grade": {"program": "grade"}},
            "programs": {"grade": {"source": "import vork; public struct Inputs {}; public float4 composite(CompositeContext ctx, Inputs inputs) { return compositor_sample(ctx.uv); }"}}}))?,
            "an image graph reads float colour");
        assert!(float(json!({"version": 2, "composition": {"space": "2d"}, "render": {"resolution": [32, 32]},
            "buffers": {"p": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}},
            "geometry": {"g": {"attributes": {"POSITION": "p"}}},
            "nodes": [{"name": "shot", "composition": {"space": "3d"}, "children": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 5]}, {"type": "mesh", "name": "tri", "geometry": "g"}]}]}))?,
            "a world's picture arrives floating point");
        // A working space: linear light needs the precision; an encoded space's code values fit eight bits.
        for (space, expected) in [("sRGB", false), ("Display P3", false), ("Linear Rec.709", true), ("Linear Rec.2020", true), ("ACEScg", true)] {
            assert_eq!(float(json!({"version": 2, "composition": {"space": "2d", "color_space": space}, "render": {"resolution": [32, 32]}, "nodes": shape}))?,
                expected, "{space}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn fitted_image_edges_keep_their_pixels_under_pan_and_crop() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let scene = dir.path().join("scene.json");
        let out = dir.path().join("frame.png");
        image::GrayImage::from_pixel(24, 16, image::Luma([255])).save(dir.path().join("white.png"))?;
        for (x, y, view) in [(0, 0, [0, 0, 96, 72]), (5, 3, [0, 0, 96, 72]), (16, 12, [12, 8, 72, 56])] {
            let document = json!({"version": 2, "composition": {"space": "2d", "viewBox": view},
                "render": {"resolution": [view[2], view[3]], "background": "black"}, "images": {"white": {"file": "white.png"}},
                "nodes": [{"type": "path", "d": "M0 0h33v23h-33Z", "translation": [x, y, 0], "fill": {"image": "white", "fit": "contain"}}]});
            std::fs::write(&scene, serde_json::to_vec(&document)?)?;
            crate::shot::Shot { scene: scene.clone(), out: vec![out.clone().into()], ..Default::default() }.render()?;
            let (left, top) = (x - view[0], y - view[1]);
            for (px, py, pixel) in image::open(&out)?.to_rgb8().enumerate_pixels() {
                let covered = (left..left + 33).contains(&px) && (top + 1..=top + 22).contains(&py);
                assert_eq!(pixel.0, [if covered { 255 } else { 0 }; 3], "view {view:?} at ({px},{py})");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn still_paint_and_compositor_honor_the_same_colour_declaration() -> Result<()> {
        use image::ImageEncoder;
        let dir = tempfile::tempdir()?;
        let tagged = std::fs::File::create(dir.path().join("tagged.png"))?;
        let mut encoder = image::codecs::png::PngEncoder::new(tagged);
        encoder.set_icc_profile(moxcms::ColorProfile::new_display_p3().encode()?)?;
        let stored = [110, 170, 65, 255];
        let mut pixels = stored.repeat(16 * 16);
        for row in pixels.chunks_exact_mut(16 * 4) {
            row[..4].copy_from_slice(&[210, 20, 190, 0]);
        }
        encoder.write_image(&pixels, 16, 16, image::ExtendedColorType::Rgba8)?;
        let document = json!({
            "version":2,"composition":{"space":"2d","compositor":["read"]},
            "render":{"resolution":[128,32],"background":"black"},
            "images":{"declared":{"file":"tagged.png","color_space":"sRGB"},"embedded":{"file":"tagged.png"}},
            "nodes":[
                {"type":"path","d":"M0 0H32V32H0Z","fill":{"image":"declared","fit":"fill"}},
                {"type":"path","d":"M32 0H64V32H32Z","fill":{"image":"embedded","fit":"fill"}}
            ],
            "materials":{"read":{"program":"read","inputs":{"a":{"image":"declared"},"b":{"image":"embedded"}}}},
            "programs":{"read":{"source":"
                import vork;
                public struct Inputs { Image a; Image b; };
                public float4 composite(CompositeContext ctx, Inputs inputs) {
                    if (ctx.uv.x < 0.5) return compositor_sample(ctx.uv);
                    if (ctx.uv.x < 0.75) return compositor_sample(inputs.a, float2(0.5, 0.5));
                    return compositor_sample(inputs.b, float2(0.5, 0.5));
                }"}}
        });
        let scene = dir.path().join("scene.json");
        let out = dir.path().join("frame.png");
        std::fs::write(&scene, serde_json::to_vec(&document)?)?;
        crate::shot::Shot { scene, out: vec![out.clone().into()], ..Default::default() }.render()?;
        let frame = image::open(out)?.to_rgba8();
        // LittleCMS independently gives these sRGB codes for the profile and input.
        let converted = [89, 172, 42, 255];
        for (x, expected) in [(16, stored), (48, converted), (80, stored), (112, converted)] {
            let actual = frame.get_pixel(x, 16).0;
            assert!(actual.into_iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 2), "{x}: {actual:?}");
        }
        assert!(frame.get_pixel(0, 16).0[..3].iter().all(|v| *v < 4));
        Ok(())
    }

    /// A canvas's image graph runs over its picture, on sRGB code values, before its view: an animated input
    /// follows the frame's time, a later entry reads a named half-resolution step, and a result that is not
    /// finite refuses the frame.
    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn a_canvas_runs_its_image_graph_before_its_view() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-canvas-graph-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let render = |name: &str, at: &str, compositor: Value, programs: Value| -> Result<Vec<u8>> {
            let document = json!({"version": 2, "composition": {"space": "2d", "compositor": compositor},
                "render": {"resolution": [32, 32], "duration": 2, "background": "rgb(128, 64, 32)"}, "nodes": [],
                "materials": {"grade": {"program": "grade"}, "pattern": {"program": "pattern"}, "clear": {"program": "clear"}, "read": {"program": "read", "inputs": {"small": {"step": "small"}}}},
                "programs": programs,
                "animation": [{"tracks": [{"path": ["materials", "grade", "inputs", "gain"], "keys": [[0, 0.5], [1, 1.0]]}]}]});
            let scene = root.join(format!("{name}.json"));
            std::fs::write(&scene, serde_json::to_vec(&document)?)?;
            let out = root.join(format!("{name}.png"));
            drop(crate::shot::Shot { scene, out: vec![out.clone().into()], at: Some(at.parse()?), ..Default::default() }.render()?);
            Ok(image::open(&out)?.to_rgba8().into_raw())
        };
        let programs = json!({
            "grade": {"source": "import vork; public struct Inputs { float gain = 1.; }; public float4 composite(CompositeContext ctx, Inputs inputs) { float4 c = compositor_sample(ctx.uv); return float4(c.rgb * inputs.gain, c.a); }"},
            "pattern": {"source": r#"
                import vork;
                public struct Inputs {};
                public float4 composite(CompositeContext ctx, Inputs inputs) {
                    int2 pixel = int2(ctx.uv * ctx.size);
                    if (all(pixel == int2(3, 5))) return float4(1, 0, 0, 1);
                    if (all(pixel == int2(10, 2))) return float4(0, 1, 0, 1);
                    return float4(0, 0, 0, 1);
                }"#},
            "clear": {"source": "import vork; public struct Inputs {}; public float4 composite(CompositeContext ctx, Inputs inputs) { return float4(0, 0, 1, 1); }"},
            "read": {"source": r#"
                import vork;
                public struct Inputs { Image small; };
                public float4 composite(CompositeContext ctx, Inputs inputs) {
                    if (any(compositor_size(inputs.small) != float2(16, 16))) return float4(1, 1, 0, 1);
                    return compositor_load(inputs.small, int2(ctx.uv * 16));
                }"#}});
        // The graph reads the picture's code values: half of code 128 is code 64, not half its light.
        let half = render("half", "0", json!(["grade"]), programs.clone())?;
        assert!(half.chunks_exact(4).all(|pixel| pixel == [64, 32, 16, 255]), "{:?}", &half[..4]);
        let whole = render("whole", "1", json!(["grade"]), programs.clone())?;
        assert!(whole.chunks_exact(4).all(|pixel| pixel == [128, 64, 32, 255]), "{:?}", &whole[..4]);
        // The intervening blue output and the original brown canvas cannot
        // satisfy the named read. A full-size saved step fails the size check.
        let stepped = render("stepped", "1",
            json!([{"material": "pattern", "name": "small", "resolution": 0.5}, "clear", "read"]),
            programs.clone())?;
        for (index, pixel) in stepped.chunks_exact(4).enumerate() {
            let (x, y) = (index % 32, index / 32);
            let expected = match (x / 2, y / 2) {
                (3, 5) => [255, 0, 0, 255],
                (10, 2) => [0, 255, 0, 255],
                _ => [0, 0, 0, 255],
            };
            assert_eq!(pixel, expected, "pixel ({x}, {y})");
        }
        let mut broken = programs;
        broken["grade"] = json!({"source": "import vork; public struct Inputs { float gain = 1.; }; public float4 composite(CompositeContext ctx, Inputs inputs) { float4 c = compositor_sample(ctx.uv); return float4(float3(1. / (c.r - c.r)), c.a); }"});
        let error = format!("{:#}", render("broken", "0", json!(["grade"]), broken).err().context("a non-finite canvas graph rendered")?);
        assert!(error.contains("composition.compositor or composition.view returned a non-finite colour"), "{error}");
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    /// A canvas's EXR is its picture after its view, as a reader takes it. An 8-bit canvas stays 8-bit: its EXR
    /// holds the codes its PNG has. A float canvas's EXR keeps what the 8-bit frame clamps.
    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn a_canvas_writes_its_picture_after_its_view_to_exr() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-canvas-exr-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let render = |name: &str, composition: Value| -> Result<(Vec<u8>, Vec<f32>)> {
            let document = json!({"version": 2, "composition": composition,
                "render": {"resolution": [32, 32], "background": "rgb(240, 64, 32)"}, "nodes": []});
            let scene = root.join(format!("{name}.json"));
            std::fs::write(&scene, serde_json::to_vec(&document)?)?;
            let (png, exr) = (root.join(format!("{name}.png")), root.join(format!("{name}.%06d.exr")));
            drop(crate::shot::Shot { scene, out: vec![png.clone().into(), exr.into()], at: Some("0".parse()?), ..Default::default() }.render()?);
            Ok((image::open(&png)?.to_rgba8().into_raw(), image::open(root.join(format!("{name}.000000.exr")))?.to_rgba32f().into_raw()))
        };
        let (png, exr) = render("plain", json!({"space": "2d"}))?;
        assert!(png.chunks_exact(4).all(|pixel| pixel == [240, 64, 32, 255]), "{:?}", &png[..4]);
        let codes = [240f32 / 255., 64. / 255., 32. / 255., 1.];
        assert!(exr.chunks_exact(4).all(|pixel| pixel.iter().zip(codes).all(|(a, b)| a.to_bits() == b.to_bits())), "{:?}", &exr[..4]);
        // Two stops up: the frame clamps red at code 255; the EXR keeps the view's code value above one.
        let (png, exr) = render("lifted", json!({"space": "2d", "view": {"program": "std/standard", "inputs": {"exposure": 2}}}))?;
        assert!(png.chunks_exact(4).all(|pixel| pixel[0] == 255), "{:?}", &png[..4]);
        assert!(exr.chunks_exact(4).all(|pixel| pixel[0] > 1.5 && pixel[3] == 1.), "{:?}", &exr[..4]);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn world_dither_keeps_black_in_range_on_a_float_canvas() -> Result<()> {
        let root = tempfile::tempdir()?;
        let scene = root.path().join("scene.json");
        let document = json!({"version": 2, "composition": {"space": "2d"},
            "render": {"resolution": [32, 32], "background": "white"},
            "nodes": [{"name": "world", "composition": {"space": "3d", "background": [0, 0, 0]},
                "children": [{"name": "cam", "type": "camera"}]}]});
        std::fs::write(&scene, serde_json::to_vec(&document)?)?;
        let out = root.path().join("%06d.exr");
        crate::shot::Shot { scene, out: vec![out.into()], at: Some("0".parse()?), ..Default::default() }.render()?;
        let image = image::open(root.path().join("000000.exr"))?.to_rgba32f();
        assert!(image.pixels().any(|p| p[0] < 0.01 && p[3] == 1.));
        assert!(image.pixels().all(|p| p.0[..3].iter().all(|&v| v >= 0.)));
        Ok(())
    }

    /// A canvas blends in the encoding its composition names. Its colours, its images and a world's picture are
    /// sRGB code values, converted before they are filtered or blended; its image graph works in that encoding;
    /// its view returns the picture to the display; an EXR stores what a reader takes, in the working space by
    /// default.
    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn a_canvas_blends_in_its_working_space() -> Result<()> {
        use v2::WorkingColorSpace as S;
        let root = std::env::temp_dir().join(format!("vork-canvas-spaces-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        image::RgbaImage::from_pixel(8, 8, image::Rgba([255, 0, 0, 128])).save(root.join("red.png"))?;
        // A grey that barely covers, black beside black beside white, a black texel beside a white one, and a
        // one-texel checker of the two.
        image::RgbaImage::from_pixel(8, 8, image::Rgba([128, 128, 128, 1])).save(root.join("faint.png"))?;
        image::RgbaImage::from_fn(3, 1, |x, _| image::Rgba(if x == 2 { [255, 255, 255, 255] } else { [0, 0, 0, 255] })).save(root.join("third.png"))?;
        image::RgbaImage::from_fn(2, 1, |x, _| image::Rgba(if x == 0 { [0, 0, 0, 255] } else { [255, 255, 255, 255] })).save(root.join("ramp.png"))?;
        image::RgbaImage::from_fn(512, 512, |x, y| image::Rgba(if (x + y) % 2 == 0 { [0, 0, 0, 255] } else { [255, 255, 255, 255] })).save(root.join("checker.png"))?;
        // A still at time zero: its PNG's bytes and its EXR's floats.
        let render = |stem: &str, document: &Value, display: Option<v2::OutputDisplay>| -> Result<(Vec<u8>, Vec<f32>)> {
            let scene = root.join(format!("{stem}.json"));
            std::fs::write(&scene, serde_json::to_vec(document)?)?;
            let (png, exr) = (root.join(format!("{stem}.png")), root.join(format!("{stem}.%06d.exr")));
            let frame = v2::OutputDestination { display, ..png.clone().into() };
            drop(crate::shot::Shot { scene, out: vec![frame, exr.into()], at: Some("0".parse()?), ..Default::default() }.render()?);
            Ok((image::open(&png)?.to_rgba8().into_raw(), image::open(root.join(format!("{stem}.000000.exr")))?.to_rgba32f().into_raw()))
        };
        let centre = (16 * 32 + 16) * 4;
        let codes = |colour: [f32; 3]| colour.map(|v| (v.clamp(0., 1.) * 255.).round() as u8);
        let near = |pixel: &[u8], expected: [u8; 3], within: u8| pixel[3] == 255 && pixel[..3].iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= within);
        let masked_group = json!({"version":2,"composition":{"space":"2d"},
            "render":{"resolution":[32,32],"background":"black"},"nodes":[
                {"mask":"cut","children":[
                    {"type":"path","d":"M0 0H32V32H0Z","fill":"red"},
                    {"type":"path","d":"M0 0H32V32H0Z","fill":"blue"}]},
                {"name":"cut","type":"path","d":"M0 0H32V32H0Z","fill":"black","mask-type":"alpha","opacity":0.5}]});
        let (masked, _) = render("group-alpha-mask", &masked_group, None)?;
        assert!(near(&masked[centre..][..4], [0, 0, 128], 1), "group mask: {:?}", &masked[centre..][..4]);
        let mut isolated = masked_group.clone();
        isolated["nodes"][0]["children"] = json!([{"isolation":"isolate","children":masked_group["nodes"][0]["children"]}]);
        isolated["nodes"][1]["fill"] = json!("white");
        isolated["nodes"][1]["mask-type"] = json!("luminance");
        let (masked, _) = render("isolated-luminance-mask", &isolated, None)?;
        assert!(near(&masked[centre..][..4], [0, 0, 128], 1), "isolated mask child: {:?}", &masked[centre..][..4]);
        let decode = vork_scene::v2::srgb_to_linear;
        let encode = vork_scene::v2::linear_to_srgb;
        let alpha = 128f32 / 255.;
        for (index, (name, space)) in [("sRGB", S::Srgb), ("Display P3", S::DisplayP3), ("Linear Rec.709", S::LinearRec709),
            ("Linear Rec.2020", S::LinearRec2020), ("ACEScg", S::ACEScg)].into_iter().enumerate() {
            let canvas = |fields: Value| -> Value {
                let mut document = json!({"version": 2, "composition": {"space": "2d", "color_space": name}, "render": {"resolution": [32, 32]}});
                for (field, value) in fields.as_object().expect("fields") {
                    if field == "background" { document["render"]["background"] = value.clone(); } else { document[field.as_str()] = value.clone(); }
                }
                document
            };
            // Red at 128/255 over blue, blended in the working encoding: a colour, and an image of that colour.
            let (red, blue) = (S::Srgb.convert_rgb(space, [1., 0., 0.]), S::Srgb.convert_rgb(space, [0., 0., 1.]));
            let blended: [f32; 3] = std::array::from_fn(|i| alpha * red[i] + (1. - alpha) * blue[i]);
            let shown = codes(space.convert_rgb(S::Srgb, blended));
            for (kind, fill) in [("colour", json!("#ff000080")), ("image", json!({"image": "red", "fit": "fill"}))] {
                let mut document = canvas(json!({"background": "blue", "nodes": [{"type": "path", "d": "M0 0H32V32H0Z", "fill": fill}]}));
                if kind == "image" { document["images"] = json!({"red": {"file": "red.png"}}); }
                let (png, exr) = render(&format!("{kind}-{index}"), &document, None)?;
                assert!(near(&png[centre..][..4], shown, 2), "{name} {kind}: {:?} for {shown:?}", &png[centre..][..4]);
                // The EXR stores the reader's picture in the working space: the blend itself.
                let stored = &exr[centre..][..4];
                assert!(stored[3] == 1. && stored[..3].iter().zip(blended).all(|(a, b)| (a - b).abs() < 0.01), "{name} {kind}: {stored:?} for {blended:?}");
                // Written for the display its encoding names, a canvas is its own code values.
                if let Some(own) = space.display().filter(|_| kind == "colour") {
                    let (png, _) = render(&format!("own-{index}"), &document, Some(own))?;
                    assert!(near(&png[centre..][..4], codes(blended), 1), "{name} for its own display: {:?} for {:?}", &png[centre..][..4], codes(blended));
                }
            }
            // An image is resampled in the working encoding. Reduced: a checker of black and white texels drawn
            // sixteen times smaller is their mean. Enlarged: two texels stretched across the canvas mix by the
            // distance between their centres. Each is a mix of code values on an encoded canvas and of light on
            // a linear one. (An sRGB canvas's small still is first enlarged by Moda's bitmap sizing, on its
            // sRGB bytes, which moves the enlarged mix by a code or two.)
            for (image, weight) in [("checker", 0.5f32), ("ramp", (16.5 / 32. - 0.25) / 0.5)] {
                let mut document = canvas(json!({"background": "black",
                    "nodes": [{"type": "path", "d": "M0 0H32V32H0Z", "fill": {"image": image, "fit": "fill"}}]}));
                document["images"] = json!({});
                document["images"][image] = json!({"file": format!("{image}.png")});
                let (png, _) = render(&format!("{image}-{index}"), &document, None)?;
                let mixed = codes([if space.is_linear() { encode(weight) } else { weight }; 3]);
                assert!(near(&png[centre..][..4], mixed, 4), "{name} resampling {image}: {:?} for {mixed:?}", &png[centre..][..4]);
            }
            // A canvas outside sRGB takes an image's decoded texels. A texel's colour survives low coverage:
            // grey 128 at alpha 1/255 over black is that grey's light at that coverage, where its 8-bit
            // associated byte would read as white. And a mip level counts every texel of an odd extent: black,
            // black and white drawn one pixel wide are a third white.
            if space.is_linear() {
                let mut document = canvas(json!({"background": "black", "nodes": [{"type": "path", "d": "M0 0H32V32H0Z", "fill": {"image": "faint", "fit": "fill"}}]}));
                document["images"] = json!({"faint": {"file": "faint.png"}});
                let (png, _) = render(&format!("faint-{index}"), &document, None)?;
                let faint = codes([encode(decode(128. / 255.) / 255.); 3]);
                assert!(near(&png[centre..][..4], faint, 1), "{name} low coverage: {:?} for {faint:?}", &png[centre..][..4]);
            }
            if space != S::Srgb {
                let mut document = canvas(json!({"background": "black", "nodes": [{"type": "path", "d": "M16 0H17V32H16Z", "fill": {"image": "third", "fit": "fill"}}]}));
                document["images"] = json!({"third": {"file": "third.png"}});
                let (png, _) = render(&format!("third-{index}"), &document, None)?;
                let third = codes([if space.is_linear() { encode(1. / 3.) } else { 1. / 3. }; 3]);
                assert!(near(&png[centre..][..4], third, 4), "{name} odd extent: {:?} for {third:?}", &png[centre..][..4]);
            }
            // The image graph works in the working encoding: half of an sRGB canvas's code values, half of a
            // linear canvas's light.
            if space == S::Srgb || space == S::LinearRec709 {
                let mut document = canvas(json!({"background": "rgb(128, 64, 32)", "nodes": [], "materials": {"half": {"program": "half"}},
                    "programs": {"half": {"source": "import vork; public struct Inputs {}; public float4 composite(CompositeContext ctx, Inputs inputs) { float4 c = compositor_sample(ctx.uv); return float4(c.rgb * 0.5, c.a); }"}}}));
                document["composition"]["compositor"] = json!(["half"]);
                let (png, _) = render(&format!("graph-{index}"), &document, None)?;
                let halved = [128f32, 64., 32.].map(|c| c / 255.).map(|c| if space == S::Srgb { c * 0.5 } else { encode(decode(c) * 0.5) });
                assert!(near(&png[centre..][..4], codes(halved), 1), "{name} graph: {:?} for {:?}", &png[centre..][..4], codes(halved));
            }
            // A world's picture is its view's sRGB code values, converted like an image: opaque, it is the same
            // picture in every working space (within the world's own dither).
            let document = canvas(json!({"materials": {"fill": {"program": "fill"}},
                "programs": {"fill": {"source": "import vork; public struct Inputs {}; public float4 composite(CompositeContext ctx, Inputs inputs) { return float4(.5, .25, .125, 1.); }"}},
                "nodes": [{"name": "shot", "composition": {"space": "3d", "compositor": ["fill"], "view": {"program": "std/standard", "inputs": {}}},
                    "children": [{"type": "camera", "name": "cam", "translation": [0, 0, 5]}]}]}));
            let (png, _) = render(&format!("world-{index}"), &document, None)?;
            let world = codes([0.5f32, 0.25, 0.125].map(encode));
            assert!(near(&png[centre..][..4], world, 3), "{name} world: {:?} for {world:?}", &png[centre..][..4]);
            // A luminance mask is the luminance of the mask's picture: black under half-covering white is
            // code 0.5 where the canvas blends sRGB code values, and half the light, code 0.735, where it
            // blends linear light. The masked white then shows through that much, blended the same way.
            if space == S::Srgb || space == S::LinearRec709 {
                let document = canvas(json!({"background": "black", "nodes": [
                    {"type": "path", "d": "M0 0H32V32H0Z", "fill": "white", "mask": "cut"},
                    {"name": "cut", "type": "path", "d": "M12 -20H44V52H12Z", "fill": "black", "stroke": "white", "stroke-width": 16, "stroke-opacity": 0.5}]}));
                let (png, _) = render(&format!("mask-{index}"), &document, None)?;
                let through = if space == S::Srgb { 0.5 } else { encode(encode(0.5)) };
                assert!(near(&png[centre..][..4], codes([through; 3]), 4), "{name} mask: {:?} for {:?}", &png[centre..][..4], codes([through; 3]));
            }
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    /// What a world that reads a canvas takes: the canvas's picture after its view, as sRGB code values, from
    /// any working space. An sRGB canvas's drawn picture is that picture; another encoding's passes its view.
    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn a_reader_takes_a_canvas_as_srgb_code_values() -> Result<()> {
        use v2::WorkingColorSpace as S;
        let renderer = Renderer::new()?;
        let alpha = 128f32 / 255.;
        for (name, space) in [("sRGB", S::Srgb), ("Display P3", S::DisplayP3), ("Linear Rec.709", S::LinearRec709),
            ("Linear Rec.2020", S::LinearRec2020), ("ACEScg", S::ACEScg)] {
            let scene = Scene::from_json(&serde_json::to_vec(&json!({"version": 2, "composition": {"space": "2d", "color_space": name},
                "render": {"resolution": [32, 32], "background": "blue"},
                "nodes": [{"type": "path", "d": "M0 0H32V32H0Z", "fill": "#ff000080"}]}))?)?;
            let document = Document::new(&scene, Path::new("."))?;
            document.install_images()?;
            let engine = crate::canvas_draw::Engine::new_picture(&renderer, document.float(), document.working())?;
            let pictures = Pictures::new(&renderer, &document, Path::new("."), true)?;
            let texture = document.draw(&engine, &pictures, &renderer, &vork_time::Request::Numeric(0.), None)?;
            let at = (16 * 32 + 16) * 4;
            let pixel: [f32; 4] = if texture.format() == wgpu::TextureFormat::Rgba16Float {
                let texels = moda_engine::readback::read_texture_rgba16f(&renderer.device, &renderer.queue, &texture, 32, 32)?;
                std::array::from_fn(|c| texels[at + c].to_f32())
            } else {
                let texels = moda_engine::readback::read_texture_rgba(&renderer.device, &renderer.queue, &texture, 32, 32)?;
                std::array::from_fn(|c| f32::from(texels[at + c]) / 255.)
            };
            // Only an sRGB canvas with the default view hands over its drawn 8-bit picture.
            assert_eq!(texture.format() == wgpu::TextureFormat::Rgba8Unorm, space == S::Srgb, "{name}");
            let (red, blue) = (S::Srgb.convert_rgb(space, [1., 0., 0.]), S::Srgb.convert_rgb(space, [0., 0., 1.]));
            let blended: [f32; 3] = std::array::from_fn(|i| alpha * red[i] + (1. - alpha) * blue[i]);
            let expected = space.convert_rgb(S::Srgb, blended);
            assert!(pixel[3] == 1. && pixel[..3].iter().zip(expected).all(|(a, b)| (a - b).abs() < 0.01), "{name}: {pixel:?} for {expected:?}");
        }
        Ok(())
    }

    /// A default canvas is its 8-bit picture copied as it is. A canvas with an authored view or a world in it
    /// keeps a float picture, finished once at the 8-bit output by its view stage. Neither is dithered: a
    /// canvas's flat colour stays flat, and only a world's own picture carries dither.
    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn default_canvases_are_copied_and_float_canvases_are_finished_once() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-canvas-float-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let render = |name: &str, composition: Value, extra: Value| -> Result<Vec<u8>> {
            let mut document = json!({"version": 2, "composition": composition,
                "render": {"resolution": [32, 32], "background": "rgb(128, 64, 32)"}, "nodes": []});
            for (field, value) in extra.as_object().expect("fields") { document[field.as_str()] = value.clone(); }
            let scene = root.join(format!("{name}.json"));
            std::fs::write(&scene, serde_json::to_vec(&document)?)?;
            let out = root.join(format!("{name}.png"));
            drop(crate::shot::Shot { scene, out: vec![out.clone().into()], ..Default::default() }.render()?);
            Ok(image::open(&out)?.to_rgba8().into_raw())
        };
        let colour = [128u8, 64, 32, 255];
        let canvas = json!({"space": "2d"});
        let plain = render("plain", canvas.clone(), json!({}))?;
        assert!(plain.chunks_exact(4).all(|p| p == colour), "a default canvas is copied as it is: {:?}", &plain[..4]);
        // std/standard at its defaults is the identity on the canvas's encoding: the same colour through the
        // float picture and the view stage, on every pixel. The stage adds no dither to a canvas.
        let identity = render("identity", json!({"space": "2d", "view": {"program": "std/standard", "inputs": {}}}), json!({}))?;
        assert!(identity.chunks_exact(4).all(|p| p == colour), "{:?}", &identity[..4]);
        // One stop up, in linear light, and still one flat colour.
        let decode = vork_scene::v2::srgb_to_linear_f64;
        let encode = vork_scene::v2::linear_to_srgb_f64;
        let lifted = [128., 64., 32.].map(|c: f64| (encode(2. * decode(c / 255.)).clamp(0., 1.) * 255.).round() as u8);
        let viewed = render("lifted", json!({"space": "2d", "view": {"program": "std/standard", "inputs": {"exposure": 1}}}), json!({}))?;
        assert!(viewed[3] == 255 && viewed[..3].iter().zip(&lifted).all(|(a, b)| a.abs_diff(*b) <= 1), "{:?} for {lifted:?}", &viewed[..4]);
        assert!(viewed.chunks_exact(4).all(|p| p == &viewed[..4]), "a viewed flat colour stays flat");
        // A view result that cannot be used refuses the frame, as a world's does.
        let broken = render("broken", json!({"space": "2d", "view": {"program": "broken"}}), json!({"programs": {"broken": {"source":
            "struct Inputs {}; import std.view; ViewResult view(ViewContext ctx, Inputs i) {return finish_view(float3(1./(ctx.color.x-ctx.color.x)),ctx,1.);}"}}}));
        let error = format!("{:#}", broken.err().context("a non-finite canvas view rendered")?);
        assert!(error.contains("view returned a non-finite colour"), "{error}");
        // A float picture keeps a translucent pixel's straight colour: it is unassociated from float values,
        // where an 8-bit picture has only the rounded associated bytes (128 * 0.02 is 3 of 255, or 153 back).
        let faint = render("faint", json!({"space": "2d", "view": {"program": "std/standard", "inputs": {}}}), json!({
            "render": {"resolution": [32, 32], "background": "transparent"},
            "nodes": [{"type": "path", "d": "M0 0H32V32H0Z", "fill": "rgb(128, 64, 32)", "opacity": 0.02}]}))?;
        let centre = &faint[(16 * 32 + 16) * 4..][..4];
        assert!(centre[3] == 5 && centre[..3].iter().zip(&colour[..3]).all(|(a, b)| a.abs_diff(*b) <= 1), "{centre:?}");
        // A world makes its canvas float without a view: the stage finishes the picture as it is. The
        // canvas's own colour beside the world (the triangle is up and right of the centre) stays exact.
        let world = json!({
            "buffers": {"p": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}},
            "geometry": {"g": {"attributes": {"POSITION": "p"}}},
            "nodes": [{"name": "shot", "composition": {"space": "3d"}, "children": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 5]}, {"type": "mesh", "name": "tri", "geometry": "g"}]}]});
        let still = render("world", canvas.clone(), world.clone())?;
        assert_eq!(still, render("world-again", canvas, world)?);
        assert_eq!(still[31 * 32 * 4..][..4], colour, "the canvas's own colour beside a world");
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU, pinned Slang and video encoder"]
    fn canvas_renders_between_encoder_handoff_and_ring_release() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-canvas-overlap-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let scene = root.join("scene.json");
        std::fs::write(&scene, serde_json::to_vec(&json!({
            "version": 2, "composition": {"space": "2d"},
            "render": {"resolution": [192, 108], "fps": 30, "duration": 0.3, "background": "white"},
            "nodes": []
        }))?)?;
        FRAME_EVENTS.with_borrow_mut(|events| *events = Some(Vec::new()));
        let result = crate::shot::Shot { scene, out: vec![root.join("movie.mp4").into()], ..Default::default() }.render();
        let events = FRAME_EVENTS.with_borrow_mut(|events| events.take().unwrap());
        let shot = result?;
        assert_eq!(shot.report["frames"], 9);
        for (end, &(event, frame)) in events.iter().enumerate().filter(|(_, (event, _))| *event == "release") {
            assert_eq!(event, "release");
            let start = events.iter().position(|e| *e == ("push", frame)).expect("release follows handoff");
            assert!(events[start + 1..end].iter().any(|&(event, next)| event == "draw" && next > frame),
                "encoder frame {frame} had no rendering to overlap before release: {events:?}");
        }
        assert!(events.iter().any(|&(event, _)| event == "release"), "exercise ring reuse");
        if cfg!(target_os = "macos") {
            // Handoff must arm GPU completion before host acceptance/readback.
            // Three submissions can occupy the existing ring before the first collection.
            let first_collect = events.iter().position(|e| *e == ("collect", 0)).unwrap();
            for frame in 0..crate::constants::FRAMES_IN_FLIGHT {
                assert!(events[..first_collect].contains(&("draw", frame)), "ring did not fill: {events:?}");
            }
            for frame in 0..9 {
                let push = events.iter().position(|e| *e == ("push", frame)).unwrap();
                let collect = events.iter().position(|e| *e == ("collect", frame)).unwrap();
                assert!(push < collect, "frame {frame} waited for readback before handoff: {events:?}");
            }
        } else {
            for (at, &(_, frame)) in events.iter().enumerate().filter(|(_, (event, frame))| *event == "push" && frame + 1 < 9) {
                assert!(events[..at].contains(&("draw", frame + 1)), "frame {frame} was accepted before frame {} was drawn: {events:?}", frame + 1);
            }
        }
        drop(shot);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    fn document(nodes: Value, animation: Value) -> Document {
        let scene = Scene::from_json(&serde_json::to_vec(&json!({
            "version": 2, "composition": {"space": "2d"},
            "render": {"resolution": [100, 100]}, "nodes": nodes, "animation": animation
        })).unwrap()).unwrap();
        Document::new(&scene, Path::new(".")).unwrap()
    }

    fn drawing(document: &Document) -> Value {
        let frame = document.snapshot(&vork_time::Request::Numeric(0.)).unwrap();
        let nodes: Vec<_> = document.items.iter().map(|item| &item.node).collect();
        crate::canvas_draw::document(&document.page, &nodes, &frame.values).unwrap()
    }

    #[test]
    fn weighted_path_colours_start_from_authored_paint() {
        for field in ["fill", "stroke"] {
            for additive in [false, true] {
                let doc = document(json!([{"name":"p", "type":"path", "d":"M0 0H100V100H0Z",
                    "fill":"red", "stroke":"red"}]), json!([{"weight":0.5, "blend": if additive {"combine"} else {"replace"},
                    "tracks":[{"path":["nodes","p",field], "keys":[[0,[0,0,1,1]],[1,[0,1,0,1]]]}]}]));
                let frame = doc.snapshot(&vork_time::Request::Numeric(0.)).unwrap();
                let path = frame.values[0].path.unwrap();
                let colour = if field == "fill" { path.fill } else { path.stroke };
                assert_eq!(colour, Some([if additive {1.} else {0.5}, 0., 0.5, 1.]), "{field}, additive={additive}");
            }
        }
    }

    #[test]
    fn clip_sources_keep_their_own_clip() {
        for group in [false, true] {
            let mut outer = json!({"name":"outer", "type":"path", "d":"M0 0H100V100H0Z", "clip-path":"inner"});
            if group {
                outer = json!({"name":"outer", "clip-path":"inner", "children":[
                    {"type":"path", "d":"M0 0H100V100H0Z"}]});
            }
            let doc = document(json!([
                {"name":"picture", "type":"path", "d":"M0 0H100V100H0Z", "fill":"red", "clip-path":"outer"},
                outer, {"name":"inner", "type":"path", "d":"M0 0H50V100H0Z"}
            ]), json!([]));
            let drawing = drawing(&doc);
            let masks = drawing["nodes"].as_array().unwrap().iter().filter(|node| node.get("clipMaskNodeId").is_some()).count();
            assert_eq!(masks, 2, "clip source group={group}: {drawing}");
        }
    }

    /// The canvas's working encoding reaches Moda's planner with the page, and the nodes it writes are the
    /// same in every encoding: Moda plans a luminance mask by the encoding its engine blends in.
    #[test]
    fn a_canvas_document_is_the_same_in_every_working_space() {
        let document = |space: &str| {
            let scene = Scene::from_json(&serde_json::to_vec(&json!({
                "version": 2, "composition": {"space": "2d", "color_space": space}, "render": {"resolution": [100, 100]},
                "nodes": [{"name":"picture", "type":"path", "d":"M0 0H100V100H0Z", "fill":"white", "mask":"cut"},
                    {"name":"cut", "type":"path", "d":"M0 0H50V100H0Z", "fill":"black", "stroke":"white", "stroke-opacity":0.5}]
            })).unwrap()).unwrap();
            Document::new(&scene, Path::new(".")).unwrap()
        };
        let srgb = document("sRGB");
        assert!(srgb.page.working.is_none());
        for space in ["Display P3", "Linear Rec.709", "Linear Rec.2020", "ACEScg"] {
            let other = document(space);
            assert_eq!(drawing(&other), drawing(&srgb), "{space}");
            let working = other.page.working.expect("a working colour");
            // Authored sRGB white is white in every encoding, and the two conversions invert each other.
            let white = working.from_srgb.apply([1., 1., 1.]);
            assert!(white.iter().all(|c| (c - 1.).abs() < 1e-5), "{space}: {white:?}");
            let back = working.to_srgb.apply(working.from_srgb.apply([0.75, 0.25, 0.5]));
            for (a, b) in back.into_iter().zip([0.75, 0.25, 0.5]) { assert!((a - b).abs() < 1e-4, "{space}: {back:?}"); }
            assert_eq!(working.from_srgb.steps().2, !other.working().is_linear(), "{space}");
        }
    }

    #[test]
    fn masked_group_blends_its_whole_picture() {
        let doc = document(json!([
            {"name":"picture","mask":"cut","mix-blend-mode":"hue","isolation":"isolate","children":[
                {"type":"path","d":"M0 0H100V100H0Z","fill":"red"},
                {"type":"path","d":"M0 0H50V100H0Z","fill":"blue"}]},
            {"name":"cut","type":"path","d":"M0 0H100V100H0Z","fill":"black","mask-type":"alpha"}
        ]), json!([]));
        let picture = drawing(&doc);
        let nodes = picture["nodes"].as_array().unwrap();
        let outer = nodes.iter().find(|n| n["id"] == "n0").unwrap();
        assert_eq!(outer["blendMode"], "hue");
        assert_eq!(outer["isolation"], "isolate");
        assert_eq!(outer["children"], json!(["n0.alpha-group"]));
        assert_eq!(nodes.iter().filter(|n| n.get("blendMode").is_some_and(|mode| mode != "normal")).count(), 1);
        assert!(nodes.iter().any(|n| n["maskType"] == "alpha"));
    }

    #[test]
    #[ignore = "requires the Vulkan wait-injection layer and a GPU"]
    fn hosted_canvas_readback_completes_after_nine_healthy_probes() -> Result<()> {
        hosted_canvas_readback_wait("inject-wait-slow", false)
    }

    #[test]
    #[ignore = "requires the Vulkan wait-injection layer and a GPU"]
    fn hosted_canvas_readback_expires_at_completion_deadline() -> Result<()> {
        hosted_canvas_readback_wait("inject-wait-pending", true)
    }

    fn hosted_canvas_readback_wait(injection: &str, expires: bool) -> Result<()> {
        let renderer = crate::test_renderer()?;
        let texture = renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("canvas readback timeout test"),
            size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let read = || moda_engine::readback::read_texture_rgba(&renderer.device, &renderer.queue, &texture, 4, 4);
        std::fs::File::create(injection)?;
        let start = std::time::Instant::now();
        let result = read();
        let elapsed = start.elapsed();
        if std::path::Path::new(injection).exists() {
            std::fs::remove_file(injection)?;
        }
        eprintln!("{injection}: hosted readback waited {elapsed:?}");
        if expires {
            let error = result.expect_err("hosted readback must expire at the completion deadline");
            assert!(matches!(error.downcast_ref::<wgpu::PollError>(), Some(wgpu::PollError::Timeout)), "{error:#}");
            assert!(elapsed >= std::time::Duration::from_secs(30), "{elapsed:?}");
        } else {
            assert_eq!(result?.len(), 4 * 4 * 4);
            assert!(elapsed >= std::time::Duration::from_secs(9), "{elapsed:?}");
        }
        assert_eq!(read()?.len(), 4 * 4 * 4);
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn luminance_mask_does_not_paint_referenced_definitions() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let doc = document(json!([
            {"name":"picture", "type":"path", "d":"M0 0H100V100H0Z", "fill":"red", "mask":"mask-group"},
            {"name":"mask-group", "children":[
                {"type":"path", "d":"M0 0H40V100H0Z", "fill":"white", "clip-path":"cut"},
                {"name":"cut", "type":"path", "d":"M20 0H80V100H20Z", "fill":"white"}
            ]}
        ]), json!([]));
        let engine = crate::canvas_draw::Engine::new_picture(&renderer, false, doc.working())?;
        let frame = doc.snapshot(&vork_time::Request::Numeric(0.))?;
        let texture = engine.render_to_texture(&doc.plan_snapshot(&frame, &[])?)?;
        let [width, height] = doc.page.size;
        let rgba = moda_engine::readback::read_texture_rgba(&renderer.device, &renderer.queue, &texture, width, height)?;
        let pixel = |x| {
            let offset = ((height / 2 * width + x) * 4) as usize;
            &rgba[offset..offset + 4]
        };
        assert_eq!(pixel(10), [0, 0, 0, 0], "outside the clip");
        assert_eq!(pixel(30), [255, 0, 0, 255], "mask paint inside the clip");
        assert_eq!(pixel(60), [0, 0, 0, 0], "only the clip definition covers this pixel");
        Ok(())
    }
}

#[cfg(test)]
#[path = "canvas_retained_tests.rs"]
mod retained_tests;

#[cfg(test)]
#[path = "canvas_style_tests.rs"]
mod style_tests;

#[cfg(test)]
#[path = "canvas_nesting_tests.rs"]
mod nesting_tests;
