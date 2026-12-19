//! Compile painter order and texture residence before submitting any drawing.
//! The plan contains only indices and descriptors. Current transforms, mask
//! pointers, bindings and textures always come from the current frame.
use super::*;
use crate::scratch::TexKey;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Step {
    Span(usize, usize),
    World(usize),
    Output(usize),
}

#[derive(Default, PartialEq)]
struct SpanStorage {
    inputs: Vec<usize>,
    temporary: u64,
    region_delta: i64,
    slots: HashMap<TexKey, (usize, u64)>,
}

#[derive(Default, PartialEq)]
struct Layout {
    owner: usize,
    output: u64,
    copy_bytes: u64,
    attachments: u64,
    stages: Vec<u64>,
    spans: Vec<SpanStorage>,
}

#[derive(PartialEq)]
struct Frame {
    pages: Vec<Layout>,
    outputs: Vec<usize>,
}

fn copy_layout(size: [u32; 2], format: wgpu::TextureFormat) -> (u64, u64) {
    let row = picture_bytes([size[0], 1], format).next_multiple_of(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));
    (row, row * u64::from(size[1]))
}

fn picture_bytes(size: [u32; 2], format: wgpu::TextureFormat) -> u64 {
    u64::from(size[0]) * u64::from(size[1]) * u64::from(format.block_copy_size(None).unwrap_or(4))
}

/// Depth from an earlier span is dead if every later test is in front of
/// every previous write. Use the actual packed depth and the stroke offset,
/// including the two-unit separation guaranteed on both depth attachment representations.
/// Unknown draws keep the attachment.
pub(super) fn depth_crosses_spans(spans: &[Span]) -> bool {
    if spans.len() < 2 {
        return false;
    }
    let mut nearest_write = 1.0f64;
    for span in spans {
        let mut nearest = nearest_write;
        for item in span.coverage.ordered_items() {
            let (depth, writes) = match item {
                DrawItem::Body { phase, instance, paint, .. } => {
                    let d = match paint {
                        crate::seams::BodyPaint::Gradient(g) => g.path_info[2],
                        crate::seams::BodyPaint::Pattern(p) => p.instance.path_info[3],
                        _ => instance.path_info[3],
                    };
                    (d, *phase == Phase::Opaque)
                }
                DrawItem::SolidShapeSdf { phase, instance, .. } => (instance.dimensions[2], *phase == Phase::Opaque),
                DrawItem::GradientShapeSdf { phase, instance, .. } => (instance.dimensions[2], *phase == Phase::Opaque),
                DrawItem::Vacant => continue,
                _ => return true,
            };
            let far = f64::from(depth);
            if !far.is_finite() || far + 2.0 * crate::depth::DEPTH_UNIT >= nearest_write {
                return true;
            }
            if writes {
                nearest = nearest.min(far + crate::depth::stroke_depth_offset());
            }
        }
        nearest_write = nearest;
    }
    false
}

fn allocation(engine: &Engine, size: [u32; 2], format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> u64 {
    engine.scratch.texture_price(&engine.gpu.device, TexKey::capture(size[0], size[1], 1, 1, format, usage))
}

/// Price raster-local pictures with the same projection and texel placement as
/// the drawing code. Open blend regions survive a span, while the two spare
/// snapshots and the mask draws belong only to this instruction.
fn coverage_storage(
    engine: &Engine,
    coverage: &CoveragePlan,
    regions: &mut Vec<u64>,
) -> Result<(u64, i64)> {
    use crate::effects::mask::{
        coverage_layout, device_coverage_budget, CoverageRequest,
    };
    use crate::seams::{BackdropOp, CoverageSource};
    use wgpu::TextureUsages as U;
    let device = &engine.gpu.device;
    let width = coverage.width_px;
    let height = coverage.height_px;
    let masks = if coverage.masks.is_empty() {
        0
    } else {
        let max = device.limits().max_texture_dimension_2d;
        let region = coverage.region_viewport.filter(|r| {
            r.raster_w <= max
                && r.raster_h <= max
                && r.shift_x <= max.saturating_mul(2)
                && r.shift_y <= max.saturating_mul(2)
        });
        let (words, viewport, projection) = frame_projection(coverage, None, region, width, height);
        let scale = (f64::from(words[0]).abs() * f64::from(viewport[2]))
            .max(f64::from(words[5]).abs() * f64::from(viewport[3]))
            * 0.5;
        let (white, placements) = coverage_layout(
            &coverage.masks,
            scale,
            words[16..20].try_into().unwrap(),
            projection,
            max,
        )?;
        let inputs: Vec<_> = placements.into_iter().zip(white).zip(coverage.masks.iter())
            .filter_map(|((p, white), m)| (!white).then(|| CoverageRequest::new(p, m)))
            .collect();
        // Graph layout prices potential draws before choosing a schedule or
        // resolving retained hits. Only the executor admits uncached tiles
        // against the headroom available when their commands actually run.
        device_coverage_budget(&inputs, device, &engine.scratch, None, engine.gpu.sample_counts.masks())?.bytes
    };
    let before: u64 = regions.iter().sum();
    let mut open = before;
    let mut peak = before;
    let (mut spare_backdrop, mut spare_source) = (0, 0);
    let mut effects = 0;
    for item in coverage.ordered_items() {
        let DrawItem::BackdropSplit(split) = item else { continue };
        let [x, y, w, h] = split.region_px;
        let size = [w.min(width.saturating_sub(x)), h.min(height.saturating_sub(y))];
        if size.contains(&0) {
            continue;
        }
        let usage = U::TEXTURE_BINDING | U::COPY_DST;
        match split.op {
            BackdropOp::BlendBegin | BackdropOp::GroupBegin => {
                let bytes = allocation(engine, size, engine.frame_format, usage);
                regions.push(bytes);
                open += bytes;
                spare_backdrop = 0;
            }
            BackdropOp::BlendEnd { .. } | BackdropOp::StackEnd { .. } => {
                if let Some(bytes) = regions.pop() {
                    // The preceding spare backdrop is still held while copying the source.
                    peak = peak.max(open + spare_backdrop + bytes);
                    open -= bytes;
                    spare_backdrop = bytes;
                    spare_source = bytes;
                }
            }
            _ => {
                // One working/spare pair per effect in this encoder. Geometry
                // coverage adds a sharp mask and glass may blur its shaping field.
                let geometry = matches!(split.coverage, CoverageSource::Geometry(_));
                let field = geometry
                    && matches!(split.op, BackdropOp::Glass { refraction_px, dispersion_px, light_intensity, .. }
                    if refraction_px > 0.25 || dispersion_px > 1e-4 || light_intensity > 1e-4);
                let textures = 2 + u64::from(geometry) + 2 * u64::from(field);
                effects += textures * allocation(engine, size, engine.frame_format, usage | U::RENDER_ATTACHMENT);
            }
        }
        peak = peak.max(open + spare_backdrop + spare_source);
    }
    Ok((masks + effects + peak - before, open as i64 - before as i64))
}

fn needs_stroke_checks(coverage: &CoveragePlan) -> bool {
    coverage.items.iter().any(|item| matches!(item,
        DrawItem::Body { phase: Phase::Transparent, paint: BodyPaint::Program(body), geometry, .. }
            if body.stroke && geometry.vertex_count > geometry.fill_vertices()
    )) || coverage.masks.iter().flat_map(|mask| mask.draws.iter()).any(|draw| matches!(&draw.paint,
        crate::seams::MaskPaint::Program { body, .. } if body.stroke && draw.count != 0
    ))
}

impl PictureGraph {
    /// A split pass needs its own resolved target between spans. Fuse painter
    /// spans if the additional borrowed inputs fit in that target's footprint.
    /// This also fuses any number of repeated reads of one picture.
    fn fuse_spans(&mut self, host: &impl PictureHost) {
        let sizes: Vec<_> = self
            .pages
            .iter()
            .enumerate()
            .map(|(id, p)| {
                if id < self.scopes {
                    let (size, format, _) = host.output(id);
                    picture_bytes(size, format)
                } else {
                    let p = p.as_ref().unwrap();
                    let c = &p.spans[0].coverage;
                    let format = if p.tiled.is_some() {
                        wgpu::TextureFormat::Rgba16Float
                    } else {
                        host.engine(p.scope).frame_format
                    };
                    picture_bytes([c.width_px, c.height_px], format)
                }
            })
            .collect();
        for page in self.pages.iter_mut().flatten() {
            let Some(whole) = page.whole.take() else { continue };
            let mut all = BTreeSet::new();
            let largest = page
                .spans
                .iter()
                .map(|s| {
                    let inputs: BTreeSet<_> = s.reads.iter().map(|r| r.0).collect();
                    all.extend(inputs.iter().copied());
                    inputs.iter().map(|&i| sizes[i]).sum::<u64>()
                })
                .max()
                .unwrap();
            let additional = all.iter().map(|&i| sizes[i]).sum::<u64>() - largest;
            let target = picture_bytes([whole.width_px, whole.height_px], host.engine(page.scope).frame_format);
            if additional <= target {
                let coverage = whole.painter_span(whole.ordered_items().cloned().collect());
                let reads = page.spans.drain(..).flat_map(|s| s.reads).collect();
                page.spans.push(Span { coverage, reads });
            }
        }
    }

    fn layout(&self, host: &impl PictureHost, outputs: &[usize]) -> Result<Frame> {
        let mut owners = HashMap::new();
        let mut layouts = Vec::with_capacity(self.pages.len());
        let published =
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        for (id, page) in self.pages.iter().enumerate() {
            let Some(page) = page else {
                let (size, format, _) = host.output(id);
                let copy_bytes = copy_layout(size, format).1.min(host.engine(id).gpu.device.limits().max_buffer_size);
                layouts.push(Layout {
                    output: allocation(host.engine(id), size, format, published),
                    copy_bytes,
                    ..Default::default()
                });
                continue;
            };
            let engine = host.engine(page.scope);
            let owner = *owners.entry(engine as *const Engine).or_insert(page.scope);
            let mut layout = Layout { owner, ..Default::default() };
            let paint = &page.spans[0].coverage;
            let size = [paint.width_px, paint.height_px];
            let color = engine.frame_format;
            let samples = engine.frame_sample_count(paint.sample_count);
            let render = wgpu::TextureUsages::RENDER_ATTACHMENT;
            let resolved = render | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING;
            let tiled = page.tiled.as_ref();
            let sizes = tiled.map_or_else(|| vec![size], |(tiles, _, _)| tiles.iter().map(|tile| tile.size).collect());
            let mut raster = HashMap::<TexKey, (usize, u64)>::new();
            for &[w, h] in &sizes {
                for (fmt, n, usage) in [(color, 1, resolved), (crate::depth::FORMAT, samples, render)]
                    .into_iter()
                    .chain((samples > 1).then_some((color, samples, render)))
                {
                    let key = TexKey::capture(w, h, 1, n, fmt, usage);
                    let price = engine.scratch.texture_price(&engine.gpu.device, key.clone());
                    let spans = page.spans.len() > 1;
                    let persistent = spans
                        && if fmt == crate::depth::FORMAT {
                            page.keep_depth
                        } else {
                            samples == 1 || n > 1
                        };
                    if persistent {
                        layout.attachments += price;
                    } else {
                        // A tile's resolved color (MSAA) and a dead depth target
                        // can serve the next tile or another painter stream.
                        raster.entry(key).or_insert((1, price));
                    }
                }
            }

            if id < self.scopes {
                layout.stages = host.stage_bytes(id);
            }
            let host_output = id < self.scopes - 1 || !layout.stages.is_empty();
            let (output_size, format, extra) = if host_output {
                host.output(id)
            } else {
                (size, if tiled.is_some() { wgpu::TextureFormat::Rgba16Float } else { color }, None)
            };
            let capture_usage = if tiled.is_some() { resolved | wgpu::TextureUsages::COPY_DST } else { resolved };
            layout.output =
                allocation(engine, output_size, format, if host_output { published } else { capture_usage });
            let extra = extra.map_or(0, |f| allocation(engine, output_size, f, published));
            layout.copy_bytes = copy_layout(output_size, format).1.min(engine.gpu.device.limits().max_buffer_size);
            let mut regions = vec![Vec::new(); tiled.map_or(1, |(tiles, _, _)| tiles.len())];
            for (index, span) in page.spans.iter().enumerate() {
                let mut storage = SpanStorage::default();
                if !span.coverage.masks.is_empty()
                    || span.coverage.items.iter().any(|item| matches!(item, DrawItem::BackdropSplit(_)))
                {
                    // Tiles submit in order. Only their open regions coexist.
                    for (tile, stack) in regions.iter_mut().enumerate() {
                        let mut projected;
                        let coverage = if let Some((tiles, scale, _)) = tiled {
                            projected = span.coverage.clone();
                            tiles[tile].project(&mut projected, *scale);
                            &projected
                        } else {
                            &span.coverage
                        };
                        let (temporary, delta) = coverage_storage(engine, coverage, stack)?;
                        storage.temporary = storage
                            .temporary
                            .max(temporary.saturating_add_signed(storage.region_delta));
                        storage.region_delta += delta;
                    }
                }
                for (child, source) in &span.reads {
                    storage.inputs.push(*child);
                    if matches!(source, Source::Picture | Source::MaskSurface)
                        && host.converts_binding(page.scope, *child)
                    {
                        storage.temporary += allocation(
                            engine,
                            host.output(*child).0,
                            wgpu::TextureFormat::Rgba16Float,
                            render | wgpu::TextureUsages::TEXTURE_BINDING,
                        );
                    }
                }
                storage.inputs.sort_unstable();
                storage.inputs.dedup();
                storage.slots.clone_from(&raster);
                // Fresh spans use the page's own sampleable offscreen target.
                // Resumed spans keep their live color while the check runs.
                if index > 0 && needs_stroke_checks(&span.coverage) {
                    for &[width, height] in &sizes {
                        let (marker, msaa) = path_program::stroke_check_attachments(
                            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                            color, samples, false, false,
                        );
                        for desc in marker.into_iter().chain(msaa) {
                            let key = TexKey::from_desc(&desc);
                            storage.slots.entry(key.clone()).or_insert_with(|| {
                                (1, engine.scratch.texture_price(&engine.gpu.device, key))
                            });
                        }
                    }
                }
                // Price only targets of filter draws. Their source pictures
                // already have lifetimes in the publication graph.
                let mut filters = crate::layer_blur::batch::FilterBatch::default();
                for item in &span.coverage.items {
                    let DrawItem::LayerBlurComposite { node_id, group, .. } = item else { continue };
                    let mut mini = crate::layer_blur::exec::build_capture_plan(node_id, group);
                    let raster = group.filters.source_raster.is_some();
                    let offset =
                        if raster { [0, 0] } else { crate::layer_blur::exec::crop_gaussian_source(&mut mini, group) };
                    let format = if raster { wgpu::TextureFormat::Rgba16Float } else { color };
                    let source = FilterSurface::new([mini.width_px, mini.height_px], format);
                    let shape = (!group.coverage.is_empty())
                        .then(|| FilterSurface::new([group.width_px, group.height_px], format));
                    let mut draws = Vec::new();
                    engine.layer_blur_renderer(samples)?.filter_capture(
                        None,
                        &mut draws,
                        &source,
                        group,
                        offset,
                        shape.as_ref(),
                    )?;
                    filters.add(draws);
                }
                for (key, count) in filters.requests() {
                    let price = engine.scratch.texture_price(&engine.gpu.device, key.clone());
                    storage.slots.entry(key).or_insert((0, price)).0 += count;
                }
                if index + 1 == page.spans.len() {
                    storage.temporary += extra;
                    if tiled.is_some() && host_output {
                        storage.temporary += allocation(engine, size, wgpu::TextureFormat::Rgba16Float, capture_usage);
                    }
                }
                layout.spans.push(storage);
            }
            layouts.push(layout);
        }
        Ok(Frame { pages: layouts, outputs: outputs.to_vec() })
    }
}

impl Frame {
    /// Depth-first numbering breaks ties in favour of finishing a subtree.
    /// A ready consumer precedes independent sources, so any number of pages
    /// can take the same piece as soon as their painter prefixes allow it.
    fn order(&self, limit: u64) -> (Vec<Step>, u64, u64) {
        struct Node {
            step: Step,
            users: Vec<usize>,
            waiting: usize,
            reads_picture: bool,
        }
        fn add(nodes: &mut Vec<Node>, step: Step, mut deps: Vec<usize>, reads_picture: bool) -> usize {
            deps.sort_unstable();
            deps.dedup();
            let id = nodes.len();
            for &dep in &deps {
                nodes[dep].users.push(id);
            }
            nodes.push(Node { step, users: Vec::new(), waiting: deps.len(), reads_picture });
            id
        }
        // Within a fork, compute the branch with the greatest temporary space
        // first. Only its completed output then overlaps its siblings' work.
        fn pressure(frame: &Frame, id: usize, peaks: &mut [Option<u64>]) -> u64 {
            if let Some(peak) = peaks[id] {
                return peak;
            }
            let page = &frame.pages[id];
            let mut peak = page.output;
            for (index, span) in page.spans.iter().enumerate() {
                let mut costs: Vec<_> = span
                    .inputs
                    .iter()
                    .map(|&input| {
                        let bytes = frame.pages[input].output;
                        (Reverse(pressure(frame, input, peaks).saturating_sub(bytes)), bytes)
                    })
                    .collect();
                costs.sort_unstable();
                let mut live = 0;
                for (Reverse(work), bytes) in costs {
                    live += bytes;
                    peak = peak.max(live + work);
                }
                let scratch: u64 = span.slots.values().map(|(count, bytes)| *count as u64 * bytes).sum();
                let stages = if index + 1 == page.spans.len() { page.stages.iter().sum() } else { 0u64 };
                peak = peak.max(live + page.output + page.attachments + span.temporary + scratch + stages);
            }
            peaks[id] = Some(peak);
            peak
        }
        fn visit(
            frame: &Frame,
            id: usize,
            peaks: &[Option<u64>],
            last: &mut [Option<usize>],
            nodes: &mut Vec<Node>,
        ) -> usize {
            if let Some(done) = last[id] {
                return done;
            }
            let priority = |child: &usize| Reverse(peaks[*child].unwrap() - frame.pages[*child].output);
            // Finish an expensive subtree before opening this painter's state.
            let page = &frame.pages[id];
            if let Some(&first) = page.spans.iter().flat_map(|s| &s.inputs).min_by_key(|c| priority(c)) {
                if peaks[first].unwrap() > frame.pages[first].output {
                    visit(frame, first, peaks, last, nodes);
                }
            }
            let mut previous = None;
            for (index, span) in frame.pages[id].spans.iter().enumerate() {
                let mut inputs = span.inputs.clone();
                inputs.sort_by_key(priority);
                let mut deps: Vec<_> =
                    inputs.into_iter().map(|input| visit(frame, input, peaks, last, nodes)).collect();
                deps.extend(previous);
                previous = Some(add(nodes, Step::Span(id, index), deps, !span.inputs.is_empty() || index > 0));
            }
            let done = previous.unwrap_or_else(|| add(nodes, Step::World(id), Vec::new(), false));
            last[id] = Some(done);
            done
        }
        let mut nodes = Vec::new();
        let mut last = vec![None; self.pages.len()];
        let mut peaks = vec![None; self.pages.len()];
        for &id in &self.outputs {
            pressure(self, id, &mut peaks);
            visit(self, id, &peaks, &mut last, &mut nodes);
        }
        // A wide shared fork is useful only while its suspended painters fit.
        // Give contiguous ranges of the page topological order a common priority.
        // Every dependency of a range belongs to that range or an earlier one:
        // draining it before opening the next range cannot stall a producer.
        let mut ranges = vec![0; self.pages.len()];
        let mut bounds = Vec::new();
        for (id, done) in last.iter().enumerate() {
            let Some(done) = done else { continue };
            let page = &self.pages[id];
            let mut open = page.attachments;
            let mut held = open;
            let mut peak = page.output;
            for (index, span) in page.spans.iter().enumerate() {
                let inputs: u64 = span.inputs.iter().map(|&i| self.pages[i].output).sum();
                let scratch: u64 = span.slots.values().map(|&(n, bytes)| n as u64 * bytes).sum();
                let output = if index + 1 == page.spans.len() { page.output + page.stages.iter().sum::<u64>() } else { 0 };
                peak = peak.max(open + inputs + scratch + span.temporary + output);
                open = open.checked_add_signed(span.region_delta).expect("open painter region");
                held = held.max(open);
            }
            bounds.push((*done, id, held, peak.saturating_sub(held)));
        }
        let exports: BTreeSet<_> = self.outputs.iter().copied().collect();
        let output_bytes = exports.iter().map(|&id| self.pages[id].output).sum::<u64>();
        let minimum = output_bytes.max(bounds.iter().map(|&(_, _, held, draw)| held + draw).max().unwrap_or(0));
        let capacity = limit.max(minimum);
        let mut accepted = 0;
        let mut next_capacity = u64::MAX;
        let (mut range, mut held, mut draw) = (0, 0, 0);
        bounds.sort_unstable();
        for (_, id, persistent, temporary) in bounds {
            let demand = held + persistent + temporary.max(draw);
            if demand > capacity {
                next_capacity = next_capacity.min(demand);
                range += 1;
                held = 0;
                draw = 0;
            } else {
                accepted = accepted.max(demand);
            }
            ranges[id] = range;
            held += persistent;
            draw = draw.max(temporary);
        }
        let rank = |node: &Node, id| {
            let page = match node.step {
                Step::World(id) | Step::Span(id, _) | Step::Output(id) => id,
            };
            (Reverse(ranges[page]), node.reads_picture, Reverse(id))
        };
        let mut queue = BinaryHeap::new();
        for (n, node) in nodes.iter().enumerate() {
            if node.waiting == 0 {
                queue.push(rank(node, n));
            }
        }
        let mut order = Vec::with_capacity(nodes.len());
        while let Some((_, _, Reverse(n))) = queue.pop() {
            order.push(nodes[n].step);
            for user in std::mem::take(&mut nodes[n].users) {
                let node = &mut nodes[user];
                node.waiting -= 1;
                if node.waiting == 0 {
                    queue.push(rank(node, user));
                }
            }
        }
        let mut exported = BTreeSet::new();
        for &id in &self.outputs {
            if exported.insert(id) {
                order.push(Step::Output(id));
            }
        }
        (order, next_capacity, if accepted > minimum { accepted } else { 0 })
    }
}

#[derive(Default)]
struct Instruction {
    // Drop GPU storage after this instruction (a later read restores from host).
    spill: Vec<usize>,
    save: Vec<(usize, u64)>,
    restore: Vec<(usize, u64)>,
    release: Vec<usize>,
    slots: Vec<(usize, TexKey, isize)>,
    move_slots: Vec<(usize, usize, TexKey)>,
    stages: Vec<usize>,
    free_stages: Vec<usize>,
}

struct Plan {
    steps: Vec<Step>,
    ops: Vec<Instruction>,
    stage_bytes: Vec<u64>,
    // Output steps can run in topological order. Return textures in caller order.
    peak: u64,
    required: u64,
    limit: u64,
    min_capacity: u64,
    next_capacity: u64,
}

enum Resource {
    Picture(usize),
    Slot(TexKey),
    Stage(usize),
}

struct Lifetime {
    resource: Resource,
    bytes: u64,
    uses: Vec<usize>,
}

impl Plan {
    fn new(frame: &Frame, steps: Vec<Step>, limit: u64) -> Self {
        let n = steps.len();
        let mut plan = Plan {
            ops: (0..n).map(|_| Default::default()).collect(),
            steps,
            stage_bytes: Vec::new(),
            peak: 0,
            required: 0,
            limit,
            min_capacity: 0,
            next_capacity: u64::MAX,
        };
        // A draw, its incoming uploads and its outgoing copies do not occupy
        // scratch at the same time. Give each phase its own liveness point.
        let draw = |pc| 3 * pc + 1;
        let mut fixed = vec![0; 3 * n];
        let mut lifetimes: Vec<_> = frame
            .pages
            .iter()
            .enumerate()
            .map(|(id, p)| Lifetime { resource: Resource::Picture(id), bytes: p.output, uses: Vec::new() })
            .collect();
        let mut slot_ids = HashMap::new();
        let mut attachments = 0;
        for (pc, step) in plan.steps.iter().enumerate() {
            fixed[draw(pc) - 1] = attachments;
            fixed[draw(pc)] = attachments;
            match *step {
                Step::World(id) => lifetimes[id].uses.push(pc),
                Step::Output(id) => {
                    lifetimes[id].uses.push(pc);
                    // The first handoff pins the texture until all outputs can be returned.
                    attachments += lifetimes[id].bytes;
                }
                Step::Span(id, index) => {
                    let page = &frame.pages[id];
                    let span = &page.spans[index];
                    if index == 0 {
                        attachments += page.attachments;
                        fixed[draw(pc)] += page.attachments;
                    }
                    fixed[draw(pc)] += span.temporary;
                    attachments = attachments.checked_add_signed(span.region_delta).expect("open painter region");
                    for &child in &span.inputs {
                        lifetimes[child].uses.push(pc);
                    }
                    for (key, &(count, bytes)) in &span.slots {
                        let ids = slot_ids.entry(key.clone()).or_insert_with(Vec::new);
                        for i in 0..count {
                            if i == ids.len() {
                                ids.push(lifetimes.len());
                                lifetimes.push(Lifetime {
                                    resource: Resource::Slot(key.clone()),
                                    bytes,
                                    uses: Vec::new(),
                                });
                            }
                            lifetimes[ids[i]].uses.push(pc);
                        }
                    }
                    if index + 1 == page.spans.len() {
                        lifetimes[id].uses.push(pc);
                        attachments -= page.attachments;
                    }
                }
            }
            fixed[draw(pc) + 1] = attachments;
        }
        // Rank the bindings within each emitted graph by size. Later groups
        // can borrow the same buffers at different logical extents. Use exact
        // sizes where padding to the shared capacities would raise the
        // largest mandatory draw (e.g. a large stage and a wide named fork).
        let mut mandatory = fixed.clone();
        for life in &lifetimes {
            for &pc in &life.uses { mandatory[draw(pc)] += life.bytes; }
        }
        let mut ranks = Vec::new();
        let mut shared = Vec::<u64>::new();
        let mut ceiling = 0;
        for (pc, step) in plan.steps.iter().enumerate() {
            let Step::Span(id, index) = *step else { continue; };
            let page = &frame.pages[id];
            if index + 1 != page.spans.len() || page.stages.is_empty() { continue; }
            let mut indices: Vec<_> = (0..page.stages.len()).collect();
            indices.sort_unstable_by_key(|&i| (Reverse(page.stages[i]), i));
            shared.resize(shared.len().max(indices.len()), 0);
            for (rank, &i) in indices.iter().enumerate() { shared[rank] = shared[rank].max(page.stages[i]); }
            ceiling = ceiling.max(mandatory[draw(pc)] + page.stages.iter().sum::<u64>());
            ranks.push((pc, id, indices));
        }
        let mut stage_ids = HashMap::new();
        let base = lifetimes.len();
        for (pc, id, indices) in ranks {
            let padded = mandatory[draw(pc)] + shared[..indices.len()].iter().sum::<u64>() <= ceiling;
            plan.ops[pc].stages.resize(indices.len(), 0);
            for (rank, i) in indices.into_iter().enumerate() {
                let bytes = if padded { shared[rank] } else { frame.pages[id].stages[i] };
                let slot = *stage_ids.entry((rank, bytes)).or_insert_with(|| {
                    let slot = plan.stage_bytes.len();
                    plan.stage_bytes.push(bytes);
                    lifetimes.push(Lifetime { resource: Resource::Stage(slot), bytes, uses: Vec::new() });
                    slot
                });
                lifetimes[base + slot].uses.push(pc);
                plan.ops[pc].stages[i] = slot;
            }
        }
        // First charge every mandatory input, output and scratch slot at the
        // instruction that uses it. Only the open intervals between uses compete
        // for the remaining space. An adjacent handoff has no such interval.
        let mut starts = vec![Vec::new(); fixed.len()];
        let mut transfer = vec![0; fixed.len()];
        for (r, life) in lifetimes.iter().enumerate() {
            for &pc in &life.uses {
                fixed[draw(pc)] += life.bytes;
            }
            for pair in life.uses.windows(2) {
                let (first, last) = (draw(pair[0]), draw(pair[1]));
                match life.resource {
                    Resource::Picture(id) => {
                        // All the inputs are held through their draw. Only the
                        // gaps strictly between these handoffs are spillable.
                        let (save, restore) = (first + 1, last - 1);
                        fixed[save] += life.bytes;
                        fixed[restore] += life.bytes;
                        starts[save].push((restore, r));
                        if pair[1] > pair[0] + 1 {
                            let band = frame.pages[id].copy_bytes;
                            transfer[save] = transfer[save].max(band);
                            transfer[restore] = transfer[restore].max(band);
                        }
                    }
                    Resource::Slot(_) | Resource::Stage(_) => starts[first].push((last, r)),
                }
            }
            if let (Resource::Picture(id), Some(&end)) = (&life.resource, life.uses.last()) {
                plan.ops[end].release.push(*id);
            }
            if let (Resource::Stage(rank), Some(&end)) = (&life.resource, life.uses.last()) {
                plan.ops[end].free_stages.push(*rank);
            }
        }
        // Compile residence first without any transfer allocation. If an image
        // must actually leave the GPU, compile its transfer phases too. One
        // staging buffer serves the copies at a cut. Its size is independent
        // of remaining cache space; only the device maximum can split a copy.
        let residence = |fixed: &[u64]| {
            let required = fixed.iter().copied().max().unwrap_or(0);
            let capacity = limit.max(required);
            let mut peak = 0;
            let mut next_capacity = u64::MAX;
            let mut held = BTreeSet::<(usize, usize, usize)>::new();
            let mut bytes = 0;
            let mut gaps = Vec::new();
            for (pc, &mandatory) in fixed.iter().enumerate() {
                while let Some(&(end, start, r)) = held.first() {
                    if end != pc {
                        break;
                    }
                    held.pop_first();
                    bytes -= lifetimes[r].bytes;
                    gaps.push((start, end, r, true));
                }
                while bytes > capacity.saturating_sub(mandatory) {
                    next_capacity = next_capacity.min(mandatory + bytes);
                    // Pictures and scratch have the same allocator. Retain the
                    // backing with the earlier planned use, whatever its owner.
                    let (end, start, r) = held.pop_last().expect("resident gap");
                    bytes -= lifetimes[r].bytes;
                    gaps.push((start, end, r, false));
                }
                peak = peak.max(mandatory + bytes);
                for &(end, r) in &starts[pc] {
                    held.insert((end, pc, r));
                    bytes += lifetimes[r].bytes;
                }
            }
            (gaps, required, peak, next_capacity, if peak > required { peak } else { 0 })
        };
        let mut placement = residence(&fixed);
        if placement.0.iter().any(|&(_, _, r, keep)| !keep && matches!(lifetimes[r].resource, Resource::Picture(_))) {
            let (upper, lower) = (placement.3, placement.4);
            for (mandatory, staging) in fixed.iter_mut().zip(transfer) {
                *mandatory += staging;
            }
            placement = residence(&fixed);
            placement.3 = placement.3.min(upper);
            placement.4 = placement.4.max(lower);
        }
        let (gaps, required, peak, next_capacity, min_capacity) = placement;
        plan.min_capacity = min_capacity;
        plan.required = required;
        plan.peak = peak;
        plan.next_capacity = next_capacity;
        for (start, end, r, keep) in gaps {
            let (start, end) = (start / 3, end / 3);
            match &lifetimes[r].resource {
                Resource::Picture(id) if !keep => {
                    plan.ops[start].spill.push(*id);
                    plan.ops[end].restore.push((*id, frame.pages[*id].copy_bytes));
                }
                Resource::Stage(rank) if !keep => plan.ops[start].free_stages.push(*rank),
                Resource::Slot(key) if keep => {
                    let owner = |pc: usize| match plan.steps[pc] {
                        Step::Span(page, _) => frame.pages[page].owner,
                        _ => unreachable!("only painter spans request scratch"),
                    };
                    let (from, to) = (owner(start), owner(end));
                    if from != to {
                        plan.ops[start].move_slots.push((from, to, key.clone()));
                    }
                    plan.ops[start].slots.push((to, key.clone(), 1));
                    plan.ops[end].slots.push((to, key.clone(), -1));
                }
                _ => {}
            }
        }
        let mut on_host = BTreeSet::new();
        for op in &mut plan.ops {
            for &id in &op.spill {
                if on_host.insert(id) {
                    op.save.push((id, frame.pages[id].copy_bytes));
                }
            }
        }
        plan
    }
}

/// One installed canvas owns its last structural plan. Reading a fresh frame's
/// edges and extents is sufficient to validate it without retaining frame data.
#[derive(Default)]
pub struct PicturePlans {
    last: Option<(Frame, Plan)>,
    root: Option<(Frame, Plan)>,
}

impl PicturePlans {
    /// A snapshot consumer or standalone root has one compositor step. Its
    /// source, output and live stage slots are all mandatory for that step.
    /// Borrowed snapshot pictures stay live through the root recording.
    pub fn root_bytes(engine: &Engine, size: [u32; 2], stages: &[u64], readers: usize) -> u64 {
        use wgpu::TextureUsages as U;
        let published = U::TEXTURE_BINDING | U::COPY_SRC | U::STORAGE_BINDING;
        let picture = allocation(engine, size, wgpu::TextureFormat::Rgba16Float, published);
        let mut bytes = picture.saturating_mul(readers as u64);
        if !stages.is_empty() {
            bytes += stages.iter().sum::<u64>() + picture +
                allocation(engine, size, engine.frame_format, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_SRC);
        }
        bytes
    }

    /// A resident painter or worker supplies an already drawn source. Run its
    /// terminal compositor through the same slot placement as a group finish.
    pub fn root_stages(&mut self, engine: &Engine, size: [u32; 2], stages: &[u64], readers: usize,
        allocate: impl FnMut(u64) -> wgpu::Buffer) -> Vec<wgpu::Buffer> {
        let total = Self::root_bytes(engine, size, stages, readers);
        let output = allocation(engine, size, wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC);
        let span = SpanStorage { temporary: total - output - stages.iter().sum::<u64>(), ..Default::default() };
        let page = Layout { output, stages: stages.to_vec(), spans: vec![span], ..Default::default() };
        let frame = Frame { pages: vec![page], outputs: vec![0] };
        if self.root.as_ref().is_none_or(|(old, _)| *old != frame) {
            // With one draw every binding is mandatory at any capacity.
            let plan = Plan::new(&frame, vec![Step::Span(0, 0), Step::Output(0)], 0);
            self.root = Some((frame, plan));
        }
        let plan = &self.root.as_ref().unwrap().1;
        if crate::prof::on() { let _ = writeln!(std::io::stderr(), "canvas root compositor: {} mandatory bytes", plan.required); }
        plan.bind_stages(0, &mut vec![None; plan.stage_bytes.len()], allocate)
    }

    pub fn draw(
        &mut self,
        graph: &mut PictureGraph,
        host: &impl PictureHost,
        outputs: &[usize],
    ) -> Result<Vec<wgpu::Texture>> {
        if outputs.is_empty() {
            return Ok(Vec::new());
        }
        graph.fuse_spans(host);
        let frame = graph.layout(host, outputs)?;
        // Only reachable leaves need a 3D camera recording. Discover these
        // without materializing a second order on structural cache hits.
        let mut pending = outputs.to_vec();
        let mut seen = vec![false; frame.pages.len()];
        let mut worlds = Vec::new();
        while let Some(id) = pending.pop() {
            if std::mem::replace(&mut seen[id], true) { continue; }
            let page = &frame.pages[id];
            if page.spans.is_empty() { worlds.push(id); }
            for span in &page.spans { pending.extend_from_slice(&span.inputs); }
        }
        worlds.sort_unstable();
        let (resident, missing) = host.world_storage(&worlds)?;
        let reserve = resident + missing;
        let pool = &host.engine(graph.scopes - 1).scratch;
        let room = pool.native_headroom().map_or_else(crate::pixel::pool::TexturePool::budget_from_env,
            |room| room.saturating_add(resident));
        let budget = crate::pixel::pool::TexturePool::configured_budget().map_or(room, |cap| cap.min(room));
        let limit = budget.saturating_sub(reserve);
        // A changed device reading only requires replanning if it crosses the
        // prior planned peak, or can avoid a previously selected spill.
        let reusable = self.last.as_ref().is_some_and(|(prior, plan)| {
            prior == &frame && (limit == plan.limit || (limit >= plan.min_capacity && limit < plan.next_capacity))
        });
        if !reusable {
            // Independent subtrees can reuse the same space. Impose barriers
            // between page ranges only if their actual simultaneous state
            // exceeds the limit and the barriers reduce that working set.
            let mut plan = Plan::new(&frame, frame.order(u64::MAX).0, limit);
            if plan.required > limit {
                let (steps, next_capacity, min_capacity) = frame.order(limit);
                plan.next_capacity = plan.next_capacity.min(next_capacity).min(plan.required);
                plan.min_capacity = plan.min_capacity.max(min_capacity);
                if steps != plan.steps {
                    let mut bounded = Plan::new(&frame, steps, limit);
                    if bounded.required < plan.required {
                        bounded.next_capacity = bounded.next_capacity.min(plan.next_capacity);
                        bounded.min_capacity = bounded.min_capacity.max(plan.min_capacity);
                        plan = bounded;
                    } else {
                        plan.next_capacity = plan.next_capacity.min(bounded.next_capacity);
                        plan.min_capacity = plan.min_capacity.max(bounded.min_capacity);
                    }
                }
            } else {
                plan.min_capacity = plan.min_capacity.max(plan.required);
            }
            self.last = Some((frame, plan));
        }
        let (frame, plan) = self.last.as_mut().unwrap();
        plan.limit = limit;
        plan.draw(frame, graph, host, reserve, budget)
    }
}

struct HostPicture {
    size: wgpu::Extent3d,
    format: wgpu::TextureFormat,
    // Only this rectangle differs from the zero bits of a fresh texture.
    region: [u32; 4],
    data: Box<[u8]>,
}

impl HostPicture {
    fn pack(mut data: Vec<u8>, width: u32, height: u32, bpp: usize) -> ([u32; 4], Box<[u8]>) {
        let stride = width as usize * bpp;
        let (mut left, mut top, mut right, mut bottom) = (stride, height as usize, 0, 0);
        // Compare raw blocks. A negative zero, a NaN payload or color below
        // zero alpha carries bits just like a visible pixel.
        let zero = [0u8; 64];
        let occupied = |block: &[u8]| *block != zero[..block.len()];
        for (y, row) in data.chunks_exact(stride).enumerate() {
            let mut blocks = row.chunks(zero.len());
            let Some(first) = blocks.position(occupied) else { continue };
            let last = blocks.rposition(occupied).map_or(first, |i| first + 1 + i);
            left = left.min(first * zero.len());
            right = right.max(stride.min((last + 1) * zero.len()));
            top = top.min(y);
            bottom = y + 1;
        }
        if bottom == 0 {
            return ([0; 4], Box::default());
        }
        let x = left / bpp;
        let w = right.div_ceil(bpp) - x;
        let h = bottom - top;
        if w * h * bpp != data.len() {
            for y in 0..h {
                let start = (top + y) * stride + x * bpp;
                data.copy_within(start..start + w * bpp, y * w * bpp);
            }
            data.truncate(h * w * bpp);
        }
        ([x as u32, top as u32, w as u32, h as u32], data.into_boxed_slice())
    }

    fn copy(engine: &Engine, texture: &wgpu::Texture, staging: u64) -> Result<Self> {
        let _timer = crate::prof::span("publication.readback");
        let size = texture.size();
        let device = &engine.gpu.device;
        let data = crate::readback::read_texture_raw_staged(
            device,
            &engine.gpu.queue,
            texture,
            size.width,
            size.height,
            crate::readback::TRANSFER_TIMEOUT,
            staging.min(device.limits().max_buffer_size),
        )?;
        if crate::prof::on() {
            let (row, _) = copy_layout([size.width, size.height], texture.format());
            let rows = crate::readback::readback_rows_per_band(
                row as u32,
                staging.min(device.limits().max_buffer_size),
                size.height,
            );
            crate::prof::add_work("publication.transfer_submit", 0, u64::from(size.height.div_ceil(rows)));
            crate::prof::add_work("publication.readback_bytes", 0, data.len() as u64);
        }
        crate::scratch::count("publication.copy_to_host");
        let format = texture.format();
        let (region, data) = Self::pack(data, size.width, size.height, format.block_copy_size(None).unwrap() as usize);
        Ok(Self { size, format, region, data })
    }

    fn upload(&self, engine: &Engine, staging: u64) -> Result<wgpu::Texture> {
        let _timer = crate::prof::span("publication.upload");
        if crate::prof::on() {
            crate::prof::add_work("publication.upload_bytes", 0, self.data.len() as u64);
        }
        let texture = engine.scratch.owned_texture(
            &engine.gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("restored frame picture"),
                size: self.size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.format,
                usage: wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        crate::scratch::count("publication.copy_to_device");
        let [x, top, width, height] = self.region;
        if height == 0 {
            return Ok(texture);
        }
        let row = width * self.format.block_copy_size(None).unwrap();
        let padded = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let rows = crate::readback::readback_rows_per_band(
            padded,
            staging.min(engine.gpu.device.limits().max_buffer_size),
            height,
        );
        for y in (0..height).step_by(rows as usize) {
            let height = rows.min(height - y);
            let offset = y as usize * row as usize;
            let end = offset + height as usize * row as usize;
            let mut target = texture.as_image_copy();
            target.origin.x = x;
            target.origin.y = top + y;
            engine.gpu.queue.write_texture(
                target,
                &self.data[offset..end],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
            // Flush each band before acquiring its successor's staging memory.
            let submission = engine.gpu.queue.submit([]);
            crate::scratch::count("publication.transfer_submit");
            moda_text_draw::device::wait_for_transfer(
                &engine.gpu.device, &engine.gpu.queue,
                Some(submission), Some(crate::readback::TRANSFER_TIMEOUT),
            )?;
        }
        Ok(texture)
    }
}

#[derive(Default)]
struct Picture {
    gpu: Option<wgpu::Texture>,
    host: Option<HostPicture>,
}

/// Scratch owns actual queue fences. The plan owns the reusable count of each
/// descriptor between instructions. On failure restore ordinary pool ownership.
struct Slots<'a> {
    engine: &'a Engine,
    keep: HashMap<TexKey, usize>,
}

impl Slots<'_> {
    fn apply(&self) {
        self.engine.scratch.retain_publication_slots(&self.keep);
        self.engine.scratch.set_publication_requests(Some(self.keep.clone()));
    }
}

impl Drop for Slots<'_> {
    fn drop(&mut self) {
        self.engine.scratch.set_publication_requests(None);
    }
}

impl Plan {
    fn bind_stages(&self, pc: usize, stages: &mut [Option<wgpu::Buffer>],
        mut allocate: impl FnMut(u64) -> wgpu::Buffer) -> Vec<wgpu::Buffer> {
        self.ops[pc].stages.iter().map(|&slot| {
            stages[slot].get_or_insert_with(|| allocate(self.stage_bytes[slot])).clone()
        }).collect()
    }

    fn draw(&self, frame: &Frame, graph: &PictureGraph, host: &impl PictureHost, reserve: u64, budget: u64) -> Result<Vec<wgpu::Texture>> {
        let mut pictures: Vec<_> = (0..frame.pages.len()).map(|_| Picture::default()).collect();
        let mut stages = vec![None; self.stage_bytes.len()];
        let mut passes = HashMap::new();
        let device = host.engine(graph.scopes - 1);
        let mut results = HashMap::new();
        let mut slots = HashMap::new();
        for &step in &self.steps {
            if let Step::Span(id, _) = step {
                let owner = frame.pages[id].owner;
                slots.entry(owner).or_insert_with(|| {
                    let group = Slots { engine: host.engine(owner), keep: HashMap::new() };
                    group.apply();
                    group
                });
            }
        }
        for (pc, &step) in self.steps.iter().enumerate() {
            let op = &self.ops[pc];
            for &(id, band) in &op.restore {
                let picture = &mut pictures[id];
                picture.gpu = Some(picture.host.as_ref().expect("planned host copy").upload(device, band)?);
            }
            let mut updated = BTreeSet::new();
            match step {
                Step::World(id) => pictures[id].gpu = Some(graph.finish(id, None, &[], host)?),
                Step::Output(id) => {
                    results.insert(id, pictures[id].gpu.as_ref().unwrap().clone());
                }
                Step::Span(id, index) => {
                    let page = graph.pages[id].as_ref().unwrap();
                    let inputs = page.spans[index]
                        .reads
                        .iter()
                        .map(|(child, _)| pictures[*child].gpu.as_ref().unwrap().clone())
                        .collect();
                    let pass = passes.entry(id).or_insert_with(|| OpenPage::new(page));
                    if let Some(texture) = graph.draw_span(id, index, pass, host, inputs)? {
                        let bindings = self.bind_stages(pc, &mut stages, |bytes| host.allocate_stage(bytes));
                        pictures[id].gpu = Some(graph.finish(id, Some(texture), &bindings, host)?);
                        passes.remove(&id);
                    }
                    updated.insert(frame.pages[id].owner);
                }
            }
            for &rank in &op.free_stages { stages[rank] = None; }
            for &id in &op.release {
                pictures[id] = Picture::default();
            }
            for (from, to, key) in &op.move_slots {
                slots[from].engine.scratch.move_publication_slot(&slots[to].engine.scratch, key);
            }
            for (owner, key, delta) in &op.slots {
                let keep = &mut slots.get_mut(owner).unwrap().keep;
                let count = keep.entry(key.clone()).or_default();
                *count = count.checked_add_signed(*delta).expect("planned scratch slot");
                if *count == 0 {
                    keep.remove(key);
                }
                updated.insert(*owner);
            }
            for owner in updated {
                slots[&owner].apply();
            }
            for &id in &op.spill {
                if pictures[id].host.is_some() {
                    pictures[id].gpu.take();
                }
            }
            for &(id, band) in &op.save {
                let picture = &mut pictures[id];
                let texture = picture.gpu.take().expect("planned resident picture");
                picture.host = Some(HostPicture::copy(device, &texture, band)?);
            }
        }
        if crate::prof::on() {
            let _ = writeln!(std::io::stderr(), "canvas publication plan: {} peak bytes, {} mandatory bytes, {} budget bytes",
                self.peak + reserve, self.required + reserve, budget
            );
        }
        Ok(frame.outputs.iter().map(|id| results[id].clone()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct LayoutHost(Engine);

    impl PictureHost for LayoutHost {
        type Bindings = ();

        fn engine(&self, _: usize) -> &Engine { &self.0 }
        fn stage_bytes(&self, _: usize) -> Vec<u64> { Vec::new() }
        fn output(&self, _: usize) -> ([u32; 2], wgpu::TextureFormat, Option<wgpu::TextureFormat>) { unreachable!() }
        fn world_storage(&self, _: &[usize]) -> Result<(u64, u64)> { unreachable!() }
        fn allocate_stage(&self, _: u64) -> wgpu::Buffer { unreachable!() }
        fn converts_binding(&self, _: usize, _: usize) -> bool { unreachable!() }
        fn bind(&self, _: usize, _: &[(usize, wgpu::Texture)]) -> Result<()> { unreachable!() }
        fn finish(&self, _: usize, _: Option<wgpu::Texture>, _: &[wgpu::Buffer]) -> Result<wgpu::Texture> { unreachable!() }
    }

    #[test]
    #[ignore = "requires a working GPU adapter"]
    fn publication_admits_resumed_stroke_check_attachments() -> Result<()> {
        use moda_scene::value::json;
        use wgpu::{TextureFormat as F, TextureUsages as U};

        let gpu = crate::device::GpuContext::new(crate::device::BackendChoice::Auto)?;
        let host = LayoutHost(Engine::new_with_frame_format(gpu, F::Rgba16Float)?);
        let scene = Scene::load(&json!({
            "nodes":[{"id":"line","type":"path","closed":false,"points":[
                {"type":"move","x":4,"y":16}, {"type":"line","x":28,"y":16}
            ],"strokes":[{"id":"ink","width":6,"paint":{
                "type":"program","unit":0,"inputs":1,"site":3,"stroke_uv":true
            }}]}],
            "pages":[{"id":"page","width":3840,"height":2160,"nodeIds":["line"]}]
        }))?;
        for requested in [1, 4] {
            let options = RenderOptions { sample_count: requested, ..Default::default() };
            let (coverage, warnings) = build_coverage_plan(&scene, 0, &options)?;
            warnings.ensure_drawn()?;
            let empty = coverage.painter_span(Vec::new());
            let mut graph = PictureGraph::new(1);
            graph.pages[0] = Some(Page {
                scope: 0, capture: true, whole: None, keep_depth: false, tiled: None,
                spans: vec![
                    Span { coverage: coverage.clone(), reads: Vec::new() },
                    Span { coverage: empty.clone(), reads: Vec::new() },
                ],
            });
            let plan = |graph: &PictureGraph, limit| {
                let frame = graph.layout(&host, &[0])?;
                Ok::<_, anyhow::Error>(Plan::new(&frame, frame.order(limit).0, limit))
            };
            let baseline = plan(&graph, u64::MAX)?.required;
            let spans = &mut graph.pages[0].as_mut().unwrap().spans;
            spans[0].coverage = empty;
            spans[1].coverage = coverage;

            let samples = host.0.frame_sample_count(requested);
            let price = |samples, usage| host.0.scratch.texture_price(&host.0.gpu.device,
                TexKey::capture(3840, 2160, 1, samples, F::Rgba16Float, usage));
            let marker = price(1, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING);
            let msaa = if samples > 1 { price(samples, U::RENDER_ATTACHMENT) } else { 0 };
            let required = baseline + marker + msaa;
            assert_eq!(plan(&graph, required - 1)?.required, required,
                "the committed painter color coexists with diagnostic attachments at {samples}x");
        }
        Ok(())
    }

    #[test]
    fn sparse_spills_preserve_every_bit_of_the_source() {
        for bytes_per_pixel in [4, 8] {
            let (width, height) = (77, 11);
            let mut bytes = vec![0; width * height * bytes_per_pixel];
            for (x, y, word) in [(17, 6, 0x80000000u32), (73, 7, 0x7f807fff)] {
                let i = (y * width + x) * bytes_per_pixel;
                bytes[i..i + 4].copy_from_slice(&word.to_ne_bytes());
            }
            let ([x, y, w, h], packed) = HostPicture::pack(bytes.clone(), width as u32, height as u32, bytes_per_pixel);
            assert_eq!((y, h), (6, 2));
            let mut restored = vec![0; bytes.len()];
            for (i, row) in packed.chunks_exact(w as usize * bytes_per_pixel).enumerate() {
                let at = ((y as usize + i) * width + x as usize) * bytes_per_pixel;
                restored[at..at + row.len()].copy_from_slice(row);
            }
            assert_eq!(restored, bytes);
            assert!(HostPicture::pack(vec![0; bytes.len()], width as u32, height as u32, bytes_per_pixel).1.is_empty());
        }
    }

}
